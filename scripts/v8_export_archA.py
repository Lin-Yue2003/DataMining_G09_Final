"""Refit final ArchA_Stack on 100% development pairs, export weights, and upload to Hugging Face Hub.

Strictly development-only (464 common matched pairs or --dataset full508 for all 508 dev pairs).
Never reads or scores the locked 254-conversation holdout.

Exported bundle (models/v8_archA_stack/):
  - member_seed{s}_inner{k}.pt : 6 early-stopped DeBERTa-v3-small LoRA + linear head checkpoints
  - proxy_lr.joblib            : StandardScaler + zero-intercept L2 LR on 32-dim DialogueProxy
  - model_config.json          : architecture metadata, temperature T, 2 meta-weights, diagnostics, SHA256s
  - inference.py               : standalone pairwise inference helper
  - README.md                  : Hugging Face Model Card

Usage:
  1. Export weights locally (GPU):
       PYTHONPATH=src:scripts python scripts/v8_export_archA.py --export-dir models/v8_archA_stack
  2. Export and upload to Hugging Face Hub using HF_TOKEN:
       HF_TOKEN=hf_xxx PYTHONPATH=src:scripts python scripts/v8_export_archA.py \
           --export-dir models/v8_archA_stack --hf-repo cga-2018-archA-stack
  3. Upload an already-exported directory without retraining:
       HF_TOKEN=hf_xxx PYTHONPATH=src:scripts python scripts/v8_export_archA.py \
           --export-dir models/v8_archA_stack --hf-repo cga-2018-archA-stack --upload-only
"""
import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

from cga_pipeline.common import ROOT
from cga_pipeline.data import development
from cga_pipeline.features import dialogue_proxies
from cga_pipeline.paper2018 import matched_pairs
from v8_pairwise_neural import DEFAULT_MODEL, encode_two_turn_balanced
from v8_simple import (
    fit_temperature,
    predict_logits,
    train_early_stopped_member,
)
from v8_tabular import (
    C_GRID,
    _fit_dense_block_oof,
    _inner_splits,
    expit,
    load_v8_data,
    tune_and_fit_meta,
)

DEFAULT_EXPORT_DIR = ROOT / 'models/v8_archA_stack'

INFERENCE_TEMPLATE = '''"""Standalone inference script for CGA-2018 V8 ArchA_Stack (pairwise risk ranker).

Given two conversations (c0 = left, c1 = right), each represented by ONLY its first two
non-header comments (text1, text2), predicts the relative probability p_left in [0, 1]
that c0 (rather than c1) will later experience a personal attack.
Strictly anti-symmetric: predict_pair(c0, c1) + predict_pair(c1, c0) == 1.0.
"""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
RULES = {
    'request': r'\\b(?:could you|would you|can you|please|why|how|explain|clarify|provide|source|reference|summary|summarize|summarise)\\b',
    'reflective': r'\\b(?:summary|summarize|summarise|consensus|rfc|what you learned|what you have learned)\\b',
    'acknowledge': r'\\b(?:thanks|thank you|appreciate|sorry|i agree)\\b',
    'reason': r'\\b(?:because|since|due to|reason|evidence|source|reference|policy)\\b',
    'action': r"\\b(?:i'll|i will|let's|we can|i can|propose|suggest)\\b",
    'referral': r'\\b(?:read my|read the|see my|see the|talk page|wiki_link|rfc|ani)\\b',
    'refusal': r"\\b(?:won't|will not|no intention|refuse|not my responsibility|not my style)\\b",
    'disengage': r"\\b(?:end of discussion|goodbye|stop discussing|won't discuss|will not discuss)\\b",
    'moderation': r'\\b(?:warn|warning|warnings|block|blocked|ban|banned|administrator|policy|tolerated)\\b',
    'past': r'\\b(?:previous|previously|earlier|recent|again|already|history|have been|you have|because of)\\b',
    'attack': r'\\b(?:attack|attacks|attacking|harass|harassment|personal insult)\\b',
    'quote': r'\\b(?:said|wrote|called|quoted|quotation)\\b|["“”]',
    'sanction': r'\\b(?:i have blocked|this account|your account|one week|for \\d+ days)\\b',
}


def _matches(name, text):
    return float(bool(re.search(RULES[name], str(text).lower())))


def dialogue_proxy_32(text1, text2):
    a, b = str(text1), str(text2)
    q = float('?' in a)
    req = _matches('request', a)
    ref = _matches('reflective', a)
    ack, reason, action, referral, refusal, disengage = [
        _matches(k, b) for k in ('acknowledge', 'reason', 'action', 'referral', 'refusal', 'disengage')
    ]
    sa, sb = set(WORD.findall(a.lower())), set(WORD.findall(b.lower()))
    overlap = len(sa & sb) / max(1, len(sa | sb))
    req_vals = [
        q, req, ref, ack, reason, action, referral, refusal, disengage, overlap,
        q * referral, req * reason, req * refusal, ref * referral, ref * action, ack * refusal,
    ]
    role = []
    for text in (a, b):
        mod, past, atk = _matches('moderation', text), _matches('past', text), _matches('attack', text)
        words = WORD.findall(text.lower())
        you_rate = sum(w in ('you', 'your', 'yours') for w in words) / max(1, len(words))
        role += [mod, past, atk, you_rate, _matches('quote', text), mod * atk, past * atk, _matches('sanction', text)]
    return np.asarray(req_vals + role, dtype=np.float64)


class _TextPairwiseModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        base = AutoModel.from_pretrained(cfg['backbone'])
        lcfg = LoraConfig(
            r=cfg['lora_r'],
            lora_alpha=cfg['lora_alpha'],
            lora_dropout=cfg['lora_dropout'],
            target_modules=cfg['lora_targets'],
            bias='none',
        )
        self.encoder = get_peft_model(base, lcfg)
        h = AutoConfig.from_pretrained(cfg['backbone']).hidden_size
        self.text_head = nn.Sequential(nn.Dropout(cfg['head_dropout']), nn.Linear(h * 4, 1, bias=False))

    def score(self, ids, mask, owners):
        z = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        pooled = []
        for turn in (0, 1):
            m = (owners == turn).to(z.dtype)
            v = (z * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp_min(1.0)
            pooled.append(F.normalize(v.float(), dim=1))
        a, b = pooled
        rep = torch.cat([a, b, (a - b).abs(), a * b], dim=1)
        return self.text_head(rep).squeeze(-1)


def _encode(tokenizer, text1, text2, max_length=256):
    ids1 = tokenizer.encode(str(text1), add_special_tokens=False)
    ids2 = tokenizer.encode(str(text2), add_special_tokens=False)
    while len(ids1) + len(ids2) > max_length - 3:
        (ids1 if len(ids1) >= len(ids2) else ids2).pop()
    cls_id = tokenizer.cls_token_id or 1
    sep_id = tokenizer.sep_token_id or 2
    return [cls_id] + ids1 + [sep_id] + ids2 + [sep_id], [-1] + [0] * len(ids1) + [-1] + [1] * len(ids2) + [-1]


class ArchAStackPredictor:
    def __init__(self, bundle_dir, device='auto'):
        self.bundle_dir = Path(bundle_dir)
        self.cfg = json.loads((self.bundle_dir / 'model_config.json').read_text(encoding='utf-8'))
        self.device = torch.device('cuda' if (device == 'auto' and torch.cuda.is_available()) else ('cpu' if device == 'auto' else device))
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.cfg['backbone'], use_fast=False)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(self.cfg['backbone'])
        self.proxy_lr = joblib.load(self.bundle_dir / 'proxy_lr.joblib')
        self.model = _TextPairwiseModel(self.cfg).to(self.device)
        self.model.eval()
        self.member_states = [
            torch.load(self.bundle_dir / m['file'], map_location='cpu', weights_only=True)
            for m in self.cfg['members']
        ]

    @torch.inference_mode()
    def predict_pair(self, c0_text1, c0_text2, c1_text1, c1_text2):
        max_len = self.cfg['max_length']
        pad_id = self.tokenizer.pad_token_id or 0
        e0, e1 = _encode(self.tokenizer, c0_text1, c0_text2, max_len), _encode(self.tokenizer, c1_text1, c1_text2, max_len)
        L = max(len(e0[0]), len(e1[0]))
        ids = torch.full((2, L), pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros((2, L), dtype=torch.long, device=self.device)
        own = torch.full((2, L), -1, dtype=torch.long, device=self.device)
        for i, (seq, ow) in enumerate((e0, e1)):
            ids[i, :len(seq)] = torch.tensor(seq, device=self.device)
            mask[i, :len(seq)] = 1
            own[i, :len(seq)] = torch.tensor(ow, device=self.device)

        neural_logits = []
        for state in self.member_states:
            self.model.load_state_dict(state, strict=False)
            scores = self.model.score(ids, mask, own).cpu().numpy()
            neural_logits.append(float(scores[0] - scores[1]))

        z_neural = float(np.mean(neural_logits)) / self.cfg['temperature']
        px_diff = (dialogue_proxy_32(c1_text1, c1_text2) - dialogue_proxy_32(c0_text1, c0_text2))[None, :]
        z_proxy = float(self.proxy_lr.decision_function(px_diff)[0])

        w_n = self.cfg['meta_weights']['Neural']
        w_p = self.cfg['meta_weights']['Proxy']
        z_final = w_n * z_neural + w_p * z_proxy
        p_left = float(1.0 / (1.0 + np.exp(-z_final)))
        return {
            'p_left_attacks': p_left,
            'predict_left': p_left > 0.5,
            'z_neural': z_neural,
            'z_proxy': z_proxy,
        }
'''


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build_model_card(cfg):
    return f"""---
license: apache-2.0
base_model: {cfg['backbone']}
tags:
  - text-classification
  - pairwise-ranking
  - lora
  - conversations-gone-awry
  - wikipedia
language:
  - en
---

# CGA-2018 V8 Final Candidate: `ArchA_Stack`

Minimal, strictly anti-symmetric pairwise early-warning ranker for **Conversations Gone Awry (ACL 2018)** — predicting which of two same-page Wikipedia discussions will later derail into a personal attack using **only the first two non-header comments** of each thread.

## Architecture Summary

`ArchA_Stack` eliminates all ConvoKit, external 2018 toxicity API, ONNX, PCA, and TF-IDF dependencies and combines only two lightweight, zero-leakage components:

1. **Pure-Text Pairwise Neural Ranker (`DeBERTa-v3-small` + LoRA `r={cfg['lora_r']}`)**
   - Shared balanced two-turn encoder (`[CLS] text1 [SEP] text2 [SEP]`, max 256 tokens), turn-specific mean-pooling + L2 normalization → `[h1, h2, |h1-h2|, h1⊙h2]` → zero-bias linear head producing scalar risk `s(c)`.
   - Trained with Bradley-Terry pairwise loss `BCEWithLogits(s(c0) - s(c1), y)`.
   - Bagged across `{cfg['inner_folds']}` page-grouped inner folds × `{len(cfg['seeds'])}` seeds (`{len(cfg['members'])}` early-stopped LoRA checkpoints), with true weight-level early stopping (`max_epochs={cfg['max_epochs']}`, `patience={cfg['patience']}`) and post-hoc temperature scaling (`T={cfg['temperature']:.4f}`).
2. **32-dim Pure-Python Regex `DialogueProxy` L2 Logistic Regression**
   - Captures request/referral/refusal/acknowledgment and moderation/past-event/second-person lexical proxies directly from `(text1, text2)`.
3. **Zero-Intercept Non-Negative Meta-Fusion**
   - Combines `[z_neural, z_proxy]` with non-negative weights `w_Neural={cfg['meta_weights']['Neural']:.4f}`, `w_Proxy={cfg['meta_weights']['Proxy']:.4f}`.
   - Strictly anti-symmetric: swapping left and right conversations guarantees `p(c1, c0) = 1 - p(c0, c1)`.

## Development Set Performance (464 Matched Pairs, Grouped 5-Fold CV)

| Model | Accuracy (464 pairs) | Brier Score ↓ | Missing-Prompt Slice (103 pairs) |
|---|---:|---:|---:|
| ACL 2018 Reconstructed `P52` | 64.01% (297/464) | 0.2277 | 59.22% |
| V7 Candidate `V7_C` (1,612 dims) | 68.10% (316/464) | 0.2093 | 57.28% |
| **V8 Final `ArchA_Stack` (this repo)** | **70.47% (327/464)** | **0.1983** | **69.90%** |

> **Scope & Provenance**: Trained exclusively on the `{cfg['train_pairs']}` development pairs (`{cfg['dataset']}`). The locked 254-conversation (127-pair) holdout test set was **never accessed or scored** during training or model selection.

## Quick Usage

```python
from inference import ArchAStackPredictor

predictor = ArchAStackPredictor(".")
res = predictor.predict_pair(
    c0_text1="Could you provide a source for that edit?",
    c0_text2="Read the talk page. I won't discuss this again.",
    c1_text1="Hi, could we check the citation format here?",
    c1_text2="Sure, thanks for pointing that out! I'll fix it.",
)
print(res)
```
"""


def load_pairs_for_export(dataset='overlap464'):
    if dataset == 'overlap464':
        pairs, _, blocks = load_v8_data('grouped5')
        proxy_diff = blocks['proxy']
    elif dataset == 'full508':
        d, _ = development()
        pairs = matched_pairs(d)
        p0 = np.stack([np.r_[dialogue_proxies(a, b)] for a, b in zip(pairs.c0_text1, pairs.c0_text2)])
        p1 = np.stack([np.r_[dialogue_proxies(a, b)] for a, b in zip(pairs.c1_text1, pairs.c1_text2)])
        proxy_diff = (p1 - p0).astype(np.float64)
    else:
        raise ValueError(f'Unknown dataset: {dataset}')
    return pairs, proxy_diff


def export_archA_stack(args):
    t0 = time.monotonic()
    export_dir = Path(args.export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else ('cpu' if args.device == 'auto' else args.device))
    local_only = args.local_files_only or os.environ.get('HF_HUB_OFFLINE') == '1'

    pairs, proxy_diff = load_pairs_for_export(args.dataset)
    y = pairs.y.to_numpy()
    print(f'[v8_export_archA] Refitting ArchA_Stack on {len(pairs)} dev pairs ({args.dataset}) | device={device}', flush=True)

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False, local_files_only=local_only)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=local_only)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    enc_c0 = [encode_two_turn_balanced(tokenizer, a, b, args.max_length) for a, b in zip(pairs.c0_text1, pairs.c0_text2)]
    enc_c1 = [encode_two_turn_balanced(tokenizer, a, b, args.max_length) for a, b in zip(pairs.c1_text1, pairs.c1_text2)]

    cfg = {
        'lora_r': args.lora_r,
        'lora_alpha': args.lora_r * 2,
        'lora_dropout': args.lora_dropout,
        'head_dropout': args.head_dropout,
        'proxy_dropout': 0.20,
        'lr': args.lr,
        'head_lr': args.head_lr,
        'proxy_lr': 2e-3,
        'weight_decay': args.weight_decay,
        'proxy_wd': 0.50,
        'label_smoothing': args.label_smoothing,
        'max_epochs': args.max_epochs,
        'patience': args.patience,
        'min_delta': 1e-4,
        'micro_batch': args.micro_batch,
        'grad_accum': args.grad_accum,
        'max_length': args.max_length,
    }

    sgkf = StratifiedGroupKFold(n_splits=args.inner_folds)
    inner_splits = list(sgkf.split(np.zeros(len(pairs)), y, pairs.group_id.to_numpy()))

    seed_inner_oof = []
    members_meta = []
    lora_targets = None

    for seed in args.seeds:
        oof_tr = np.zeros(len(pairs), dtype=np.float64)
        for k_idx, (ia, ib) in enumerate(inner_splits):
            m_seed = seed * 100 + k_idx
            model, _, _, amp_dt, info = train_early_stopped_member(
                args.model, enc_c0, enc_c1, y, ia, ib, pad_id, device, cfg, m_seed,
                use_proxy=False, local_files_only=local_only,
            )
            if lora_targets is None:
                lora_targets = list(model.encoder.peft_config['default'].target_modules)
            oof_tr[ib] = predict_logits(model, enc_c0, enc_c1, ib, pad_id, device, amp_dt)

            fname = f'member_seed{seed}_inner{k_idx}.pt'
            fpath = export_dir / fname
            torch.save(model.get_trainable_state(), fpath)
            members_meta.append({
                'file': fname,
                'seed': seed,
                'inner_fold': k_idx,
                'best_epoch': info['best_epoch'],
                'stopped_epoch': info['stopped_epoch'],
                'best_val_logloss': info['best_val_logloss'],
                'sha256': sha256_file(fpath),
            })
            print(f'  saved {fname} | best_ep={info["best_epoch"]}/{info["stopped_epoch"]} '
                  f'| val_ll={info["best_val_logloss"]:.4f}', flush=True)

            del model
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        seed_inner_oof.append(oof_tr)

    mean_inner_oof = np.mean(np.stack(seed_inner_oof, axis=0), axis=0)
    T = fit_temperature(mean_inner_oof, y)
    cal_inner_oof = mean_inner_oof / T

    # Fit 32-dim DialogueProxy LR via 5-fold group-stratified inner Log-Loss tuning
    proxy_inner = _inner_splits(pairs, y, n_splits=5)
    oof_pr, _, best_pr_cfg = _fit_dense_block_oof(proxy_diff, y, proxy_diff[:1], proxy_inner, c_grid=C_GRID, use_pca=False)
    best_c = float(best_pr_cfg[0])

    scaler = StandardScaler().fit(proxy_diff)
    scaler.scale_ = np.where(scaler.scale_ < 1e-12, 1.0, scaler.scale_)
    clf = LogisticRegression(C=best_c, solver='lbfgs', fit_intercept=False, max_iter=2000, tol=1e-6)
    clf.fit(scaler.transform(proxy_diff), y)
    proxy_pipe = Pipeline([('scaler', scaler), ('classifier', clf)])
    proxy_path = export_dir / 'proxy_lr.joblib'
    joblib.dump(proxy_pipe, proxy_path)

    # Fit 2-weight non-negative zero-intercept meta-learner strictly on inner-OOF logits
    Z_oof = np.column_stack([cal_inner_oof, oof_pr])
    _, w_meta, best_alpha = tune_and_fit_meta(Z_oof, y, Z_oof[:1], proxy_inner)

    oof_p_stack = expit(Z_oof @ w_meta)
    oof_acc = float(np.mean((oof_p_stack > 0.5) == y))
    oof_brier = float(np.mean((oof_p_stack - y) ** 2))

    model_cfg = {
        'model_name': 'CGA-2018 V8 ArchA_Stack',
        'scope': 'development_only_refit; locked 254-conversation holdout NOT accessed',
        'dataset': args.dataset,
        'train_pairs': int(len(pairs)),
        'backbone': args.model,
        'max_length': args.max_length,
        'lora_r': args.lora_r,
        'lora_alpha': args.lora_r * 2,
        'lora_dropout': args.lora_dropout,
        'lora_targets': sorted(lora_targets or ['query_proj', 'key_proj', 'value_proj']),
        'head_dropout': args.head_dropout,
        'max_epochs': args.max_epochs,
        'patience': args.patience,
        'inner_folds': args.inner_folds,
        'seeds': list(args.seeds),
        'temperature': float(T),
        'proxy_best_C': best_c,
        'meta_best_alpha': float(best_alpha),
        'meta_weights': {'Neural': float(w_meta[0]), 'Proxy': float(w_meta[1])},
        'proxy_lr_sha256': sha256_file(proxy_path),
        'members': members_meta,
        'inner_oof_diagnostics': {
            'neural_logloss': float(log_loss(y, np.clip(expit(cal_inner_oof), 1e-6, 1 - 1e-6))),
            'stack_acc': oof_acc,
            'stack_brier': oof_brier,
        },
        'elapsed_seconds': round(time.monotonic() - t0, 2),
    }

    (export_dir / 'model_config.json').write_text(json.dumps(model_cfg, indent=2), encoding='utf-8')
    (export_dir / 'inference.py').write_text(INFERENCE_TEMPLATE, encoding='utf-8')
    (export_dir / 'README.md').write_text(build_model_card(model_cfg), encoding='utf-8')

    print(f'[v8_export_archA] Exported bundle to {export_dir} in {model_cfg["elapsed_seconds"]}s '
          f'| T={T:.3f} | meta_w={model_cfg["meta_weights"]}', flush=True)
    return export_dir, model_cfg


def upload_to_hf(export_dir, repo_id, private=False):
    token = os.environ.get('HF_TOKEN')
    if not token:
        raise EnvironmentError(
            'HF_TOKEN environment variable is required to upload to Hugging Face Hub. '
            'Export it first: `export HF_TOKEN=hf_...`'
        )
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    if '/' not in repo_id:
        user = api.whoami()['name']
        repo_id = f'{user}/{repo_id}'

    print(f'[v8_export_archA] Uploading {export_dir} -> https://huggingface.co/{repo_id} (private={private})...', flush=True)
    api.create_repo(repo_id=repo_id, repo_type='model', private=private, exist_ok=True)
    commit_info = api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type='model',
        commit_message='Upload CGA-2018 V8 final candidate ArchA_Stack weights and inference code',
    )
    url = f'https://huggingface.co/{repo_id}'
    print(f'[v8_export_archA] Upload complete: {url}', flush=True)
    return url, commit_info


def main():
    parser = argparse.ArgumentParser(description='Export final ArchA_Stack weights & upload to Hugging Face Hub')
    parser.add_argument('--export-dir', type=str, default=str(DEFAULT_EXPORT_DIR))
    parser.add_argument('--dataset', choices=['overlap464', 'full508'], default='overlap464',
                        help='Development pair scope for final refit (default: overlap464 to match V7/V8 dev benchmark)')
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43])
    parser.add_argument('--inner-folds', type=int, default=3)
    parser.add_argument('--max-epochs', type=int, default=15)
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--head-lr', type=float, default=5e-4)
    parser.add_argument('--lora-r', type=int, default=4)
    parser.add_argument('--lora-dropout', type=float, default=0.15)
    parser.add_argument('--head-dropout', type=float, default=0.25)
    parser.add_argument('--weight-decay', type=float, default=0.05)
    parser.add_argument('--label-smoothing', type=float, default=0.05)
    parser.add_argument('--micro-batch', type=int, default=2)
    parser.add_argument('--grad-accum', type=int, default=4)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'])
    parser.add_argument('--hf-repo', type=str, default=None,
                        help='Hugging Face model repo ID (e.g., "cga-2018-archA-stack" or "user/repo")')
    parser.add_argument('--private', action='store_true', help='Create Hugging Face repo as private')
    parser.add_argument('--upload-only', action='store_true', help='Skip training and upload existing --export-dir')
    args = parser.parse_args()

    if not args.upload_only:
        export_archA_stack(args)

    if args.hf_repo:
        upload_to_hf(Path(args.export_dir), args.hf_repo, private=args.private)
    elif args.upload_only:
        raise ValueError('--upload-only requires --hf-repo')


if __name__ == '__main__':
    main()
