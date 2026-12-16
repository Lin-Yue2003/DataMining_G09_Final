"""V8 Stage 3 (GPU, 4GB VRAM safe): End-to-End Pairwise Ranking Fine-Tuning with LoRA.

Directly optimizes the V7/V8 pairwise task via anti-symmetric Bradley-Terry pairwise loss:
    logit(pair) = score(c0) - score(c1),  loss = BCEWithLogits(logit, y)
where y=1 means c0 (left) attacks and y=0 means c1 (right) attacks.

Engineered for RTX 3050 Laptop GPU (4GB VRAM):
  - Default backbone: microsoft/deberta-v3-small (or configurable via --model)
  - LoRA adapters (via peft) + gradient checkpointing
  - Automatic BF16 on Ampere+ GPUs (RTX 30xx/40xx) to avoid DeBERTa-v3 FP16 overflow
  - Small micro-batch (2 pairs = 4 turns) with gradient accumulation
  - Optional Reddit CGA-CMV intermediate pre-training (--pretrain-cmv) for transfer learning
  - Strict grouped 5-fold outer CV on the 464 common development pairs; never accesses holdout

Run from repo root:
    PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        python scripts/v8_pairwise_neural.py
"""
import argparse
import gc
import json
import os
import random
import re
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from cga_pipeline.common import ROOT, write_json
from cga_pipeline.paper2018 import pair_bootstrap
from v8_tabular import OUT_V7, OUT_V8, load_v8_data

DEFAULT_MODEL = 'microsoft/deberta-v3-small'
CMV_URL = 'https://zissou.infosci.cornell.edu/convokit/datasets/conversations-gone-awry-cmv-corpus/conversations-gone-awry-cmv-corpus.zip'


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_amp_dtype(device):
    """Use BF16 on Ampere+ (RTX 3050) for DeBERTa-v3 numerical stability; else FP16."""
    if device.type != 'cuda':
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def encode_two_turn_balanced(tokenizer, text1, text2, max_length=256):
    """Tokenize (text1, text2) with balanced truncation so neither turn starves the other.

    Returns (input_ids, turn_owner) where turn_owner is 0 for turn1 tokens, 1 for turn2 tokens, -1 for specials.
    """
    max_content = max_length - 3  # [CLS] t1 [SEP] t2 [SEP]
    ids1 = tokenizer.encode(str(text1), add_special_tokens=False)
    ids2 = tokenizer.encode(str(text2), add_special_tokens=False)

    while len(ids1) + len(ids2) > max_content:
        if len(ids1) >= len(ids2):
            ids1.pop()
        else:
            ids2.pop()

    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    if cls_id is None:
        cls_id = 1
    if sep_id is None:
        sep_id = 2

    input_ids = [cls_id] + ids1 + [sep_id] + ids2 + [sep_id]
    owners = [-1] + [0] * len(ids1) + [-1] + [1] * len(ids2) + [-1]
    return input_ids, owners


def collate_conversations(encoded_list, pad_id, device):
    max_len = max(len(x[0]) for x in encoded_list)
    bsz = len(encoded_list)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    owners = torch.full((bsz, max_len), -1, dtype=torch.long)
    for i, (ids, own) in enumerate(encoded_list):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :L] = 1
        owners[i, :L] = torch.tensor(own, dtype=torch.long)
    return {
        'input_ids': input_ids.to(device, non_blocking=True),
        'attention_mask': attention_mask.to(device, non_blocking=True),
        'owners': owners.to(device, non_blocking=True),
    }


def detect_lora_targets(model):
    """Auto-detect attention projection module names across DeBERTa, BERT, RoBERTa, ModernBERT."""
    names = {n.split('.')[-1] for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    for candidate in (
        ['query_proj', 'key_proj', 'value_proj'],  # DeBERTa-v2/v3
        ['query', 'key', 'value'],                 # BERT / RoBERTa / MiniLM
        ['q_proj', 'k_proj', 'v_proj'],            # LLaMA / Qwen style
        ['Wqkv'],                                  # ModernBERT
    ):
        found = [c for c in candidate if c in names]
        if found:
            return found
    return ['query_proj', 'value_proj']


class PairwiseRanker(nn.Module):
    """Shared two-turn dialogue encoder producing an anti-symmetric pairwise risk logit."""

    def __init__(self, model_name, use_lora=True, lora_r=8, lora_alpha=16, lora_dropout=0.1,
                 head_dropout=0.15, grad_checkpointing=True):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        base = AutoModel.from_pretrained(model_name)

        if grad_checkpointing and hasattr(base, 'gradient_checkpointing_enable'):
            try:
                base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            except TypeError:
                base.gradient_checkpointing_enable()
            if hasattr(base, 'enable_input_require_grads'):
                base.enable_input_require_grads()

        self.use_lora = False
        if use_lora:
            try:
                from peft import LoraConfig, get_peft_model
                targets = detect_lora_targets(base)
                lcfg = LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    target_modules=targets,
                    bias='none',
                )
                base = get_peft_model(base, lcfg)
                self.use_lora = True
            except ImportError:
                print('[v8_pairwise_neural] WARNING: peft not installed; falling back to unfreezing last 2 layers.', flush=True)
                for p in base.parameters():
                    p.requires_grad = False
                if hasattr(base, 'encoder') and hasattr(base.encoder, 'layer'):
                    for layer in base.encoder.layer[-2:]:
                        for p in layer.parameters():
                            p.requires_grad = True
                else:
                    for p in base.parameters():
                        p.requires_grad = True

        self.encoder = base
        h = self.config.hidden_size
        # Zero-bias linear head ensures pure anti-symmetry: score(c0) - score(c1)
        self.head = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(h * 4, 1, bias=False),
        )

    def encode_turn_rep(self, batch):
        out = self.encoder(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
        )
        z = out.last_hidden_state
        pooled = []
        for turn in (0, 1):
            mask = (batch['owners'] == turn).to(z.dtype)
            denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            vec = (z * mask.unsqueeze(-1)).sum(dim=1) / denom
            pooled.append(F.normalize(vec.float(), dim=1))
        a, b = pooled
        return torch.cat([a, b, (a - b).abs(), a * b], dim=1)

    def score_conversations(self, batch):
        rep = self.encode_turn_rep(batch)
        return self.head(rep).squeeze(-1)

    def forward_pairs(self, batch_c0, batch_c1):
        s0 = self.score_conversations(batch_c0)
        s1 = self.score_conversations(batch_c1)
        return s0 - s1

    def save_trainable(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        state = {k: v.cpu() for k, v in self.state_dict().items() if 'lora_' in k or k.startswith('head.')}
        if not self.use_lora:
            state = {k: v.cpu() for k, v in self.state_dict().items()}
        torch.save(state, folder / 'trainable_weights.pt')

    def load_trainable(self, folder, strict=False):
        path = Path(folder) / 'trainable_weights.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        self.load_state_dict(state, strict=strict)


def predict_pairs(model, enc_c0, enc_c1, indices, pad_id, device, amp_dtype, batch_size=8):
    model.eval()
    logits_all = []
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            idx = indices[start:start + batch_size]
            b0 = collate_conversations([enc_c0[i] for i in idx], pad_id, device)
            b1 = collate_conversations([enc_c1[i] for i in idx], pad_id, device)
            if amp_dtype is not None:
                with torch.amp.autocast('cuda', dtype=amp_dtype):
                    logits = model.forward_pairs(b0, b1)
            else:
                logits = model.forward_pairs(b0, b1)
            logits_all.extend(logits.float().cpu().numpy().tolist())
    return np.asarray(logits_all, dtype=np.float64)


def train_pairwise_model(model_name, enc_c0, enc_c1, y, tr_idx, pad_id, device, cfg, seed,
                         va_idx=None, init_dir=None, epochs_override=None):
    seed_everything(seed)
    model = PairwiseRanker(
        model_name,
        use_lora=cfg['use_lora'],
        lora_r=cfg['lora_r'],
        lora_alpha=cfg['lora_alpha'],
        lora_dropout=cfg['lora_dropout'],
        head_dropout=cfg['head_dropout'],
        grad_checkpointing=True,
    )
    if init_dir is not None and (Path(init_dir) / 'trainable_weights.pt').exists():
        model.load_trainable(init_dir, strict=False)
    model.to(device)

    amp_dtype = select_amp_dtype(device)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('head.')]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith('head.')]
    opt = torch.optim.AdamW(
        [
            {'params': enc_params, 'lr': cfg['lr']},
            {'params': head_params, 'lr': cfg['head_lr']},
        ],
        weight_decay=cfg['weight_decay'],
    )

    max_epochs = epochs_override if epochs_override is not None else cfg['epochs']
    eff_batch = cfg['micro_batch'] * cfg['grad_accum']
    steps_per_epoch = max(1, (len(tr_idx) + eff_batch - 1) // eff_batch)
    total_steps = max_epochs * steps_per_epoch
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps)

    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(tr_idx)
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        step_count = 0

        for start in range(0, len(order), eff_batch):
            group = order[start:start + eff_batch]
            for mstart in range(0, len(group), cfg['micro_batch']):
                sub = group[mstart:mstart + cfg['micro_batch']]
                b0 = collate_conversations([enc_c0[i] for i in sub], pad_id, device)
                b1 = collate_conversations([enc_c1[i] for i in sub], pad_id, device)
                yb = torch.as_tensor(y[sub], dtype=torch.float32, device=device)

                if amp_dtype is not None:
                    with torch.amp.autocast('cuda', dtype=amp_dtype):
                        logits = model.forward_pairs(b0, b1)
                        loss = F.binary_cross_entropy_with_logits(logits, yb)
                else:
                    logits = model.forward_pairs(b0, b1)
                    loss = F.binary_cross_entropy_with_logits(logits, yb)

                scaled_loss = loss * (len(sub) / len(group))
                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                loss_sum += float(loss.detach().cpu()) * len(sub)

            if use_scaler:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step_count += 1

        rec = {'epoch': epoch, 'train_loss': loss_sum / len(tr_idx)}
        if va_idx is not None:
            va_logits = predict_pairs(model, enc_c0, enc_c1, va_idx, pad_id, device, amp_dtype, batch_size=8)
            va_probs = expit(va_logits)
            rec['val_logloss'] = float(log_loss(y[va_idx], np.clip(va_probs, 1e-6, 1 - 1e-6)))
            rec['val_acc'] = float(np.mean((va_probs > 0.5) == y[va_idx]))
            rec['val_brier'] = float(np.mean((va_probs - y[va_idx]) ** 2))
        history.append(rec)

    return model, history, amp_dtype


def prepare_cmv_pairs(cache_dir, max_pairs=1500, seed=42):
    """Download & extract matched Reddit CMV first-two-turn pairs (zero Wikipedia overlap)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / 'conversations-gone-awry-cmv-corpus.zip'
    pairs_path = cache_dir / 'cmv_pairs.json'

    if pairs_path.exists():
        with open(pairs_path, 'r', encoding='utf-8') as f:
            rows = json.load(f)
        return rows[:max_pairs]

    if not zip_path.exists():
        print(f'[v8_pairwise_neural] Downloading Reddit CGA-CMV corpus from Cornell ({CMV_URL})...', flush=True)
        tmp = zip_path.with_suffix('.zip.partial')
        urllib.request.urlretrieve(CMV_URL, tmp)
        os.replace(tmp, zip_path)

    print('[v8_pairwise_neural] Parsing Reddit CGA-CMV first-two-turn pairs...', flush=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        conv_file = next(n for n in names if n.endswith('conversations.json'))
        utt_file = next(n for n in names if n.endswith('utterances.jsonl'))
        with zf.open(conv_file) as f:
            convs = json.load(f)

        # Group utterances by conversation_id sorted by timestamp
        by_conv = {}
        with zf.open(utt_file) as f:
            for line in f:
                u = json.loads(line)
                cid = str(u.get('conversation_id') or u.get('root'))
                text = (u.get('text') or '').strip()
                if not text or text in ('[deleted]', '[removed]'):
                    continue
                ts = u.get('timestamp') or 0
                by_conv.setdefault(cid, []).append((ts, text))

    # Build matched pairs using pair_id metadata
    pair_buckets = {}
    for cid, meta in convs.items():
        m = meta.get('meta', meta)
        pid = m.get('pair_id')
        awry = m.get('has_removed_comment')
        if pid is None or awry is None:
            continue
        utts = by_conv.get(str(cid), [])
        if len(utts) < 2:
            continue
        utts.sort(key=lambda x: x[0])
        pair_buckets.setdefault(str(pid), []).append((bool(awry), utts[0][1], utts[1][1]))

    rows = []
    rng = np.random.default_rng(seed)
    for i, (pid, items) in enumerate(sorted(pair_buckets.items())):
        if len(items) != 2 or {items[0][0], items[1][0]} != {True, False}:
            continue
        bad = next(x for x in items if x[0])
        good = next(x for x in items if not x[0])
        if i % 2 == 0:
            rows.append({'c0_t1': good[1], 'c0_t2': good[2], 'c1_t1': bad[1], 'c1_t2': bad[2], 'y': 0})
        else:
            rows.append({'c0_t1': bad[1], 'c0_t2': bad[2], 'c1_t1': good[1], 'c1_t2': good[2], 'y': 1})

    rng.shuffle(rows)
    with open(pairs_path, 'w', encoding='utf-8') as f:
        json.dump(rows, f)
    print(f'[v8_pairwise_neural] Extracted {len(rows)} Reddit CMV pairs (using up to {max_pairs}).', flush=True)
    return rows[:max_pairs]


def pretrain_on_cmv(model_name, tokenizer, device, cfg, max_pairs=1500, cmv_epochs=2):
    slug = re.sub(r'[^a-zA-Z0-9._-]+', '_', model_name)
    out_dir = ROOT / 'cache/v8_cmv_pretrain' / f'{slug}_n{max_pairs}_e{cmv_epochs}'
    if (out_dir / 'trainable_weights.pt').exists():
        print(f'[v8_pairwise_neural] Reusing cached CMV pre-trained weights: {out_dir}', flush=True)
        return out_dir

    rows = prepare_cmv_pairs(ROOT / 'cache/cmv', max_pairs=max_pairs)
    enc_c0 = [encode_two_turn_balanced(tokenizer, r['c0_t1'], r['c0_t2'], cfg['max_length']) for r in rows]
    enc_c1 = [encode_two_turn_balanced(tokenizer, r['c1_t1'], r['c1_t2'], cfg['max_length']) for r in rows]
    y = np.array([r['y'] for r in rows], dtype=np.int64)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    print(f'[v8_pairwise_neural] Pre-training on {len(rows)} Reddit CMV pairs for {cmv_epochs} epochs...', flush=True)
    model, hist, _ = train_pairwise_model(
        model_name, enc_c0, enc_c1, y, np.arange(len(rows)), pad_id, device,
        cfg, seed=42, va_idx=None, init_dir=None, epochs_override=cmv_epochs,
    )
    model.save_trainable(out_dir)
    write_json(out_dir / 'meta.json', {'model': model_name, 'cmv_pairs': len(rows), 'epochs': cmv_epochs, 'history': hist})
    del model
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return out_dir


def run(args):
    t_start = time.monotonic()
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else ('cpu' if args.device == 'auto' else args.device))
    amp_dtype = select_amp_dtype(device)
    print(f'[v8_pairwise_neural] Model={args.model} | Device={device} | AMP={amp_dtype} | LoRA={not args.no_lora}', flush=True)

    pairs, splits, blocks = load_v8_data('grouped5')
    y = pairs.y.to_numpy()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    enc_c0 = [encode_two_turn_balanced(tokenizer, a, b, args.max_length) for a, b in zip(pairs.c0_text1, pairs.c0_text2)]
    enc_c1 = [encode_two_turn_balanced(tokenizer, a, b, args.max_length) for a, b in zip(pairs.c1_text1, pairs.c1_text2)]

    cfg = {
        'use_lora': not args.no_lora,
        'lora_r': args.lora_r,
        'lora_alpha': args.lora_r * 2,
        'lora_dropout': 0.1,
        'head_dropout': 0.15,
        'lr': args.lr,
        'head_lr': args.head_lr,
        'weight_decay': 0.01,
        'epochs': args.epochs,
        'micro_batch': args.micro_batch,
        'grad_accum': args.grad_accum,
        'max_length': args.max_length,
    }

    init_dir = None
    tag = 'wiki_only'
    if args.pretrain_cmv:
        init_dir = pretrain_on_cmv(args.model, tokenizer, device, cfg, max_pairs=args.cmv_max_pairs, cmv_epochs=args.cmv_epochs)
        tag = f'cmv_transfer_{args.cmv_max_pairs}'

    slug = re.sub(r'[^a-zA-Z0-9._-]+', '_', args.model)
    out_dir = OUT_V8 / 'neural' / f'{slug}_{tag}'
    ckpt_dir = out_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    seed_logits = {}
    for seed in args.seeds:
        oof_logits = np.zeros(len(pairs), dtype=np.float64)
        fold_arr = np.full(len(pairs), -1, dtype=int)
        for fold, tr, va in splits:
            fold_arr[va] = fold
            ckpt = ckpt_dir / f'seed{seed}_fold{fold}.json'
            if ckpt.exists():
                saved = json.loads(ckpt.read_text(encoding='utf-8'))
                oof_logits[va] = np.asarray(saved['val_logits'], dtype=np.float64)
                print(f'  [resume] seed={seed} fold={fold} epoch={saved["selected_epoch"]}', flush=True)
                continue

            # Inner group-stratified CV strictly inside outer train fold to choose best epoch by log-loss
            groups_tr = pairs.iloc[tr].group_id.to_numpy()
            sgkf = StratifiedGroupKFold(n_splits=max(2, args.inner_splits))
            inner_list = list(sgkf.split(np.zeros(len(tr)), y[tr], groups_tr))[:args.inner_eval_folds]

            val_losses_by_epoch = np.zeros(cfg['epochs'], dtype=np.float64)
            for ia, ib in inner_list:
                m_in, hist_in, _ = train_pairwise_model(
                    args.model, enc_c0, enc_c1, y, tr[ia], pad_id, device, cfg, seed=seed,
                    va_idx=tr[ib], init_dir=init_dir,
                )
                for h in hist_in:
                    val_losses_by_epoch[h['epoch'] - 1] += h['val_logloss'] / len(inner_list)
                del m_in
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

            best_epoch = int(np.argmin(val_losses_by_epoch)) + 1

            # Refit on full outer training fold for best_epoch
            model, _, amp_dt = train_pairwise_model(
                args.model, enc_c0, enc_c1, y, tr, pad_id, device, cfg, seed=seed,
                va_idx=None, init_dir=init_dir, epochs_override=best_epoch,
            )
            va_logits = predict_pairs(model, enc_c0, enc_c1, va, pad_id, device, amp_dt, batch_size=8)
            oof_logits[va] = va_logits

            va_probs = expit(va_logits)
            va_acc = float(np.mean((va_probs > 0.5) == y[va]))
            va_brier = float(np.mean((va_probs - y[va]) ** 2))
            print(
                f'  seed={seed} fold={fold} | selected_epoch={best_epoch} '
                f'(inner_logloss={val_losses_by_epoch[best_epoch - 1]:.4f}) '
                f'| outer_acc={va_acc:.4f} outer_brier={va_brier:.4f}',
                flush=True,
            )

            tmp = ckpt.with_suffix('.json.partial')
            tmp.write_text(json.dumps({
                'seed': seed,
                'fold': int(fold),
                'selected_epoch': best_epoch,
                'inner_val_logloss_curve': val_losses_by_epoch.tolist(),
                'val_logits': va_logits.tolist(),
                'outer_acc': va_acc,
                'outer_brier': va_brier,
            }, indent=2), encoding='utf-8')
            os.replace(tmp, ckpt)

            del model
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        seed_logits[seed] = oof_logits

    # Average logits across seeds (strictly anti-symmetric) & compute probabilities
    mean_logits = np.mean(np.stack([seed_logits[s] for s in args.seeds], axis=0), axis=0)
    mean_probs = expit(mean_logits)

    model_label = f'V8_Neural_{tag}'
    oof_df = pairs[['pair_id', 'group_id', 'y']].assign(
        fold=fold_arr,
        model=model_label,
        logit=mean_logits,
        score=mean_probs,
        correct_credit=((mean_probs > 0.5) == y).astype(int),
        brier=(mean_probs - y) ** 2,
    )
    oof_df.to_csv(out_dir / 'grouped5_oof.csv', index=False)

    # Also write latest pointer for Stage 4 fusion
    latest_path = OUT_V8 / 'neural/latest_grouped5_oof.csv'
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    oof_df.to_csv(latest_path, index=False)

    acc = oof_df['correct_credit'].mean()
    brier = oof_df['brier'].mean()
    print(f'\n[v8_pairwise_neural] DONE ({time.monotonic() - t_start:.1f}s) | {model_label}: '
          f'grouped5 Acc={acc:.4f} ({oof_df["correct_credit"].sum()}/{len(pairs)}), Brier={brier:.4f}', flush=True)

    # Quick CI against V7_C if present
    v7_oof_path = OUT_V7 / 'grouped5/oof.csv'
    if v7_oof_path.exists():
        v7_c = pd.read_csv(v7_oof_path, dtype={'pair_id': str, 'group_id': str})
        v7_c = v7_c[v7_c.model == 'C'].copy()
        v7_c['model'] = 'V7_C'
        both = pd.concat([oof_df[['pair_id', 'group_id', 'correct_credit', 'model']],
                          v7_c[['pair_id', 'group_id', 'correct_credit', 'model']]], ignore_index=True)
        ci = pair_bootstrap(both, model_label, 'V7_C')
        print(f'  vs V7_C: delta_acc={ci["delta_pair_accuracy"]:+.4f} [{ci["CI_low"]:+.4f}, {ci["CI_high"]:+.4f}]', flush=True)


def main():
    parser = argparse.ArgumentParser(description='V8 Stage 3 Pairwise LoRA Neural Ranker (4GB VRAM safe)')
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43])
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=2e-4, help='LoRA adapter learning rate')
    parser.add_argument('--head-lr', type=float, default=1e-3, help='Pairwise linear head learning rate')
    parser.add_argument('--lora-r', type=int, default=8)
    parser.add_argument('--no-lora', action='store_true')
    parser.add_argument('--micro-batch', type=int, default=2, help='Pairs per micro-step (2 pairs = 4 turns; safe for 4GB VRAM)')
    parser.add_argument('--grad-accum', type=int, default=4, help='Gradient accumulation steps')
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--inner-splits', type=int, default=5)
    parser.add_argument('--inner-eval-folds', type=int, default=2, help='Number of inner folds used for epoch selection (1-5)')
    parser.add_argument('--pretrain-cmv', action='store_true', help='Enable intermediate pre-training on Reddit CGA-CMV')
    parser.add_argument('--cmv-max-pairs', type=int, default=1500)
    parser.add_argument('--cmv-epochs', type=int, default=2)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'])
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
