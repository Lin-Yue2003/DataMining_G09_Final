"""V8 Simplified Architectures (Arch A & Arch C) with True Early Stopping & Generalization Guards.

Both architectures use ZERO ConvoKit, ZERO 2018 toxicity API, ZERO ONNX extractors, ZERO PCA,
and ZERO TF-IDF — only raw (text1, text2) + 32 pure-Python regex DialogueProxy features:

  - Arch A (Minimal 2-Component):
      1. Pure-text DeBERTa-v3-small + LoRA PairwiseRanker (bagged over K=3 inner folds x seeds
         with true weight-level early stopping on inner validation Log-Loss + temperature scaling)
      2. 32-dim pure-Python regex DialogueProxy L2 LR
      -> Simple 2-weight non-negative fusion (ArchA_Stack) & parameter-free 50/50 blend (ArchA_Blend50)

  - Arch C (Single End-to-End Unified Model):
      1. UnifiedPairwiseRanker fusing DeBERTa-v3-small + LoRA text representation with a strongly
         L2-regularized 32-dim DialogueProxy residual branch inside ONE anti-symmetric network
      -> Zero two-stage stacking, single forward pass, true early stopping + temperature scaling

Anti-overfitting safeguards for small sample size (~370 outer-train pairs):
  - Compact LoRA rank (r=4, alpha=8, dropout=0.15) + head_dropout=0.25 + weight_decay=0.05
  - Strong L2 decay (0.5) on Arch C's 32-dim proxy residual head
  - Training-only label smoothing (0.05); early stopping monitors UNSMOOTHED inner val Log-Loss
  - True weight-level early stopping (max_epochs=15, patience=4, min_delta=1e-4)
  - Page-grouped K=3 inner-fold bagging (reduces variance & yields 100% leakage-free inner OOF)
  - Post-hoc temperature scaling fit strictly on inner-OOF logits for sharp Brier calibration

Run from repo root:
    PYTHONPATH=src:scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        python scripts/v8_simple.py --arch both
"""
import argparse
import copy
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from cga_pipeline.common import ROOT
from cga_pipeline.features import dialogue_proxies
from cga_pipeline.paper2018 import pair_bootstrap
from v8_pairwise_neural import (
    DEFAULT_MODEL,
    collate_conversations,
    detect_lora_targets,
    encode_two_turn_balanced,
    seed_everything,
    select_amp_dtype,
)
from v8_tabular import (
    OUT_V7,
    OUT_V8,
    _fit_dense_block_oof,
    _inner_splits,
    evaluate_and_save,
    expit,
    load_v8_data,
    tune_and_fit_meta,
)

OUT_SIMPLE = OUT_V8 / 'simple'


class UnifiedPairwiseRanker(nn.Module):
    """Anti-symmetric pairwise ranker supporting pure-text (Arch A) or text+proxy (Arch C).

    s(c) = s_text(c) [+ s_proxy(c)]
    logit(c0, c1) = s(c0) - s(c1)  =>  p(c0, c1) + p(c1, c0) == 1 identically.
    """

    def __init__(self, model_name, proxy_dim=0, lora_r=4, lora_alpha=8, lora_dropout=0.15,
                 head_dropout=0.25, proxy_dropout=0.20, grad_checkpointing=True,
                 local_files_only=False):
        super().__init__()
        self.proxy_dim = int(proxy_dim)
        self.config = AutoConfig.from_pretrained(model_name, local_files_only=local_files_only)
        base = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)

        if grad_checkpointing and hasattr(base, 'gradient_checkpointing_enable'):
            try:
                base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            except TypeError:
                base.gradient_checkpointing_enable()
            if hasattr(base, 'enable_input_require_grads'):
                base.enable_input_require_grads()

        from peft import LoraConfig, get_peft_model
        targets = detect_lora_targets(base)
        lcfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=targets,
            bias='none',
        )
        self.encoder = get_peft_model(base, lcfg)

        h = self.config.hidden_size
        self.text_head = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(h * 4, 1, bias=False),
        )
        if self.proxy_dim > 0:
            self.proxy_head = nn.Sequential(
                nn.Dropout(proxy_dropout),
                nn.Linear(self.proxy_dim, 1, bias=False),
            )
        else:
            self.proxy_head = None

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

    def score_conversations(self, batch, proxy_vec=None):
        rep = self.encode_turn_rep(batch)
        score = self.text_head(rep).squeeze(-1)
        if self.proxy_head is not None:
            if proxy_vec is None:
                raise ValueError('proxy_vec is required when proxy_dim > 0')
            score = score + self.proxy_head(proxy_vec).squeeze(-1)
        return score

    def forward_pairs(self, batch_c0, batch_c1, proxy_c0=None, proxy_c1=None):
        s0 = self.score_conversations(batch_c0, proxy_c0)
        s1 = self.score_conversations(batch_c1, proxy_c1)
        return s0 - s1

    def get_trainable_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()
                if 'lora_' in k or k.startswith('text_head.') or k.startswith('proxy_head.')}

    def load_trainable_state(self, state):
        self.load_state_dict(state, strict=False)


def fit_temperature(logits, y, bounds=(0.25, 5.0)):
    """Fit post-hoc temperature scaling T > 0 minimizing binary log-loss (anti-symmetric)."""
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    def nll(T):
        z = logits / T
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    res = minimize_scalar(nll, bounds=bounds, method='bounded')
    return float(res.x)


def predict_logits(model, enc_c0, enc_c1, indices, pad_id, device, amp_dtype,
                   proxy_c0=None, proxy_c1=None, batch_size=8):
    model.eval()
    logits_all = []
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            idx = indices[start:start + batch_size]
            b0 = collate_conversations([enc_c0[i] for i in idx], pad_id, device)
            b1 = collate_conversations([enc_c1[i] for i in idx], pad_id, device)
            p0 = torch.as_tensor(proxy_c0[idx], dtype=torch.float32, device=device) if proxy_c0 is not None else None
            p1 = torch.as_tensor(proxy_c1[idx], dtype=torch.float32, device=device) if proxy_c1 is not None else None
            if amp_dtype is not None:
                with torch.amp.autocast('cuda', dtype=amp_dtype):
                    logits = model.forward_pairs(b0, b1, p0, p1)
            else:
                logits = model.forward_pairs(b0, b1, p0, p1)
            logits_all.extend(logits.float().cpu().numpy().tolist())
    return np.asarray(logits_all, dtype=np.float64)


def standardize_proxy_pair(raw_p0, raw_p1, fit_idx):
    """Fit StandardScaler strictly on conversations in fit_idx; return scaled (p0, p1) for all rows."""
    fit_rows = np.vstack([raw_p0[fit_idx], raw_p1[fit_idx]])
    scaler = StandardScaler().fit(fit_rows)
    scaler.scale_ = np.where(scaler.scale_ < 1e-12, 1.0, scaler.scale_)
    return scaler.transform(raw_p0).astype(np.float32), scaler.transform(raw_p1).astype(np.float32)


def train_early_stopped_member(model_name, enc_c0, enc_c1, y, tr_idx, va_idx, pad_id, device, cfg, seed,
                               raw_p0=None, raw_p1=None, use_proxy=False, local_files_only=False):
    """Train one inner-fold member continuously up to max_epochs with true weight-level early stopping."""
    seed_everything(seed)

    # Fit proxy scaler strictly on inner train fold tr_idx (zero leakage)
    p0_scaled, p1_scaled = (None, None)
    proxy_dim = 0
    if use_proxy:
        p0_scaled, p1_scaled = standardize_proxy_pair(raw_p0, raw_p1, tr_idx)
        proxy_dim = raw_p0.shape[1]

    model = UnifiedPairwiseRanker(
        model_name,
        proxy_dim=proxy_dim,
        lora_r=cfg['lora_r'],
        lora_alpha=cfg['lora_alpha'],
        lora_dropout=cfg['lora_dropout'],
        head_dropout=cfg['head_dropout'],
        proxy_dropout=cfg['proxy_dropout'],
        grad_checkpointing=True,
        local_files_only=local_files_only,
    ).to(device)

    amp_dtype = select_amp_dtype(device)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and 'lora_' in n]
    text_head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith('text_head.')]
    param_groups = [
        {'params': lora_params, 'lr': cfg['lr'], 'weight_decay': cfg['weight_decay']},
        {'params': text_head_params, 'lr': cfg['head_lr'], 'weight_decay': cfg['weight_decay']},
    ]
    if use_proxy:
        proxy_head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith('proxy_head.')]
        param_groups.append({'params': proxy_head_params, 'lr': cfg['proxy_lr'], 'weight_decay': cfg['proxy_wd']})

    opt = torch.optim.AdamW(param_groups)
    eff_batch = cfg['micro_batch'] * cfg['grad_accum']
    steps_per_epoch = max(1, (len(tr_idx) + eff_batch - 1) // eff_batch)
    total_steps = cfg['max_epochs'] * steps_per_epoch
    sched = get_cosine_schedule_with_warmup(
        opt,
        num_warmup_steps=max(1, int(0.10 * total_steps)),
        num_training_steps=total_steps,
    )

    eps = cfg['label_smoothing']
    rng = np.random.default_rng(seed)

    best_val_loss = np.inf
    best_epoch = 0
    best_state = None
    no_improve = 0
    curve = []

    for epoch in range(1, cfg['max_epochs'] + 1):
        model.train()
        order = rng.permutation(tr_idx)
        opt.zero_grad(set_to_none=True)
        train_loss_sum = 0.0

        for start in range(0, len(order), eff_batch):
            group = order[start:start + eff_batch]
            for mstart in range(0, len(group), cfg['micro_batch']):
                sub = group[mstart:mstart + cfg['micro_batch']]
                b0 = collate_conversations([enc_c0[i] for i in sub], pad_id, device)
                b1 = collate_conversations([enc_c1[i] for i in sub], pad_id, device)
                p0 = torch.as_tensor(p0_scaled[sub], dtype=torch.float32, device=device) if use_proxy else None
                p1 = torch.as_tensor(p1_scaled[sub], dtype=torch.float32, device=device) if use_proxy else None

                # Label smoothing ONLY during training loss to discourage overconfident logits
                yb_raw = torch.as_tensor(y[sub], dtype=torch.float32, device=device)
                yb_smooth = yb_raw * (1.0 - eps) + 0.5 * eps

                if amp_dtype is not None:
                    with torch.amp.autocast('cuda', dtype=amp_dtype):
                        logits = model.forward_pairs(b0, b1, p0, p1)
                        loss = F.binary_cross_entropy_with_logits(logits, yb_smooth)
                else:
                    logits = model.forward_pairs(b0, b1, p0, p1)
                    loss = F.binary_cross_entropy_with_logits(logits, yb_smooth)

                scaled_loss = loss * (len(sub) / len(group))
                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                train_loss_sum += float(loss.detach().cpu()) * len(sub)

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

        # Evaluate UNSMOOTHED inner validation Log-Loss for true early stopping
        va_logits = predict_logits(model, enc_c0, enc_c1, va_idx, pad_id, device, amp_dtype,
                                   p0_scaled, p1_scaled, batch_size=8)
        va_probs = expit(va_logits)
        val_ll = float(log_loss(y[va_idx], np.clip(va_probs, 1e-6, 1.0 - 1e-6)))
        val_brier = float(np.mean((va_probs - y[va_idx]) ** 2))
        val_acc = float(np.mean((va_probs > 0.5) == y[va_idx]))
        tr_ll = train_loss_sum / len(tr_idx)
        curve.append({
            'epoch': epoch,
            'train_loss': round(tr_ll, 5),
            'val_logloss': round(val_ll, 5),
            'val_brier': round(val_brier, 5),
            'val_acc': round(val_acc, 4),
        })

        if val_ll < best_val_loss - cfg['min_delta']:
            best_val_loss = val_ll
            best_epoch = epoch
            best_state = model.get_trainable_state()
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg['patience']:
                break

    # Restore exact best validation checkpoint weights
    model.load_trainable_state(best_state)
    info = {
        'best_epoch': best_epoch,
        'stopped_epoch': curve[-1]['epoch'],
        'best_val_logloss': round(best_val_loss, 5),
        'train_loss_at_best': curve[best_epoch - 1]['train_loss'],
        'curve': curve,
    }
    return model, p0_scaled, p1_scaled, amp_dtype, info


def run_architecture(arch_name, use_proxy, pairs, splits, enc_c0, enc_c1, raw_p0, raw_p1,
                     pad_id, device, cfg, args, local_files_only=False):
    """Run grouped5 CV with K-fold inner bagging + true weight-level early stopping."""
    y = pairs.y.to_numpy()
    out_dir = OUT_SIMPLE / arch_name
    ckpt_dir = out_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f'\n==================================================================', flush=True)
    print(f'[{arch_name}] use_proxy={use_proxy} | max_epochs={cfg["max_epochs"]} | '
          f'patience={cfg["patience"]} | inner_bag_k={args.inner_folds} | seeds={args.seeds}', flush=True)
    print(f'==================================================================', flush=True)

    outer_raw_logits = np.zeros(len(pairs), dtype=np.float64)
    outer_cal_logits = np.zeros(len(pairs), dtype=np.float64)
    # Also store per-outer-fold inner-OOF logits (for Arch A's 2-weight stack)
    inner_oof_by_fold = {}
    temps = []
    best_epochs = []
    stopped_epochs = []
    gen_gaps = []

    for fold, tr, va in splits:
        ckpt = ckpt_dir / f'fold{fold}.json'
        if ckpt.exists():
            saved = json.loads(ckpt.read_text(encoding='utf-8'))
            outer_raw_logits[va] = np.asarray(saved['outer_raw_logits'], dtype=np.float64)
            outer_cal_logits[va] = np.asarray(saved['outer_cal_logits'], dtype=np.float64)
            inner_oof_by_fold[fold] = np.asarray(saved['inner_oof_cal_logits'], dtype=np.float64)
            temps.append(saved['temperature'])
            best_epochs.extend(saved['best_epochs'])
            stopped_epochs.extend(saved['stopped_epochs'])
            gen_gaps.extend(saved['gen_gaps'])
            print(f'  [resume] fold={fold} | acc={saved["outer_acc"]:.4f} | brier={saved["outer_brier"]:.4f} '
                  f'| T={saved["temperature"]:.3f} | best_ep={saved["best_epochs"]}', flush=True)
            continue

        t_fold = time.monotonic()
        groups_tr = pairs.iloc[tr].group_id.to_numpy()
        sgkf = StratifiedGroupKFold(n_splits=args.inner_folds)
        inner_splits = list(sgkf.split(np.zeros(len(tr)), y[tr], groups_tr))

        # Accumulate inner-OOF logits over seeds and outer-va logits over (seeds x inner_folds)
        seed_inner_oof = []
        member_va_logits = []
        fold_best_eps = []
        fold_stop_eps = []
        fold_gaps = []
        member_logs = []

        for seed in args.seeds:
            oof_tr = np.zeros(len(tr), dtype=np.float64)
            for k_idx, (ia, ib) in enumerate(inner_splits):
                m_seed = seed * 100 + k_idx
                model, p0_s, p1_s, amp_dt, info = train_early_stopped_member(
                    args.model, enc_c0, enc_c1, y, tr[ia], tr[ib], pad_id, device, cfg, m_seed,
                    raw_p0=raw_p0, raw_p1=raw_p1, use_proxy=use_proxy,
                    local_files_only=local_files_only,
                )
                oof_tr[ib] = predict_logits(model, enc_c0, enc_c1, tr[ib], pad_id, device, amp_dt, p0_s, p1_s)
                va_l = predict_logits(model, enc_c0, enc_c1, va, pad_id, device, amp_dt, p0_s, p1_s)
                member_va_logits.append(va_l)

                fold_best_eps.append(info['best_epoch'])
                fold_stop_eps.append(info['stopped_epoch'])
                fold_gaps.append(round(info['best_val_logloss'] - info['train_loss_at_best'], 5))
                member_logs.append({'seed': seed, 'inner_fold': k_idx, **info})

                del model
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
            seed_inner_oof.append(oof_tr)

        mean_inner_oof = np.mean(np.stack(seed_inner_oof, axis=0), axis=0)
        mean_va_raw = np.mean(np.stack(member_va_logits, axis=0), axis=0)

        # Post-hoc temperature scaling fit strictly on inner-OOF logits of tr
        T = fit_temperature(mean_inner_oof, y[tr])
        cal_inner_oof = mean_inner_oof / T
        cal_va = mean_va_raw / T

        outer_raw_logits[va] = mean_va_raw
        outer_cal_logits[va] = cal_va
        inner_oof_by_fold[fold] = cal_inner_oof
        temps.append(T)
        best_epochs.extend(fold_best_eps)
        stopped_epochs.extend(fold_stop_eps)
        gen_gaps.extend(fold_gaps)

        va_p = expit(cal_va)
        va_acc = float(np.mean((va_p > 0.5) == y[va]))
        va_brier = float(np.mean((va_p - y[va]) ** 2))
        inner_ll = float(log_loss(y[tr], np.clip(expit(cal_inner_oof), 1e-6, 1 - 1e-6)))

        print(
            f'  fold={fold} ({time.monotonic() - t_fold:.1f}s) | best_ep={fold_best_eps} '
            f'stop_ep={fold_stop_eps} | T={T:.3f} | inner_ll={inner_ll:.4f} '
            f'| outer_acc={va_acc:.4f} outer_brier={va_brier:.4f}',
            flush=True,
        )

        tmp = ckpt.with_suffix('.json.partial')
        tmp.write_text(json.dumps({
            'arch': arch_name,
            'fold': int(fold),
            'temperature': T,
            'best_epochs': fold_best_eps,
            'stopped_epochs': fold_stop_eps,
            'gen_gaps': fold_gaps,
            'inner_oof_cal_logits': cal_inner_oof.tolist(),
            'outer_raw_logits': mean_va_raw.tolist(),
            'outer_cal_logits': cal_va.tolist(),
            'outer_acc': va_acc,
            'outer_brier': va_brier,
            'members': member_logs,
        }, indent=2), encoding='utf-8')
        os.replace(tmp, ckpt)

    summary_stats = {
        'arch': arch_name,
        'mean_best_epoch': float(np.mean(best_epochs)),
        'min_best_epoch': int(np.min(best_epochs)),
        'max_best_epoch': int(np.max(best_epochs)),
        'mean_stopped_epoch': float(np.mean(stopped_epochs)),
        'mean_temperature': float(np.mean(temps)),
        'mean_val_minus_train_loss': float(np.mean(gen_gaps)),
    }
    print(f'  [{arch_name} diagnostics] best_epoch: mean={summary_stats["mean_best_epoch"]:.2f} '
          f'(range {summary_stats["min_best_epoch"]}..{summary_stats["max_best_epoch"]}), '
          f'mean_stop={summary_stats["mean_stopped_epoch"]:.2f}, '
          f'mean_T={summary_stats["mean_temperature"]:.3f}, '
          f'mean(val_ll - tr_ll)={summary_stats["mean_val_minus_train_loss"]:+.4f}', flush=True)

    return outer_raw_logits, outer_cal_logits, inner_oof_by_fold, summary_stats


def main():
    parser = argparse.ArgumentParser(description='V8 Simplified Arch A & Arch C with Early Stopping')
    parser.add_argument('--arch', choices=['A', 'C', 'both'], default='both')
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43])
    parser.add_argument('--inner-folds', type=int, default=3, help='Page-grouped inner folds for early-stopping bagging')
    parser.add_argument('--max-epochs', type=int, default=15)
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--min-delta', type=float, default=1e-4)
    parser.add_argument('--lr', type=float, default=1e-4, help='LoRA learning rate')
    parser.add_argument('--head-lr', type=float, default=5e-4, help='Text head learning rate')
    parser.add_argument('--proxy-lr', type=float, default=2e-3, help='Arch C proxy residual head learning rate')
    parser.add_argument('--lora-r', type=int, default=4, help='Compact LoRA rank for small-N generalization')
    parser.add_argument('--lora-dropout', type=float, default=0.15)
    parser.add_argument('--head-dropout', type=float, default=0.25)
    parser.add_argument('--proxy-dropout', type=float, default=0.20)
    parser.add_argument('--weight-decay', type=float, default=0.05)
    parser.add_argument('--proxy-wd', type=float, default=0.50, help='Strong L2 on Arch C 32-dim proxy residual')
    parser.add_argument('--label-smoothing', type=float, default=0.05)
    parser.add_argument('--micro-batch', type=int, default=2)
    parser.add_argument('--grad-accum', type=int, default=4)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'])
    args = parser.parse_args()

    t0 = time.monotonic()
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else ('cpu' if args.device == 'auto' else args.device))
    local_only = args.local_files_only or os.environ.get('HF_HUB_OFFLINE') == '1'

    pairs, splits, blocks = load_v8_data('grouped5')
    y = pairs.y.to_numpy()

    # Load tokenizer (use_fast=False avoids sentencepiece byte-fallback & mistral regex warnings)
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False, local_files_only=local_only)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=local_only)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    enc_c0 = [encode_two_turn_balanced(tokenizer, a, b, args.max_length) for a, b in zip(pairs.c0_text1, pairs.c0_text2)]
    enc_c1 = [encode_two_turn_balanced(tokenizer, a, b, args.max_length) for a, b in zip(pairs.c1_text1, pairs.c1_text2)]

    # Per-conversation 32-dim pure-Python regex proxy features (for Arch C)
    raw_p0 = np.stack([np.r_[dialogue_proxies(a, b)] for a, b in zip(pairs.c0_text1, pairs.c0_text2)]).astype(np.float32)
    raw_p1 = np.stack([np.r_[dialogue_proxies(a, b)] for a, b in zip(pairs.c1_text1, pairs.c1_text2)]).astype(np.float32)

    cfg = {
        'lora_r': args.lora_r,
        'lora_alpha': args.lora_r * 2,
        'lora_dropout': args.lora_dropout,
        'head_dropout': args.head_dropout,
        'proxy_dropout': args.proxy_dropout,
        'lr': args.lr,
        'head_lr': args.head_lr,
        'proxy_lr': args.proxy_lr,
        'weight_decay': args.weight_decay,
        'proxy_wd': args.proxy_wd,
        'label_smoothing': args.label_smoothing,
        'max_epochs': args.max_epochs,
        'patience': args.patience,
        'min_delta': args.min_delta,
        'micro_batch': args.micro_batch,
        'grad_accum': args.grad_accum,
        'max_length': args.max_length,
    }

    probs_dict = {}
    diagnostics = {}

    if args.arch in ('A', 'both'):
        raw_a, cal_a, inner_oof_a, stats_a = run_architecture(
            'ArchA_PureText', False, pairs, splits, enc_c0, enc_c1, raw_p0, raw_p1,
            pad_id, device, cfg, args, local_files_only=local_only,
        )
        diagnostics['ArchA'] = stats_a
        probs_dict['ArchA_Neural_Raw'] = expit(raw_a)
        probs_dict['ArchA_Neural'] = expit(cal_a)

        # Build Arch A's 2-component fusion: Neural + 32-dim regex Proxy (strictly inside outer folds)
        proxy_diff = blocks['proxy']  # c1 - c0 (positive = right higher; wait: LR learns sign!)
        p_archA_stack = np.zeros(len(pairs), dtype=np.float64)
        p_archA_blend50 = np.zeros(len(pairs), dtype=np.float64)
        p_proxy_only = np.zeros(len(pairs), dtype=np.float64)
        archA_weights = []

        for fold, tr, va in splits:
            inner = _inner_splits(pairs.iloc[tr], y[tr], n_splits=5)
            oof_pr, va_pr, _ = _fit_dense_block_oof(proxy_diff[tr], y[tr], proxy_diff[va], inner, use_pca=False)
            p_proxy_only[va] = expit(va_pr)
            p_archA_blend50[va] = 0.5 * (expit(cal_a[va]) + expit(va_pr))

            Z_tr = np.column_stack([inner_oof_a[fold], oof_pr])
            Z_va = np.column_stack([cal_a[va], va_pr])
            p_va, w, _ = tune_and_fit_meta(Z_tr, y[tr], Z_va, inner)
            p_archA_stack[va] = p_va
            archA_weights.append(w)

        probs_dict['ArchA_ProxyOnly'] = p_proxy_only
        probs_dict['ArchA_Stack'] = p_archA_stack
        probs_dict['ArchA_Blend50'] = p_archA_blend50
        diagnostics['ArchA_meta_weights'] = {
            'Neural': float(np.mean([w[0] for w in archA_weights])),
            'Proxy': float(np.mean([w[1] for w in archA_weights])),
        }

    if args.arch in ('C', 'both'):
        raw_c, cal_c, _, stats_c = run_architecture(
            'ArchC_Unified', True, pairs, splits, enc_c0, enc_c1, raw_p0, raw_p1,
            pad_id, device, cfg, args, local_files_only=local_only,
        )
        diagnostics['ArchC'] = stats_c
        probs_dict['ArchC_Unified_Raw'] = expit(raw_c)
        probs_dict['ArchC_Unified'] = expit(cal_c)

    if args.arch == 'both':
        probs_dict['ArchAC_Blend50'] = 0.5 * (probs_dict['ArchA_Stack'] + probs_dict['ArchC_Unified'])

    probs_df = pd.DataFrame(probs_dict, index=pairs.index)
    out_eval = OUT_SIMPLE / 'grouped5'
    summary = evaluate_and_save('grouped5', pairs, splits, probs_df, out_eval, blocks=blocks)

    # Also append V8_StackNeuralBlend & V8_FullStack references for direct comparison if present
    v8_final_oof = OUT_V8 / 'final_grouped5/oof.csv'
    if v8_final_oof.exists():
        ref_oof = pd.read_csv(v8_final_oof, dtype={'pair_id': str, 'group_id': str})
        cur_oof = pd.read_csv(out_eval / 'oof.csv', dtype={'pair_id': str, 'group_id': str})
        extra_refs = []
        for m in ('V8_StackNeuralBlend', 'V8_FullStack', 'V8_Stack_Gated'):
            sub = ref_oof[ref_oof.model == m]
            if len(sub) == len(pairs):
                extra_refs.append(sub[['pair_id', 'group_id', 'y', 'fold', 'model', 'score', 'correct_credit', 'brier']])
        if extra_refs:
            combined = pd.concat([cur_oof] + extra_refs, ignore_index=True)
            cis = [
                pair_bootstrap(combined, cand, ref)
                for cand in probs_dict.keys()
                for ref in ('V7_C', 'V7_Mean', 'V8_StackNeuralBlend', 'V8_FullStack')
                if ref in set(combined.model)
            ]
            pd.DataFrame(cis).to_csv(out_eval / 'ci_vs_v7_v8.csv', index=False)

    (out_eval / 'diagnostics.json').write_text(json.dumps(diagnostics, indent=2), encoding='utf-8')

    print(f'\n=== V8 Simplified Arch A & Arch C Summary [grouped5] ({time.monotonic() - t0:.1f}s) ===', flush=True)
    print(summary[['correct', 'accuracy', 'brier', 'acc_sd', 'meets_65']].to_string(), flush=True)
    sl = pd.read_csv(out_eval / 'slices.csv')
    piv = sl.pivot(index='model', columns='missing_prompt', values=['accuracy', 'brier'])
    print('\nSlice breakdown [False=361 full-prompt, True=103 missing-prompt]:', flush=True)
    print(piv.round(4).to_string(), flush=True)


if __name__ == '__main__':
    main()
