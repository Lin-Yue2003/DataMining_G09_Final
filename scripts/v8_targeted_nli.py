"""V8 Stage 2 (GPU, <1.5 GB VRAM): Label-free Targeted NLI extractor for hard-case error modes.

Addresses the top high-confidence error patterns found in V7 error analysis & Hard Cases review:
  1. Target of criticism: article/layout/content vs. third party/vandal vs. conversation partner.
  2. Role & temporal context: formal moderation warning or reference to past violation.
  3. Conversational cooperation vs. dismissive refusal / personal escalation / repair.

Strictly reads ONLY (text1, text2) from data/examples.jsonl (development set, 1,016 conversations).
Never reads labels or locked holdout. Outputs cache/v8_targeted_nli.npz.

Run from repo root:
    PYTHONPATH=src python scripts/v8_targeted_nli.py
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from cga_pipeline.common import ROOT, write_json
from cga_pipeline.data import development, pair_key

DEFAULT_MODEL = 'MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli'
DEFAULT_OUT = ROOT / 'cache/v8_targeted_nli.npz'

SINGLE_TURN_HYPOTHESES = [
    ('critique_content', 'This message criticizes an article, edit, layout, source, or formatting rather than a person.'),
    ('critique_third_party', 'This message complains about a third party, vandal, or outside group rather than the person being addressed.'),
    ('critique_partner', 'This message personally criticizes, accuses, mocks, or insults the conversation partner.'),
    ('moderation_past', 'This message is a formal policy warning, administrative notice, or report about a past violation or block.'),
]

PAIR_TURN_HYPOTHESES = [
    ('cooperation_fulfilled', "The second message constructively answers the first message's request or proposes a helpful solution."),
    ('dismissive_refusal', 'The second message dismisses, sarcastically deflects, ignores, or refuses to cooperate with the first message.'),
    ('personal_escalation', 'The second message escalates hostility by shifting from the topic to confronting or attacking the first speaker.'),
    ('deescalation_repair', 'The second message apologizes, expresses goodwill, or tries to calm and de-escalate the disagreement.'),
]


def find_entailment_index(config):
    """Safely locate the entailment class index from model config.id2label."""
    id2label = {int(k): str(v).lower() for k, v in config.id2label.items()}
    for idx, name in id2label.items():
        if 'entail' in name:
            return idx
    raise ValueError(f'Could not find entailment label in id2label={id2label}')


def clip_words(text, max_words=110):
    words = str(text).split()
    if len(words) <= max_words:
        return str(text)
    # Keep opening + closing words so both initial framing and concluding tone survive
    head = max_words // 2
    tail = max_words - head
    return ' '.join(words[:head]) + ' ... ' + ' '.join(words[-tail:])


def infer_entailment(premises, hypotheses, tokenizer, model, entail_idx, device, batch_size=8, max_length=256):
    """Run FP16-accelerated batched NLI inference and return entailment probabilities."""
    assert len(premises) == len(hypotheses)
    n = len(premises)
    # Sort by approximate character length to minimize padding overhead and peak VRAM
    order = sorted(range(n), key=lambda i: len(premises[i]) + len(hypotheses[i]))
    scores = np.zeros(n, dtype=np.float32)

    use_amp = device.type == 'cuda'
    model.eval()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            batch_idx = order[start:start + batch_size]
            p_batch = [premises[i] for i in batch_idx]
            h_batch = [hypotheses[i] for i in batch_idx]
            enc = tokenizer(
                p_batch,
                h_batch,
                padding=True,
                truncation='only_first',
                max_length=max_length,
                return_tensors='pt',
            )
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            if use_amp:
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    logits = model(**enc).logits
            else:
                logits = model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1)[:, entail_idx].cpu().numpy()
            for j, orig_i in enumerate(batch_idx):
                scores[orig_i] = probs[j]
    return scores


def extract_targeted_nli(model_name=DEFAULT_MODEL, out_path=DEFAULT_OUT, batch_size=8,
                         max_length=256, device_str='auto'):
    t0 = time.monotonic()
    if device_str == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_str)

    print(f'[v8_targeted_nli] Model: {model_name} | Device: {device} | batch_size={batch_size} | max_length={max_length}', flush=True)
    d, _ = development()
    # Hard allowlist: only text1, text2
    text1 = d['text1'].astype(str).tolist()
    text2 = d['text2'].astype(str).tolist()
    keys = np.array([pair_key(a, b) for a, b in zip(text1, text2)])

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    entail_idx = find_entailment_index(model.config)
    model.to(device)
    model.eval()
    print(f'[v8_targeted_nli] Loaded model (entailment index={entail_idx}, id2label={model.config.id2label})', flush=True)

    # Deduplicate single comments to halve inference work
    unique_comments = sorted(set(text1) | set(text2))
    clipped_comments = [clip_words(c, max_words=140) for c in unique_comments]
    print(f'[v8_targeted_nli] Scoring {len(unique_comments)} unique turns x {len(SINGLE_TURN_HYPOTHESES)} hypotheses...', flush=True)

    single_matrix = np.zeros((len(unique_comments), len(SINGLE_TURN_HYPOTHESES)), dtype=np.float32)
    for hi, (hname, htext) in enumerate(SINGLE_TURN_HYPOTHESES):
        single_matrix[:, hi] = infer_entailment(
            clipped_comments,
            [htext] * len(clipped_comments),
            tokenizer, model, entail_idx, device,
            batch_size=batch_size, max_length=max_length,
        )
        print(f'  done single-turn hypothesis [{hi + 1}/{len(SINGLE_TURN_HYPOTHESES)}]: {hname}', flush=True)

    comment_lookup = dict(zip(unique_comments, single_matrix))
    t1_feats = np.stack([comment_lookup[c] for c in text1])  # (1016, 4)
    t2_feats = np.stack([comment_lookup[c] for c in text2])  # (1016, 4)

    # Joint two-turn context hypotheses
    pair_contexts = [
        f'First message: {clip_words(a, max_words=85)}\nSecond message: {clip_words(b, max_words=85)}'
        for a, b in zip(text1, text2)
    ]
    print(f'[v8_targeted_nli] Scoring {len(pair_contexts)} two-turn contexts x {len(PAIR_TURN_HYPOTHESES)} hypotheses...', flush=True)
    pair_feats = np.zeros((len(pair_contexts), len(PAIR_TURN_HYPOTHESES)), dtype=np.float32)
    for hi, (hname, htext) in enumerate(PAIR_TURN_HYPOTHESES):
        pair_feats[:, hi] = infer_entailment(
            pair_contexts,
            [htext] * len(pair_contexts),
            tokenizer, model, entail_idx, device,
            batch_size=batch_size, max_length=max_length,
        )
        print(f'  done pair-turn hypothesis [{hi + 1}/{len(PAIR_TURN_HYPOTHESES)}]: {hname}', flush=True)

    # Derived contrast features explicitly targeting V7 Table 5 failure modes:
    # index 0=content, 1=third_party, 2=partner, 3=moderation_past
    t1_partner_vs_nonpartner = t1_feats[:, 2] - np.maximum(t1_feats[:, 0], t1_feats[:, 1])
    t2_partner_vs_nonpartner = t2_feats[:, 2] - np.maximum(t2_feats[:, 0], t2_feats[:, 1])
    partner_escalation = t2_feats[:, 2] - t1_feats[:, 2]
    # pair_feats: 0=cooperation, 1=dismissive, 2=personal_escalation, 3=deescalation
    hostile_vs_cooperative = (pair_feats[:, 1] + pair_feats[:, 2]) - (pair_feats[:, 0] + pair_feats[:, 3])

    derived = np.column_stack([
        t1_partner_vs_nonpartner,
        t2_partner_vs_nonpartner,
        partner_escalation,
        hostile_vs_cooperative,
    ]).astype(np.float32)

    features = np.column_stack([t1_feats, t2_feats, pair_feats, derived]).astype(np.float32)
    feature_names = (
        [f't1_{n}' for n, _ in SINGLE_TURN_HYPOTHESES]
        + [f't2_{n}' for n, _ in SINGLE_TURN_HYPOTHESES]
        + [f'pair_{n}' for n, _ in PAIR_TURN_HYPOTHESES]
        + ['t1_partner_vs_nonpartner', 't2_partner_vs_nonpartner', 'partner_escalation', 'hostile_vs_cooperative']
    )
    assert features.shape == (len(d), 16) and np.isfinite(features).all()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix('.npz.partial')
    with open(tmp, 'wb') as f:
        np.savez_compressed(f, keys=keys, features=features, feature_names=np.array(feature_names))
    os.replace(tmp, out_path)

    meta = {
        'scope': 'development first-two text only; label-free frozen NLI extraction',
        'model_name': model_name,
        'max_length': max_length,
        'shape': list(features.shape),
        'feature_names': feature_names,
        'elapsed_seconds': round(time.monotonic() - t0, 2),
    }
    write_json(out_path.with_suffix('.meta.json'), meta)
    print(f'[v8_targeted_nli] Saved {out_path} shape={features.shape} in {meta["elapsed_seconds"]}s', flush=True)

    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return out_path


def main():
    parser = argparse.ArgumentParser(description='V8 Stage 2 Targeted NLI GPU Feature Extractor')
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL)
    parser.add_argument('--out', type=str, default=str(DEFAULT_OUT))
    parser.add_argument('--batch-size', type=int, default=8, help='Safe default 8 for 4GB VRAM')
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'])
    args = parser.parse_args()
    extract_targeted_nli(
        model_name=args.model,
        out_path=args.out,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device_str=args.device,
    )


if __name__ == '__main__':
    main()
