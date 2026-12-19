"""V9 one-time final test on the locked 127 test pairs (254 conversations).

Everything is decided before this script runs: the model (ArchA_Stack, refit on development
pairs by scripts/v8_export_archA.py), the baselines, the metrics and the 65% threshold.
The script refuses to run twice. Order of operations:

  1. freeze  : hash the exported bundle + this script into outputs/v9_final/freeze.json
  2. consume : write outputs/v9_final/CONSUMED (before any test label is read)
  3. build   : rebuild the 127 locked pairs from the original 2018 corpus (SHA256-checked)
  4. predict : Constant 0.5, TF-IDF paired LR, regex proxies only, DeBERTa LoRA only, ArchA_Stack
  5. report  : accuracy, Brier, page-bootstrap CIs vs. ArchA_Stack, 5 largest test errors

Prerequisites (run from repo root):
    python scripts/download_dataset.py --download-original --test-custodian   # private/raw/
    ./run_v8_export_and_upload.sh --dataset full508                            # models/v8_archA_stack/
    PYTHONPATH=src:scripts python scripts/v9_final_test.py --enable-final-test \
        --confirm "RUN G09 FINAL TEST ONCE"
Rebuild tables from the saved predictions only (no model, no refit):
    PYTHONPATH=src:scripts python scripts/v9_final_test.py --report-only
"""
import argparse
import collections
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from cga_pipeline.common import ROOT
from cga_pipeline.data import clean_text, development, validate_holdout
from cga_pipeline.features import dialogue_proxies
from cga_pipeline.paper2018 import matched_pairs, pair_bootstrap

CONFIRM = 'RUN G09 FINAL TEST ONCE'
RAW_SHA256 = '9318b834453bc9469cf028d299b8fb8bce2b310c7567eca21ec982d25bb58303'
THRESHOLD = 0.65
FINAL = 'ArchA_Stack'
MODELS = ['Constant 0.5', 'TF-IDF paired LR', 'Regex proxies only', 'DeBERTa LoRA only', FINAL]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def freeze(bundle, out):
    cfg = json.loads((bundle / 'model_config.json').read_text(encoding='utf-8'))
    files = ['model_config.json', 'proxy_lr.joblib', 'inference.py'] + [m['file'] for m in cfg['members']]
    record = {
        'frozen_at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'bundle_dir': str(bundle), 'bundle_dataset': cfg.get('dataset'), 'train_pairs': cfg.get('train_pairs'),
        'files': {f: sha256(bundle / f) for f in files},
        'script_sha256': sha256(Path(__file__)),
        'models': MODELS, 'threshold_accuracy': THRESHOLD,
        'decision_rule': 'choose left iff p_left > 0.5; ties go right',
    }
    for m in cfg['members']:
        if record['files'][m['file']] != m['sha256']:
            raise ValueError(f"Bundle member {m['file']} differs from its recorded SHA256.")
    (out / 'freeze.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    return cfg, record


def locked_test_frame(raw_path, root=ROOT):
    """Same extraction rule as cga_pipeline.custodian.materialize, without writing the holdout to disk."""
    if sha256(raw_path) != RAW_SHA256:
        raise ValueError('Original 2018 corpus checksum differs; do not substitute the modern corpus.')
    m = pd.read_csv(root / 'data/split_manifest.csv', dtype=str)
    locked = m[m.partition == 'LOCKED_TEST'].set_index('conversation_id')
    allowed = set(locked.index)
    raw = json.loads(Path(raw_path).read_text(encoding='utf-8'))
    grouped = collections.defaultdict(list)
    for i, u in enumerate(raw):
        if str(u['root']) in allowed and not u.get('is_section_header', False):
            grouped[str(u['root'])].append((i, u))
    del raw
    records = []
    for cid in sorted(allowed):
        us = [u for _, u in sorted(grouped[cid], key=lambda x: (x[1]['timestamp'], x[0]))]
        assert len(us) >= 3 and not any(u['awry_info']['comment_has_personal_attack'] for u in us[:2])
        y = int(any(u['awry_info']['comment_has_personal_attack'] for u in us[2:]))
        assert y == int(us[0]['awry_info']['conversation_has_personal_attack'])
        records.append({'conversation_id': cid, **locked.loc[cid].to_dict(),
                        'text1': clean_text(us[0]['text']), 'text2': clean_text(us[1]['text']), 'y': y})
    return validate_holdout(pd.DataFrame(records), root)


def proxy_diff(pairs):
    p0 = np.stack([np.r_[dialogue_proxies(a, b)] for a, b in zip(pairs.c0_text1, pairs.c0_text2)])
    p1 = np.stack([np.r_[dialogue_proxies(a, b)] for a, b in zip(pairs.c1_text1, pairs.c1_text2)])
    return (p1 - p0).astype(np.float64)


def tfidf_baseline(dev_pairs, test_pairs):
    """Same fold-local TF-IDF block as V8.0, fit on development pairs only."""
    from v8_tabular import _fit_tfidf_block_oof, _inner_splits, expit
    both = pd.concat([dev_pairs, test_pairs], ignore_index=True)
    t0 = (both.c0_text1 + ' TURNBREAK ' + both.c0_text2).to_numpy()
    t1 = (both.c1_text1 + ' TURNBREAK ' + both.c1_text2).to_numpy()
    tr, va = np.arange(len(dev_pairs)), np.arange(len(dev_pairs), len(both))
    y_tr = dev_pairs.y.to_numpy()
    _, z_va, cfg = _fit_tfidf_block_oof(t0, t1, tr, va, y_tr, _inner_splits(dev_pairs, y_tr, n_splits=5))
    return expit(z_va), cfg


def load_predictor(bundle):
    spec = importlib.util.spec_from_file_location('archA_inference', bundle / 'inference.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ArchAStackPredictor(bundle)


def predict_all(bundle, cfg, test_pairs):
    dev, _ = development()
    if cfg.get('dataset') == 'overlap464':
        from v8_tabular import load_v8_data
        dev_pairs = load_v8_data('grouped5')[0]
    else:
        dev_pairs = matched_pairs(dev)
    p_tfidf, tfidf_cfg = tfidf_baseline(dev_pairs, test_pairs)
    pred = load_predictor(bundle)
    z_n, z_p, p_s = [], [], []
    for r in test_pairs.itertuples():
        out = pred.predict_pair(r.c0_text1, r.c0_text2, r.c1_text1, r.c1_text2)
        z_n.append(out['z_neural']); z_p.append(out['z_proxy']); p_s.append(out['p_left_attacks'])
    sig = lambda z: 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))
    scores = {'Constant 0.5': np.full(len(test_pairs), 0.5), 'TF-IDF paired LR': p_tfidf,
              'Regex proxies only': sig(z_p), 'DeBERTa LoRA only': sig(z_n), FINAL: np.asarray(p_s)}
    rows = []
    for name in MODELS:
        rows.append(test_pairs[['pair_id', 'group_id', 'y']].assign(model=name, score=scores[name]))
    long = pd.concat(rows, ignore_index=True)
    return long, {'tfidf_selected_C': float(tfidf_cfg[0]), 'baseline_train_pairs': int(len(dev_pairs))}


def score(long):
    long = long.copy()
    long['correct_credit'] = ((long.score > 0.5).astype(int) == long.y).astype(int)
    long['brier'] = (long.score - long.y) ** 2
    return long


def brier_ci(rows, a, b, B=2000, seed=6142):
    x = rows[rows.model == a].merge(rows[rows.model == b], on=['pair_id', 'group_id'], suffixes=('_a', '_b'))
    g = pd.DataFrame({'g': x.group_id, 'd': x.brier_a - x.brier_b, 'n': 1}).groupby('g')[['d', 'n']].sum()
    c = np.random.default_rng(seed).multinomial(len(g), np.full(len(g), 1 / len(g)), size=B)
    d = (c @ g.d.to_numpy()) / (c @ g.n.to_numpy())
    return float((x.brier_a - x.brier_b).mean()), float(np.quantile(d, .025)), float(np.quantile(d, .975))


def report(out, test_pairs=None):
    long = score(pd.read_csv(out / 'test_predictions.csv', dtype={'pair_id': str, 'group_id': str}))
    metrics = long.groupby('model', sort=False).agg(correct=('correct_credit', 'sum'), n=('y', 'size'),
                                                    accuracy=('correct_credit', 'mean'), brier=('brier', 'mean'))
    metrics['meets_65'] = metrics.accuracy >= THRESHOLD
    metrics = metrics.loc[MODELS].reset_index()
    paired = []
    for ref in MODELS:
        if ref == FINAL:
            continue
        a = pair_bootstrap(long, FINAL, ref)
        d, lo, hi = brier_ci(long, FINAL, ref)
        paired.append({'reference': ref, 'delta_acc_pp': 100 * a['delta_pair_accuracy'],
                       'acc_CI_low_pp': 100 * a['CI_low'], 'acc_CI_high_pp': 100 * a['CI_high'],
                       'delta_brier': d, 'brier_CI_low': lo, 'brier_CI_high': hi})
    paired = pd.DataFrame(paired)
    metrics.to_csv(out / 'test_metrics.csv', index=False)
    paired.to_csv(out / 'test_paired_ci.csv', index=False)
    fin = long[long.model == FINAL].assign(abs_error=lambda x: (x.score - x.y).abs()).nlargest(5, 'abs_error')
    if test_pairs is not None:
        fin = fin.merge(test_pairs, on=['pair_id', 'group_id', 'y'])
        fin.to_csv(out / 'test_errors.csv', index=False)
    print(metrics.round(4).to_string(index=False))
    print(paired.round(4).to_string(index=False))
    return metrics, paired


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bundle', type=Path, default=ROOT / 'models/v8_archA_stack')
    ap.add_argument('--raw', type=Path, default=ROOT / 'private/raw/paired_conversations.json')
    ap.add_argument('--out', type=Path, default=ROOT / 'outputs/v9_final')
    ap.add_argument('--enable-final-test', action='store_true')
    ap.add_argument('--confirm', default='')
    ap.add_argument('--report-only', action='store_true')
    args = ap.parse_args()
    out = args.out
    if args.report_only:
        report(out)
        return
    if not args.enable_final_test or args.confirm != CONFIRM:
        print(f'SKIPPED: final test not run. Needs --enable-final-test --confirm "{CONFIRM}".')
        return
    if (out / 'CONSUMED').exists():
        raise SystemExit('Final test already consumed. Use --report-only to rebuild tables from saved predictions.')
    for p, hint in [(args.bundle / 'model_config.json', 'run ./run_v8_export_and_upload.sh --dataset full508'),
                    (args.raw, 'run python scripts/download_dataset.py --download-original --test-custodian')]:
        if not p.exists():
            raise SystemExit(f'Missing {p}: {hint}')
    out.mkdir(parents=True, exist_ok=True)
    cfg, record = freeze(args.bundle, out)
    with (out / 'CONSUMED').open('x', encoding='utf-8') as f:  # written before any test label is read
        f.write(json.dumps({'consumed_at': record['frozen_at'], 'freeze_script_sha256': record['script_sha256']}))
    frame = locked_test_frame(args.raw)
    test_pairs = matched_pairs(frame)
    assert len(test_pairs) == 127
    long, info = predict_all(args.bundle, cfg, test_pairs)
    long.to_csv(out / 'test_predictions.csv', index=False)
    (out / 'run_info.json').write_text(json.dumps({**info, 'n_test_pairs': 127, 'test_pages': int(test_pairs.page_id.nunique()),
                                                   'left_derails': int(test_pairs.y.sum())}, indent=2), encoding='utf-8')
    os.chmod(out / 'test_predictions.csv', 0o644)
    report(out, test_pairs)


if __name__ == '__main__':
    main()
