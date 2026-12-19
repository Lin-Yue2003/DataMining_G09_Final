"""V9 final consolidation (CPU only, development set only).

Reads the frozen V7/V8 out-of-fold predictions on the 464 common development pairs and
produces the tables the course report needs, without retraining any neural model:

  outputs/v9/main_cv.csv         main comparison: every baseline vs. the final model (same folds)
  outputs/v9/paired_ci.csv       ArchA_Stack minus each baseline: accuracy and Brier, page bootstrap
  outputs/v9/ablation.csv        Set A/B/C (V7, same LR) + final-model component ablation (V8.5)
  outputs/v9/proxy_effects.csv   32 regex proxy features: coefficient, page-bootstrap 95% CI
  outputs/v9/dev_errors.csv      3 largest ArchA_Stack OOF errors with their text context
  outputs/v9/summary.json        headline numbers quoted in docs/FINAL.md

Run from repo root:
    PYTHONPATH=src:scripts python scripts/v9_final_analysis.py
The locked 254-conversation holdout is never read.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cga_pipeline.common import ROOT
from cga_pipeline.features import REQUEST_NAMES, ROLE_NAMES
from cga_pipeline.paper2018 import pair_bootstrap
from v8_tabular import C_GRID, _fit_dense_block_oof, _inner_splits, expit, load_v8_data

OUT = ROOT / 'outputs/v9'
V7 = ROOT / 'outputs/v7/grouped5'
V8 = ROOT / 'outputs/v8'
FINAL = 'ArchA_Stack'
THRESHOLD = 0.65  # exploratory decision threshold fixed in V7 (accuracy of the two-way choice)

# (row name in the paper, source, model id in that source, short description)
MAIN_ROWS = [
    ('Constant 0.5', 'const', None, 'Trivial: always p=0.5 (ties go right)'),
    ('Reply-toxicity rule', 'v7', 'ReplyTox', 'One-feature rule: pick the side whose reply is more toxic'),
    ('TF-IDF paired LR', 'block', 'TFIDF', 'Classic text baseline: 1-2 gram TF-IDF difference + L2 LR'),
    ('Random forest (all 1,612 cols)', 'v7', 'RF', 'Raw-feature nonlinear baseline'),
    ('2018 reconstruction (P52)', 'v7', 'P52', 'Zhang et al. 2018 politeness+prompt+toxicity, our rebuild'),
    ('V7 group-scaled LR (Set C)', 'v7', 'C', 'Four feature groups, block-scaled, one LR'),
    ('Regex proxies only', 'simple', 'ArchA_ProxyOnly', '32 rule features, L2 LR (final model, branch 2)'),
    ('DeBERTa LoRA only', 'simple', 'ArchA_Neural', 'Pairwise text ranker (final model, branch 1)'),
    ('ArchA_Stack (final)', 'simple', 'ArchA_Stack', 'Branch 1 + branch 2, 2 non-negative weights'),
]


def load_oof():
    """One long table: pair_id, group_id, y, fold, model, score, correct_credit, brier."""
    simple = pd.read_csv(V8 / 'simple/grouped5/oof.csv', dtype={'pair_id': str, 'group_id': str})
    v7 = pd.read_csv(V7 / 'oof.csv', dtype={'pair_id': str, 'group_id': str})
    blk = pd.read_csv(V8 / 'grouped5/block_logits.csv', dtype={'pair_id': str, 'group_id': str})
    base = simple.loc[simple.model == FINAL, ['pair_id', 'group_id', 'y', 'fold']].reset_index(drop=True)
    rows = [simple, v7.assign(model='v7:' + v7.model)]
    for name in ['TFIDF']:
        p = expit(blk[name].to_numpy())
        rows.append(blk[['pair_id', 'group_id', 'y', 'fold']].assign(model='block:' + name, score=p))
    const = base.assign(model='const', score=0.5)
    rows.append(const)
    long = pd.concat(rows, ignore_index=True)
    # Shared decision rule: choose left iff p_left > 0.5 (ties -> right), as in V7/V8.
    long['correct_credit'] = ((long.score > 0.5).astype(int) == long.y).astype(int)
    long['brier'] = (long.score - long.y) ** 2
    ids = set(base.pair_id)
    for m, part in long.groupby('model'):
        if set(part.pair_id) != ids or len(part) != len(ids):
            raise ValueError(f'{m}: OOF predictions do not cover the same 464 pairs')
    return long


def key(src, mid):
    return {'const': 'const', 'v7': f'v7:{mid}', 'block': f'block:{mid}', 'simple': mid}[src]


def brier_bootstrap(rows, a, b, B=2000, seed=6142):
    x = rows.loc[rows.model == a, ['pair_id', 'group_id', 'brier']].merge(
        rows.loc[rows.model == b, ['pair_id', 'group_id', 'brier']], on=['pair_id', 'group_id'], suffixes=('_a', '_b'))
    g = pd.DataFrame({'g': x.group_id, 'd': x.brier_a - x.brier_b, 'n': 1}).groupby('g')[['d', 'n']].sum()
    counts = np.random.default_rng(seed).multinomial(len(g), np.full(len(g), 1 / len(g)), size=B)
    deltas = (counts @ g.d.to_numpy()) / (counts @ g.n.to_numpy())
    return float((x.brier_a - x.brier_b).mean()), float(np.quantile(deltas, .025)), float(np.quantile(deltas, .975))


def main_table(long):
    out = []
    for name, src, mid, desc in MAIN_ROWS:
        part = long[long.model == key(src, mid)]
        f = part.groupby('fold').agg(acc=('correct_credit', 'mean'), brier=('brier', 'mean'))
        out.append({'method': name, 'model_id': key(src, mid), 'description': desc,
                    'correct_of_464': int(part.correct_credit.sum()),
                    'acc_pooled': part.correct_credit.mean(), 'acc_fold_mean': f.acc.mean(), 'acc_fold_sd': f.acc.std(ddof=1),
                    'brier_pooled': part.brier.mean(), 'brier_fold_mean': f.brier.mean(), 'brier_fold_sd': f.brier.std(ddof=1),
                    'folds_meeting_65': int((f.acc >= THRESHOLD).sum()),
                    'meets_65_pooled': bool(part.correct_credit.mean() >= THRESHOLD)})
    return pd.DataFrame(out)


def paired_table(long):
    out = []
    for name, src, mid, _ in MAIN_ROWS:
        ref = key(src, mid)
        if ref == FINAL:
            continue
        acc = pair_bootstrap(long, FINAL, ref)
        d, lo, hi = brier_bootstrap(long, FINAL, ref)
        out.append({'reference': name, 'delta_acc_pp': 100 * acc['delta_pair_accuracy'],
                    'acc_CI_low_pp': 100 * acc['CI_low'], 'acc_CI_high_pp': 100 * acc['CI_high'],
                    'delta_brier': d, 'brier_CI_low': lo, 'brier_CI_high': hi,
                    'acc_CI_excludes_0': acc['CI_low'] > 0, 'brier_CI_excludes_0': hi < 0})
    return pd.DataFrame(out)


def ablation_table(main):
    v7 = pd.read_csv(V7 / 'summary.csv').set_index('model')
    rows = []
    for s, desc, cols in [('A', 'Set A: all raw columns (1,612), one LR', 1612),
                          ('B', 'Set B: top-76 |Pearson r| columns, chosen inside each training fold', 76),
                          ('C', 'Set C: same 1,612 columns, each of 4 groups scaled to equal total variance', 1612)]:
        r = v7.loc[s]
        rows.append({'study': 'Set A/B/C (V7, same L2 LR, C=1)', 'variant': desc, 'n_features': cols,
                     'acc_pooled': r.accuracy, 'acc_fold_mean': r.acc_mean, 'acc_fold_sd': r.acc_sd,
                     'brier_pooled': r.brier})
    m = main.set_index('model_id')
    for mid, desc in [('ArchA_ProxyOnly', 'Final model without the neural branch (regex only)'),
                      ('ArchA_Neural', 'Final model without the regex branch (neural only)'),
                      ('ArchA_Stack', 'Full final model')]:
        r = m.loc[mid]
        rows.append({'study': 'Component ablation (V8.5 ArchA)', 'variant': desc, 'n_features': None,
                     'acc_pooled': r.acc_pooled, 'acc_fold_mean': r.acc_fold_mean, 'acc_fold_sd': r.acc_fold_sd,
                     'brier_pooled': r.brier_pooled})
    return pd.DataFrame(rows)


def proxy_effects(pairs, proxy, B=1000, seed=2026):
    """Coefficient of each 32-dim proxy in the final model's regex branch, refit on all 464 pairs.

    Inputs are right-minus-left differences and y=1 means the LEFT conversation derails, so a
    negative raw coefficient means the cue raises the risk of the conversation that contains it.
    We report own_risk_logodds_per_sd = -coef (positive = cue signals later attack).
    """
    y = pairs.y.to_numpy()
    groups = pairs.group_id.to_numpy()
    inner = _inner_splits(pairs, y, n_splits=5)
    _, _, cfg = _fit_dense_block_oof(proxy, y, proxy[:1], inner, c_grid=C_GRID, use_pca=False)
    c = float(cfg[0])

    def fit(idx):
        sc = StandardScaler().fit(proxy[idx])
        sc.scale_ = np.where(sc.scale_ < 1e-12, 1.0, sc.scale_)
        clf = LogisticRegression(C=c, fit_intercept=False, max_iter=2000, tol=1e-6)
        return clf.fit(sc.transform(proxy[idx]), y[idx]).coef_[0]

    beta = fit(np.arange(len(y)))
    ug = np.unique(groups)
    by_g = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(seed)
    boot = np.array([fit(np.concatenate([by_g[g] for g in rng.choice(ug, len(ug))])) for _ in range(B)])
    names = REQUEST_NAMES + ROLE_NAMES
    lo, hi = np.quantile(-boot, .025, axis=0), np.quantile(-boot, .975, axis=0)
    fires = (proxy != 0).mean(axis=0)
    df = pd.DataFrame({'feature': names, 'group': ['request/response'] * 16 + ['role/time'] * 16,
                       'own_risk_logodds_per_sd': -beta, 'CI_low': lo, 'CI_high': hi,
                       'odds_ratio_per_sd': np.exp(-beta), 'CI_excludes_0': (lo > 0) | (hi < 0),
                       'pairs_where_sides_differ': fires, 'selected_C': c, 'bootstrap_B': B})
    return df.sort_values('own_risk_logodds_per_sd', key=np.abs, ascending=False)


def dev_errors(long, pairs, k=3):
    part = long[long.model == FINAL].merge(pairs, on=['pair_id', 'group_id', 'y'])
    part = part.assign(abs_error=(part.score - part.y).abs()).nlargest(k, 'abs_error')
    cut = lambda s: (s[:220] + '…') if len(s) > 220 else s
    return pd.DataFrame([{
        'pair_id': r.pair_id, 'actual': 'left derails' if r.y == 1 else 'right derails',
        'predicted': 'left' if r.score > 0.5 else 'right', 'p_left': r.score, 'abs_error': r.abs_error,
        'left_turn1': cut(r.c0_text1), 'left_turn2': cut(r.c0_text2),
        'right_turn1': cut(r.c1_text1), 'right_turn2': cut(r.c1_text2)} for r in part.itertuples()])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    long = load_oof()
    pairs, _, blocks = load_v8_data('grouped5')
    main = main_table(long)
    paired = paired_table(long)
    abl = ablation_table(main)
    eff = proxy_effects(pairs, blocks['proxy'])
    err = dev_errors(long, pairs)
    for name, df in [('main_cv', main), ('paired_ci', paired), ('ablation', abl),
                     ('proxy_effects', eff), ('dev_errors', err)]:
        df.to_csv(OUT / f'{name}.csv', index=False)
    fin = main.set_index('model_id').loc[FINAL]
    summary = {
        'scope': '464 common development pairs, fixed page-grouped 5 folds; holdout not read',
        'final_model': FINAL, 'threshold_accuracy': THRESHOLD,
        'final_correct': int(fin.correct_of_464), 'final_acc': fin.acc_pooled,
        'final_acc_fold_mean_sd': [fin.acc_fold_mean, fin.acc_fold_sd],
        'final_brier': fin.brier_pooled, 'final_folds_meeting_65': int(fin.folds_meeting_65),
        'proxy_selected_C': float(eff.selected_C.iloc[0]),
        'proxy_effects_CI_excluding_0': eff.loc[eff.CI_excludes_0, 'feature'].tolist(),
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    pd.set_option('display.width', 200)
    print(main[['method', 'correct_of_464', 'acc_pooled', 'acc_fold_mean', 'acc_fold_sd', 'brier_pooled', 'folds_meeting_65']].round(4).to_string(index=False))
    print(paired.round(4).to_string(index=False))
    print(eff.head(10).round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
