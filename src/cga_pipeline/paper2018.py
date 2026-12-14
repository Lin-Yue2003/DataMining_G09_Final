"""Matched-pair diagnostics and the official-demo-style paired LR evaluation.

Never loads a full original corpus or the sealed holdout. Published table values,
OOF score ranking, and newly fitted paired classifiers remain separate products.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from joblib import Memory, parallel_backend

from .common import ROOT, digest, environment, fingerprint, json_hash, read_json, write_json
from .data import development, pair_key


def settings(root=ROOT):
    return read_json(Path(root) / 'configs/paper2018_protocol.json')


def matched_pairs(d):
    """Stable orientation; both members and their source page stay together."""
    rows = []
    for i, (pid, part) in enumerate(d.groupby('pair_id', sort=True)):
        if len(part) != 2 or set(part.y) != {0, 1}:
            raise ValueError('Each matched pair must contain exactly one example of each class.')
        for key in ['page_id', 'group_id']:
            if part[key].nunique() != 1:
                raise ValueError('Matched pair crosses ' + key)
        good = part.loc[part.y == 0].iloc[0]
        bad = part.loc[part.y == 1].iloc[0]
        c0, c1 = (good, bad) if i % 2 == 0 else (bad, good)
        rows.append({'pair_id': str(pid), 'page_id': str(c0.page_id),
                     'group_id': str(c0.group_id), 'c0': str(c0.conversation_id),
                     'c1': str(c1.conversation_id), 'y': int(c0.y),
                     'c0_text1': c0.text1, 'c0_text2': c0.text2,
                     'c1_text1': c1.text1, 'c1_text2': c1.text2})
    return pd.DataFrame(rows)


def outer_splits(d, pairs, mode, conversation_folds):
    if mode == 'grouped5':
        by_id = {str(d.iloc[i].conversation_id): fold
                 for fold, _, va in conversation_folds for i in va}
        f0 = pairs.c0.map(by_id).to_numpy()
        f1 = pairs.c1.map(by_id).to_numpy()
        if not np.array_equal(f0, f1):
            raise ValueError('Pair members have different outer folds.')
        splits = [(int(f), np.flatnonzero(f0 != f), np.flatnonzero(f0 == f))
                  for f in sorted(set(f0))]
    elif mode == 'lopo':
        splits = [(i, tr, va) for i, (tr, va) in enumerate(
            LeaveOneGroupOut().split(pairs, pairs.y, pairs.page_id))]
    else:
        raise ValueError('mode must be grouped5 or lopo')
    for _, tr, va in splits:
        for key in ['page_id', 'group_id', 'pair_id']:
            if not set(pairs.iloc[tr][key]).isdisjoint(pairs.iloc[va][key]):
                raise ValueError('Outer leakage in ' + key)
    return splits


def score_existing_oof(predictions, d):
    """Rank the two independent OOF scores; this does NOT refit paired LR."""
    truth = d.set_index('conversation_id')
    rows = []
    for name, part in predictions.groupby('model', sort=True):
        part = part.copy()
        part.conversation_id = part.conversation_id.astype(str)
        if part.conversation_id.duplicated().any() or set(part.conversation_id) != set(truth.index):
            raise ValueError('Require exactly one OOF prediction for every development example.')
        for r in part.itertuples():
            t = truth.loc[r.conversation_id]
            if r.y != t.y or str(r.pair_id) != str(t.pair_id) or str(r.group_id) != str(t.group_id):
                raise ValueError('OOF truth/group mismatch.')
            if not np.isfinite(r.score) or not 0 <= r.score <= 1:
                raise ValueError('Invalid score')
        for pid, pair in part.groupby('pair_id', sort=True):
            if len(pair) != 2 or set(pair.y) != {0, 1} or pair.fold.nunique() != 1:
                raise ValueError('OOF pair must contain both classes in the same fold.')
            bad = pair.loc[pair.y == 1].iloc[0]
            good = pair.loc[pair.y == 0].iloc[0]
            margin = float(bad.score - good.score)
            rows.append({'model': name, 'pair_id': str(pid), 'group_id': str(bad.group_id),
                         'fold': int(bad.fold), 'correct_credit': float(margin > 0) + .5 * float(margin == 0),
                         'tie': bool(margin == 0), 'diagnostic': 'independent_OOF_pair_ranking_not_paired_classifier'})
    return pd.DataFrame(rows)


def pair_bootstrap(rows, candidate, reference, B=2000, seed=6142):
    a = rows.loc[rows.model == candidate, ['pair_id', 'group_id', 'correct_credit']]
    b = rows.loc[rows.model == reference, ['pair_id', 'group_id', 'correct_credit']]
    x = a.merge(b, on=['pair_id', 'group_id'], validate='one_to_one', suffixes=('_a', '_b'))
    if len(x) != len(a) or len(x) != len(b):
        raise ValueError('Paired comparison requires identical pair sets.')
    diff = x.correct_credit_a - x.correct_credit_b
    g = pd.DataFrame({'group': x.group_id, 'delta': diff, 'n': 1}).groupby('group')[['delta', 'n']].sum()
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=B)
    deltas = (counts @ g.delta.to_numpy()) / (counts @ g.n.to_numpy())
    return {'model': candidate, 'reference': reference, 'delta_pair_accuracy': float(diff.mean()),
            'CI_low': float(np.quantile(deltas, .025)), 'CI_high': float(np.quantile(deltas, .975)),
            'bootstrap_B': B, 'scope': 'conditional on existing development OOF; no refit/search correction'}


def audit_existing(root=ROOT, predictions=None, output=None):
    root = Path(root)
    d, folds = development(root)
    pred = pd.read_csv(predictions or root / 'references/all_predictions.csv',
                       dtype={'conversation_id': str, 'pair_id': str, 'group_id': str})
    expected_fold = {str(d.iloc[i].conversation_id): f for f, _, va in folds for i in va}
    if any(expected_fold.get(str(r.conversation_id)) != r.fold for r in pred.itertuples()):
        raise ValueError('Predictions do not match frozen development folds.')
    rows = score_existing_oof(pred, d)
    s = rows.groupby('model').agg(pair_accuracy=('correct_credit', 'mean'),
                                 correct_credit=('correct_credit', 'sum'), pairs=('pair_id', 'size'),
                                 ties=('tie', 'sum')).sort_values('pair_accuracy', ascending=False)
    p = settings(root)
    comparisons = [pair_bootstrap(rows, n, ref, p['bootstrap_B'], p['bootstrap_seed'])
                   for ref in ['Word-LR', 'V4-S+ER'] if ref in s.index
                   for n in s.index if n != ref]
    out = Path(output) if output else root / 'outputs/pair_diagnostic_v1'
    out.mkdir(parents=True, exist_ok=True)
    s.to_csv(out / 'summary.csv')
    rows.to_csv(out / 'pair_predictions.csv', index=False)
    pd.DataFrame(comparisons).to_csv(out / 'paired_comparisons.csv', index=False)
    write_json(out / 'scope.json', {'scope': 'DEVELOPMENT_ONLY_FIVE_FOLD_EXISTING_SCORE_DIAGNOSTIC',
               'development_conversations': len(d), 'pairs': len(matched_pairs(d)),
               'official_paired_classifier_refit': False, 'lopo': False,
               'directly_comparable_to_paper': False, 'predictions_sha256': digest(predictions or root / 'references/all_predictions.csv')})
    return s


def load_official_bank(root, model_id, d):
    spec = settings(root)['official_feature_banks'][model_id]
    path = Path(root) / spec['path']
    meta_path = path.with_suffix('.meta.json')
    if not path.exists() or not meta_path.exists():
        raise FileNotFoundError('Original feature bank is NOT available: ' + model_id +
                                '. E/R proxies cannot substitute for the original 50/52 features.')
    meta = read_json(meta_path)
    if meta.get('sha256') != digest(path) or not meta.get('first_two_only') or not meta.get('extractor_provenance'):
        raise ValueError('Official feature provenance/checksum is incomplete.')
    if not meta.get('prompt_pretraining_excludes_cga'):
        raise ValueError('Prompt types require a separately trained background corpus.')
    if model_id.endswith('52') and not meta.get('toxicity_source_provenance'):
        raise ValueError('52-feature method needs provenance for both toxicity scores.')
    with np.load(path, allow_pickle=False) as bank:
        ids = bank['conversation_id'].astype(str)
        values = bank['features']
        if len(set(ids)) != len(ids) or set(ids) != set(d.conversation_id):
            raise ValueError('Official bank must contain EXACTLY development IDs; no test IDs.')
        if values.shape != (len(d), spec['dimensions']) or not np.isfinite(values).all():
            raise ValueError('Original feature dimensions/values are invalid.')
        if len(bank['feature_names']) != spec['dimensions']:
            raise ValueError('Original feature names are incomplete.')
        lookup = dict(zip(ids, values))
    return lookup


class PairFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, model_id='PAIR_ER24', root=str(ROOT)):
        self.model_id = model_id
        self.root = root

    def fit(self, X, y=None):
        if self.model_id == 'PAIR_TFIDF5000':
            self.vectorizer_ = TfidfVectorizer(max_features=5000, ngram_range=(1, 1))
            texts = pd.concat([X.c0_text1 + ' TURNBREAK ' + X.c0_text2,
                               X.c1_text1 + ' TURNBREAK ' + X.c1_text2])
            self.vectorizer_.fit(texts)
        else:
            # Frozen, label-free lookup; all supervised fitting remains in the CV pipeline.
            d, _ = development(self.root)
            if self.model_id in settings(self.root)['official_feature_banks']:
                self.lookup_ = load_official_bank(self.root, self.model_id, d)
            else:
                kinds = {'PAIR_ER24': ['ER'], 'PAIR_ER24_IND': ['ER', 'Ind'],
                         'PAIR_ER24_JOINT': ['ER', 'Joint']}[self.model_id]
                with np.load(Path(self.root) / 'cache/development_bank.npz', allow_pickle=False) as bank:
                    keyed = dict(zip(bank['keys'].astype(str), np.concatenate([bank[k] for k in kinds], axis=1)))
                self.lookup_ = {r.conversation_id: keyed[pair_key(r.text1, r.text2)] for r in d.itertuples()}
        return self

    def transform(self, X):
        if self.model_id == 'PAIR_TFIDF5000':
            f0 = self.vectorizer_.transform(X.c0_text1 + ' TURNBREAK ' + X.c0_text2)
            f1 = self.vectorizer_.transform(X.c1_text1 + ' TURNBREAK ' + X.c1_text2)
            return f1 - f0
        return np.stack([self.lookup_[i] for i in X.c1]) - np.stack([self.lookup_[i] for i in X.c0])


def run_paired(root=ROOT, run_id='paired_dev_v1', mode='lopo', model_ids=None, fold_ids=None, enabled=False):
    if not enabled:
        return 'SKIPPED: paired classifier not fitted; no heldout data opened.'
    import re
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', run_id):
        raise ValueError('Simple run ID required')
    root = Path(root)
    p = settings(root)
    names = model_ids or ['PAIR_PRAGMATIC50']
    if any(n not in p['model_ids'] for n in names):
        raise ValueError('Unregistered paired method')
    d, conversation_folds = development(root)
    pairs = matched_pairs(d)
    splits = outer_splits(d, pairs, mode, conversation_folds)
    # Fail before creating a run if required original methods are unavailable.
    for name in names:
        if name in p['official_feature_banks']:
            load_official_bank(root, name, d)
    out = root / 'outputs' / run_id
    out.mkdir(parents=True, exist_ok=True)
    official_sha = {n: digest(root / p['official_feature_banks'][n]['path']) for n in names if n in p['official_feature_banks']}
    run = {'protocol_id': p['protocol_id'], 'scope': p['scope'], 'mode': mode,
           'fingerprint': json_hash({'code': fingerprint(root), 'paired_config': p, 'mode': mode,
                                     'official_features': official_sha}),
           'environment': environment(), 'official_feature_sha256': official_sha,
           'original_full_benchmark_reproduced': False, 'holdout_evaluated': False}
    if (out / 'run.json').exists() and read_json(out / 'run.json') != run:
        raise ValueError('Run/config/environment changed: use a new paired run ID.')
    write_json(out / 'run.json', run)
    checkpoint_dir = out / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    cache = Memory(root / 'cache/paper2018_training_only' / run_id, verbose=0)
    with threadpool_limits(limits=1), parallel_backend('threading', n_jobs=p['jobs']):
        for fold, tr, va in splits:
            if fold_ids is not None and fold not in fold_ids:
                continue
            train = pairs.iloc[tr]
            test = pairs.iloc[va]
            for name in names:
                target = checkpoint_dir / f'{name}_fold{fold:04d}.json'
                if target.exists():
                    continue
                pipeline = Pipeline([
                    ('features', PairFeatures(name, str(root))),
                    ('scale', StandardScaler(with_mean=name != 'PAIR_TFIDF5000')),
                    ('select', SelectPercentile(f_classif)),
                    ('classifier', LogisticRegression(solver='liblinear', max_iter=p['max_iter'], random_state=p['random_state']))
                ], memory=cache)
                search = GridSearchCV(pipeline, {'classifier__C': p['C'], 'select__percentile': p['percentiles']},
                                      cv=StratifiedKFold(3, shuffle=False), scoring='accuracy', n_jobs=p['jobs'], error_score='raise')
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', message='Features .* are constant')
                    warnings.filterwarnings('ignore', category=RuntimeWarning, module='sklearn.feature_selection._univariate_selection')
                    search.fit(train, train.y)
                pred = search.predict(test)
                score = search.predict_proba(test)[:, 1]
                records = [{'model': name, 'pair_id': r.pair_id, 'group_id': r.group_id, 'page_id': r.page_id,
                            'fold': fold, 'y_first_attacks': int(r.y), 'prediction': int(y),
                            'score_first_attacks': float(s), 'correct_credit': float(y == r.y)}
                           for r, y, s in zip(test.itertuples(), pred, score)]
                write_json(target, {'predictions': records, 'best_params': search.best_params_,
                                    'inner_accuracy': search.best_score_, 'train_pairs': len(tr), 'test_pairs': len(va)})
                print(name, mode, 'fold', fold, 'pairs', len(va), 'correct', sum(x['correct_credit'] for x in records), flush=True)
            # Reuse fitted transformations across C values, but bound LOPO disk usage.
            cache.clear(warn=False)
    rows = []
    for path in sorted(checkpoint_dir.glob('*.json')):
        rows.extend(read_json(path)['predictions'])
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError('No completed paired folds')
    if result.duplicated(['model', 'pair_id']).any():
        raise ValueError('Duplicate pair predictions')
    summary = result.groupby('model').agg(pair_accuracy=('correct_credit', 'mean'),
              correct_pairs=('correct_credit', 'sum'), evaluated_pairs=('pair_id', 'size'), completed_folds=('fold', 'nunique'))
    summary['complete_development'] = summary.evaluated_pairs.eq(len(pairs)) & summary.completed_folds.eq(len(splits))
    result.to_csv(out / 'pair_predictions.csv', index=False)
    summary.to_csv(out / 'summary.csv')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['audit-oof', 'run'])
    parser.add_argument('--root', default=str(ROOT))
    parser.add_argument('--predictions')
    parser.add_argument('--output')
    parser.add_argument('--run', default='paired_dev_v1')
    parser.add_argument('--mode', choices=['grouped5', 'lopo'], default='lopo')
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--folds', nargs='+', type=int)
    parser.add_argument('--enable-training', action='store_true')
    a = parser.parse_args()
    print(audit_existing(a.root, a.predictions, a.output) if a.command == 'audit-oof' else
          run_paired(a.root, a.run, a.mode, a.models, a.folds, a.enable_training))


if __name__ == '__main__':
    main()
