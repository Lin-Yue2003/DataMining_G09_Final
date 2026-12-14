import tempfile
import sys
from pathlib import Path
from unittest import TestCase, mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import pandas as pd

from cga_pipeline.common import ROOT, read_json, write_json, digest
from cga_pipeline.data import development
from cga_pipeline.paper2018 import (matched_pairs, outer_splits, score_existing_oof,
                                   PairFeatures, pair_bootstrap, run_paired, load_official_bank)


class PairedEvaluationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.folds = development(ROOT)

    def test_pairs_orientation_and_outer_isolation(self):
        pairs = matched_pairs(self.d)
        self.assertEqual(len(pairs), 508)
        self.assertEqual(pairs.y.value_counts().to_dict(), {0: 254, 1: 254})
        truth = self.d.set_index('conversation_id')
        for r in pairs.itertuples():
            self.assertEqual(r.y, truth.loc[r.c0, 'y'])
            self.assertNotEqual(truth.loc[r.c0, 'y'], truth.loc[r.c1, 'y'])
        for mode, n in [('grouped5', 5), ('lopo', 460)]:
            splits = outer_splits(self.d, pairs, mode, self.folds)
            self.assertEqual(len(splits), n)
            seen = []
            for f, tr, va in splits:
                seen.extend(va)
                for key in ['page_id', 'group_id', 'pair_id']:
                    self.assertTrue(set(pairs.iloc[tr][key]).isdisjoint(pairs.iloc[va][key]))
            self.assertEqual(sorted(seen), list(range(508)))

    def test_rank_diagnostic_counts_ties_and_rejects_bad_pairs(self):
        d = self.d.iloc[:0].copy()
        for i, (label, pair) in enumerate([(0, 'a'), (1, 'a'), (0, 'b'), (1, 'b')]):
            d.loc[i] = {k: '' for k in d.columns}
            d.loc[i, ['conversation_id', 'pair_id', 'group_id', 'y']] = [str(i), pair, pair, label]
        p = d[['conversation_id', 'pair_id', 'group_id', 'y']].copy()
        p['model'] = 'toy';p['fold'] = 0;p['score'] = [.1, .9, .5, .5]
        rows = score_existing_oof(p, d)
        self.assertEqual(rows.correct_credit.tolist(), [1., .5])
        p.loc[0, 'fold'] = 1
        with self.assertRaises(ValueError):score_existing_oof(p, d)
        with self.assertRaises(ValueError):score_existing_oof(p.iloc[:-1], d)

    def test_pair_difference_sign_and_label_independence(self):
        pair = matched_pairs(self.d).iloc[:3].copy()
        model = PairFeatures('PAIR_ER24', str(ROOT)).fit(pair)
        a = model.transform(pair)
        b = pair.copy()
        for key in ['c0', 'c1', 'c0_text1', 'c0_text2', 'c1_text1', 'c1_text2']:
            other = {'c0': 'c1', 'c1': 'c0', 'c0_text1': 'c1_text1', 'c0_text2': 'c1_text2',
                     'c1_text1': 'c0_text1', 'c1_text2': 'c0_text2'}[key]
            b[key] = pair[other]
        b['y'] = 1 - pair.y
        np.testing.assert_array_equal(model.transform(b), -a)
        b = pair.copy();b['y'] = 1 - b.y
        np.testing.assert_array_equal(model.transform(b), a)

    def test_tfidf_vocabulary_is_training_only(self):
        x = pd.DataFrame({'c0_text1': ['shared hello'], 'c0_text2': ['shared there'],
                          'c1_text1': ['shared goodbye'], 'c1_text2': ['shared friend']})
        f = PairFeatures('PAIR_TFIDF5000').fit(x)
        test = x.copy();test.c1_text1 = 'validationonlytoken'
        f.transform(test)
        self.assertNotIn('validationonlytoken', f.vectorizer_.vocabulary_)

    def test_disabled_runner_does_not_read_any_data(self):
        with mock.patch('cga_pipeline.paper2018.development', side_effect=AssertionError('no read')):
            self.assertIn('SKIPPED', run_paired(root='/does/not/exist', enabled=False))

    def test_missing_original_features_rejected_instead_of_proxy_fallback(self):
        with self.assertRaises(FileNotFoundError):
            load_official_bank(ROOT, 'PAIR_PRAGMATIC50', self.d)
        with self.assertRaises(FileNotFoundError):
            run_paired(ROOT, 'never_created_original_run', enabled=True)
        self.assertFalse((ROOT / 'outputs/never_created_original_run').exists())

    def test_bootstrap_identical_models_zero_difference(self):
        rows = pd.DataFrame({'model': ['a', 'a', 'b', 'b'], 'pair_id': ['1', '2', '1', '2'],
                             'group_id': ['g1', 'g2', 'g1', 'g2'], 'correct_credit': [1, .5, 1, .5]})
        ci = pair_bootstrap(rows, 'a', 'b', B=100)
        self.assertEqual(ci['CI_low'], 0)
        self.assertEqual(ci['CI_high'], 0)
