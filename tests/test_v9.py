import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]

import v9_final_test as ft  # noqa: E402

ENV = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(ROOT / 'src'), str(ROOT / 'scripts')])}


class FinalTestGateTest(TestCase):
    def test_refuses_without_explicit_confirmation(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, str(ROOT / 'scripts/v9_final_test.py'), '--out', d,
                                '--enable-final-test', '--confirm', 'yes'],
                               capture_output=True, text=True, env=ENV)
            self.assertIn('SKIPPED', r.stdout)
            self.assertFalse((Path(d) / 'CONSUMED').exists())

    def test_refuses_second_run(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'CONSUMED').write_text('{}')
            r = subprocess.run([sys.executable, str(ROOT / 'scripts/v9_final_test.py'), '--out', d,
                                '--enable-final-test', '--confirm', ft.CONFIRM],
                               capture_output=True, text=True, env=ENV)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('already consumed', r.stdout + r.stderr)


class FinalTestReportTest(TestCase):
    def test_report_on_synthetic_predictions(self):
        rng = np.random.default_rng(0)
        n = 40
        base = pd.DataFrame({'pair_id': [f'p{i}' for i in range(n)], 'group_id': [f'g{i // 2}' for i in range(n)],
                             'y': np.arange(n) % 2})
        rows = []
        for name in ft.MODELS:
            if name == 'Constant 0.5':
                s = np.full(n, 0.5)
            else:
                s = np.clip(base.y * 0.6 + 0.2 + rng.normal(0, 0.25, n), 0.01, 0.99)
            rows.append(base.assign(model=name, score=s))
        with tempfile.TemporaryDirectory() as d:
            pd.concat(rows).to_csv(Path(d) / 'test_predictions.csv', index=False)
            metrics, paired = ft.report(Path(d))
            self.assertEqual(list(metrics.model), ft.MODELS)
            const = metrics.set_index('model').loc['Constant 0.5']
            self.assertAlmostEqual(const.accuracy, 0.5)   # ties go right; half the pairs are right-derails
            self.assertAlmostEqual(const.brier, 0.25)
            self.assertEqual(len(paired), len(ft.MODELS) - 1)
            self.assertTrue((paired.acc_CI_low_pp <= paired.delta_acc_pp).all())
