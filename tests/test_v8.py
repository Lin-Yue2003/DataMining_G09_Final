"""Unit tests for V8 optimization modules (no GPU or network download required)."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / p) for p in ['src', 'scripts']]

import numpy as np
from scipy.special import expit

from v8_tabular import (
    fit_direct_block_model,
    fit_nonneg_meta,
    impute_prompt_diff,
)


class V8TabularUnitTests(TestCase):
    def test_nonneg_meta_antisymmetry_and_bounds(self):
        rng = np.random.default_rng(7)
        Z = rng.normal(size=(120, 4))
        true_w = np.array([1.2, 0.0, 0.8, 0.4])
        y = (Z @ true_w + rng.normal(scale=0.3, size=120) > 0).astype(int)
        w = fit_nonneg_meta(Z, y, alpha=0.5)
        self.assertEqual(w.shape, (4,))
        self.assertTrue(np.all(w >= -1e-12))
        # Anti-symmetry: swapping left and right negates Z and flips probability to 1 - p
        p_pos = expit(Z @ w)
        p_neg = expit((-Z) @ w)
        np.testing.assert_allclose(p_pos + p_neg, np.ones_like(p_pos), atol=1e-12)

    def test_prompt_imputation_leakage_free_and_antisymmetric(self):
        # 4 pairs: train = [0, 1, 2], val = [3]
        p0 = np.ones((4, 2, 6), dtype=np.float64) * 2.0
        p1 = np.ones((4, 2, 6), dtype=np.float64) * 4.0
        # Inject extreme value in val missing entry to ensure it is overwritten by train mean (3.0)
        p0[3, 0, :] = 999.0
        m0 = np.zeros((4, 2), dtype=bool)
        m1 = np.zeros((4, 2), dtype=bool)
        m0[3, 0] = True
        blocks = {
            'prompt_c0': p0,
            'prompt_c1': p1,
            'prompt_miss_c0': m0,
            'prompt_miss_c1': m1,
        }
        tr = np.array([0, 1, 2])
        va = np.array([3])
        diff = impute_prompt_diff(blocks, tr, va)
        # Train mean for turn 0 is mean(2.0, 4.0) = 3.0 -> p1(4.0) - imputed_p0(3.0) = 1.0
        np.testing.assert_allclose(diff[0, :6], np.ones(6), atol=1e-12)
        # Turn 1 not missing -> 4.0 - 2.0 = 2.0
        np.testing.assert_allclose(diff[0, 6:], np.full(6, 2.0), atol=1e-12)

        # Swapping c0 and c1 must negate the imputed difference
        swapped = {
            'prompt_c0': p1,
            'prompt_c1': p0,
            'prompt_miss_c0': m1,
            'prompt_miss_c1': m0,
        }
        diff_swapped = impute_prompt_diff(swapped, tr, va)
        np.testing.assert_allclose(diff_swapped, -diff, atol=1e-12)

    def test_direct_block_model_gating_and_antisymmetry(self):
        rng = np.random.default_rng(42)
        b1 = rng.normal(size=(80, 2))
        b2 = rng.normal(size=(80, 12))
        b3 = rng.normal(size=(80, 16))
        y = (b1[:, 0] - 0.5 * b3[:, 0] > 0).astype(int)
        gate = np.zeros(80, dtype=bool)
        gate[::4] = True
        tr, va = np.arange(60), np.arange(60, 80)

        p = fit_direct_block_model(
            [b1[tr], b2[tr], b3[tr]],
            [b1[va], b2[va], b3[va]],
            y[tr],
            gate_tr=gate[tr],
            gate_va=gate[va],
            gated_block_idx=1,
        )
        self.assertEqual(p.shape, (20,))
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(((p >= 0) & (p <= 1)).all())

        # Perturbing the gated block on gated validation rows must have ZERO effect on predictions
        b2_mod = b2.copy()
        b2_mod[va[gate[va]]] = 1e6
        p_mod = fit_direct_block_model(
            [b1[tr], b2[tr], b3[tr]],
            [b1[va], b2_mod[va], b3[va]],
            y[tr],
            gate_tr=gate[tr],
            gate_va=gate[va],
            gated_block_idx=1,
        )
        np.testing.assert_allclose(p, p_mod, atol=1e-12)


class V8HelperUnitTests(TestCase):
    def test_entailment_index_detection(self):
        try:
            from v8_targeted_nli import find_entailment_index
        except ImportError:
            self.skipTest('torch/transformers not installed in this environment')
        self.assertEqual(find_entailment_index(SimpleNamespace(id2label={0: 'entailment', 1: 'neutral', 2: 'contradiction'})), 0)
        self.assertEqual(find_entailment_index(SimpleNamespace(id2label={0: 'CONTRADICTION', 1: 'NEUTRAL', 2: 'ENTAILMENT'})), 2)

    def test_balanced_two_turn_encoding(self):
        try:
            from v8_pairwise_neural import encode_two_turn_balanced
        except ImportError:
            self.skipTest('torch/transformers not installed in this environment')

        class DummyTok:
            cls_token_id = 101
            sep_token_id = 102
            bos_token_id = None
            eos_token_id = None

            def encode(self, text, add_special_tokens=False):
                return list(range(10, 10 + len(text.split())))

        ids, owners = encode_two_turn_balanced(DummyTok(), ' '.join(['a'] * 200), ' '.join(['b'] * 20), max_length=64)
        self.assertLessEqual(len(ids), 64)
        self.assertEqual(len(ids), len(owners))
        # Turn 2 (20 tokens) must be completely preserved while Turn 1 is truncated
        self.assertEqual(owners.count(1), 20)
        self.assertEqual(owners.count(0), 64 - 3 - 20)

    def test_temperature_scaling_and_proxy_scaler_antisymmetry(self):
        try:
            from v8_simple import fit_temperature, standardize_proxy_pair
        except ImportError:
            self.skipTest('torch/transformers not installed in this environment')
        rng = np.random.default_rng(123)
        logits = rng.normal(scale=4.0, size=200)
        y = (logits + rng.normal(scale=2.0, size=200) > 0).astype(int)
        T = fit_temperature(logits, y)
        self.assertGreater(T, 1.0)  # overconfident logits must be cooled (T > 1)
        # Anti-symmetry preserved under temperature scaling
        np.testing.assert_allclose(expit(logits / T) + expit((-logits) / T), np.ones_like(logits), atol=1e-12)

        # Proxy scaler must only use fit_idx and preserve c1 - c0 anti-symmetry
        p0 = rng.normal(size=(20, 8)).astype(np.float32)
        p1 = rng.normal(size=(20, 8)).astype(np.float32)
        p0[19] = 1e5  # extreme outlier in held-out index
        s0, s1 = standardize_proxy_pair(p0, p1, fit_idx=np.arange(15))
        s0_b, s1_b = standardize_proxy_pair(p0[:19], p1[:19], fit_idx=np.arange(15))
        np.testing.assert_allclose(s0[:19], s0_b, atol=1e-6)
        np.testing.assert_allclose(s1[:19], s1_b, atol=1e-6)
        # Swapping p0 and p1 negates standardized difference
        s0_sw, s1_sw = standardize_proxy_pair(p1, p0, fit_idx=np.arange(15))
        np.testing.assert_allclose(s1_sw - s0_sw, -(s1 - s0), atol=1e-6)

    def test_exported_inference_template_proxy_parity(self):
        try:
            from v8_export_archA import INFERENCE_TEMPLATE
            from cga_pipeline.features import dialogue_proxies
        except ImportError:
            self.skipTest('torch/transformers not installed in this environment')
        ns = {}
        exec(compile(INFERENCE_TEMPLATE, '<inference.py>', 'exec'), ns)
        samples = [
            ('Could you provide a source for that edit?', "Read the talk page. I won't discuss this again."),
            ('You were previously warned about personal attacks.', 'Thanks, sorry about that! I will fix it.'),
        ]
        for a, b in samples:
            expected = np.r_[dialogue_proxies(a, b)]
            actual = ns['dialogue_proxy_32'](a, b)
            np.testing.assert_allclose(actual, expected, atol=1e-12)
