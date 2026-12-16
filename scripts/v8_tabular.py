"""V8 Stage 1 (CPU): Tabular, missing-prompt gating, lexical/proxy, and OOF stacking optimizations.

Development-only paired evaluation on the exact 464-pair / 425-page common development set
(grouped5 and lopo), maintaining strict zero-leakage outer and inner CV.
Never accesses the locked 254-conversation holdout.

Run from repo root:
    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/v8_tabular.py
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from cga_pipeline.common import ROOT, digest
from cga_pipeline.data import development, pair_key
from cga_pipeline.features import dialogue_proxies
from cga_pipeline.paper2018 import matched_pairs, outer_splits, pair_bootstrap

OUT_V8 = ROOT / 'outputs/v8'
OUT_V7 = ROOT / 'outputs/v7'
BANK_SHA256 = '3311b5ba58a36482740527b694791a4a9d4f2b3025e0249b479d60cbf42a3c9b'
OVERLAP_SHA256 = '4c2a327fa6cf0dbea488d92165ac9c983a1e70fafc87cd77e2c44dd63f851b64'
TARGET_ACC = 0.65
C_GRID = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
PCA_GRID = (32, 64, 128)
META_ALPHA_GRID = (0.1, 0.5, 2.0, 10.0)


def expit(z):
    """Numerically stable sigmoid (picklable across loky/cloudpickle workers)."""
    z = np.asarray(z, dtype=np.float64)
    pos = z >= 0
    out = np.empty_like(z, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def load_v8_data(mode='grouped5', nli_cache_path=None):
    """Load verified 464 development pairs, splits, and per-conversation raw feature blocks.

    All supervised transforms (imputation, scaling, PCA, TF-IDF) remain strictly inside CV folds.
    """
    bank_path = ROOT / 'cache/development_bank.npz'
    if not bank_path.exists():
        raise FileNotFoundError(
            'Missing cache/development_bank.npz. Run `python scripts/assemble_cache.py` first.'
        )
    if digest(bank_path) != BANK_SHA256:
        raise ValueError('Unverified development_bank.npz checksum.')

    overlap_path = ROOT / 'cache/overlap52.npz'
    if digest(overlap_path) != OVERLAP_SHA256:
        raise ValueError('Unverified overlap52.npz checksum.')

    d, folds = development()
    with np.load(overlap_path, allow_pickle=False) as z:
        ov_ids = z['ids'].astype(str)
        ov_vals = z['values'].astype(np.float64)        # (928, 2, 26)
        ov_missing = z['prompt_missing'].astype(bool)   # (928, 2)

    sub = d[d.conversation_id.isin(ov_ids)].copy()
    assert len(sub) == len(ov_ids) == 928 and ov_vals.shape == (928, 2, 26)
    assert ov_missing.shape == (928, 2) and sub.page_id.nunique() == 425

    pairs = matched_pairs(sub)
    splits = outer_splits(d, pairs, mode, folds)

    # Map conversation_id -> index in overlap52
    ov_idx = pd.Index(ov_ids)
    i0 = ov_idx.get_indexer(pairs.c0)
    i1 = ov_idx.get_indexer(pairs.c1)
    assert (i0 >= 0).all() and (i1 >= 0).all()

    # Per-conversation overlap features for left (c0) and right (c1)
    v0, v1 = ov_vals[i0], ov_vals[i1]           # (464, 2, 26)
    m0, m1 = ov_missing[i0], ov_missing[i1]     # (464, 2)

    # 1. Politeness (38d): right - left
    polite = (v1[:, :, :19] - v0[:, :, :19]).reshape(len(pairs), 38)

    # 2. Raw prompt vectors per side (stored separately so imputation happens strictly inside training fold)
    prompt_c0 = v0[:, :, 19:25].copy()          # (464, 2, 6)
    prompt_c1 = v1[:, :, 19:25].copy()          # (464, 2, 6)
    prompt_miss_c0 = m0.copy()                  # (464, 2)
    prompt_miss_c1 = m1.copy()                  # (464, 2)
    pair_prompt_missing = m0.any(axis=1) | m1.any(axis=1)
    # Signed missingness indicator: right missing - left missing (anti-symmetric)
    miss_diff = m1.astype(np.float64) - m0.astype(np.float64)  # (464, 2)

    # 3. Toxicity (2d) + Turn-2 minus Turn-1 escalation (1d) = 3d
    tox_c0 = v0[:, :, 25]                       # (464, 2)
    tox_c1 = v1[:, :, 25]                       # (464, 2)
    toxic2 = tox_c1 - tox_c0                    # (464, 2)
    toxic_esc = ((tox_c1[:, 1] - tox_c1[:, 0]) - (tox_c0[:, 1] - tox_c0[:, 0]))[:, None]
    toxic3 = np.column_stack([toxic2, toxic_esc])

    # 4. ER (24d) + emotion escalation (4d) + Joint (1536d) from development_bank.npz
    with np.load(bank_path, allow_pickle=False) as bank:
        keys = bank['keys'].astype(str)
        er_map = dict(zip(keys, bank['ER'].astype(np.float64)))
        joint_map = dict(zip(keys, bank['Joint'].astype(np.float64)))

    er_c0 = np.stack([er_map[pair_key(a, b)] for a, b in zip(pairs.c0_text1, pairs.c0_text2)])
    er_c1 = np.stack([er_map[pair_key(a, b)] for a, b in zip(pairs.c1_text1, pairs.c1_text2)])
    er24 = er_c1 - er_c0

    # Turn-2 minus Turn-1 escalation for the 4 max-emotion channels (indices 1,3,5,7 vs 9,11,13,15)
    emo_max_idx_t1 = np.array([1, 3, 5, 7])
    emo_max_idx_t2 = np.array([9, 11, 13, 15])
    er_esc_c0 = er_c0[:, emo_max_idx_t2] - er_c0[:, emo_max_idx_t1]
    er_esc_c1 = er_c1[:, emo_max_idx_t2] - er_c1[:, emo_max_idx_t1]
    er28 = np.column_stack([er24, er_esc_c1 - er_esc_c0])

    joint_c0 = np.stack([joint_map[pair_key(a, b)] for a, b in zip(pairs.c0_text1, pairs.c0_text2)])
    joint_c1 = np.stack([joint_map[pair_key(a, b)] for a, b in zip(pairs.c1_text1, pairs.c1_text2)])
    joint1536 = joint_c1 - joint_c0

    # 5. V6 DialogueProxy (32d): right - left
    proxy_c0 = np.stack([np.r_[dialogue_proxies(a, b)] for a, b in zip(pairs.c0_text1, pairs.c0_text2)])
    proxy_c1 = np.stack([np.r_[dialogue_proxies(a, b)] for a, b in zip(pairs.c1_text1, pairs.c1_text2)])
    proxy32 = (proxy_c1 - proxy_c0).astype(np.float64)

    # 6. Raw texts for strictly fold-local TF-IDF
    text_c0 = (pairs.c0_text1 + ' TURNBREAK ' + pairs.c0_text2).to_numpy()
    text_c1 = (pairs.c1_text1 + ' TURNBREAK ' + pairs.c1_text2).to_numpy()

    blocks = {
        'polite': polite,
        'prompt_c0': prompt_c0,
        'prompt_c1': prompt_c1,
        'prompt_miss_c0': prompt_miss_c0,
        'prompt_miss_c1': prompt_miss_c1,
        'pair_prompt_missing': pair_prompt_missing,
        'miss_diff': miss_diff,
        'toxic2': toxic2,
        'toxic3': toxic3,
        'er24': er24,
        'er28': er28,
        'joint': joint1536,
        'proxy': proxy32,
        'text_c0': text_c0,
        'text_c1': text_c1,
    }

    # Optional Stage 2 Targeted NLI features (label-free frozen cache)
    if nli_cache_path is not None and Path(nli_cache_path).exists():
        with np.load(nli_cache_path, allow_pickle=False) as nz:
            nkeys = nz['keys'].astype(str)
            nvals = nz['features'].astype(np.float64)
            nli_map = dict(zip(nkeys, nvals))
        nli_c0 = np.stack([nli_map[pair_key(a, b)] for a, b in zip(pairs.c0_text1, pairs.c0_text2)])
        nli_c1 = np.stack([nli_map[pair_key(a, b)] for a, b in zip(pairs.c1_text1, pairs.c1_text2)])
        blocks['targeted_nli'] = nli_c1 - nli_c0

    return pairs, splits, blocks


def impute_prompt_diff(blocks, tr, idx):
    """Impute missing prompt vectors using ONLY training-fold non-missing means, then return c1 - c0."""
    p0_tr, p1_tr = blocks['prompt_c0'][tr], blocks['prompt_c1'][tr]
    m0_tr, m1_tr = blocks['prompt_miss_c0'][tr], blocks['prompt_miss_c1'][tr]

    # Compute per-turn mean over all valid conversations in the training fold
    means = np.zeros((2, 6), dtype=np.float64)
    for t in range(2):
        valid0 = p0_tr[~m0_tr[:, t], t, :]
        valid1 = p1_tr[~m1_tr[:, t], t, :]
        valid = np.vstack([valid0, valid1]) if (len(valid0) + len(valid1)) > 0 else np.ones((1, 6))
        means[t] = valid.mean(axis=0)

    p0 = blocks['prompt_c0'][idx].copy()
    p1 = blocks['prompt_c1'][idx].copy()
    m0 = blocks['prompt_miss_c0'][idx]
    m1 = blocks['prompt_miss_c1'][idx]
    for t in range(2):
        p0[m0[:, t], t, :] = means[t]
        p1[m1[:, t], t, :] = means[t]

    return (p1 - p0).reshape(len(idx), 12)


def _zero_intercept_lr(C):
    return LogisticRegression(
        C=C, solver='lbfgs', fit_intercept=False, max_iter=2000, tol=1e-6
    )


def _predict_logit(model, X):
    return model.decision_function(X).astype(np.float64)


def _safe_scale_fit_transform(X_tr, X_va):
    scaler = StandardScaler().fit(X_tr)
    # Zero out near-constant columns so they contribute 0 rather than exploding noise
    scaler.scale_ = np.where(scaler.scale_ < 1e-12, 1.0, scaler.scale_)
    return scaler.transform(X_tr), scaler.transform(X_va)


def _inner_splits(pairs_tr, y_tr, n_splits=5):
    """Group-aware stratified inner folds to prevent page leakage inside tuning/stacking."""
    groups = pairs_tr.group_id.to_numpy()
    k = min(n_splits, len(np.unique(groups)))
    sgkf = StratifiedGroupKFold(n_splits=k)
    return list(sgkf.split(np.zeros(len(y_tr)), y_tr, groups))


def _fit_dense_block_oof(X_tr, y_tr, X_va, inner, c_grid=C_GRID, use_pca=False):
    """Tune C (and optionally PCA dim) on inner OOF log-loss; return inner-OOF logits & val logits."""
    n_tr = len(y_tr)
    best_loss = np.inf
    best_oof = None
    best_cfg = None

    if not use_pca:
        # Pre-scale each inner split once
        scaled_splits = []
        for a, b in inner:
            Xa, Xb = _safe_scale_fit_transform(X_tr[a], X_tr[b])
            scaled_splits.append((a, b, Xa, Xb))

        for c in c_grid:
            oof = np.zeros(n_tr, dtype=np.float64)
            for a, b, Xa, Xb in scaled_splits:
                clf = _zero_intercept_lr(c).fit(Xa, y_tr[a])
                oof[b] = _predict_logit(clf, Xb)
            loss = log_loss(y_tr, expit(oof))
            if loss < best_loss:
                best_loss, best_oof, best_cfg = loss, oof, (c, None)

        Z_tr, Z_va = _safe_scale_fit_transform(X_tr, X_va)
        clf = _zero_intercept_lr(best_cfg[0]).fit(Z_tr, y_tr)
        return best_oof, _predict_logit(clf, Z_va), best_cfg
    else:
        max_k = min(max(PCA_GRID), X_tr.shape[1], min(len(a) for a, _ in inner) - 1)
        ks = [k for k in PCA_GRID if k <= max_k] or [max_k]
        # Compute PCA once per inner fold up to max_k
        pca_splits = []
        for a, b in inner:
            Xa, Xb = _safe_scale_fit_transform(X_tr[a], X_tr[b])
            pca = PCA(n_components=max_k, svd_solver='randomized', random_state=42).fit(Xa)
            pca_splits.append((a, b, pca.transform(Xa), pca.transform(Xb)))

        for k in ks:
            for c in c_grid:
                oof = np.zeros(n_tr, dtype=np.float64)
                for a, b, Pa, Pb in pca_splits:
                    clf = _zero_intercept_lr(c).fit(Pa[:, :k], y_tr[a])
                    oof[b] = _predict_logit(clf, Pb[:, :k])
                loss = log_loss(y_tr, expit(oof))
                if loss < best_loss:
                    best_loss, best_oof, best_cfg = loss, oof, (c, k)

        Z_tr, Z_va = _safe_scale_fit_transform(X_tr, X_va)
        pca = PCA(n_components=best_cfg[1], svd_solver='randomized', random_state=42).fit(Z_tr)
        clf = _zero_intercept_lr(best_cfg[0]).fit(pca.transform(Z_tr), y_tr)
        return best_oof, _predict_logit(clf, pca.transform(Z_va)), best_cfg


def _fit_tfidf_block_oof(text0, text1, tr, va, y_tr, inner, c_grid=C_GRID):
    """Strictly fold-local paired TF-IDF (c1 - c0) tuned on inner OOF log-loss."""
    n_tr = len(tr)
    t0_tr, t1_tr = text0[tr], text1[tr]
    t0_va, t1_va = text0[va], text1[va]

    tfidf_splits = []
    for a, b in inner:
        vec = TfidfVectorizer(
            ngram_range=(1, 2), max_features=5000, min_df=2, sublinear_tf=True
        )
        vec.fit(np.concatenate([t0_tr[a], t1_tr[a]]))
        Xa = vec.transform(t1_tr[a]) - vec.transform(t0_tr[a])
        Xb = vec.transform(t1_tr[b]) - vec.transform(t0_tr[b])
        tfidf_splits.append((a, b, Xa, Xb))

    best_loss = np.inf
    best_oof = None
    best_c = 1.0
    for c in c_grid:
        oof = np.zeros(n_tr, dtype=np.float64)
        for a, b, Xa, Xb in tfidf_splits:
            clf = _zero_intercept_lr(c).fit(Xa, y_tr[a])
            oof[b] = _predict_logit(clf, Xb)
        loss = log_loss(y_tr, expit(oof))
        if loss < best_loss:
            best_loss, best_oof, best_c = loss, oof, c

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=2, sublinear_tf=True)
    vec.fit(np.concatenate([t0_tr, t1_tr]))
    X_tr = vec.transform(t1_tr) - vec.transform(t0_tr)
    X_va = vec.transform(t1_va) - vec.transform(t0_va)
    clf = _zero_intercept_lr(best_c).fit(X_tr, y_tr)
    return best_oof, _predict_logit(clf, X_va), (best_c, None)


def fit_nonneg_meta(Z_tr, y_tr, alpha=1.0):
    """Zero-intercept, non-negative L2-regularized logistic meta-learner.

    Guarantees anti-symmetry (p(c0, c1) = 1 - p(c1, c0)) and prevents sign-flip overfitting.
    """
    n, k = Z_tr.shape
    y = y_tr.astype(np.float64)

    def objective(w):
        logits = Z_tr @ w
        # Numerically stable binary cross-entropy: log(1 + exp(z)) - y*z
        loss = np.mean(np.logaddexp(0.0, logits) - y * logits) + 0.5 * (alpha / n) * np.dot(w, w)
        probs = expit(logits)
        grad = (Z_tr.T @ (probs - y)) / n + (alpha / n) * w
        return loss, grad

    w0 = np.full(k, 1.0 / max(1, k), dtype=np.float64)
    res = minimize(objective, w0, jac=True, method='L-BFGS-B', bounds=[(0.0, None)] * k)
    return res.x


def tune_and_fit_meta(Z_tr, y_tr, Z_va, inner, alphas=META_ALPHA_GRID):
    """Select L2 meta-regularization alpha on inner CV log-loss, then fit on full outer train."""
    best_loss = np.inf
    best_alpha = alphas[0]
    for alpha in alphas:
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for a, b in inner:
            w = fit_nonneg_meta(Z_tr[a], y_tr[a], alpha=alpha)
            oof[b] = Z_tr[b] @ w
        loss = log_loss(y_tr, expit(oof))
        if loss < best_loss:
            best_loss, best_alpha = loss, alpha
    w = fit_nonneg_meta(Z_tr, y_tr, alpha=best_alpha)
    return expit(Z_va @ w), w, best_alpha


def fit_direct_block_model(block_arrays_tr, block_arrays_va, y_tr, gate_tr=None, gate_va=None,
                           gated_block_idx=None, C=1.0):
    """Equal-variance multi-block L2 LR with optional missingness gating on one block."""
    n_blocks = len(block_arrays_tr)
    parts_tr, parts_va = [], []
    for bi, (Xtr, Xva) in enumerate(zip(block_arrays_tr, block_arrays_va)):
        Ztr, Zva = _safe_scale_fit_transform(Xtr, Xva)
        scale = 1.0 / np.sqrt(n_blocks * Xtr.shape[1])
        Ztr = Ztr * scale
        Zva = Zva * scale
        if gated_block_idx is not None and bi == gated_block_idx and gate_tr is not None:
            Ztr[gate_tr] = 0.0
            Zva[gate_va] = 0.0
        parts_tr.append(Ztr)
        parts_va.append(Zva)

    M_tr = np.column_stack(parts_tr)
    M_va = np.column_stack(parts_va)

    if gated_block_idx is not None and gate_tr is not None and n_blocks > 1:
        # Re-normalize remaining active blocks on gated rows so total variance matches full rows
        boost = np.sqrt(n_blocks / (n_blocks - 1))
        M_tr[gate_tr] *= boost
        M_va[gate_va] *= boost

    clf = _zero_intercept_lr(C).fit(M_tr, y_tr)
    return clf.predict_proba(M_va)[:, 1]


def fit_outer_fold(pairs, blocks, tr, va):
    """Fit all V8 Stage-1 tabular models on a single outer fold."""
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=RuntimeWarning)
        y = pairs.y.to_numpy()
        y_tr = y[tr]
        inner = _inner_splits(pairs.iloc[tr], y_tr, n_splits=5)

        # Fold-local imputed prompt differences (strictly train-fold means)
        prompt_tr = impute_prompt_diff(blocks, tr, tr)
        prompt_va = impute_prompt_diff(blocks, tr, va)
        miss_pair_tr = blocks['pair_prompt_missing'][tr]
        miss_pair_va = blocks['pair_prompt_missing'][va]

        preds = {}

        # 1. V8_PromptFix: 5 blocks (Toxic, Polite, PromptImputed+MissDiff, ER, Joint)
        prompt_plus_tr = np.column_stack([prompt_tr, blocks['miss_diff'][tr]])
        prompt_plus_va = np.column_stack([prompt_va, blocks['miss_diff'][va]])
        preds['V8_PromptFix'] = fit_direct_block_model(
            [blocks['toxic2'][tr], blocks['polite'][tr], prompt_plus_tr, blocks['er24'][tr], blocks['joint'][tr]],
            [blocks['toxic2'][va], blocks['polite'][va], prompt_plus_va, blocks['er24'][va], blocks['joint'][va]],
            y_tr,
        )

        # 2. V8_Gated: Missingness-gated 5-block model (zeros out unreliable prompt block when missing)
        preds['V8_Gated'] = fit_direct_block_model(
            [blocks['toxic2'][tr], blocks['polite'][tr], prompt_tr, blocks['er24'][tr], blocks['joint'][tr]],
            [blocks['toxic2'][va], blocks['polite'][va], prompt_va, blocks['er24'][va], blocks['joint'][va]],
            y_tr,
            gate_tr=miss_pair_tr,
            gate_va=miss_pair_va,
            gated_block_idx=2,
        )

        # 3. V8_PlusLexProxy: Gated 6-block model adding V6 DialogueProxy (32d) + escalation deltas
        preds['V8_PlusLexProxy'] = fit_direct_block_model(
            [blocks['toxic3'][tr], blocks['polite'][tr], prompt_tr, blocks['er28'][tr], blocks['joint'][tr], blocks['proxy'][tr]],
            [blocks['toxic3'][va], blocks['polite'][va], prompt_va, blocks['er28'][va], blocks['joint'][va], blocks['proxy'][va]],
            y_tr,
            gate_tr=miss_pair_tr,
            gate_va=miss_pair_va,
            gated_block_idx=2,
        )

        # 4. Multi-Block OOF Stacking (all base models tuned via inner Log-Loss)
        block_names = ['Toxic', 'Polite', 'Prompt', 'ER', 'JointPCA', 'TFIDF', 'Proxy']
        oof_logits = []
        val_logits = []

        # Dense blocks
        for Xtr, Xva, use_pca in [
            (blocks['toxic3'][tr], blocks['toxic3'][va], False),
            (blocks['polite'][tr], blocks['polite'][va], False),
            (prompt_tr, prompt_va, False),
            (blocks['er28'][tr], blocks['er28'][va], False),
            (blocks['joint'][tr], blocks['joint'][va], True),
        ]:
            o, v, _ = _fit_dense_block_oof(Xtr, y_tr, Xva, inner, use_pca=use_pca)
            oof_logits.append(o)
            val_logits.append(v)

        # TF-IDF block
        o_tf, v_tf, _ = _fit_tfidf_block_oof(blocks['text_c0'], blocks['text_c1'], tr, va, y_tr, inner)
        oof_logits.append(o_tf)
        val_logits.append(v_tf)

        # V6 Proxy block
        o_pr, v_pr, _ = _fit_dense_block_oof(blocks['proxy'][tr], y_tr, blocks['proxy'][va], inner, use_pca=False)
        oof_logits.append(o_pr)
        val_logits.append(v_pr)

        # Optional Stage-2 Targeted NLI block if present
        if 'targeted_nli' in blocks:
            block_names.append('TargetedNLI')
            o_nli, v_nli, _ = _fit_dense_block_oof(
                blocks['targeted_nli'][tr], y_tr, blocks['targeted_nli'][va], inner, use_pca=False
            )
            oof_logits.append(o_nli)
            val_logits.append(v_nli)

        Z_tr = np.column_stack(oof_logits)
        Z_va = np.column_stack(val_logits)

        # Ungated stack
        p_stack, w_stack, _ = tune_and_fit_meta(Z_tr, y_tr, Z_va, inner)
        preds['V8_Stack'] = p_stack

        # Gated stack: zero out Prompt logit (index 2) whenever either side has missing prompt vector
        Z_tr_g = Z_tr.copy()
        Z_va_g = Z_va.copy()
        Z_tr_g[miss_pair_tr, 2] = 0.0
        Z_va_g[miss_pair_va, 2] = 0.0
        p_stack_g, w_stack_g, _ = tune_and_fit_meta(Z_tr_g, y_tr, Z_va_g, inner)
        preds['V8_Stack_Gated'] = p_stack_g

        # Hybrid ensemble: V8_Gated + V8_Stack_Gated
        preds['V8_Ensemble'] = 0.5 * (preds['V8_Gated'] + preds['V8_Stack_Gated'])

        # Save per-block OOF logits for downstream fusion (Stage 4)
        for bi, bname in enumerate(block_names):
            preds[f'_logit_{bname}'] = Z_va[:, bi]

        return pd.DataFrame(preds, index=va), w_stack_g, block_names


def evaluate_and_save(mode, pairs, splits, probs_df, out_dir, meta_weights=None, block_names=None,
                      blocks=None):
    """Save OOF predictions, summary metrics, slice diagnostics, and V7 bootstrap CIs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y = pairs.y.to_numpy()

    fold_arr = np.full(len(pairs), -1, dtype=int)
    for f, _, va in splits:
        fold_arr[va] = f
    assert (fold_arr >= 0).all()

    # Separate model probability columns from internal _logit_ columns
    model_cols = [c for c in probs_df.columns if not c.startswith('_logit_')]
    logit_cols = [c for c in probs_df.columns if c.startswith('_logit_')]

    if logit_cols:
        logit_df = pairs[['pair_id', 'group_id', 'y']].assign(fold=fold_arr)
        for c in logit_cols:
            logit_df[c.replace('_logit_', '')] = probs_df[c].to_numpy()
        logit_df.to_csv(out_dir / 'block_logits.csv', index=False)

    base_frame = pairs[['pair_id', 'group_id', 'y']].assign(fold=fold_arr)
    rows = []
    for name in model_cols:
        p = np.clip(probs_df[name].to_numpy(), 0.0, 1.0)
        rows.append(base_frame.assign(
            model=name,
            score=p,
            correct_credit=((p > 0.5) == y).astype(int),
            brier=(p - y) ** 2,
        ))

    # Append V7 baselines for side-by-side comparison if available
    v7_oof_path = OUT_V7 / mode / 'oof.csv'
    v7_refs = []
    if v7_oof_path.exists():
        v7_oof = pd.read_csv(v7_oof_path, dtype={'pair_id': str, 'group_id': str})
        for ref_name, alias in [('C', 'V7_C'), ('Mean', 'V7_Mean'), ('ER24_JOINT', 'V62_ER24_JOINT'), ('P52', 'V62_P52')]:
            sub = v7_oof[v7_oof.model == ref_name].copy()
            if len(sub) == len(pairs):
                sub['model'] = alias
                rows.append(sub[['pair_id', 'group_id', 'y', 'fold', 'model', 'score', 'correct_credit', 'brier']])
                v7_refs.append(alias)

    all_rows = pd.concat(rows, ignore_index=True)
    all_rows.to_csv(out_dir / 'oof.csv', index=False)

    folds_tbl = all_rows.groupby(['model', 'fold'])[['correct_credit', 'brier']].mean()
    folds_tbl.to_csv(out_dir / 'folds.csv')

    summary = all_rows.groupby('model').agg(
        correct=('correct_credit', 'sum'),
        accuracy=('correct_credit', 'mean'),
        brier=('brier', 'mean'),
    )
    for metric, col in [('acc', 'correct_credit'), ('brier', 'brier')]:
        g = folds_tbl[col].groupby(level=0)
        summary[f'{metric}_mean'] = g.mean()
        summary[f'{metric}_sd'] = g.std()
    summary['meets_65'] = summary['accuracy'] >= TARGET_ACC
    summary = summary.sort_values(['brier', 'accuracy'], ascending=[True, False])
    summary.to_csv(out_dir / 'summary.csv')

    # Missing-prompt slice breakdown
    if blocks is not None:
        miss_map = dict(zip(pairs.pair_id, blocks['pair_prompt_missing']))
        all_rows['missing_prompt'] = all_rows.pair_id.map(miss_map)
        slices = all_rows.groupby(['missing_prompt', 'model']).agg(
            n=('y', 'size'),
            accuracy=('correct_credit', 'mean'),
            brier=('brier', 'mean'),
        )
        slices.to_csv(out_dir / 'slices.csv')

    # Paired bootstrap CIs vs V7 references
    if v7_refs:
        cis = [
            pair_bootstrap(all_rows, m, r)
            for m in model_cols
            for r in v7_refs
        ]
        pd.DataFrame(cis).to_csv(out_dir / 'ci.csv', index=False)

    # Save mean learned meta-weights
    if meta_weights is not None and block_names is not None:
        w_df = pd.DataFrame(meta_weights, columns=block_names)
        w_summary = pd.DataFrame({'block': block_names, 'mean_weight': w_df.mean(axis=0).values, 'sd_weight': w_df.std(axis=0).values})
        w_summary.to_csv(out_dir / 'meta_weights.csv', index=False)

    # Top-5 highest probability errors for the best V8 model (by Brier)
    best_v8 = summary.loc[model_cols].sort_values('brier').index[0]
    best_p = probs_df[best_v8].to_numpy()
    err_df = pairs[['pair_id', 'y']].assign(
        model=best_v8, p_left=best_p, error=np.abs(best_p - y)
    ).nlargest(5, 'error')
    err_df.to_csv(out_dir / 'errors.csv', index=False)

    return summary


def run(modes=('grouped5', 'lopo'), jobs=4, nli_cache_path=None, out_root=OUT_V8):
    for mode in modes:
        print(f'\n=== V8 Stage 1 Tabular & Stacking [{mode}] ===', flush=True)
        pairs, splits, blocks = load_v8_data(mode, nli_cache_path=nli_cache_path)
        with parallel_config(backend='loky', inner_max_num_threads=1):
            results = Parallel(n_jobs=jobs, verbose=5 if mode == 'lopo' else 0)(
                delayed(fit_outer_fold)(pairs, blocks, tr, va) for _, tr, va in splits
            )
        probs_df = pd.concat([r[0] for r in results]).sort_index()
        assert probs_df.index.equals(pairs.index)
        meta_weights = np.stack([r[1] for r in results])
        block_names = results[0][2]
        summary = evaluate_and_save(
            mode, pairs, splits, probs_df, Path(out_root) / mode,
            meta_weights=meta_weights, block_names=block_names, blocks=blocks,
        )
        print(summary[['correct', 'accuracy', 'brier', 'acc_sd', 'meets_65']].to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description='V8 Stage 1 Tabular & Stacking Optimizations')
    parser.add_argument('--modes', nargs='+', default=['grouped5', 'lopo'], choices=['grouped5', 'lopo'])
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--nli-cache', type=str, default=None, help='Optional Stage 2 targeted NLI cache .npz')
    args = parser.parse_args()
    run(modes=tuple(args.modes), jobs=args.jobs, nli_cache_path=args.nli_cache)


if __name__ == '__main__':
    main()
