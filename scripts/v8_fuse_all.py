"""V8 Stage 4 (CPU): Unified Fusion & Comparative Report against V7.

Automatically detects completed Stage 2 (cache/v8_targeted_nli.npz) and Stage 3
(outputs/v8/neural/latest_grouped5_oof.csv) artifacts and performs strict, leakage-free
outer-CV evaluation and meta-fusion against V7 baselines.

Run from repo root:
    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/v8_fuse_all.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from cga_pipeline.common import ROOT
from cga_pipeline.paper2018 import pair_bootstrap
from v8_tabular import (
    OUT_V7,
    OUT_V8,
    _inner_splits,
    evaluate_and_save,
    load_v8_data,
    run as run_tabular,
    tune_and_fit_meta,
)

DEFAULT_NLI = ROOT / 'cache/v8_targeted_nli.npz'
DEFAULT_NEURAL_OOF = OUT_V8 / 'neural/latest_grouped5_oof.csv'


def fuse_with_neural_grouped5(fused_dir, neural_oof_path):
    """Fuse Stage 1+2 block logits with Stage 3 neural OOF logits strictly within outer grouped5 folds."""
    fused_dir = Path(fused_dir)
    logits_path = fused_dir / 'block_logits.csv'
    oof_path = fused_dir / 'oof.csv'
    if not logits_path.exists() or not oof_path.exists():
        raise FileNotFoundError(f'Missing {logits_path} or {oof_path}. Run Stage 1/fused tabular first.')

    pairs, splits, blocks = load_v8_data('grouped5')
    y = pairs.y.to_numpy()
    miss_pair = blocks['pair_prompt_missing']

    block_df = pd.read_csv(logits_path, dtype={'pair_id': str, 'group_id': str})
    assert block_df.pair_id.equals(pairs.pair_id)

    neural_df = pd.read_csv(neural_oof_path, dtype={'pair_id': str, 'group_id': str})
    neural_df = neural_df.set_index('pair_id').loc[pairs.pair_id].reset_index()
    assert neural_df.pair_id.equals(pairs.pair_id)
    assert np.array_equal(neural_df.y.to_numpy(), y)

    meta_cols = [c for c in block_df.columns if c not in ('pair_id', 'group_id', 'y', 'fold')]
    Z_blocks = block_df[meta_cols].to_numpy(dtype=np.float64)
    if 'Prompt' in meta_cols:
        p_idx = meta_cols.index('Prompt')
        Z_blocks[miss_pair, p_idx] = 0.0

    z_neural = neural_df['logit'].to_numpy(dtype=np.float64)
    p_neural = neural_df['score'].to_numpy(dtype=np.float64)
    Z_all = np.column_stack([Z_blocks, z_neural])
    all_names = meta_cols + ['PairwiseNeural']

    # Existing best tabular+NLI OOF probabilities for clean 50/50 blend
    prev_oof = pd.read_csv(oof_path, dtype={'pair_id': str, 'group_id': str})
    prev_pivot = prev_oof.pivot(index='pair_id', columns='model', values='score').loc[pairs.pair_id]
    p_stack_g = prev_pivot['V8_Stack_Gated'].to_numpy(dtype=np.float64)
    p_ens = prev_pivot['V8_Ensemble'].to_numpy(dtype=np.float64)

    # Strictly out-of-fold meta-fusion: fit non-negative meta-weights ONLY on tr, predict va
    p_full_stack = np.zeros(len(pairs), dtype=np.float64)
    weights = []
    for _, tr, va in splits:
        inner = _inner_splits(pairs.iloc[tr], y[tr], n_splits=5)
        p_va, w, _ = tune_and_fit_meta(Z_all[tr], y[tr], Z_all[va], inner)
        p_full_stack[va] = p_va
        weights.append(w)

    extra_probs = pd.DataFrame(
        {
            'V8_Neural': p_neural,
            'V8_FullStack': p_full_stack,
            'V8_SuperBlend': 0.5 * (p_ens + p_neural),
            'V8_StackNeuralBlend': 0.5 * (p_stack_g + p_neural),
            'V8_Stack_Gated': p_stack_g,
            'V8_Ensemble': p_ens,
        },
        index=pairs.index,
    )
    if 'V8_Gated' in prev_pivot.columns:
        extra_probs['V8_Gated'] = prev_pivot['V8_Gated'].to_numpy(dtype=np.float64)

    final_dir = OUT_V8 / 'final_grouped5'
    summary = evaluate_and_save(
        'grouped5', pairs, splits, extra_probs, final_dir,
        meta_weights=np.stack(weights), block_names=all_names, blocks=blocks,
    )
    print('\n=== V8 Final Unified Report [grouped5: Tabular + Targeted NLI + Pairwise Neural] ===', flush=True)
    print(summary[['correct', 'accuracy', 'brier', 'acc_sd', 'meets_65']].to_string(), flush=True)
    print('\nLearned non-negative meta-weights (V8_FullStack):', flush=True)
    print(pd.read_csv(final_dir / 'meta_weights.csv').to_string(index=False), flush=True)
    return final_dir, summary


def print_slice_and_ci_report(folder):
    folder = Path(folder)
    slices_path = folder / 'slices.csv'
    ci_path = folder / 'ci.csv'
    if slices_path.exists():
        sl = pd.read_csv(slices_path)
        piv = sl.pivot(index='model', columns='missing_prompt', values=['accuracy', 'brier'])
        print(f'\nSlice breakdown ({folder.name}) [False=361 full-prompt pairs, True=103 missing-prompt pairs]:', flush=True)
        print(piv.round(4).to_string(), flush=True)
    if ci_path.exists():
        ci = pd.read_csv(ci_path)
        sub = ci[ci.reference.isin(['V7_C', 'V7_Mean'])].sort_values(['reference', 'delta_pair_accuracy'], ascending=[True, False])
        print(f'\nPaired Page-Group Bootstrap 95% CI vs V7 ({folder.name}):', flush=True)
        print(sub[['model', 'reference', 'delta_pair_accuracy', 'CI_low', 'CI_high']].round(4).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description='V8 Stage 4 Unified Fusion & Evaluation')
    parser.add_argument('--modes', nargs='+', default=['grouped5', 'lopo'], choices=['grouped5', 'lopo'])
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--nli-cache', type=str, default=str(DEFAULT_NLI))
    parser.add_argument('--neural-oof', type=str, default=str(DEFAULT_NEURAL_OOF))
    args = parser.parse_args()

    nli_path = Path(args.nli_cache) if args.nli_cache else None
    has_nli = nli_path is not None and nli_path.exists()
    neural_path = Path(args.neural_oof) if args.neural_oof else None
    has_neural = neural_path is not None and neural_path.exists()

    print(f'[v8_fuse_all] Targeted NLI cache found: {has_nli} ({nli_path})', flush=True)
    print(f'[v8_fuse_all] Pairwise Neural OOF found: {has_neural} ({neural_path})', flush=True)

    target_root = OUT_V8 / ('fused_with_nli' if has_nli else 'tabular_only')
    run_tabular(
        modes=tuple(args.modes),
        jobs=args.jobs,
        nli_cache_path=nli_path if has_nli else None,
        out_root=target_root,
    )

    for mode in args.modes:
        print_slice_and_ci_report(target_root / mode)

    if has_neural and 'grouped5' in args.modes:
        final_dir, _ = fuse_with_neural_grouped5(target_root / 'grouped5', neural_path)
        print_slice_and_ci_report(final_dir)
    elif not has_neural:
        print('\n[v8_fuse_all] Stage 3 neural OOF not found yet; skipped neural stacking. '
              'Run `scripts/v8_pairwise_neural.py` and re-run `scripts/v8_fuse_all.py` to include it.', flush=True)


if __name__ == '__main__':
    main()
