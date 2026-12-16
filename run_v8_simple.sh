#!/usr/bin/env bash
# ==============================================================================
# V8 Simplified Architectures Runner: Arch A & Arch C (RTX 3050 4GB VRAM safe)
# ==============================================================================
# Architectures:
#   Arch A: Pure-text DeBERTa-v3-small + LoRA (K=3 inner-fold bagging + true
#           early stopping + temperature scaling) fused with 32-dim pure-Python
#           regex DialogueProxy (2-weight stack & 50/50 blend).
#   Arch C: Single end-to-end UnifiedPairwiseRanker combining DeBERTa-v3-small
#           LoRA + strongly L2-regularized 32-dim DialogueProxy residual head
#           inside ONE anti-symmetric network (zero stacking, single forward).
#
# Usage examples:
#   1) Run BOTH Arch A and Arch C (default, max_epochs=15, patience=4, seeds 42 43):
#        ./run_v8_simple.sh
#
#   2) Run only Arch A or only Arch C:
#        ./run_v8_simple.sh --arch A
#        ./run_v8_simple.sh --arch C
#
#   3) Use cached local HF model offline (skip HuggingFace network check):
#        ./run_v8_simple.sh --offline
#
#   4) Customize backbone / early stopping / seeds:
#        ./run_v8_simple.sh --backbone microsoft/deberta-v3-base \
#            --micro-batch 1 --grad-accum 8 --max-epochs 15 --patience 4 --seeds "42 43"
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

VENV_DIR="$ROOT_DIR/.venv"
ARCH="both"
BACKBONE="microsoft/deberta-v3-small"
MAX_EPOCHS=15
PATIENCE=4
INNER_FOLDS=3
SEEDS="42 43"
LORA_R=4
LR="1e-4"
HEAD_LR="5e-4"
PROXY_WD="0.50"
LABEL_SMOOTHING="0.05"
MICRO_BATCH=2
GRAD_ACCUM=4
MAX_LEN=256
OFFLINE=0

print_help() {
  sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)            ARCH="$2"; shift 2 ;;
    --backbone)        BACKBONE="$2"; shift 2 ;;
    --max-epochs)      MAX_EPOCHS="$2"; shift 2 ;;
    --patience)        PATIENCE="$2"; shift 2 ;;
    --inner-folds)     INNER_FOLDS="$2"; shift 2 ;;
    --seeds)           SEEDS="$2"; shift 2 ;;
    --lora-r)          LORA_R="$2"; shift 2 ;;
    --lr)              LR="$2"; shift 2 ;;
    --head-lr)         HEAD_LR="$2"; shift 2 ;;
    --proxy-wd)        PROXY_WD="$2"; shift 2 ;;
    --label-smoothing) LABEL_SMOOTHING="$2"; shift 2 ;;
    --micro-batch)     MICRO_BATCH="$2"; shift 2 ;;
    --grad-accum)      GRAD_ACCUM="$2"; shift 2 ;;
    --max-len)         MAX_LEN="$2"; shift 2 ;;
    --offline)         OFFLINE=1; shift ;;
    -h|--help)         print_help; exit 0 ;;
    *)                 echo "Unknown option: $1" >&2; print_help; exit 1 ;;
  esac
done

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "ERROR: .venv not found. Run ./run_v8_experiments.sh --setup --stage setup first." >&2
  exit 1
fi
PYTHON="$VENV_DIR/bin/python"

export PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR/scripts"
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

EXTRA_ARGS=()
if [[ "$OFFLINE" -eq 1 ]]; then
  export HF_HUB_OFFLINE=1
  EXTRA_ARGS+=(--local-files-only)
fi

echo "=================================================================="
echo "[V8 Simplified] Arch=$ARCH | Backbone=$BACKBONE"
echo "  max_epochs=$MAX_EPOCHS | patience=$PATIENCE | inner_folds=$INNER_FOLDS | seeds=$SEEDS"
echo "  LoRA r=$LORA_R | lr=$LR | head_lr=$HEAD_LR | proxy_wd=$PROXY_WD | label_smoothing=$LABEL_SMOOTHING"
echo "  micro_batch=$MICRO_BATCH x grad_accum=$GRAD_ACCUM | max_len=$MAX_LEN"
echo "=================================================================="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader
fi

"$PYTHON" scripts/assemble_cache.py

# shellcheck disable=SC2086
"$PYTHON" scripts/v8_simple.py \
  --arch "$ARCH" \
  --model "$BACKBONE" \
  --max-epochs "$MAX_EPOCHS" \
  --patience "$PATIENCE" \
  --inner-folds "$INNER_FOLDS" \
  --seeds $SEEDS \
  --lora-r "$LORA_R" \
  --lr "$LR" \
  --head-lr "$HEAD_LR" \
  --proxy-wd "$PROXY_WD" \
  --label-smoothing "$LABEL_SMOOTHING" \
  --micro-batch "$MICRO_BATCH" \
  --grad-accum "$GRAD_ACCUM" \
  --max-length "$MAX_LEN" \
  "${EXTRA_ARGS[@]}"

echo ""
echo "=================================================================="
echo "[Done] Results saved under: $ROOT_DIR/outputs/v8/simple/grouped5/"
echo "=================================================================="
