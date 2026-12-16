#!/usr/bin/env bash
# ==============================================================================
# V8 Optimization Experiment Runner (Tuned for RTX 3050 Laptop GPU, 4GB VRAM)
# ==============================================================================
# Usage examples:
#   1) First-time environment setup + run ALL stages (tabular -> nli -> neural -> fuse):
#        ./run_v8_experiments.sh --setup --stage all
#
#   2) Run ALL stages including Reddit CGA-CMV transfer pre-training:
#        ./run_v8_experiments.sh --stage all --pretrain-cmv
#
#   3) Run individual stages:
#        ./run_v8_experiments.sh --stage tabular        # CPU only (~30-60s)
#        ./run_v8_experiments.sh --stage nli            # GPU <1.5GB VRAM (~2-3 min)
#        ./run_v8_experiments.sh --stage neural         # GPU <2.0GB VRAM (~8-12 min)
#        ./run_v8_experiments.sh --stage fuse           # CPU only (~30-60s)
#
#   4) Customize neural backbone / seeds / batch:
#        ./run_v8_experiments.sh --stage neural \
#            --backbone microsoft/deberta-v3-base --micro-batch 1 --grad-accum 8 --seeds "42 43 44"
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

VENV_DIR="$ROOT_DIR/.venv"
DO_SETUP=0
STAGE="all"
PRETRAIN_CMV=0
BACKBONE="microsoft/deberta-v3-small"
NLI_MODEL="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
NLI_BATCH=8
MICRO_BATCH=2
GRAD_ACCUM=4
MAX_LEN=256
EPOCHS=5
SEEDS="42 43"
JOBS=4
MODES="grouped5 lopo"

print_help() {
  sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --setup)         DO_SETUP=1; shift ;;
    --stage)         STAGE="$2"; shift 2 ;;
    --pretrain-cmv)  PRETRAIN_CMV=1; shift ;;
    --backbone)      BACKBONE="$2"; shift 2 ;;
    --nli-model)     NLI_MODEL="$2"; shift 2 ;;
    --nli-batch)     NLI_BATCH="$2"; shift 2 ;;
    --micro-batch)   MICRO_BATCH="$2"; shift 2 ;;
    --grad-accum)    GRAD_ACCUM="$2"; shift 2 ;;
    --max-len)       MAX_LEN="$2"; shift 2 ;;
    --epochs)        EPOCHS="$2"; shift 2 ;;
    --seeds)         SEEDS="$2"; shift 2 ;;
    --jobs)          JOBS="$2"; shift 2 ;;
    --modes)         MODES="$2"; shift 2 ;;
    -h|--help)       print_help; exit 0 ;;
    *)               echo "Unknown option: $1" >&2; print_help; exit 1 ;;
  esac
done

export PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR/scripts"
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

setup_env() {
  echo "=================================================================="
  echo "[Setup] Creating Python 3.12 virtualenv & installing dependencies"
  echo "=================================================================="
  if command -v uv >/dev/null 2>&1; then
    if [[ ! -d "$VENV_DIR" ]]; then
      uv venv --python 3.12 "$VENV_DIR"
    fi
    uv pip install --python "$VENV_DIR/bin/python" -r requirements-core.txt
    echo "[Setup] Installing PyTorch (CUDA 12.4 wheel compatible with Driver 550 / CUDA 12.4)..."
    uv pip install --python "$VENV_DIR/bin/python" \
      --index https://download.pytorch.org/whl/cu124 \
      --index-strategy unsafe-best-match \
      "torch==2.6.0+cu124"
    uv pip install --python "$VENV_DIR/bin/python" \
      -r requirements-neural.txt peft sentencepiece protobuf
  else
    if [[ ! -d "$VENV_DIR" ]]; then
      python3 -m venv "$VENV_DIR"
    fi
    "$VENV_DIR/bin/python" -m pip install --upgrade pip
    "$VENV_DIR/bin/python" -m pip install -r requirements-core.txt
    "$VENV_DIR/bin/python" -m pip install "torch==2.6.0+cu124" --index-url https://download.pytorch.org/whl/cu124
    "$VENV_DIR/bin/python" -m pip install -r requirements-neural.txt peft sentencepiece protobuf
  fi
  "$VENV_DIR/bin/python" -c "import torch; print('[Setup] PyTorch:', torch.__version__, '| CUDA built:', torch.version.cuda, '| CUDA available:', torch.cuda.is_available())"
}

if [[ "$DO_SETUP" -eq 1 ]]; then
  setup_env
fi

if [[ -x "$VENV_DIR/bin/python" ]]; then
  PYTHON="$VENV_DIR/bin/python"
else
  echo "ERROR: .venv not found. Run with --setup first: ./run_v8_experiments.sh --setup --stage $STAGE" >&2
  exit 1
fi

check_gpu() {
  echo "------------------------------------------------------------------"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader
    FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
    if [[ -n "$FREE_MB" && "$FREE_MB" -lt 1800 ]]; then
      echo "WARNING: Only ${FREE_MB} MiB free VRAM detected on GPU."
      echo "         Consider closing browser/GPU apps or lowering --micro-batch 1 --nli-batch 4."
    fi
  else
    echo "WARNING: nvidia-smi not found; scripts will fall back to CPU if CUDA is unavailable."
  fi
  echo "------------------------------------------------------------------"
}

echo "[Prep] Verifying development feature cache..."
"$PYTHON" scripts/assemble_cache.py

run_stage_tabular() {
  echo ""
  echo "=================================================================="
  echo "[Stage 1 / CPU] V8 Tabular, Missing-Prompt Gating & OOF Stacking"
  echo "=================================================================="
  # shellcheck disable=SC2086
  "$PYTHON" scripts/v8_tabular.py --modes $MODES --jobs "$JOBS"
}

run_stage_nli() {
  echo ""
  echo "=================================================================="
  echo "[Stage 2 / GPU] V8 Targeted NLI Feature Extraction"
  echo "  Model: $NLI_MODEL | batch_size=$NLI_BATCH | max_len=$MAX_LEN"
  echo "=================================================================="
  check_gpu
  "$PYTHON" scripts/v8_targeted_nli.py \
    --model "$NLI_MODEL" \
    --batch-size "$NLI_BATCH" \
    --max-length "$MAX_LEN"
}

run_stage_neural() {
  echo ""
  echo "=================================================================="
  echo "[Stage 3 / GPU] V8 Pairwise LoRA Neural Ranker (grouped5 CV)"
  echo "  Backbone: $BACKBONE | micro_batch=$MICRO_BATCH x accum=$GRAD_ACCUM | seeds=$SEEDS"
  echo "=================================================================="
  check_gpu
  CMV_ARGS=()
  if [[ "$PRETRAIN_CMV" -eq 1 ]]; then
    echo "  Reddit CGA-CMV intermediate transfer pre-training: ENABLED"
    CMV_ARGS+=(--pretrain-cmv)
  fi
  # shellcheck disable=SC2086
  "$PYTHON" scripts/v8_pairwise_neural.py \
    --model "$BACKBONE" \
    --seeds $SEEDS \
    --epochs "$EPOCHS" \
    --micro-batch "$MICRO_BATCH" \
    --grad-accum "$GRAD_ACCUM" \
    --max-length "$MAX_LEN" \
    "${CMV_ARGS[@]}"
}

run_stage_fuse() {
  echo ""
  echo "=================================================================="
  echo "[Stage 4 / CPU] V8 Unified Fusion & Full Comparison vs V7"
  echo "=================================================================="
  # shellcheck disable=SC2086
  "$PYTHON" scripts/v8_fuse_all.py --modes $MODES --jobs "$JOBS"
}

run_stage_simple() {
  echo ""
  echo "=================================================================="
  echo "[Simplified / GPU] V8 Arch A & Arch C (Early Stopping + LoRA)"
  echo "  Backbone: $BACKBONE | micro_batch=$MICRO_BATCH x accum=$GRAD_ACCUM | seeds=$SEEDS"
  echo "=================================================================="
  check_gpu
  # shellcheck disable=SC2086
  "$PYTHON" scripts/v8_simple.py \
    --arch both \
    --model "$BACKBONE" \
    --seeds $SEEDS \
    --micro-batch "$MICRO_BATCH" \
    --grad-accum "$GRAD_ACCUM" \
    --max-length "$MAX_LEN"
}

case "$STAGE" in
  setup)
    "$PYTHON" -m unittest discover -s tests -v
    ;;
  tabular)
    run_stage_tabular
    ;;
  nli)
    run_stage_nli
    ;;
  neural)
    run_stage_neural
    ;;
  fuse)
    run_stage_fuse
    ;;
  simple)
    run_stage_simple
    ;;
  all)
    run_stage_tabular
    run_stage_nli
    run_stage_neural
    run_stage_fuse
    ;;
  *)
    echo "Invalid --stage '$STAGE'. Choose from: setup, tabular, nli, neural, fuse, simple, all" >&2
    exit 1
    ;;
esac

echo ""
echo "=================================================================="
echo "[Done] Outputs saved under: $ROOT_DIR/outputs/v8/"
echo "=================================================================="
