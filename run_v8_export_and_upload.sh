#!/usr/bin/env bash
# ==============================================================================
# Refit Final ArchA_Stack on Full Development Set & Upload to Hugging Face Hub
# ==============================================================================
# Usage:
#   1) Refit + export + upload to Hugging Face (auto-prefixes your HF username):
#        export HF_TOKEN="hf_your_token_here"
#        ./run_v8_export_and_upload.sh --hf-repo cga-2018-archA-stack
#
#   2) Specify full namespace & private repo (or full 508 dev pairs):
#        export HF_TOKEN="hf_your_token_here"
#        ./run_v8_export_and_upload.sh --hf-repo username/cga-2018-archA-stack --private --dataset full508
#
#   3) Only refit & export locally (no upload yet):
#        ./run_v8_export_and_upload.sh --offline
#
#   4) Upload already-exported weights without retraining:
#        export HF_TOKEN="hf_your_token_here"
#        ./run_v8_export_and_upload.sh --upload-only --hf-repo cga-2018-archA-stack
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

VENV_DIR="$ROOT_DIR/.venv"
EXPORT_DIR="$ROOT_DIR/models/v8_archA_stack"
DATASET="overlap464"
HF_REPO=""
PRIVATE=0
UPLOAD_ONLY=0
OFFLINE=0

print_help() {
  sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --export-dir)  EXPORT_DIR="$2"; shift 2 ;;
    --dataset)     DATASET="$2"; shift 2 ;;
    --hf-repo)     HF_REPO="$2"; shift 2 ;;
    --private)     PRIVATE=1; shift ;;
    --upload-only) UPLOAD_ONLY=1; shift ;;
    --offline)     OFFLINE=1; shift ;;
    -h|--help)     print_help; exit 0 ;;
    *)             echo "Unknown option: $1" >&2; print_help; exit 1 ;;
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

ARGS=(--export-dir "$EXPORT_DIR" --dataset "$DATASET")
if [[ -n "$HF_REPO" ]]; then
  if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "ERROR: HF_TOKEN is not set. Run: export HF_TOKEN=\"hf_...\"" >&2
    exit 1
  fi
  ARGS+=(--hf-repo "$HF_REPO")
fi
if [[ "$PRIVATE" -eq 1 ]]; then ARGS+=(--private); fi
if [[ "$UPLOAD_ONLY" -eq 1 ]]; then ARGS+=(--upload-only); fi
if [[ "$OFFLINE" -eq 1 ]]; then
  export HF_HUB_OFFLINE=1
  ARGS+=(--local-files-only)
fi

"$PYTHON" scripts/assemble_cache.py
"$PYTHON" scripts/v8_export_archA.py "${ARGS[@]}"
