# One-shot Windows setup for the G09 final project (PowerShell, from the repo root).
#   .\setup_windows.ps1          # NVIDIA GPU (CUDA 12.4 wheels, e.g. RTX 3050)
#   .\setup_windows.ps1 -Cpu     # CPU only: tables, tests and inference, no fine-tuning
# If scripts are blocked: Set-ExecutionPolicy -Scope Process Bypass
param([switch]$Cpu)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

# Data files are SHA256-pinned: make sure Git did not convert them to CRLF.
$crlf = (Get-Content -Raw data\cv_folds.csv) -match "`r`n"
if ($crlf) {
  Write-Warning 'data\cv_folds.csv has CRLF line endings, so SHA256 checks will fail.'
  Write-Warning 'Commit .gitattributes, then re-clone (or: git config core.autocrlf false; re-checkout the files).'
  exit 1
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'uv not found: https://docs.astral.sh/uv/' }
uv venv --python 3.12 .venv
$py = '.venv\Scripts\python.exe'
uv pip install --python $py -r requirements-core.txt -r requirements-dev.txt
if ($Cpu) {
  uv pip install --python $py --index https://download.pytorch.org/whl/cpu 'torch==2.6.0+cpu'
} else {
  uv pip install --python $py --index https://download.pytorch.org/whl/cu124 'torch==2.6.0+cu124'
}
uv pip install --python $py -r requirements-neural.txt peft sentencepiece protobuf

$env:PYTHONPATH = 'src;scripts'
# Windows defaults to cp950; the data and docs are UTF-8
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
# uv run picks up .venv in the repo root automatically
uv run python scripts\assemble_cache.py
uv run python -m cga_pipeline.cli verify
uv run python -m unittest discover -s tests
uv run python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
Write-Host 'Setup done. Next steps: docs\FINAL.md, section 9.'
