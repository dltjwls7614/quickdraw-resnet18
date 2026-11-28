#!/usr/bin/env bash
set -euo pipefail
# Run from the directory containing this script, on the GPU VM.
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python - <<'PY'
import sys, torch, torchvision
print('Python:', sys.version)
print('PyTorch:', torch.__version__, 'torchvision:', torchvision.__version__)
print('CUDA available:', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit('CUDA not ready: check nvidia-smi before training.')
print('GPU:', torch.cuda.get_device_name(0))
print('CUDA runtime:', torch.version.cuda)
x = torch.ones(2, device='cuda')
print('CUDA computation:', (x + x).cpu().tolist())
PY
python verify.py
