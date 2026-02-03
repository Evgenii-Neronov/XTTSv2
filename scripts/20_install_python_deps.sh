#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv}"

if [ ! -f "$VENV_DIR/bin/activate" ]; then
  bash scripts/10_venv.sh
fi

# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA detected. Installing CUDA torch (cu121)..."
  python -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
else
  echo "No NVIDIA. Installing CPU torch..."
  python -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
fi

python -m pip install -r requirements.txt
echo "OK: deps installed"
