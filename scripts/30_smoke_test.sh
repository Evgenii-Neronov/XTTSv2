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

python -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
python src/tts_demo.py
ls -lah out.wav
echo "OK: smoke test done"
