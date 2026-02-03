#!/usr/bin/env bash
set -euo pipefail

sudo apt-get update

# Базовые инструменты + аудио-зависимости (ffmpeg, libsndfile)
sudo apt-get install -y \
  git \
  build-essential \
  python3 \
  python3-venv \
  python3-pip \
  ffmpeg \
  libsndfile1

echo "OK: system deps installed"
