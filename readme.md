# XTTS v2 in WSL (Coqui TTS)

## 0) Предпосылки
- Windows 11 + WSL2 (Ubuntu)
- Рекомендуется Python 3.10 в WSL (у TTS 0.22.0 ограничение < 3.11)

## 1) Быстрый старт
```bash
cp .env.example .env
source .env
make setup
make test
