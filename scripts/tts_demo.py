#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional


TAG_RE = re.compile(
    r"\[НАСТРОЕНИЕ=(?P<mood>[А-ЯЁа-яё _-]+)\](?P<body>.*?)\[/НАСТРОЕНИЕ\]",
    re.DOTALL,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    p.add_argument("--text", required=True, help="Текст. Можно с тегами [НАСТРОЕНИЕ=...]...[/НАСТРОЕНИЕ]")
    p.add_argument("--speaker-wav", required=True, help="Референс-голос (wav)")
    p.add_argument("--language", default="ru")
    p.add_argument("--out", default="out.wav")
    p.add_argument("--model", default="tts_models/multilingual/multi-dataset/xtts_v2")
    p.add_argument("--device", default=None, choices=[None, "cpu", "cuda"])

    # Базовые ручки (используются, если нет тегов или как “по умолчанию”)
    p.add_argument("--speed", type=float, default=0.96)
    p.add_argument("--emotion", default=None, help="Если модель принимает emotion (строка)")

    # Экспрессивный пресет (если задан — мы поднимаем экспрессию по умолчанию)
    p.add_argument("--max-expr", action="store_true", help="Включить максимально экспрессивные дефолты")

    # Семплинг-ручки (через **kwargs). Если какая-то не поддержана — убери её.
    p.add_argument("--temperature", type=float, default=0.95)
    p.add_argument("--top_p", type=float, default=0.92)
    p.add_argument("--top_k", type=int, default=60)
    p.add_argument("--repetition_penalty", type=float, default=1.08)
    p.add_argument("--length_penalty", type=float, default=1.0)

    # Разбиение на предложения: иногда полезно выключить, если у тебя уже сегменты/абзацы
    p.add_argument("--split-sentences", action="store_true")
    p.add_argument("--no-split-sentences", action="store_true")

    return p.parse_args()


def choose_device(args: argparse.Namespace, torch) -> str:
    if args.device is None:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[warn] --device cuda задан, но torch.cuda.is_available()=False, переключаюсь на cpu")
        return "cpu"
    return args.device


def safe_globals_patch() -> None:
    """
    PyTorch 2.6+ / nightly часто включает weights_only=True по умолчанию.
    Для чекпойнтов XTTS иногда нужно allowlist классы, встречающиеся в pickle.
    """
    try:
        import torch.serialization  # noqa

        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
        from TTS.config.shared_configs import BaseDatasetConfig

        allow = [XttsConfig, XttsAudioConfig, XttsArgs, BaseDatasetConfig]
        import torch

        torch.serialization.add_safe_globals(allow)
        print(
            "[ok] added safe globals:",
            ", ".join([c.__module__ + "." + c.__name__ for c in allow]),
        )
    except Exception as e:
        print(f"[warn] safe_globals patch skipped: {e}")


def normalize_ws(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    return s.strip()


def parse_tagged_text(text: str) -> List[Tuple[str, str]]:
    """
    Возвращает список (mood, body).
    Если тегов нет — один элемент ("ОБЫЧНО", весь текст).
    Также поддерживает “вне тегов” — они будут mood="ОБЫЧНО".
    """
    text = normalize_ws(text)
    matches = list(TAG_RE.finditer(text))
    if not matches:
        return [("ОБЫЧНО", text)]

    parts: List[Tuple[str, str]] = []
    pos = 0
    for m in matches:
        if m.start() > pos:
            outside = normalize_ws(text[pos : m.start()])
            if outside:
                parts.append(("ОБЫЧНО", outside))
        mood = normalize_ws(m.group("mood"))
        body = normalize_ws(m.group("body"))
        if body:
            parts.append((mood.upper(), body))
        pos = m.end()

    if pos < len(text):
        tail = normalize_ws(text[pos:])
        if tail:
            parts.append(("ОБЫЧНО", tail))

    return parts


def mood_profiles(base: Dict[str, object], max_expr: bool) -> Dict[str, Dict[str, object]]:
    """
    Набор контрастных профилей.
    Ключи — в верхнем регистре (как мы делаем mood.upper()).
    """
    # База = то, что пришло из args
    prof: Dict[str, Dict[str, object]] = {}

    # “ОБЫЧНО” — дефолт
    prof["ОБЫЧНО"] = dict(base)

    # Если попросили “максимум экспрессии”, поднимем дефолт
    if max_expr:
        prof["ОБЫЧНО"].update(
            temperature=1.02,
            top_p=0.95,
            top_k=90,
            repetition_penalty=1.10,
            speed=0.95,
        )

    # Холодный “научный отчёт”: ровно, сухо, минимальная случайность
    prof["ХОЛОДНО"] = dict(prof["ОБЫЧНО"])
    prof["ХОЛОДНО"].update(
        temperature=0.70,
        top_p=0.80,
        top_k=40,
        repetition_penalty=1.06,
        speed=0.97,
    )

    # Скепсис: чуть медленнее, жёстче штраф повтора, умеренная случайность
    prof["СКЕПТИЧНО"] = dict(prof["ОБЫЧНО"])
    prof["СКЕПТИЧНО"].update(
        temperature=0.90,
        top_p=0.88,
        top_k=60,
        repetition_penalty=1.14,
        speed=0.94,
    )

    # Азарт “гик-лекции”: больше вариативности, быстрее
    prof["АЗАРТНО"] = dict(prof["ОБЫЧНО"])
    prof["АЗАРТНО"].update(
        temperature=1.08,
        top_p=0.96,
        top_k=110,
        repetition_penalty=1.08,
        speed=1.02,
    )

    # Иронично: чуть больше случайности, но без разгона скорости
    prof["ИРОНИЧНО"] = dict(prof["ОБЫЧНО"])
    prof["ИРОНИЧНО"].update(
        temperature=1.05,
        top_p=0.95,
        top_k=100,
        repetition_penalty=1.06,
        speed=0.98,
    )

    # Лирично: мягче, медленнее, чуть больше свободы
    prof["ЛИРИЧНО"] = dict(prof["ОБЫЧНО"])
    prof["ЛИРИЧНО"].update(
        temperature=1.03,
        top_p=0.96,
        top_k=90,
        repetition_penalty=1.05,
        speed=0.92,
    )

    # Напряжённо: рваный темп (чуть быстрее), выше штраф повторов
    prof["НАПРЯЖЁННО"] = dict(prof["ОБЫЧНО"])
    prof["НАПРЯЖЁННО"].update(
        temperature=0.98,
        top_p=0.92,
        top_k=80,
        repetition_penalty=1.16,
        speed=1.01,
    )

    return prof


def synth_segment(tts, text: str, speaker_wav: str, language: str, emotion: Optional[str],
                  split_sentences: bool, params: Dict[str, object]):
    # отделяем speed из kwargs, потому что у tts_to_file speed — отдельный аргумент
    speed = float(params.get("speed", 1.0))

    # kwargs для семплинга (попадут в XTTS, если поддерживается)
    kwargs = dict(params)
    kwargs.pop("speed", None)

    # emotion — отдельный аргумент (может игнорироваться моделью, но хотя бы не ломает вызов)
    return tts.tts(
        text=text,
        speaker_wav=speaker_wav,
        language=language,
        emotion=emotion,
        speed=speed,
        split_sentences=split_sentences,
        **kwargs,
    )


def main() -> None:
    import torch
    import soundfile as sf

    args = parse_args()

    repo_root = Path(__file__).resolve().parents[1]

    speaker_wav = Path(args.speaker_wav)
    if not speaker_wav.is_absolute():
        speaker_wav = (repo_root / speaker_wav).resolve()

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (repo_root / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = choose_device(args, torch)

    print(f"torch {torch.__version__} cuda? {torch.cuda.is_available()} -> device={device}")
    print(f"model={args.model}")
    print(f"speaker_wav={speaker_wav}")
    print(f"out={out_path}")

    safe_globals_patch()

    from TTS.api import TTS

    tts = TTS(args.model).to(device)

    split_sentences = True
    if args.no_split_sentences:
        split_sentences = False
    elif args.split_sentences:
        split_sentences = True

    base_params: Dict[str, object] = dict(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        length_penalty=args.length_penalty,
        speed=args.speed,
    )

    profiles = mood_profiles(base_params, max_expr=args.max_expr)

    segments = parse_tagged_text(args.text)
    print("[info] segments:", [m for (m, _) in segments])

    all_audio = []
    out_sr = None

    for i, (mood, body) in enumerate(segments, start=1):
        params = profiles.get(mood.upper(), profiles["ОБЫЧНО"])
        print(f"[seg {i}] mood={mood} params={{"
              f"temp={params.get('temperature')}, top_p={params.get('top_p')}, top_k={params.get('top_k')}, "
              f"rep={params.get('repetition_penalty')}, speed={params.get('speed')}}}")

        wav = synth_segment(
            tts=tts,
            text=body,
            speaker_wav=str(speaker_wav),
            language=args.language,
            emotion=args.emotion,  # можешь привязать emotion к mood, если захочешь
            split_sentences=split_sentences,
            params=params,
        )

        # wav может быть list[float] или np.ndarray
        import numpy as np
        wav = np.asarray(wav, dtype=np.float32)

        # У TTS обычно sample rate = 24000 для XTTS (но лучше читать из synthesizer, если доступно)
        sr = getattr(getattr(tts, "synthesizer", None), "output_sample_rate", None)
        if sr is None:
            sr = 24000

        if out_sr is None:
            out_sr = sr
        elif sr != out_sr:
            # крайне редкий кейс; на всякий
            raise RuntimeError(f"Разные sample rate между сегментами: {out_sr} vs {sr}")

        # микропауза между сегментами для “театральности”
        pause = int(out_sr * 0.18)
        all_audio.append(wav)
        all_audio.append(np.zeros((pause,), dtype=np.float32))

    if not all_audio:
        raise RuntimeError("Нечего синтезировать: текст пустой?")

    import numpy as np
    final = np.concatenate(all_audio, axis=0)
    sf.write(str(out_path), final, out_sr)
    print("[ok] done:", out_path)


if __name__ == "__main__":
    main()
