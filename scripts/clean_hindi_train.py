#!/usr/bin/env python3
"""
Clean and optionally augment Hindi ASR training manifests.

This script:
- Normalizes text (optional)
- Filters noisy/non-Hindi samples
- Filters by duration
- Optionally adds prompt
- Optionally adds simple augmentation metadata (speed, gain)

Output format is Qwen3-ASR JSONL with fields:
  audio, text, optional prompt, optional augment
"""

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Tuple


def read_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: str, rows: Iterable[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_duration_seconds(path: str) -> Optional[float]:
    if not path or not os.path.isfile(path):
        return None
    try:
        import soundfile as sf  # type: ignore

        info = sf.info(path)
        if info.samplerate and info.frames:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        pass
    try:
        import librosa  # type: ignore

        return float(librosa.get_duration(filename=path))
    except Exception:
        return None


DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
UNINTELLIGIBLE_RE = re.compile(r"^\s*<?\s*unintelligible\s*>?\s*$", re.IGNORECASE)
ASR_PREFIX_RE = re.compile(r"^language\s+\w+<asr_text>")


def extract_transcript(text: str) -> str:
    """Strip 'language XYZ<asr_text>' prefix, return transcript only."""
    m = ASR_PREFIX_RE.match(text)
    return text[m.end():] if m else text


def devanagari_ratio(text: str) -> float:
    if not text:
        return 0.0
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    dev = sum(1 for c in letters if DEVANAGARI_RE.match(c))
    return dev / max(1, len(letters))


@dataclass
class Stats:
    total: int = 0
    kept: int = 0
    missing_audio: int = 0
    too_short: int = 0
    too_long: int = 0
    text_too_short: int = 0
    non_hindi: int = 0
    unintelligible: int = 0
    empty_text: int = 0


def parse_floats(raw: str) -> List[float]:
    if not raw:
        return []
    return [float(x) for x in raw.split(",") if x.strip()]


def normalize_text(text: str, remove_numbers: bool) -> str:
    from hindi_normalizer import get_normalizer

    normalizer = get_normalizer(remove_numbers=remove_numbers)
    return normalizer(text)


def build_augments(speed_factors: List[float], gain_db_values: List[float]) -> List[Dict[str, float]]:
    augments = []
    for s in speed_factors or [1.0]:
        for g in gain_db_values or [0.0]:
            if abs(s - 1.0) < 1e-6 and abs(g) < 1e-6:
                continue
            augments.append({"speed": s, "gain_db": g})
    return augments


def maybe_add_prompt(row: Dict, prompt: Optional[str]) -> None:
    if prompt:
        row["prompt"] = prompt


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Hindi ASR training JSONL")
    parser.add_argument("--input", required=True, help="Input JSONL path")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--stats", default="", help="Stats JSON path")

    parser.add_argument("--min_duration", type=float, default=0.5)
    parser.add_argument("--max_duration", type=float, default=20.0)
    parser.add_argument("--min_text_len", type=int, default=5)
    parser.add_argument("--min_devanagari_ratio", type=float, default=0.6)
    parser.add_argument("--drop_unintelligible", type=int, default=1)
    parser.add_argument("--normalize_text", type=int, default=1)
    parser.add_argument("--remove_numbers", type=int, default=0)
    parser.add_argument("--add_prompt", type=str, default="")

    parser.add_argument("--augment_speed", type=str, default="",
                        help="Comma-separated speed factors e.g. 0.9,1.0,1.1")
    parser.add_argument("--augment_gain_db", type=str, default="",
                        help="Comma-separated gain dB values e.g. -3,0,3")

    args = parser.parse_args()

    stats = Stats()
    speed_factors = parse_floats(args.augment_speed)
    gain_db_values = parse_floats(args.augment_gain_db)
    augments = build_augments(speed_factors, gain_db_values)

    cleaned_rows: List[Dict] = []
    for row in read_jsonl(args.input):
        stats.total += 1

        audio = row.get("audio")
        if not audio or not os.path.isfile(audio):
            stats.missing_audio += 1
            continue

        text = row.get("text", "")
        if not text or not text.strip():
            stats.empty_text += 1
            continue

        if args.drop_unintelligible == 1 and UNINTELLIGIBLE_RE.match(text.strip()):
            stats.unintelligible += 1
            continue

        raw_text = text.strip()
        transcript = extract_transcript(raw_text)

        if args.normalize_text == 1:
            norm_transcript = normalize_text(transcript, remove_numbers=(args.remove_numbers == 1))
        else:
            norm_transcript = transcript

        if not norm_transcript:
            stats.empty_text += 1
            continue

        if len(norm_transcript) < args.min_text_len:
            stats.text_too_short += 1
            continue

        ratio = devanagari_ratio(norm_transcript)
        if ratio < args.min_devanagari_ratio:
            stats.non_hindi += 1
            continue

        # Reconstruct output text: preserve prefix, use normalized transcript
        prefix_match = ASR_PREFIX_RE.match(raw_text)
        if prefix_match and args.normalize_text == 1:
            text = raw_text[:prefix_match.end()] + norm_transcript
        elif args.normalize_text == 1:
            text = norm_transcript
        else:
            text = raw_text

        duration = row.get("duration")
        if duration is None:
            duration = load_duration_seconds(audio)
        if duration is None:
            stats.missing_audio += 1
            continue

        if duration < args.min_duration:
            stats.too_short += 1
            continue
        if duration > args.max_duration:
            stats.too_long += 1
            continue

        base = dict(row)
        base["text"] = text
        maybe_add_prompt(base, args.add_prompt)
        stats.kept += 1
        cleaned_rows.append(base)

        if augments:
            for aug in augments:
                aug_row = dict(base)
                aug_row["augment"] = aug
                if "id" in aug_row and aug_row["id"]:
                    aug_row["id"] = f"{aug_row['id']}_sp{aug['speed']}_g{aug['gain_db']}"
                cleaned_rows.append(aug_row)

    write_jsonl(args.output, cleaned_rows)

    if args.stats:
        with open(args.stats, "w", encoding="utf-8") as f:
            json.dump(asdict(stats), f, ensure_ascii=False, indent=2)

    print(f"[clean] total={stats.total} kept={stats.kept} output={args.output}")
    if args.stats:
        print(f"[clean] stats={args.stats}")


if __name__ == "__main__":
    main()
