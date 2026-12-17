#!/usr/bin/env python3
"""
Build a fixed stratified IndicVoices dev split from the full test JSONL.

Stratification keys:
- duration bucket
- reference word-count bucket

Usage:
    python scripts/build_iv_dev_split.py \
      --input data/benchmarks/indicvoices_hindi/test.jsonl \
      --output data/benchmarks/indicvoices_hindi/dev_960.jsonl \
      --size 960 \
      --seed 42 \
      --stats data/benchmarks/indicvoices_hindi/dev_960.stats.json
"""

import argparse
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

try:
    import soundfile as sf
except ImportError:  # pragma: no cover - optional dependency
    sf = None

ASR_PREFIX_RE = re.compile(r"^language\s+\w+<asr_text>")
_DURATION_BUCKETS = [
    (0.0, 2.0, "0-2s"),
    (2.0, 4.0, "2-4s"),
    (4.0, 6.0, "4-6s"),
    (6.0, 8.0, "6-8s"),
    (8.0, 10.0, "8-10s"),
    (10.0, 15.0, "10-15s"),
    (15.0, 30.0, "15-30s"),
]


def read_jsonl(path: str) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: str, rows: List[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def strip_prefix(text: str) -> str:
    m = ASR_PREFIX_RE.match(text or "")
    return text[m.end() :] if m else (text or "")


def get_duration_seconds(entry: dict) -> float:
    raw = entry.get("duration")
    try:
        if raw is not None:
            val = float(raw)
            if val > 0:
                return val
    except Exception:
        pass

    if sf is None:
        return 0.0

    audio = entry.get("audio", "")
    try:
        return float(sf.info(audio).duration)
    except Exception:
        return 0.0


def get_duration_bucket(duration_s: float) -> str:
    for low, high, label in _DURATION_BUCKETS:
        if low <= duration_s < high:
            return label
    return "30s+"


def get_word_bucket(word_count: int) -> str:
    if word_count <= 1:
        return "1"
    if word_count == 2:
        return "2"
    if word_count == 3:
        return "3"
    if word_count <= 5:
        return "4-5"
    if word_count <= 10:
        return "6-10"
    if word_count <= 20:
        return "11-20"
    return "21+"


def allocate_group_targets(group_sizes: Dict[Tuple[str, str], int], total_target: int) -> Dict[Tuple[str, str], int]:
    total_available = sum(group_sizes.values())
    if total_target > total_available:
        total_target = total_available

    allocations: Dict[Tuple[str, str], int] = {}
    fractions: List[Tuple[float, Tuple[str, str]]] = []

    for key, size in group_sizes.items():
        exact = (size / total_available) * total_target
        base = min(size, int(math.floor(exact)))
        allocations[key] = base
        fractions.append((exact - base, key))

    assigned = sum(allocations.values())
    remaining = total_target - assigned
    fractions.sort(reverse=True, key=lambda x: x[0])

    i = 0
    while remaining > 0 and i < len(fractions):
        _, key = fractions[i]
        if allocations[key] < group_sizes[key]:
            allocations[key] += 1
            remaining -= 1
        i += 1
        if i == len(fractions) and remaining > 0:
            i = 0
            if all(allocations[k] >= group_sizes[k] for _, k in fractions):
                break

    return allocations


def summarize(rows: List[dict]) -> Dict:
    by_duration = defaultdict(int)
    by_words = defaultdict(int)
    by_joint = defaultdict(int)

    for row in rows:
        d = row.get("_duration_bucket", "unknown")
        w = row.get("_word_bucket", "unknown")
        by_duration[d] += 1
        by_words[w] += 1
        by_joint[f"{d}|{w}"] += 1

    return {
        "count": len(rows),
        "duration_buckets": dict(sorted(by_duration.items())),
        "word_buckets": dict(sorted(by_words.items())),
        "joint_buckets": dict(sorted(by_joint.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stratified IndicVoices dev split")
    parser.add_argument("--input", required=True, help="Input JSONL (full test set)")
    parser.add_argument("--output", required=True, help="Output JSONL path for dev split")
    parser.add_argument("--size", type=int, default=960, help="Target dev size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--stats", default="", help="Optional stats JSON output path")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = list(read_jsonl(args.input))
    if not rows:
        raise SystemExit(f"No rows found in {args.input}")

    groups: Dict[Tuple[str, str], List[dict]] = defaultdict(list)

    for row in rows:
        text = strip_prefix(row.get("text", ""))
        word_count = len(text.split())
        duration_s = get_duration_seconds(row)
        d_bucket = get_duration_bucket(duration_s)
        w_bucket = get_word_bucket(word_count)

        row_copy = dict(row)
        row_copy["_duration_seconds"] = duration_s
        row_copy["_duration_bucket"] = d_bucket
        row_copy["_word_bucket"] = w_bucket
        groups[(d_bucket, w_bucket)].append(row_copy)

    for bucket_rows in groups.values():
        rng.shuffle(bucket_rows)

    group_sizes = {k: len(v) for k, v in groups.items()}
    alloc = allocate_group_targets(group_sizes, args.size)

    selected: List[dict] = []
    for key, n in alloc.items():
        selected.extend(groups[key][:n])

    rng.shuffle(selected)

    cleaned = []
    for row in selected:
        row_out = dict(row)
        row_out.pop("_duration_bucket", None)
        row_out.pop("_word_bucket", None)
        if "duration" not in row_out or not row_out["duration"]:
            row_out["duration"] = row.get("_duration_seconds", 0.0)
        row_out.pop("_duration_seconds", None)
        cleaned.append(row_out)

    write_jsonl(args.output, cleaned)

    if args.stats:
        stats_path = Path(args.stats)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats = {
            "seed": args.seed,
            "requested_size": args.size,
            "actual_size": len(cleaned),
            "input_summary": summarize([r for bucket in groups.values() for r in bucket]),
            "output_summary": summarize(selected),
        }
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(cleaned)} rows to {args.output}")
    if args.stats:
        print(f"Wrote stats to {args.stats}")


if __name__ == "__main__":
    main()
