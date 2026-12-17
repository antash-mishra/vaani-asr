#!/usr/bin/env python3
"""
Prepare a balanced training set for short-utterance voice bot performance.

This script:
1. Loads existing train.jsonl (e.g. hindi_5hr with 2,215 samples, ~86 short)
2. Builds dedup sets from training + test text to prevent data leakage
3. Streams IndicVoices Hindi to harvest short utterances (0.5-4.0s, 1-5 words)
4. Computes upsample factor to reach target short utterance percentage
5. Creates augmented copies of short utterances
6. Writes balanced train.jsonl + statistics.json

Usage:
    python scripts/prepare_balanced_train.py \
        --base_train data/hindi_5hr/train.jsonl \
        --test_manifest data/benchmarks/indicvoices_hindi/test.jsonl \
        --output_dir data/hindi_5hr_balanced \
        --target_short_pct 0.18 \
        --max_harvest 500 \
        --max_words 5
"""

import argparse
import json
import logging
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import librosa
import numpy as np
import soundfile as sf
from datasets import load_dataset
from tqdm import tqdm

# Add scripts/ to path so we can import hindi_normalizer
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hindi_normalizer import get_normalizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
ASR_PREFIX_RE = re.compile(r"^language\s+\w+<asr_text>")

# Augmentation presets (consumed by qwen3_asr_sft.py)
AUGMENT_PRESETS = [
    {"speed": 0.9},
    {"speed": 1.1},
    {"gain_db": 3},
    {"gain_db": -3},
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_transcript(text: str) -> str:
    """Strip 'language XYZ<asr_text>' prefix, return transcript only."""
    m = ASR_PREFIX_RE.match(text)
    return text[m.end() :] if m else text


def devanagari_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    dev = sum(1 for c in letters if DEVANAGARI_RE.match(c))
    return dev / len(letters)


def word_count(text: str) -> int:
    return len(text.split())


def get_text_from_sample(sample: Dict[str, Any]) -> Optional[str]:
    """Extract best available text from an IndicVoices sample."""
    text = sample.get("normalized") or sample.get("text") or sample.get("verbatim")
    if text:
        return text.strip()
    return None


def resample_audio(audio_array: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    if orig_sr == target_sr:
        return audio_array
    return librosa.resample(audio_array, orig_sr=orig_sr, target_sr=target_sr)


# ---------------------------------------------------------------------------
# Step 1: Load base training data
# ---------------------------------------------------------------------------

def load_base_train(
    path: str, normalizer, max_words: int, test_texts: Optional[Set[str]] = None
) -> Tuple[List[Dict], List[Dict], Set[str]]:
    """
    Load base training manifest, filtering out any test-set leaks.

    Returns:
        (short_entries, non_short_entries, normalized_text_set)
    """
    short, non_short = [], []
    text_set: Set[str] = set()
    leaked = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            transcript = extract_transcript(entry.get("text", ""))
            norm = normalizer(transcript)

            # Skip entries that match test texts (prevent leakage)
            if test_texts and norm in test_texts:
                leaked += 1
                continue

            text_set.add(norm)

            if word_count(norm) <= max_words:
                short.append(entry)
            else:
                non_short.append(entry)

    if leaked:
        logger.warning(f"Filtered {leaked} base train entries that overlap with test set")
    logger.info(f"Base train: {len(short)} short, {len(non_short)} non-short, total={len(short)+len(non_short)}")
    return short, non_short, text_set


# ---------------------------------------------------------------------------
# Step 2: Build dedup set from test manifest
# ---------------------------------------------------------------------------

def load_test_texts(path: str, normalizer) -> Set[str]:
    """Load normalized test texts for leakage prevention."""
    texts: Set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            raw = entry.get("text", "")
            transcript = extract_transcript(raw)
            norm = normalizer(transcript)
            if norm:
                texts.add(norm)
    logger.info(f"Test dedup set: {len(texts)} unique normalized texts")
    return texts


# ---------------------------------------------------------------------------
# Step 3: Harvest short utterances from IndicVoices
# ---------------------------------------------------------------------------

def harvest_short_utterances(
    dedup_set: Set[str],
    normalizer,
    output_audio_dir: Path,
    max_harvest: int = 500,
    max_words: int = 5,
    min_duration: float = 0.5,
    max_duration: float = 4.0,
    min_devanagari: float = 0.6,
    max_per_speaker: int = 10,
    start_index: int = 0,
) -> Tuple[List[Dict], Dict[str, Any]]:
    """
    Stream IndicVoices Hindi and harvest short utterances.

    Returns:
        (harvested_entries, harvest_stats)
    """
    output_audio_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading IndicVoices Hindi (streaming)...")
    dataset = load_dataset("ai4bharat/IndicVoices", "hindi", split="train", streaming=True)
    # Note: audio is already decoded in the 'audio_filepath' column (dict with array/sampling_rate)

    harvested: List[Dict] = []
    speaker_counts: Dict[str, int] = defaultdict(int)
    stats = {
        "iterated": 0,
        "skipped_no_text": 0,
        "skipped_duration": 0,
        "skipped_word_count": 0,
        "skipped_devanagari": 0,
        "skipped_dedup": 0,
        "skipped_speaker_limit": 0,
        "skipped_audio_error": 0,
        "harvested": 0,
    }

    with tqdm(total=max_harvest, desc="Harvesting short utterances") as pbar:
        for sample in iter(dataset):
            stats["iterated"] += 1

            # Text check
            text = get_text_from_sample(sample)
            if not text:
                stats["skipped_no_text"] += 1
                continue

            # Duration check
            duration = sample.get("duration", 0)
            if duration < min_duration or duration > max_duration:
                stats["skipped_duration"] += 1
                continue

            # Normalize and word count check
            norm_text = normalizer(text)
            if not norm_text:
                stats["skipped_no_text"] += 1
                continue

            wc = word_count(norm_text)
            if wc < 1 or wc > max_words:
                stats["skipped_word_count"] += 1
                continue

            # Devanagari ratio
            if devanagari_ratio(norm_text) < min_devanagari:
                stats["skipped_devanagari"] += 1
                continue

            # Dedup (against train + test)
            if norm_text in dedup_set:
                stats["skipped_dedup"] += 1
                continue

            # Speaker limit
            speaker_id = sample.get("speaker_id", "unknown")
            if speaker_counts[speaker_id] >= max_per_speaker:
                stats["skipped_speaker_limit"] += 1
                continue

            # Process audio — IndicVoices stores decoded audio in 'audio_filepath'
            try:
                audio_data = sample.get("audio_filepath")
                if audio_data is None or not isinstance(audio_data, dict):
                    stats["skipped_audio_error"] += 1
                    continue

                audio_array = np.array(audio_data["array"])
                sampling_rate = audio_data["sampling_rate"]

                # Ensure mono float32
                if len(audio_array.shape) > 1:
                    audio_array = audio_array.mean(axis=1)
                if audio_array.dtype != np.float32:
                    audio_array = audio_array.astype(np.float32)

                # Resample to 16kHz
                if sampling_rate != 16000:
                    audio_array = resample_audio(audio_array, sampling_rate, 16000)

                # Save
                idx = start_index + len(harvested)
                audio_filename = f"short_{idx:06d}.wav"
                audio_path = output_audio_dir / audio_filename
                sf.write(str(audio_path), audio_array, 16000)

            except Exception as e:
                logger.debug(f"Audio error: {e}")
                stats["skipped_audio_error"] += 1
                continue

            # Create entry
            entry = {
                "audio": str(audio_path.absolute()),
                "text": f"language Hindi<asr_text>{text}",
            }
            harvested.append(entry)
            dedup_set.add(norm_text)  # prevent harvesting duplicates
            speaker_counts[speaker_id] += 1
            stats["harvested"] += 1
            pbar.update(1)

            if len(harvested) >= max_harvest:
                logger.info(f"Reached harvest target ({max_harvest}) after {stats['iterated']} iterations")
                break

    logger.info(f"Harvest stats: {json.dumps(stats, indent=2)}")
    return harvested, stats


# ---------------------------------------------------------------------------
# Step 4-5: Upsample short utterances with augmentation
# ---------------------------------------------------------------------------

def upsample_short(
    short_entries: List[Dict],
    non_short_count: int,
    target_short_pct: float,
) -> List[Dict]:
    """
    Upsample short utterance entries to reach target percentage.

    Creates augmented copies using AUGMENT_PRESETS metadata.
    The training script applies the actual audio transformations at load time.

    Returns:
        List of all short entries (original + augmented copies).
    """
    n_short = len(short_entries)
    if n_short == 0:
        logger.warning("No short utterances to upsample!")
        return []

    # target_short_pct = n_short_final / (n_short_final + non_short_count)
    # n_short_final = target_short_pct * non_short_count / (1 - target_short_pct)
    target_short_total = target_short_pct * non_short_count / (1.0 - target_short_pct)
    target_short_total = int(math.ceil(target_short_total))

    logger.info(
        f"Upsampling: {n_short} unique short -> target {target_short_total} entries "
        f"({target_short_pct*100:.0f}% of {non_short_count + target_short_total} total)"
    )

    # Start with originals
    result = list(short_entries)

    # How many augmented copies do we need?
    needed = target_short_total - n_short
    if needed <= 0:
        logger.info("Already have enough short entries, no augmentation needed")
        return result

    # Cycle through entries and augment presets
    aug_idx = 0
    entry_idx = 0
    while len(result) < target_short_total:
        base = short_entries[entry_idx % n_short]
        preset = AUGMENT_PRESETS[aug_idx % len(AUGMENT_PRESETS)]

        aug_entry = dict(base)
        aug_entry["augment"] = dict(preset)
        result.append(aug_entry)

        entry_idx += 1
        if entry_idx % n_short == 0:
            aug_idx += 1  # move to next preset after cycling all entries

    logger.info(f"Upsampled: {n_short} unique -> {len(result)} entries ({len(result) - n_short} augmented)")
    return result


# ---------------------------------------------------------------------------
# Step 6: Write output
# ---------------------------------------------------------------------------

def write_output(
    short_upsampled: List[Dict],
    non_short_entries: List[Dict],
    output_dir: Path,
    harvest_stats: Dict[str, Any],
    n_short_unique: int,
    n_short_base: int,
    n_harvested: int,
) -> None:
    """Write final train.jsonl and statistics.json."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Combine and shuffle deterministically
    all_entries = short_upsampled + non_short_entries
    rng = np.random.RandomState(42)
    indices = rng.permutation(len(all_entries))
    all_entries = [all_entries[i] for i in indices]

    # Write manifest
    manifest_path = output_dir / "train.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for entry in all_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    total = len(all_entries)
    n_short_final = len(short_upsampled)
    n_non_short = len(non_short_entries)

    stats = {
        "total_entries": total,
        "short_entries": n_short_final,
        "non_short_entries": n_non_short,
        "short_pct": round(n_short_final / total * 100, 2) if total else 0,
        "short_unique": n_short_unique,
        "short_from_base": n_short_base,
        "short_harvested": n_harvested,
        "short_augmented": n_short_final - n_short_unique,
        "harvest_stats": harvest_stats,
    }

    stats_path = output_dir / "statistics.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    logger.info(f"\nOutput written to {output_dir}")
    logger.info(f"  Manifest: {manifest_path} ({total} entries)")
    logger.info(f"  Statistics: {stats_path}")
    logger.info(f"\n{'='*50}")
    logger.info(f"  Short unique:       {n_short_unique} ({n_short_base} base + {n_harvested} harvested)")
    logger.info(f"  Short entries:      {n_short_final} (incl {n_short_final - n_short_unique} augmented)")
    logger.info(f"  Non-short entries:  {n_non_short}")
    logger.info(f"  Total:              {total}")
    logger.info(f"  Short %:            {stats['short_pct']}%")
    logger.info(f"{'='*50}")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_output(output_dir: Path, test_texts: Set[str], normalizer) -> bool:
    """Validate the output manifest: check audio exists, no test leakage."""
    manifest_path = output_dir / "train.jsonl"
    errors = []
    leaks = 0
    total = 0

    with open(manifest_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            entry = json.loads(line.strip())
            total += 1

            # Check audio exists
            audio_path = entry.get("audio", "")
            if not os.path.isfile(audio_path):
                errors.append(f"Line {i}: audio not found: {audio_path}")

            # Check leakage
            transcript = extract_transcript(entry.get("text", ""))
            norm = normalizer(transcript)
            if norm in test_texts:
                leaks += 1

    if errors:
        for e in errors[:10]:
            logger.error(e)
        if len(errors) > 10:
            logger.error(f"... and {len(errors) - 10} more errors")

    logger.info(f"Validation: {total} entries, {len(errors)} missing audio, {leaks} test leaks")

    if leaks > 0:
        logger.error(f"DATA LEAKAGE DETECTED: {leaks} training texts match test set!")
        return False
    if errors:
        logger.error(f"{len(errors)} audio files missing!")
        return False

    logger.info("Validation PASSED: zero leaks, all audio files present")
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Prepare balanced training set with more short utterances"
    )
    parser.add_argument("--base_train", type=str, default="data/hindi_5hr/train.jsonl",
                        help="Path to base training JSONL")
    parser.add_argument("--test_manifest", type=str, default="data/benchmarks/indicvoices_hindi/test.jsonl",
                        help="Path to test JSONL (for leakage prevention)")
    parser.add_argument("--output_dir", type=str, default="data/hindi_5hr_balanced",
                        help="Output directory")
    parser.add_argument("--target_short_pct", type=float, default=0.18,
                        help="Target percentage of short utterances (0-1)")
    parser.add_argument("--max_harvest", type=int, default=500,
                        help="Maximum new short utterances to harvest from IndicVoices")
    parser.add_argument("--max_words", type=int, default=5,
                        help="Max word count to classify as 'short'")
    parser.add_argument("--min_duration", type=float, default=0.5,
                        help="Min audio duration for harvested utterances")
    parser.add_argument("--max_duration", type=float, default=4.0,
                        help="Max audio duration for harvested utterances")
    parser.add_argument("--min_devanagari", type=float, default=0.6,
                        help="Min Devanagari character ratio")
    parser.add_argument("--max_per_speaker", type=int, default=10,
                        help="Max harvested utterances per speaker")
    parser.add_argument("--skip_harvest", action="store_true",
                        help="Skip harvesting, only use existing base short utterances")

    args = parser.parse_args()

    normalizer = get_normalizer()
    output_dir = Path(args.output_dir)

    # Step 1: Load test texts first (needed to filter base train leaks)
    logger.info(f"Loading test texts from {args.test_manifest}")
    test_texts = load_test_texts(args.test_manifest, normalizer)

    # Step 2: Load base training data, filtering out test leaks
    logger.info(f"Loading base training data from {args.base_train}")
    short_base, non_short, train_texts = load_base_train(
        args.base_train, normalizer, args.max_words, test_texts=test_texts
    )

    # Combined dedup set
    dedup_set = train_texts | test_texts
    logger.info(f"Combined dedup set: {len(dedup_set)} unique normalized texts")

    # Step 3: Harvest short utterances
    harvested = []
    harvest_stats: Dict[str, Any] = {}
    if not args.skip_harvest:
        audio_dir = output_dir / "audio"
        harvested, harvest_stats = harvest_short_utterances(
            dedup_set=dedup_set,
            normalizer=normalizer,
            output_audio_dir=audio_dir,
            max_harvest=args.max_harvest,
            max_words=args.max_words,
            min_duration=args.min_duration,
            max_duration=args.max_duration,
            min_devanagari=args.min_devanagari,
            max_per_speaker=args.max_per_speaker,
        )
    else:
        logger.info("Skipping harvest (--skip_harvest)")

    # Combine all short utterances
    all_short_unique = short_base + harvested
    n_short_unique = len(all_short_unique)
    logger.info(f"Total unique short utterances: {n_short_unique} ({len(short_base)} base + {len(harvested)} harvested)")

    # Step 4-5: Upsample short utterances
    short_upsampled = upsample_short(
        all_short_unique,
        non_short_count=len(non_short),
        target_short_pct=args.target_short_pct,
    )

    # Step 6: Write output
    write_output(
        short_upsampled=short_upsampled,
        non_short_entries=non_short,
        output_dir=output_dir,
        harvest_stats=harvest_stats,
        n_short_unique=n_short_unique,
        n_short_base=len(short_base),
        n_harvested=len(harvested),
    )

    # Validation
    logger.info("\nRunning validation...")
    valid = validate_output(output_dir, test_texts, normalizer)
    if not valid:
        logger.error("Validation FAILED — check output carefully before training")
        sys.exit(1)

    logger.info("\nDone! Balanced training set ready.")


if __name__ == "__main__":
    main()
