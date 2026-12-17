#!/usr/bin/env python3
"""
Prepare FLEURS Hindi test set for ASR benchmarking.

This script:
1. Downloads FLEURS Hindi (google/fleurs, hi_in config)
2. Resamples audio to 16kHz mono
3. Exports to JSONL format for benchmark evaluation

Usage:
    python scripts/prepare_fleurs_hindi.py --output_dir data/benchmarks/fleurs_hindi
"""

import argparse
import json
import logging
import os
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from datasets import load_dataset
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


TARGET_SAMPLE_RATE = 16000


def resample_audio(audio_array: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Resample audio to target sample rate."""
    if orig_sr == target_sr:
        return audio_array
    return librosa.resample(audio_array, orig_sr=orig_sr, target_sr=target_sr)


def prepare_fleurs_hindi(output_dir: Path, split: str = "test"):
    """
    Download and prepare FLEURS Hindi dataset.

    Args:
        output_dir: Directory to save processed data
        split: Dataset split to use (test, validation, train)
    """
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading FLEURS Hindi dataset (split={split})")
    # trust_remote_code=True to auto-accept the dataset loading script
    dataset = load_dataset("google/fleurs", "hi_in", split=split, trust_remote_code=True)

    logger.info(f"Found {len(dataset)} samples in {split} split")

    manifest_entries = []
    total_duration = 0.0

    for idx, sample in enumerate(tqdm(dataset, desc="Processing audio")):
        try:
            # Get audio data
            audio_data = sample["audio"]
            audio_array = np.array(audio_data["array"], dtype=np.float32)
            sampling_rate = audio_data["sampling_rate"]

            # Get transcription
            transcription = sample["transcription"].strip()
            if not transcription:
                logger.warning(f"Sample {idx} has empty transcription, skipping")
                continue

            # Ensure mono
            if len(audio_array.shape) > 1:
                audio_array = audio_array.mean(axis=0)

            # Resample to 16kHz
            if sampling_rate != TARGET_SAMPLE_RATE:
                audio_array = resample_audio(audio_array, sampling_rate, TARGET_SAMPLE_RATE)

            # Calculate duration
            duration = len(audio_array) / TARGET_SAMPLE_RATE
            total_duration += duration

            # Save audio file
            audio_filename = f"fleurs_hindi_{idx:05d}.wav"
            audio_path = audio_dir / audio_filename
            sf.write(str(audio_path), audio_array, TARGET_SAMPLE_RATE)

            # Create manifest entry
            manifest_entries.append({
                "id": sample.get("id", idx),
                "audio": str(audio_path.absolute()),
                "text": transcription,
                "duration": duration,
            })

        except Exception as e:
            logger.error(f"Error processing sample {idx}: {e}")
            continue

    # Write manifest
    manifest_path = output_dir / f"{split}.jsonl"
    with open(manifest_path, 'w', encoding='utf-8') as f:
        for entry in manifest_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    # Write statistics
    stats = {
        "split": split,
        "total_samples": len(manifest_entries),
        "total_duration_seconds": total_duration,
        "total_duration_hours": total_duration / 3600,
        "avg_duration_seconds": total_duration / len(manifest_entries) if manifest_entries else 0,
    }

    stats_path = output_dir / f"{split}_stats.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    logger.info("=" * 60)
    logger.info("FLEURS HINDI PREPARATION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"  Split: {split}")
    logger.info(f"  Samples: {stats['total_samples']}")
    logger.info(f"  Duration: {stats['total_duration_hours']:.2f} hours")
    logger.info(f"  Avg duration: {stats['avg_duration_seconds']:.2f} seconds")
    logger.info(f"  Manifest: {manifest_path}")
    logger.info(f"  Audio dir: {audio_dir}")

    return manifest_path


def main():
    parser = argparse.ArgumentParser(
        description="Prepare FLEURS Hindi test set for ASR benchmarking"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/benchmarks/fleurs_hindi",
        help="Output directory for processed data"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "validation", "train"],
        help="Dataset split to prepare"
    )

    args = parser.parse_args()
    output_dir = Path(args.output_dir)

    prepare_fleurs_hindi(output_dir, split=args.split)


if __name__ == "__main__":
    main()
