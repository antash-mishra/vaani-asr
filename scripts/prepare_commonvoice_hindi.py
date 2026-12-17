#!/usr/bin/env python3
"""
Prepare IndicVoices Hindi validation set for ASR benchmarking.

This script:
1. Downloads IndicVoices Hindi (ai4bharat/IndicVoices, hindi config)
2. Uses the validation split for benchmarking
3. Resamples audio to 16kHz mono
4. Exports to JSONL format for benchmark evaluation

Note: Originally planned for Common Voice, but Mozilla removed data from HuggingFace.
Using IndicVoices as alternative - it provides conversational Hindi speech data.

Usage:
    python scripts/prepare_commonvoice_hindi.py --output_dir data/benchmarks/indicvoices_hindi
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


def get_text(sample) -> str:
    """
    Extract best available text from sample.
    Priority: normalized > text > verbatim
    """
    text = sample.get('normalized') or sample.get('text') or sample.get('verbatim')
    if text:
        return text.strip()
    return ""


def prepare_indicvoices_hindi(output_dir: Path, split: str = "valid", max_samples: int = None):
    """
    Download and prepare IndicVoices Hindi dataset for benchmarking.

    Args:
        output_dir: Directory to save processed data
        split: Dataset split to use (valid, train)
        max_samples: Maximum number of samples to process (None = all)
    """
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading IndicVoices Hindi dataset (split={split})")

    try:
        # Load with streaming for memory efficiency
        # Note: IndicVoices provides audio in 'audio_filepath' field (already decoded)
        dataset = load_dataset(
            "ai4bharat/IndicVoices",
            "hindi",
            split=split,
            streaming=True,
            trust_remote_code=True
        )
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        logger.info("You may need to authenticate with HuggingFace: huggingface-cli login")
        raise

    manifest_entries = []
    total_duration = 0.0
    skipped_empty = 0
    skipped_error = 0

    # Process samples
    desc = f"Processing audio (max={max_samples})" if max_samples else "Processing audio"

    for idx, sample in enumerate(tqdm(dataset, desc=desc)):
        if max_samples and idx >= max_samples:
            logger.info(f"Reached max_samples limit: {max_samples}")
            break

        try:
            # Get audio data - IndicVoices uses 'audio_filepath' field
            audio_data = sample.get('audio_filepath') or sample.get('audio')
            if audio_data is None:
                skipped_error += 1
                continue

            # Handle different audio data formats
            if isinstance(audio_data, dict):
                audio_array = np.array(audio_data['array'], dtype=np.float32)
                sampling_rate = audio_data['sampling_rate']
            elif hasattr(audio_data, 'get_all_samples'):
                # torchcodec AudioDecoder object
                audio_samples = audio_data.get_all_samples()
                audio_tensor = audio_samples.data
                sampling_rate = audio_samples.sample_rate
                if hasattr(audio_tensor, 'numpy'):
                    audio_array = audio_tensor.numpy().astype(np.float32)
                else:
                    audio_array = np.array(audio_tensor, dtype=np.float32)
                if len(audio_array.shape) > 1:
                    audio_array = audio_array.squeeze()
            else:
                logger.warning(f"Sample {idx} has unexpected audio format: {type(audio_data)}")
                skipped_error += 1
                continue

            # Get transcription
            transcription = get_text(sample)
            if not transcription:
                skipped_empty += 1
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
            audio_filename = f"iv_hindi_{idx:05d}.wav"
            audio_path = audio_dir / audio_filename
            sf.write(str(audio_path), audio_array, TARGET_SAMPLE_RATE)

            # Create manifest entry (standard benchmark format)
            manifest_entries.append({
                "id": sample.get('audio_id', f"iv_{idx}"),
                "audio": str(audio_path.absolute()),
                "text": transcription,
                "duration": duration,
            })

        except Exception as e:
            logger.error(f"Error processing sample {idx}: {e}")
            skipped_error += 1
            continue

    # Write manifest
    manifest_path = output_dir / "test.jsonl"
    with open(manifest_path, 'w', encoding='utf-8') as f:
        for entry in manifest_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    # Write statistics
    stats = {
        "dataset": "ai4bharat/IndicVoices",
        "language": "hindi",
        "split": split,
        "total_samples": len(manifest_entries),
        "skipped_empty_transcription": skipped_empty,
        "skipped_errors": skipped_error,
        "total_duration_seconds": total_duration,
        "total_duration_hours": total_duration / 3600,
        "avg_duration_seconds": total_duration / len(manifest_entries) if manifest_entries else 0,
    }

    stats_path = output_dir / "test_stats.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    logger.info("=" * 60)
    logger.info("INDICVOICES HINDI BENCHMARK PREPARATION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"  Dataset: ai4bharat/IndicVoices (hindi)")
    logger.info(f"  Split: {split}")
    logger.info(f"  Samples: {stats['total_samples']}")
    logger.info(f"  Skipped (empty): {skipped_empty}")
    logger.info(f"  Skipped (errors): {skipped_error}")
    logger.info(f"  Duration: {stats['total_duration_hours']:.2f} hours")
    logger.info(f"  Avg duration: {stats['avg_duration_seconds']:.2f} seconds")
    logger.info(f"  Manifest: {manifest_path}")
    logger.info(f"  Audio dir: {audio_dir}")

    return manifest_path


def main():
    parser = argparse.ArgumentParser(
        description="Prepare IndicVoices Hindi for ASR benchmarking"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/benchmarks/indicvoices_hindi",
        help="Output directory for processed data"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="valid",
        choices=["valid", "train"],
        help="Dataset split to prepare (valid recommended for benchmarking)"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to process (default: all)"
    )

    args = parser.parse_args()
    output_dir = Path(args.output_dir)

    prepare_indicvoices_hindi(output_dir, split=args.split, max_samples=args.max_samples)


if __name__ == "__main__":
    main()
