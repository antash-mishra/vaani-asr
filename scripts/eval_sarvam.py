#!/usr/bin/env python3
"""
Sarvam AI Saaras Speech-to-Text evaluation script for Hindi ASR benchmarking.

Evaluates Sarvam AI's Saaras model on benchmark datasets
using the same normalization as other models for fair comparison.

Usage:
    python scripts/eval_sarvam.py \
        --eval_file data/benchmarks/fleurs_hindi/test.jsonl \
        --output results/sarvam_fleurs.json

Environment variables required:
    SARVAM_API_KEY: Sarvam AI API subscription key
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import requests
from tqdm import tqdm

# Add scripts directory to path for hindi_normalizer
sys.path.insert(0, str(Path(__file__).parent))
from hindi_normalizer import normalize_hindi, get_normalizer, filter_empty_references

try:
    from jiwer import wer, cer
except ImportError:
    raise SystemExit(
        "Missing dependency: jiwer. Install with `pip install -U jiwer`."
    )

try:
    from evaluate import load as load_metric
    HAS_EVALUATE = True
except ImportError:
    HAS_EVALUATE = False

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Sarvam API configuration
SARVAM_API_URL = "https://api.sarvam.ai/speech-to-text"


def read_jsonl(path: str):
    """Read JSONL file and yield entries."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def count_jsonl(path: str) -> int:
    """Count entries in JSONL file."""
    count = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


class SarvamTranscriber:
    """Wrapper for Sarvam AI Speech-to-Text transcription."""

    def __init__(
        self,
        api_key: str,
        model: str = "saaras:v3",
        language: str = "hi-IN",
        mode: str = "transcribe",
    ):
        self.api_key = api_key
        self.model = model
        self.language = language
        self.mode = mode

        logger.info(f"Sarvam configured: model={model}, language={language}, mode={mode}")

    def transcribe(self, audio_path: str, max_retries: int = 3) -> str:
        """Transcribe a single audio file."""
        headers = {
            "api-subscription-key": self.api_key,
        }

        for attempt in range(max_retries):
            try:
                with open(audio_path, "rb") as audio_file:
                    files = {
                        "file": (Path(audio_path).name, audio_file, "audio/wav"),
                    }
                    data = {
                        "model": self.model,
                        "language_code": self.language,
                    }
                    # Mode is only for saaras:v3
                    if "saaras" in self.model:
                        data["mode"] = self.mode

                    response = requests.post(
                        SARVAM_API_URL,
                        headers=headers,
                        files=files,
                        data=data,
                        timeout=60,
                    )

                if response.status_code == 200:
                    result = response.json()
                    return result.get("transcript", "").strip()
                elif response.status_code == 429:
                    # Rate limited - wait and retry
                    wait_time = 2 ** attempt
                    logger.warning(f"Rate limited, waiting {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                elif response.status_code == 413:
                    # File too large - likely >30s
                    logger.warning(f"Audio file too large for REST API: {audio_path}")
                    return ""
                else:
                    logger.error(f"API error {response.status_code}: {response.text}")
                    if attempt < max_retries - 1:
                        time.sleep(1)
                        continue
                    return ""

            except requests.exceptions.Timeout:
                logger.warning(f"Request timeout for {audio_path}, attempt {attempt + 1}")
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                return ""
            except Exception as e:
                logger.error(f"Error transcribing {audio_path}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                return ""

        return ""


def evaluate_sarvam(
    eval_file: str,
    output_path: Optional[str] = None,
    api_key: Optional[str] = None,
    model: str = "saaras:v3",
    language: str = "hi-IN",
    mode: str = "transcribe",
    limit: int = 0,
) -> Dict:
    """
    Evaluate Sarvam AI Speech-to-Text on benchmark dataset.

    Args:
        eval_file: Path to evaluation JSONL file
        output_path: Path to save results JSON
        api_key: Sarvam API subscription key
        model: Model to use (saaras:v3 or saarika:v2.5)
        language: Language code for transcription (hi-IN for Hindi)
        mode: Transcription mode (transcribe, translate, verbatim, translit, codemix)
        limit: Limit number of samples (0 = all)

    Returns:
        Dictionary with evaluation results
    """
    # Get credentials from environment if not provided
    if api_key is None:
        api_key = os.environ.get("SARVAM_API_KEY")

    if not api_key:
        raise SystemExit(
            "Sarvam API key not provided. "
            "Set SARVAM_API_KEY environment variable "
            "or use --api_key argument."
        )

    logger.info(f"Evaluating Sarvam {model}")

    # Initialize transcriber
    transcriber = SarvamTranscriber(
        api_key=api_key,
        model=model,
        language=language,
        mode=mode,
    )

    # Initialize normalizer
    normalizer = get_normalizer()

    # Count total samples
    total_samples = count_jsonl(eval_file)
    if limit > 0:
        total_samples = min(total_samples, limit)

    logger.info(f"Evaluating on {total_samples} samples from {eval_file}")

    # Storage for results
    refs: List[str] = []
    hyps: List[str] = []
    per_sample_results: List[Dict] = []

    count = 0
    start_time = time.time()
    errors = 0
    skipped = 0

    for entry in tqdm(read_jsonl(eval_file), total=total_samples, desc=f"Evaluating Sarvam {model}"):
        if limit > 0 and count >= limit:
            break

        audio_path = entry.get("audio", "")
        if not audio_path or not os.path.isfile(audio_path):
            logger.warning(f"Audio not found: {audio_path}")
            continue

        ref_text = entry.get("text", "").strip()
        if not ref_text:
            continue

        # Check audio duration (REST API limited to 30s)
        duration = entry.get("duration", 0)
        if duration > 30:
            logger.debug(f"Skipping {audio_path} - duration {duration}s exceeds 30s limit")
            skipped += 1
            continue

        try:
            hyp = transcriber.transcribe(audio_path)
        except Exception as e:
            logger.error(f"Error transcribing {audio_path}: {e}")
            hyp = ""
            errors += 1

        ref_norm = normalizer(ref_text)
        hyp_norm = normalizer(hyp)

        refs.append(ref_norm)
        hyps.append(hyp_norm)

        per_sample_results.append({
            "id": entry.get("id", count),
            "audio": audio_path,
            "reference": ref_text,
            "hypothesis": hyp,
            "reference_normalized": ref_norm,
            "hypothesis_normalized": hyp_norm,
        })

        count += 1

    elapsed_time = time.time() - start_time

    # Filter out samples with empty normalized references
    refs_filtered, hyps_filtered = filter_empty_references(refs, hyps)
    samples_filtered = len(refs) - len(refs_filtered)
    if samples_filtered > 0:
        logger.info(f"Filtered {samples_filtered} samples with empty normalized references")

    # Calculate metrics
    if not refs_filtered:
        logger.error("No valid samples processed!")
        return {"error": "No valid samples"}

    # Use evaluate library if available
    if HAS_EVALUATE:
        wer_metric = load_metric("wer")
        cer_metric = load_metric("cer")
        wer_score = wer_metric.compute(references=refs_filtered, predictions=hyps_filtered)
        cer_score = cer_metric.compute(references=refs_filtered, predictions=hyps_filtered)
    else:
        wer_score = wer(refs_filtered, hyps_filtered)
        cer_score = cer(refs_filtered, hyps_filtered)

    # Calculate per-sample WER/CER
    for result in per_sample_results:
        try:
            result["wer"] = wer([result["reference_normalized"]], [result["hypothesis_normalized"]])
            result["cer"] = cer([result["reference_normalized"]], [result["hypothesis_normalized"]])
        except Exception:
            result["wer"] = None
            result["cer"] = None

    # Compile results
    results = {
        "model_name": f"sarvam-{model}",
        "model_id": f"sarvam/{model}",
        "eval_file": eval_file,
        "timestamp": datetime.now().isoformat(),
        "metrics": {
            "wer": wer_score,
            "cer": cer_score,
            "wer_percent": wer_score * 100,
            "cer_percent": cer_score * 100,
        },
        "stats": {
            "total_samples": len(refs),
            "errors": errors,
            "skipped_long_audio": skipped,
            "elapsed_seconds": elapsed_time,
            "samples_per_second": len(refs) / elapsed_time if elapsed_time > 0 else 0,
        },
        "config": {
            "model": model,
            "language": language,
            "mode": mode,
        },
        "per_sample": per_sample_results,
    }

    # Print summary
    logger.info("=" * 60)
    logger.info(f"SARVAM {model.upper()} EVALUATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"  Model: {model}")
    logger.info(f"  Language: {language}")
    logger.info(f"  Mode: {mode}")
    logger.info(f"  Samples: {len(refs)}")
    logger.info(f"  Errors: {errors}")
    logger.info(f"  Skipped (>30s): {skipped}")
    logger.info(f"  WER: {wer_score:.4f} ({wer_score * 100:.2f}%)")
    logger.info(f"  CER: {cer_score:.4f} ({cer_score * 100:.2f}%)")
    logger.info(f"  Time: {elapsed_time:.1f}s ({len(refs) / elapsed_time:.2f} samples/s)")

    # Save results
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        logger.info(f"Results saved to {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Sarvam AI Speech-to-Text on Hindi ASR benchmarks"
    )
    parser.add_argument(
        "--eval_file",
        type=str,
        required=True,
        help="Path to evaluation JSONL file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save results JSON"
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="Sarvam API subscription key (or set SARVAM_API_KEY env var)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="saaras:v3",
        choices=["saaras:v3", "saarika:v2.5"],
        help="Model to use (default: saaras:v3)"
    )
    parser.add_argument(
        "--language",
        type=str,
        default="hi-IN",
        help="Language code for transcription (default: hi-IN for Hindi)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="transcribe",
        choices=["transcribe", "translate", "verbatim", "translit", "codemix"],
        help="Transcription mode (default: transcribe)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of samples (0 = all)"
    )

    args = parser.parse_args()

    # Default output path if not specified
    if args.output is None:
        eval_name = Path(args.eval_file).parent.name
        model_name = args.model.replace(":", "_")
        args.output = f"results/sarvam_{model_name}_{eval_name}.json"

    evaluate_sarvam(
        eval_file=args.eval_file,
        output_path=args.output,
        api_key=args.api_key,
        model=args.model,
        language=args.language,
        mode=args.mode,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
