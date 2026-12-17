#!/usr/bin/env python3
"""
Azure Speech-to-Text evaluation script for Hindi ASR benchmarking.

Evaluates Azure Speech Service on benchmark datasets
using the same normalization as other models for fair comparison.

Usage:
    python scripts/eval_azure_speech.py \
        --eval_file data/benchmarks/fleurs_hindi/test.jsonl \
        --output results/azure_speech_fleurs.json

Environment variables required:
    AZURE_SPEECH_KEY: Azure Speech service subscription key
    AZURE_SPEECH_REGION: Azure region (e.g., centralindia)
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

try:
    import azure.cognitiveservices.speech as speechsdk
    HAS_AZURE = True
except ImportError:
    HAS_AZURE = False

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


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


class AzureSpeechTranscriber:
    """Wrapper for Azure Speech-to-Text transcription."""

    def __init__(
        self,
        speech_key: str,
        speech_region: str,
        language: str = "hi-IN",
    ):
        self.speech_key = speech_key
        self.speech_region = speech_region
        self.language = language

        # Configure speech service
        self.speech_config = speechsdk.SpeechConfig(
            subscription=speech_key,
            region=speech_region
        )
        self.speech_config.speech_recognition_language = language

        logger.info(f"Azure Speech configured for region: {speech_region}, language: {language}")

    def transcribe(self, audio_path: str) -> str:
        """Transcribe a single audio file."""
        # Configure audio input from file
        audio_config = speechsdk.AudioConfig(filename=audio_path)

        # Create recognizer
        speech_recognizer = speechsdk.SpeechRecognizer(
            speech_config=self.speech_config,
            audio_config=audio_config
        )

        # For longer audio files, we need continuous recognition
        # But for typical ASR benchmark clips (<30s), single-shot should work
        result = speech_recognizer.recognize_once()

        if result.reason == speechsdk.ResultReason.RecognizedSpeech:
            return result.text.strip()
        elif result.reason == speechsdk.ResultReason.NoMatch:
            logger.debug(f"No speech recognized in {audio_path}")
            return ""
        elif result.reason == speechsdk.ResultReason.Canceled:
            cancellation = result.cancellation_details
            logger.warning(f"Recognition canceled: {cancellation.reason}")
            if cancellation.reason == speechsdk.CancellationReason.Error:
                logger.error(f"Error: {cancellation.error_details}")
            return ""

        return ""

    def transcribe_continuous(self, audio_path: str) -> str:
        """Transcribe longer audio files using continuous recognition."""
        audio_config = speechsdk.AudioConfig(filename=audio_path)
        speech_recognizer = speechsdk.SpeechRecognizer(
            speech_config=self.speech_config,
            audio_config=audio_config
        )

        done = False
        all_results = []

        def handle_final_result(evt):
            all_results.append(evt.result.text)

        def stop_cb(evt):
            nonlocal done
            done = True

        speech_recognizer.recognized.connect(handle_final_result)
        speech_recognizer.session_stopped.connect(stop_cb)
        speech_recognizer.canceled.connect(stop_cb)

        speech_recognizer.start_continuous_recognition()

        while not done:
            time.sleep(0.1)

        speech_recognizer.stop_continuous_recognition()

        return " ".join(all_results).strip()


def evaluate_azure_speech(
    eval_file: str,
    output_path: Optional[str] = None,
    speech_key: Optional[str] = None,
    speech_region: Optional[str] = None,
    language: str = "hi-IN",
    limit: int = 0,
    use_continuous: bool = False,
) -> Dict:
    """
    Evaluate Azure Speech-to-Text on benchmark dataset.

    Args:
        eval_file: Path to evaluation JSONL file
        output_path: Path to save results JSON
        speech_key: Azure Speech subscription key
        speech_region: Azure region
        language: Language code for transcription (hi-IN for Hindi)
        limit: Limit number of samples (0 = all)
        use_continuous: Use continuous recognition for longer audio

    Returns:
        Dictionary with evaluation results
    """
    if not HAS_AZURE:
        raise SystemExit(
            "Missing dependency: azure-cognitiveservices-speech. "
            "Install with `pip install azure-cognitiveservices-speech`."
        )

    # Get credentials from environment if not provided
    if speech_key is None:
        speech_key = os.environ.get("AZURE_SPEECH_KEY")
    if speech_region is None:
        speech_region = os.environ.get("AZURE_SPEECH_REGION")

    if not speech_key or not speech_region:
        raise SystemExit(
            "Azure Speech credentials not provided. "
            "Set AZURE_SPEECH_KEY and AZURE_SPEECH_REGION environment variables "
            "or use --speech_key and --speech_region arguments."
        )

    logger.info(f"Evaluating Azure Speech-to-Text (region: {speech_region})")

    # Initialize transcriber
    transcriber = AzureSpeechTranscriber(
        speech_key=speech_key,
        speech_region=speech_region,
        language=language,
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

    for entry in tqdm(read_jsonl(eval_file), total=total_samples, desc="Evaluating Azure Speech"):
        if limit > 0 and count >= limit:
            break

        audio_path = entry.get("audio", "")
        if not audio_path or not os.path.isfile(audio_path):
            logger.warning(f"Audio not found: {audio_path}")
            continue

        ref_text = entry.get("text", "").strip()
        if not ref_text:
            continue

        try:
            if use_continuous:
                hyp = transcriber.transcribe_continuous(audio_path)
            else:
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
        "model_name": "azure-speech-to-text",
        "model_id": f"azure/{speech_region}",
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
            "elapsed_seconds": elapsed_time,
            "samples_per_second": len(refs) / elapsed_time if elapsed_time > 0 else 0,
        },
        "config": {
            "region": speech_region,
            "language": language,
            "use_continuous": use_continuous,
        },
        "per_sample": per_sample_results,
    }

    # Print summary
    logger.info("=" * 60)
    logger.info("AZURE SPEECH-TO-TEXT EVALUATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"  Region: {speech_region}")
    logger.info(f"  Language: {language}")
    logger.info(f"  Samples: {len(refs)}")
    logger.info(f"  Errors: {errors}")
    logger.info(f"  WER: {wer_score:.4f} ({wer_score * 100:.2f}%)")
    logger.info(f"  CER: {cer_score:.4f} ({cer_score * 100:.2f}%)")
    logger.info(f"  Time: {elapsed_time:.1f}s ({len(refs) / elapsed_time:.1f} samples/s)")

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
        description="Evaluate Azure Speech-to-Text on Hindi ASR benchmarks"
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
        "--speech_key",
        type=str,
        default=None,
        help="Azure Speech subscription key (or set AZURE_SPEECH_KEY env var)"
    )
    parser.add_argument(
        "--speech_region",
        type=str,
        default=None,
        help="Azure region (or set AZURE_SPEECH_REGION env var)"
    )
    parser.add_argument(
        "--language",
        type=str,
        default="hi-IN",
        help="Language code for transcription (default: hi-IN for Hindi)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of samples (0 = all)"
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Use continuous recognition for longer audio files"
    )

    args = parser.parse_args()

    # Default output path if not specified
    if args.output is None:
        eval_name = Path(args.eval_file).stem
        args.output = f"results/azure_speech_{eval_name}.json"

    evaluate_azure_speech(
        eval_file=args.eval_file,
        output_path=args.output,
        speech_key=args.speech_key,
        speech_region=args.speech_region,
        language=args.language,
        limit=args.limit,
        use_continuous=args.continuous,
    )


if __name__ == "__main__":
    main()
