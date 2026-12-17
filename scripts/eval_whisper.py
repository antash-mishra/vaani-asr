#!/usr/bin/env python3
"""
Whisper evaluation script for Hindi ASR benchmarking.

Evaluates OpenAI Whisper models on benchmark datasets
using the same normalization as Qwen3-ASR for fair comparison.

Usage:
    python scripts/eval_whisper.py \
        --model large-v3 \
        --eval_file data/benchmarks/fleurs_hindi/test.jsonl \
        --output results/whisper_large_v3_fleurs.json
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

import torch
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

# Try to use evaluate library (recommended by HuggingFace Audio Course)
try:
    from evaluate import load as load_metric
    HAS_EVALUATE = True
except ImportError:
    HAS_EVALUATE = False

try:
    import whisper
    HAS_WHISPER = True
except ImportError:
    HAS_WHISPER = False

try:
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Whisper model mapping
WHISPER_MODELS = {
    "tiny": "openai/whisper-tiny",
    "base": "openai/whisper-base",
    "small": "openai/whisper-small",
    "medium": "openai/whisper-medium",
    "large": "openai/whisper-large",
    "large-v2": "openai/whisper-large-v2",
    "large-v3": "openai/whisper-large-v3",
    "large-v3-turbo": "openai/whisper-large-v3-turbo",
}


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


class WhisperTranscriber:
    """Wrapper for Whisper transcription using transformers pipeline."""

    def __init__(
        self,
        model_id: str,
        device: str = "cuda:0",
        torch_dtype: Optional[torch.dtype] = None,
    ):
        self.model_id = model_id
        self.device = device

        if torch_dtype is None:
            if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
                torch_dtype = torch.bfloat16
            else:
                torch_dtype = torch.float16

        self.torch_dtype = torch_dtype

        logger.info(f"Loading Whisper model: {model_id}")

        # Load model and processor
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
        self.model.to(device)

        self.processor = AutoProcessor.from_pretrained(model_id)

        # Create pipeline
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            torch_dtype=torch_dtype,
            device=device,
        )

        logger.info(f"Model loaded on {device} with dtype {torch_dtype}")

    def transcribe(self, audio_path: str, language: str = "hi") -> str:
        """Transcribe a single audio file."""
        result = self.pipe(
            audio_path,
            generate_kwargs={
                "language": language,
                "task": "transcribe",
            },
            # Enable timestamps for long-form audio (>30 seconds)
            return_timestamps=True,
        )
        return result["text"].strip()

    def transcribe_batch(self, audio_paths: List[str], language: str = "hi") -> List[str]:
        """Transcribe multiple audio files."""
        results = self.pipe(
            audio_paths,
            generate_kwargs={
                "language": language,
                "task": "transcribe",
            },
            # Enable timestamps for long-form audio (>30 seconds)
            return_timestamps=True,
            batch_size=len(audio_paths),
        )
        return [r["text"].strip() for r in results]


def evaluate_whisper(
    model: str,
    eval_file: str,
    output_path: Optional[str] = None,
    device: str = "cuda:0",
    batch_size: int = 1,
    limit: int = 0,
    language: str = "hi",
) -> Dict:
    """
    Evaluate Whisper model on benchmark dataset.

    Args:
        model: Whisper model name (large-v3, medium, etc.) or HuggingFace model ID
        eval_file: Path to evaluation JSONL file
        output_path: Path to save results JSON
        device: Device to run on
        batch_size: Batch size for inference
        limit: Limit number of samples (0 = all)
        language: Language code for transcription

    Returns:
        Dictionary with evaluation results
    """
    if not HAS_TRANSFORMERS:
        raise SystemExit(
            "Missing dependency: transformers. Install with `pip install transformers`."
        )

    # Resolve model ID
    if model in WHISPER_MODELS:
        model_id = WHISPER_MODELS[model]
        model_name = f"whisper-{model}"
    else:
        model_id = model
        model_name = Path(model).name if "/" not in model else model.split("/")[-1]

    logger.info(f"Evaluating Whisper model: {model_name} ({model_id})")

    # Initialize transcriber
    transcriber = WhisperTranscriber(model_id=model_id, device=device)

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

    batch_audio: List[str] = []
    batch_refs: List[str] = []
    batch_ids: List = []

    count = 0
    start_time = time.time()

    for entry in tqdm(read_jsonl(eval_file), total=total_samples, desc=f"Evaluating {model_name}"):
        if limit > 0 and count >= limit:
            break

        audio_path = entry.get("audio", "")
        if not audio_path or not os.path.isfile(audio_path):
            logger.warning(f"Audio not found: {audio_path}")
            continue

        ref_text = entry.get("text", "").strip()
        if not ref_text:
            continue

        batch_audio.append(audio_path)
        batch_refs.append(ref_text)
        batch_ids.append(entry.get("id", count))
        count += 1

        # Process batch
        if len(batch_audio) >= batch_size:
            if batch_size == 1:
                preds = [transcriber.transcribe(batch_audio[0], language=language)]
            else:
                preds = transcriber.transcribe_batch(batch_audio, language=language)

            for sample_id, audio, ref, hyp in zip(batch_ids, batch_audio, batch_refs, preds):
                ref_norm = normalizer(ref)
                hyp_norm = normalizer(hyp)

                refs.append(ref_norm)
                hyps.append(hyp_norm)

                per_sample_results.append({
                    "id": sample_id,
                    "audio": audio,
                    "reference": ref,
                    "hypothesis": hyp,
                    "reference_normalized": ref_norm,
                    "hypothesis_normalized": hyp_norm,
                })

            batch_audio = []
            batch_refs = []
            batch_ids = []

    # Process remaining batch
    if batch_audio:
        if len(batch_audio) == 1:
            preds = [transcriber.transcribe(batch_audio[0], language=language)]
        else:
            preds = transcriber.transcribe_batch(batch_audio, language=language)

        for sample_id, audio, ref, hyp in zip(batch_ids, batch_audio, batch_refs, preds):
            ref_norm = normalizer(ref)
            hyp_norm = normalizer(hyp)

            refs.append(ref_norm)
            hyps.append(hyp_norm)

            per_sample_results.append({
                "id": sample_id,
                "audio": audio,
                "reference": ref,
                "hypothesis": hyp,
                "reference_normalized": ref_norm,
                "hypothesis_normalized": hyp_norm,
            })

    elapsed_time = time.time() - start_time

    # Filter out samples with empty normalized references (per HuggingFace Audio Course)
    refs_filtered, hyps_filtered = filter_empty_references(refs, hyps)
    samples_filtered = len(refs) - len(refs_filtered)
    if samples_filtered > 0:
        logger.info(f"Filtered {samples_filtered} samples with empty normalized references")

    # Calculate metrics
    if not refs_filtered:
        logger.error("No valid samples processed!")
        return {"error": "No valid samples"}

    # Use evaluate library if available (recommended approach)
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
        "model_name": model_name,
        "model_id": model_id,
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
            "elapsed_seconds": elapsed_time,
            "samples_per_second": len(refs) / elapsed_time if elapsed_time > 0 else 0,
        },
        "config": {
            "device": device,
            "batch_size": batch_size,
            "language": language,
        },
        "per_sample": per_sample_results,
    }

    # Print summary
    logger.info("=" * 60)
    logger.info("WHISPER EVALUATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"  Model: {model_name}")
    logger.info(f"  Samples: {len(refs)}")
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
        description="Evaluate Whisper models on Hindi ASR benchmarks"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help=f"Whisper model name ({', '.join(WHISPER_MODELS.keys())}) or HuggingFace model ID"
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
        "--device",
        type=str,
        default="cuda:0",
        help="Device to run on (cuda:0, cpu)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for inference"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of samples (0 = all)"
    )
    parser.add_argument(
        "--language",
        type=str,
        default="hi",
        help="Language code for transcription"
    )

    args = parser.parse_args()

    # Default output path if not specified
    if args.output is None:
        model_name = args.model.replace("/", "_")
        eval_name = Path(args.eval_file).stem
        args.output = f"results/whisper_{model_name}_{eval_name}.json"

    evaluate_whisper(
        model=args.model,
        eval_file=args.eval_file,
        output_path=args.output,
        device=args.device,
        batch_size=args.batch_size,
        limit=args.limit,
        language=args.language,
    )


if __name__ == "__main__":
    main()
