#!/usr/bin/env python3
"""
Benchmark evaluation script for Qwen3-ASR models.

Evaluates ASR models on benchmark datasets and computes WER/CER metrics with
consistent normalization. Supports short-audio decoding controls to reduce
hallucination risk and optional bucketed reports.

Usage:
    python scripts/benchmark_eval.py \
        --model_path ./output/hindi-5hr-optimized/merged \
        --eval_file data/benchmarks/fleurs_hindi/test.jsonl \
        --output results/qwen_finetuned_fleurs.json
"""

import argparse
import json
import logging
import math
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
from tqdm import tqdm

try:
    import soundfile as sf
except ImportError:  # pragma: no cover - optional dependency
    sf = None

# Add scripts directory to path for hindi_normalizer
sys.path.insert(0, str(Path(__file__).parent))
from hindi_normalizer import filter_empty_references, get_normalizer

try:
    from jiwer import cer, wer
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
    from qwen_asr import Qwen3ASRModel
except ImportError:
    raise SystemExit(
        "Missing dependency: qwen_asr. Install the Qwen3-ASR package."
    )

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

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


def strip_prefix(text: str) -> str:
    """
    Strip optional Qwen training prefix from text.
    Example: language Hindi<asr_text>नमस्ते -> नमस्ते
    """
    m = ASR_PREFIX_RE.match(text)
    return text[m.end() :] if m else text


def get_audio_duration_seconds(audio_path: str) -> Optional[float]:
    """Return audio duration in seconds when available."""
    if sf is None:
        return None
    try:
        return float(sf.info(audio_path).duration)
    except Exception:
        return None


def get_duration_bucket(duration_s: Optional[float]) -> str:
    if duration_s is None or duration_s < 0:
        return "unknown"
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


def compute_word_cap(
    duration_s: Optional[float],
    max_words_per_sec: float,
    max_words_floor: int,
    max_words_ceiling: int,
) -> Optional[int]:
    if duration_s is None or duration_s <= 0:
        return None
    raw = int(math.ceil(duration_s * max_words_per_sec))
    capped = max(max_words_floor, raw)
    capped = min(max_words_ceiling, capped)
    return max(1, capped)


def transcribe_batch(model, audio_paths: List[str], contexts: Optional[List[str]] = None) -> List[str]:
    """Transcribe a batch of audio files."""
    if contexts and any((c or "").strip() for c in contexts):
        results = model.transcribe(audio=audio_paths, context=contexts)
    else:
        results = model.transcribe(audio=audio_paths)
    return [r.text for r in results]


def build_bucket_report(per_sample_results: List[Dict]) -> Dict:
    """Aggregate WER/CER by duration and reference-word buckets."""
    duration_stats: Dict[str, Dict] = {}
    word_stats: Dict[str, Dict] = {}
    short_subset = {"count": 0, "wer_sum": 0.0}

    for row in per_sample_results:
        sample_wer = row.get("wer")
        sample_cer = row.get("cer")
        if sample_wer is None or sample_cer is None:
            continue

        duration_key = get_duration_bucket(row.get("duration_seconds"))
        d = duration_stats.setdefault(duration_key, {"count": 0, "wer_sum": 0.0, "cer_sum": 0.0})
        d["count"] += 1
        d["wer_sum"] += float(sample_wer)
        d["cer_sum"] += float(sample_cer)

        ref_words = int(row.get("reference_word_count", 0) or 0)
        word_key = get_word_bucket(ref_words)
        w = word_stats.setdefault(word_key, {"count": 0, "wer_sum": 0.0, "cer_sum": 0.0})
        w["count"] += 1
        w["wer_sum"] += float(sample_wer)
        w["cer_sum"] += float(sample_cer)

        if row.get("duration_seconds") is not None and row["duration_seconds"] <= 2.0:
            short_subset["count"] += 1
            short_subset["wer_sum"] += float(sample_wer)

    for stats in duration_stats.values():
        count = max(1, stats["count"])
        stats["wer_mean"] = stats["wer_sum"] / count
        stats["cer_mean"] = stats["cer_sum"] / count
        del stats["wer_sum"]
        del stats["cer_sum"]

    for stats in word_stats.values():
        count = max(1, stats["count"])
        stats["wer_mean"] = stats["wer_sum"] / count
        stats["cer_mean"] = stats["cer_sum"] / count
        del stats["wer_sum"]
        del stats["cer_sum"]

    short_wer = None
    if short_subset["count"] > 0:
        short_wer = short_subset["wer_sum"] / short_subset["count"]

    return {
        "duration_buckets": duration_stats,
        "reference_word_buckets": word_stats,
        "short_audio": {
            "threshold_seconds": 2.0,
            "count": short_subset["count"],
            "wer_mean": short_wer,
        },
    }


def evaluate_model(
    model_path: str,
    eval_file: str,
    output_path: Optional[str] = None,
    device: str = "cuda:0",
    batch_size: int = 1,
    limit: int = 0,
    model_name: Optional[str] = None,
    context_mode: str = "none",
    short_audio_sec: float = 2.0,
    short_context: str = (
        "केवल सुने गए शब्द लिखें। बहुत छोटा उत्तर दें। अतिरिक्त शब्द न जोड़ें।"
    ),
    enable_length_cap: bool = False,
    max_words_per_sec: float = 2.4,
    max_words_floor: int = 2,
    max_words_ceiling: int = 12,
    bucket_report_path: Optional[str] = None,
) -> Dict:
    """
    Evaluate Qwen3-ASR model on benchmark dataset.
    """
    if model_name is None:
        model_name = Path(model_path).name

    logger.info(f"Loading model from {model_path}")

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    model = Qwen3ASRModel.from_pretrained(
        model_path,
        dtype=dtype,
        device_map=device,
    )

    normalizer = get_normalizer()

    total_samples = count_jsonl(eval_file)
    if limit > 0:
        total_samples = min(total_samples, limit)

    logger.info(f"Evaluating on {total_samples} samples from {eval_file}")

    refs: List[str] = []
    hyps: List[str] = []
    per_sample_results: List[Dict] = []

    batch_audio: List[str] = []
    batch_refs: List[str] = []
    batch_ids: List = []
    batch_durations: List[Optional[float]] = []
    batch_contexts: List[str] = []

    count = 0
    start_time = time.time()
    short_context_applied = 0
    length_cap_applied = 0

    def process_batch() -> None:
        nonlocal batch_audio, batch_refs, batch_ids, batch_durations, batch_contexts
        nonlocal short_context_applied, length_cap_applied
        if not batch_audio:
            return

        preds = transcribe_batch(model, batch_audio, batch_contexts)

        for sample_id, audio, ref, hyp, duration_s, context in zip(
            batch_ids, batch_audio, batch_refs, preds, batch_durations, batch_contexts
        ):
            hypothesis_raw = hyp
            max_word_cap = None
            if enable_length_cap and duration_s is not None and duration_s <= short_audio_sec:
                max_word_cap = compute_word_cap(
                    duration_s=duration_s,
                    max_words_per_sec=max_words_per_sec,
                    max_words_floor=max_words_floor,
                    max_words_ceiling=max_words_ceiling,
                )
                if max_word_cap is not None:
                    words = hyp.split()
                    if len(words) > max_word_cap:
                        hyp = " ".join(words[:max_word_cap])
                        length_cap_applied += 1

            if context:
                short_context_applied += 1

            ref_norm = normalizer(ref)
            hyp_norm = normalizer(hyp)
            ref_word_count = len(ref_norm.split()) if ref_norm else 0

            refs.append(ref_norm)
            hyps.append(hyp_norm)

            per_sample_results.append(
                {
                    "id": sample_id,
                    "audio": audio,
                    "duration_seconds": duration_s,
                    "reference": ref,
                    "hypothesis": hyp,
                    "hypothesis_raw": hypothesis_raw,
                    "reference_normalized": ref_norm,
                    "hypothesis_normalized": hyp_norm,
                    "reference_word_count": ref_word_count,
                    "short_context_applied": bool(context),
                    "max_word_cap": max_word_cap,
                }
            )

        batch_audio = []
        batch_refs = []
        batch_ids = []
        batch_durations = []
        batch_contexts = []

    for entry in tqdm(read_jsonl(eval_file), total=total_samples, desc="Evaluating"):
        if limit > 0 and count >= limit:
            break

        audio_path = entry.get("audio", "")
        if not audio_path or not os.path.isfile(audio_path):
            logger.warning(f"Audio not found: {audio_path}")
            continue

        ref_text_raw = entry.get("text", "").strip()
        if not ref_text_raw:
            continue
        ref_text = strip_prefix(ref_text_raw).strip()
        if not ref_text:
            continue

        duration_s = entry.get("duration")
        try:
            duration_s = float(duration_s) if duration_s is not None else None
        except Exception:
            duration_s = None
        if duration_s is None or duration_s <= 0:
            duration_s = get_audio_duration_seconds(audio_path)

        context = ""
        if context_mode == "short_prompt" and duration_s is not None and duration_s <= short_audio_sec:
            context = short_context

        batch_audio.append(audio_path)
        batch_refs.append(ref_text)
        batch_ids.append(entry.get("id", count))
        batch_durations.append(duration_s)
        batch_contexts.append(context)
        count += 1

        if len(batch_audio) >= batch_size:
            process_batch()

    process_batch()

    elapsed_time = time.time() - start_time

    refs_filtered, hyps_filtered = filter_empty_references(refs, hyps)
    samples_filtered = len(refs) - len(refs_filtered)
    if samples_filtered > 0:
        logger.info(f"Filtered {samples_filtered} samples with empty normalized references")

    if not refs_filtered:
        logger.error("No valid samples processed!")
        return {"error": "No valid samples"}

    if HAS_EVALUATE:
        wer_metric = load_metric("wer")
        cer_metric = load_metric("cer")
        wer_score = wer_metric.compute(references=refs_filtered, predictions=hyps_filtered)
        cer_score = cer_metric.compute(references=refs_filtered, predictions=hyps_filtered)
    else:
        wer_score = wer(refs_filtered, hyps_filtered)
        cer_score = cer(refs_filtered, hyps_filtered)

    for result in per_sample_results:
        try:
            result["wer"] = wer([result["reference_normalized"]], [result["hypothesis_normalized"]])
            result["cer"] = cer([result["reference_normalized"]], [result["hypothesis_normalized"]])
        except Exception:
            result["wer"] = None
            result["cer"] = None

    bucket_report = build_bucket_report(per_sample_results)

    results = {
        "model_name": model_name,
        "model_path": model_path,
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
            "short_context_applied": short_context_applied,
            "length_cap_applied": length_cap_applied,
        },
        "config": {
            "device": device,
            "batch_size": batch_size,
            "dtype": str(dtype),
            "context_mode": context_mode,
            "short_audio_sec": short_audio_sec,
            "enable_length_cap": bool(enable_length_cap),
            "max_words_per_sec": max_words_per_sec,
            "max_words_floor": max_words_floor,
            "max_words_ceiling": max_words_ceiling,
        },
        "bucket_report": bucket_report,
        "per_sample": per_sample_results,
    }

    logger.info("=" * 60)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"  Model: {model_name}")
    logger.info(f"  Samples: {len(refs)}")
    logger.info(f"  WER: {wer_score:.4f} ({wer_score * 100:.2f}%)")
    logger.info(f"  CER: {cer_score:.4f} ({cer_score * 100:.2f}%)")
    logger.info(f"  Time: {elapsed_time:.1f}s ({len(refs) / elapsed_time:.1f} samples/s)")
    logger.info(f"  Short context applied: {short_context_applied}")
    logger.info(f"  Length cap applied: {length_cap_applied}")

    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info(f"Results saved to {output_file}")

    if bucket_report_path:
        bucket_file = Path(bucket_report_path)
        bucket_file.parent.mkdir(parents=True, exist_ok=True)
        with open(bucket_file, "w", encoding="utf-8") as f:
            json.dump(bucket_report, f, ensure_ascii=False, indent=2)
        logger.info(f"Bucket report saved to {bucket_file}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark evaluation for Qwen3-ASR models")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to model weights (local path or HuggingFace model ID)",
    )
    parser.add_argument(
        "--eval_file",
        type=str,
        required=True,
        help="Path to evaluation JSONL file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save results JSON",
    )
    parser.add_argument(
        "--bucket_report",
        type=str,
        default=None,
        help="Optional path to save only bucket metrics JSON",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device to run on (cuda:0, cpu)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for inference",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of samples (0 = all)",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Name for the model in results",
    )
    parser.add_argument(
        "--context_mode",
        type=str,
        default="none",
        choices=["none", "short_prompt"],
        help="Context routing strategy",
    )
    parser.add_argument(
        "--short_audio_sec",
        type=float,
        default=2.0,
        help="Short-audio threshold in seconds",
    )
    parser.add_argument(
        "--short_context",
        type=str,
        default="केवल सुने गए शब्द लिखें। बहुत छोटा उत्तर दें। अतिरिक्त शब्द न जोड़ें।",
        help="Prompt context to apply for short audio when context_mode=short_prompt",
    )
    parser.add_argument(
        "--enable_length_cap",
        type=int,
        default=0,
        help="Enable short-audio post-decoding word cap (0/1)",
    )
    parser.add_argument(
        "--max_words_per_sec",
        type=float,
        default=2.4,
        help="Words-per-second ratio for dynamic short-audio cap",
    )
    parser.add_argument(
        "--max_words_floor",
        type=int,
        default=2,
        help="Minimum word cap",
    )
    parser.add_argument(
        "--max_words_ceiling",
        type=int,
        default=12,
        help="Maximum word cap",
    )

    args = parser.parse_args()

    if args.output is None:
        model_name = args.model_name or Path(args.model_path).name
        eval_name = Path(args.eval_file).stem
        args.output = f"results/{model_name}_{eval_name}.json"

    evaluate_model(
        model_path=args.model_path,
        eval_file=args.eval_file,
        output_path=args.output,
        device=args.device,
        batch_size=args.batch_size,
        limit=args.limit,
        model_name=args.model_name,
        context_mode=args.context_mode,
        short_audio_sec=args.short_audio_sec,
        short_context=args.short_context,
        enable_length_cap=(args.enable_length_cap == 1),
        max_words_per_sec=args.max_words_per_sec,
        max_words_floor=args.max_words_floor,
        max_words_ceiling=args.max_words_ceiling,
        bucket_report_path=args.bucket_report,
    )


if __name__ == "__main__":
    main()
