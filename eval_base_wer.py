#!/usr/bin/env python3
"""Evaluate WER for a Qwen3-ASR model on a JSONL eval file."""
import argparse
import json
import os
import sys
from typing import List

import torch

# Add the Qwen3-ASR directory to path to import qwen_asr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "Qwen3-ASR", "finetuning"))

from qwen_asr import Qwen3ASRModel


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def strip_asr_prefix(text: str) -> str:
    if "<asr_text>" in text:
        return text.split("<asr_text>", 1)[1]
    return text


def build_wer_normalizer(lower: bool, remove_punct: bool):
    from jiwer import Compose, RemoveMultipleSpaces, Strip, ToLowerCase, RemovePunctuation
    steps = [Strip(), RemoveMultipleSpaces()]
    if remove_punct:
        steps.insert(0, RemovePunctuation())
    if lower:
        steps.insert(0, ToLowerCase())
    return Compose(steps)


def compute_wer(
    asr_wrapper,
    eval_file: str,
    batch_size: int,
    lower: bool,
    remove_punct: bool,
    limit: int,
    dump_pred: str,
):
    from jiwer import wer

    normalizer = build_wer_normalizer(lower=lower, remove_punct=remove_punct)

    refs: List[str] = []
    hyps: List[str] = []
    to_dump = []

    batch_audio: List[str] = []
    batch_refs: List[str] = []

    count = 0
    for ex in read_jsonl(eval_file):
        if limit and count >= limit:
            break
        audio = ex.get("audio", "")
        if not audio:
            continue
        if not os.path.isfile(audio):
            raise FileNotFoundError(f"Missing audio: {audio}")
        raw_ref = ex.get("text", "")
        ref = strip_asr_prefix(raw_ref).strip()
        batch_audio.append(audio)
        batch_refs.append(ref)
        count += 1

        if len(batch_audio) >= batch_size:
            results = asr_wrapper.transcribe(audio=batch_audio)
            preds = [r.text for r in results]
            refs.extend(batch_refs)
            hyps.extend(preds)
            if dump_pred:
                for a, r, p in zip(batch_audio, batch_refs, preds):
                    to_dump.append({"audio": a, "ref": r, "pred": p})
            batch_audio, batch_refs = [], []

    if batch_audio:
        results = asr_wrapper.transcribe(audio=batch_audio)
        preds = [r.text for r in results]
        refs.extend(batch_refs)
        hyps.extend(preds)
        if dump_pred:
            for a, r, p in zip(batch_audio, batch_refs, preds):
                to_dump.append({"audio": a, "ref": r, "pred": p})

    refs_n = [normalizer(r) for r in refs]
    hyps_n = [normalizer(h) for h in hyps]
    score = wer(refs_n, hyps_n)

    print(f"[WER] score={score:.4f} samples={len(refs)}")

    if dump_pred:
        with open(dump_pred, "w", encoding="utf-8") as f:
            for row in to_dump:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Predictions saved to: {dump_pred}")

    return score


def main():
    parser = argparse.ArgumentParser(description="Evaluate WER for Qwen3-ASR model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model")
    parser.add_argument("--eval_file", type=str, required=True, help="Path to eval JSONL file")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for inference")
    parser.add_argument("--lower", action="store_true", help="Lowercase for WER computation")
    parser.add_argument("--remove_punct", action="store_true", help="Remove punctuation for WER")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of samples (0=all)")
    parser.add_argument("--dump_pred", type=str, default="", help="Path to dump predictions JSONL")
    args = parser.parse_args()

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    print(f"Loading model from: {args.model_path}")
    asr_wrapper = Qwen3ASRModel.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
    )
    asr_wrapper.model.eval()

    with torch.inference_mode():
        compute_wer(
            asr_wrapper,
            eval_file=args.eval_file,
            batch_size=args.batch_size,
            lower=args.lower,
            remove_punct=args.remove_punct,
            limit=args.limit,
            dump_pred=args.dump_pred,
        )


if __name__ == "__main__":
    main()
