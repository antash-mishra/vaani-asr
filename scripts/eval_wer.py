#!/usr/bin/env python3
import argparse
import json
import os
from typing import Iterable, List, Tuple

import torch
from qwen_asr import Qwen3ASRModel

try:
    from jiwer import wer
    from jiwer import Compose, RemoveMultipleSpaces, Strip
    from jiwer import ToLowerCase, RemovePunctuation
except Exception as exc:  # pragma: no cover - optional dependency
    raise SystemExit(
        "Missing dependency: jiwer. Install with `pip install -U jiwer`."
    ) from exc


def read_jsonl(path: str) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def strip_prefix(text: str) -> str:
    # Expected format: "language Hindi<asr_text>..."
    if "<asr_text>" in text:
        return text.split("<asr_text>", 1)[1]
    return text


def build_normalizer(lower: bool, remove_punct: bool):
    steps = [Strip(), RemoveMultipleSpaces()]
    if remove_punct:
        steps.insert(0, RemovePunctuation())
    if lower:
        steps.insert(0, ToLowerCase())
    return Compose(steps)


def transcribe_batch(model, audio_paths: List[str]) -> List[str]:
    # qwen_asr accepts list of paths; if not, it will still work per-item below.
    results = model.transcribe(audio=audio_paths)
    return [r.text for r in results]


def eval_wer(
    model_path: str,
    eval_file: str,
    device: str,
    batch_size: int,
    lower: bool,
    remove_punct: bool,
    limit: int,
    dump_pred: str,
):
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = Qwen3ASRModel.from_pretrained(
        model_path,
        dtype=dtype,
        device_map=device,
    )

    normalizer = build_normalizer(lower=lower, remove_punct=remove_punct)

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
        ref = strip_prefix(raw_ref).strip()
        batch_audio.append(audio)
        batch_refs.append(ref)
        count += 1

        if len(batch_audio) >= batch_size:
            preds = transcribe_batch(model, batch_audio)
            refs.extend(batch_refs)
            hyps.extend(preds)
            if dump_pred:
                for a, r, p in zip(batch_audio, batch_refs, preds):
                    to_dump.append({"audio": a, "ref": r, "pred": p})
            batch_audio, batch_refs = [], []

    if batch_audio:
        preds = transcribe_batch(model, batch_audio)
        refs.extend(batch_refs)
        hyps.extend(preds)
        if dump_pred:
            for a, r, p in zip(batch_audio, batch_refs, preds):
                to_dump.append({"audio": a, "ref": r, "pred": p})

    # Normalize before WER
    refs_n = [normalizer(r) for r in refs]
    hyps_n = [normalizer(h) for h in hyps]

    score = wer(refs_n, hyps_n)
    print(f"WER: {score:.4f}")
    print(f"samples: {len(refs)}")

    if dump_pred:
        with open(dump_pred, "w", encoding="utf-8") as f:
            for row in to_dump:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser("Qwen3-ASR WER evaluation")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--eval_file", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--lower", type=int, default=0)
    p.add_argument("--remove_punct", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dump_pred", type=str, default="")
    args = p.parse_args()

    eval_wer(
        model_path=args.model_path,
        eval_file=args.eval_file,
        device=args.device,
        batch_size=args.batch_size,
        lower=bool(args.lower),
        remove_punct=bool(args.remove_punct),
        limit=args.limit,
        dump_pred=args.dump_pred,
    )


if __name__ == "__main__":
    main()
