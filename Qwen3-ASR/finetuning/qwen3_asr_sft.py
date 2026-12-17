# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import inspect
import json
import os
import re
import shutil
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

import librosa
import torch
from datasets import DatasetDict, load_dataset
from qwen_asr import Qwen3ASRModel
from transformers import (GenerationConfig, Trainer, TrainerCallback,
                          TrainingArguments)
try:
    from peft import LoraConfig, get_peft_model
    try:
        from peft import AdaLoraConfig
    except Exception:  # pragma: no cover - optional dependency
        AdaLoraConfig = None
    try:
        from peft import prepare_model_for_kbit_training
    except Exception:  # pragma: no cover - optional dependency
        prepare_model_for_kbit_training = None
except Exception:  # pragma: no cover - optional dependency
    LoraConfig = None
    get_peft_model = None
    AdaLoraConfig = None
    prepare_model_for_kbit_training = None

try:
    from transformers import BitsAndBytesConfig
except Exception:  # pragma: no cover - optional dependency
    BitsAndBytesConfig = None


def patch_outer_forward(model):
    cls = model.__class__
    if getattr(cls, "_forward_patched", False):
        return

    if not hasattr(model, "thinker") or not hasattr(model.thinker, "forward"):
        raise RuntimeError(
            "Cannot patch forward: model has no `.thinker.forward`. "
            "Your qwen3_asr model may be incompatible."
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        input_features=None,
        feature_attention_mask=None,
        labels=None,
        **kwargs,
    ):
        return self.thinker.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            input_features=input_features,
            feature_attention_mask=feature_attention_mask,
            labels=labels,
            **kwargs,
        )

    cls.forward = forward
    cls._forward_patched = True


_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    if not output_dir or not os.path.isdir(output_dir):
        return None
    best_step = None
    best_path = None
    for name in os.listdir(output_dir):
        m = _CKPT_RE.match(name)
        if not m:
            continue
        step = int(m.group(1))
        path = os.path.join(output_dir, name)
        if os.path.isdir(path) and (best_step is None or step > best_step):
            best_step = step
            best_path = path
    return best_path


def _apply_speed(wav, sr: int, speed: float):
    if not speed or abs(speed - 1.0) < 1e-6:
        return wav
    target_sr = max(1000, int(sr * float(speed)))
    return librosa.resample(wav, orig_sr=sr, target_sr=target_sr)


def _apply_gain(wav, gain_db: float):
    if not gain_db or abs(gain_db) < 1e-6:
        return wav
    gain = float(10 ** (gain_db / 20.0))
    wav = wav * gain
    return wav


def load_audio(path: str, sr: int = 16000, speed: float = 1.0, gain_db: float = 0.0):
    wav, _ = librosa.load(path, sr=sr, mono=True)
    wav = _apply_speed(wav, sr=sr, speed=speed)
    wav = _apply_gain(wav, gain_db=gain_db)
    return wav


def build_prefix_messages(prompt: str, audio_array):
    return [
        {"role": "system", "content": prompt or ""},
        {"role": "user", "content": [{"type": "audio", "audio": audio_array}]},
    ]


def make_preprocess_fn_prefix_only(processor):
    def _preprocess(ex: Dict[str, Any]) -> Dict[str, Any]:
        prompt = ex.get("prompt", "")
        dummy_audio = None
        prefix_msgs = build_prefix_messages(prompt, dummy_audio)
        prefix_text = processor.apply_chat_template(
            [prefix_msgs], add_generation_prompt=True, tokenize=False
        )[0]
        payload = {
            "prompt": prompt,
            "audio": ex["audio"],
            "target": ex["text"],
            "prefix_text": prefix_text,
        }
        if "augment" in ex and ex.get("augment"):
            payload["augment"] = ex.get("augment")
        return payload

    return _preprocess


@dataclass
class DataCollatorForQwen3ASRFinetuning:
    processor: Any
    sampling_rate: int = 16000

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        audio_paths = [f["audio"] for f in features]
        prefix_texts = [f["prefix_text"] for f in features]
        targets = [f["target"] for f in features]
        augments = [f.get("augment") or {} for f in features]

        eos = self.processor.tokenizer.eos_token or ""
        full_texts = [pfx + tgt + eos for pfx, tgt in zip(prefix_texts, targets)]
        audios = [
            load_audio(
                p,
                sr=self.sampling_rate,
                speed=float(aug.get("speed", 1.0) or 1.0),
                gain_db=float(aug.get("gain_db", 0.0) or 0.0),
            )
            for p, aug in zip(audio_paths, augments)
        ]

        full_inputs = self.processor(
            text=full_texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        prefix_inputs = self.processor(
            text=prefix_texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )

        prefix_lens = prefix_inputs["attention_mask"].sum(dim=1).tolist()
        labels = full_inputs["input_ids"].clone()
        for i, pl in enumerate(prefix_lens):
            labels[i, :pl] = -100

        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        full_inputs["labels"] = labels
        return full_inputs


class CastFloatInputsTrainer(Trainer):
    def __init__(self, *args, loraplus_lr_ratio: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.loraplus_lr_ratio = float(loraplus_lr_ratio or 1.0)

    def _prepare_inputs(self, inputs):
        inputs = super()._prepare_inputs(inputs)
        model_dtype = getattr(self.model, "dtype", None)
        if model_dtype is None:
            # Try PEFT model's get_base_model() first
            if hasattr(self.model, "get_base_model"):
                base_model = self.model.get_base_model()
            else:
                base_model = getattr(self.model, "base_model", None)
            model_dtype = getattr(base_model, "dtype", None)
        if model_dtype is not None:
            for k, v in list(inputs.items()):
                if torch.is_tensor(v) and v.is_floating_point():
                    inputs[k] = v.to(dtype=model_dtype)
        return inputs

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer

        ratio = float(self.loraplus_lr_ratio or 1.0)
        if ratio <= 0:
            raise ValueError("loraplus_lr_ratio must be > 0")
        if abs(ratio - 1.0) < 1e-6:
            return super().create_optimizer()

        lr = self.args.learning_rate
        params_a = []
        params_b = []
        params_other = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "lora_B" in name:
                params_b.append(param)
            elif "lora_A" in name:
                params_a.append(param)
            else:
                params_other.append(param)

        if not params_a and not params_b:
            return super().create_optimizer()

        try:
            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
        except Exception:  # pragma: no cover - compatibility
            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args)

        optimizer_kwargs = dict(optimizer_kwargs)
        optimizer_kwargs.pop("lr", None)

        weight_decay = self.args.weight_decay
        groups = []
        if params_a:
            groups.append({"params": params_a, "lr": lr, "weight_decay": weight_decay})
        if params_b:
            groups.append({"params": params_b, "lr": lr * ratio, "weight_decay": weight_decay})
        if params_other:
            groups.append({"params": params_other, "lr": lr, "weight_decay": weight_decay})

        self.optimizer = optimizer_cls(groups, **optimizer_kwargs)
        return self.optimizer


def copy_required_hf_files_for_qwen_asr(src_dir: str, dst_dir: str):
    os.makedirs(dst_dir, exist_ok=True)
    required = [
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "chat_template.json",
        "merges.txt",
        "vocab.json",
    ]
    for fn in required:
        src = os.path.join(src_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst_dir, fn))


_DEFAULT_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def parse_lora_targets(raw: str) -> List[str]:
    if not raw:
        return list(_DEFAULT_LORA_TARGETS)
    parts = [p.strip() for p in raw.split(",")]
    return [p for p in parts if p]


def find_lora_targets(model, candidates: List[str], scope: str) -> List[str]:
    present = set()
    for name, _ in model.named_modules():
        if scope == "thinker" and not name.startswith("thinker."):
            continue
        base = name.split(".")[-1]
        if base in candidates:
            present.add(base)
    return [m for m in candidates if m in present]


def _filter_kwargs_for(fn, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except Exception:
        return dict(kwargs)
    allowed = {}
    for k, v in kwargs.items():
        if k in sig.parameters:
            allowed[k] = v
    return allowed


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def fix_generation_config(model):
    """Fix generation_config to avoid validation errors when saving."""
    if hasattr(model, "generation_config"):
        gc = model.generation_config
        # If do_sample is False, reset sampling params to defaults to avoid validation error
        if not getattr(gc, "do_sample", True):
            gc.temperature = 1.0
            gc.top_p = 1.0
            gc.top_k = 50


def read_jsonl(path: str) -> Iterable[dict]:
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


def build_wer_normalizer(lower: bool, remove_punct: bool, use_hindi_normalizer: bool = False):
    if use_hindi_normalizer:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
        from hindi_normalizer import get_normalizer
        return get_normalizer(lowercase=lower, remove_punctuation=remove_punct)

    try:
        from jiwer import Compose, RemoveMultipleSpaces, Strip, ToLowerCase, RemovePunctuation
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("jiwer is required for WER. Install with: pip install -U jiwer") from exc

    steps = [Strip(), RemoveMultipleSpaces()]
    if remove_punct:
        steps.insert(0, RemovePunctuation())
    if lower:
        steps.insert(0, ToLowerCase())
    return Compose(steps)


def compute_wer(asr_wrapper, eval_file: str, batch_size: int, lower: bool, remove_punct: bool, limit: int, dump_pred: str, use_hindi_normalizer: bool = False):
    try:
        from jiwer import wer
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("jiwer is required for WER. Install with: pip install -U jiwer") from exc

    normalizer = build_wer_normalizer(lower=lower, remove_punct=remove_punct, use_hindi_normalizer=use_hindi_normalizer)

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

    print(f"[wer] score={score:.4f} samples={len(refs)}")

    if dump_pred:
        with open(dump_pred, "w", encoding="utf-8") as f:
            for row in to_dump:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return score


def is_adapter_dir(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "adapter_config.json"))


class WERCheckpointCallback(TrainerCallback):
    def __init__(
        self,
        asr_wrapper,
        eval_file: str,
        batch_size: int,
        lower: bool,
        remove_punct: bool,
        limit: int,
        dump_pred: str,
        patience: int,
        min_delta: float,
        best_dir: str,
        base_model_path: str,
        save_best: bool,
        use_hindi_normalizer: bool = False,
    ):
        self.asr_wrapper = asr_wrapper
        self.eval_file = eval_file
        self.batch_size = batch_size
        self.lower = lower
        self.remove_punct = remove_punct
        self.limit = limit
        self.dump_pred = dump_pred
        self.patience = patience
        self.min_delta = min_delta
        self.best_dir = best_dir
        self.base_model_path = base_model_path
        self.save_best = save_best
        self.use_hindi_normalizer = use_hindi_normalizer
        self.trigger_on_save = False
        self.best_wer = None
        self.best_step = None
        self.bad_count = 0

    def _save_best(self, model, args, state):
        best_dir = self.best_dir or os.path.join(args.output_dir, "best-wer")
        os.makedirs(best_dir, exist_ok=True)
        model.save_pretrained(best_dir, safe_serialization=True)
        copy_required_hf_files_for_qwen_asr(self.base_model_path, best_dir)
        self.best_dir = best_dir
        self.best_step = state.global_step

    def _run_wer(self, args: TrainingArguments, state, control, model):
        if args.process_index != 0:
            return control

        if model is None:
            return control

        # Ensure wrapper uses current model
        self.asr_wrapper.model = model
        was_training = self.asr_wrapper.model.training
        self.asr_wrapper.model.eval()
        with torch.inference_mode():
            score = compute_wer(
                self.asr_wrapper,
                eval_file=self.eval_file,
                batch_size=max(1, self.batch_size),
                lower=self.lower,
                remove_punct=self.remove_punct,
                limit=self.limit,
                dump_pred=self.dump_pred,
                use_hindi_normalizer=self.use_hindi_normalizer,
            )
        if was_training:
            self.asr_wrapper.model.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        improved = self.best_wer is None or (self.best_wer - score) > self.min_delta
        if improved:
            self.best_wer = score
            self.bad_count = 0
            if self.save_best:
                self._save_best(model, args, state)
            print(f"[wer] new best={score:.4f} at step={state.global_step}")
        else:
            self.bad_count += 1
            print(f"[wer] no improvement (best={self.best_wer:.4f}) bad_count={self.bad_count}")
            if self.patience > 0 and self.bad_count >= self.patience:
                print("[wer] early stopping triggered")
                control.should_training_stop = True

        return control

    def on_evaluate(self, args: TrainingArguments, state, control, **kwargs):
        if self.trigger_on_save:
            return control
        model = kwargs.get("model", None)
        return self._run_wer(args, state, control, model)

    def on_save(self, args: TrainingArguments, state, control, **kwargs):
        if not self.trigger_on_save:
            return control
        model = kwargs.get("model", None)
        return self._run_wer(args, state, control, model)


class MakeEveryCheckpointInferableCallback(TrainerCallback):
    def __init__(self, base_model_path: str):
        self.base_model_path = base_model_path

    def on_save(self, args: TrainingArguments, state, control, **kwargs):
        if args.process_index != 0:
            return control

        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt_dir):
            ckpt_dir = kwargs.get("checkpoint", ckpt_dir)

        copy_required_hf_files_for_qwen_asr(self.base_model_path, ckpt_dir)
        return control


def parse_args():
    p = argparse.ArgumentParser("Qwen3-ASR Finetuning")

    # Paths
    p.add_argument("--model_path", type=str, default="Qwen/Qwen3-ASR-1.7B")
    p.add_argument("--train_file", type=str, default="train.jsonl")
    p.add_argument("--eval_file", type=str, default="")
    p.add_argument("--output_dir", type=str, default="./qwen3-asr-finetuning-out")

    # Audio
    p.add_argument("--sr", type=int, default=16000)

    # Train hyper-params
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_acc", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--log_steps", type=int, default=10)
    p.add_argument("--lr_scheduler_type", type=str, default="linear")
    p.add_argument("--warmup_ratio", type=float, default=0.02)
    p.add_argument("--gradient_checkpointing", type=int, default=0)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--label_smoothing_factor", type=float, default=0.0)

    # DataLoader
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--pin_memory", type=int, default=1)
    p.add_argument("--persistent_workers", type=int, default=1)
    p.add_argument("--prefetch_factor", type=int, default=2)

    # Save
    p.add_argument("--save_strategy", type=str, default="steps")
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--save_total_limit", type=int, default=5)
    p.add_argument("--eval_steps", type=int, default=0, help="Override eval steps (0 = use save_steps)")
    p.add_argument("--eval_batch_size", type=int, default=0, help="Override eval batch size (0 = use batch_size)")

    # Resume
    p.add_argument("--resume_from", type=str, default="")
    p.add_argument("--resume", type=int, default=0)

    # LoRA (optional)
    p.add_argument("--lora", type=int, default=0, help="Enable LoRA adapters")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=float, default=32.0)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lora_bias", type=str, default="none")
    p.add_argument("--lora_target_modules", type=str, default="")
    p.add_argument("--lora_scope", type=str, default="thinker", help="thinker or all")
    p.add_argument("--lora_merge_on_end", type=int, default=0, help="Merge LoRA into base and save")
    p.add_argument("--lora_adapter_name", type=str, default="default")
    p.add_argument("--lora_use_dora", type=int, default=0, help="Enable DoRA if supported by PEFT")
    p.add_argument("--lora_use_adalora", type=int, default=0, help="Enable AdaLoRA if supported by PEFT")
    p.add_argument("--loraplus_lr_ratio", type=float, default=1.0, help="LoRA+ lr ratio for lora_B / lora_A")

    # QLoRA / k-bit
    p.add_argument("--load_in_4bit", type=int, default=0)
    p.add_argument("--bnb_4bit_quant_type", type=str, default="nf4")
    p.add_argument("--bnb_4bit_compute_dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--bnb_4bit_use_double_quant", type=int, default=1)

    # Post-training WER eval
    p.add_argument("--post_eval_wer", type=int, default=0)
    p.add_argument("--wer_batch_size", type=int, default=1)
    p.add_argument("--wer_lower", type=int, default=0)
    p.add_argument("--wer_remove_punct", type=int, default=0)
    p.add_argument("--wer_limit", type=int, default=0)
    p.add_argument("--wer_dump_pred", type=str, default="")
    p.add_argument("--wer_best", type=int, default=0, help="Track best WER and save checkpoint")
    p.add_argument("--wer_best_dir", type=str, default="")
    p.add_argument("--wer_patience", type=int, default=2)
    p.add_argument("--wer_use_hindi_normalizer", type=int, default=0, help="Use HindiNormalizer from scripts/hindi_normalizer.py for WER (matches benchmark_eval.py)")
    p.add_argument("--wer_min_delta", type=float, default=0.0)
    p.add_argument("--wer_on_save", type=int, default=0, help="Compute WER on save instead of HF eval")
    p.add_argument("--disable_hf_eval", type=int, default=0, help="Disable HF eval loop (use WER only)")

    return p.parse_args()


def main():
    args_cli = parse_args()

    if not args_cli.train_file:
        raise ValueError("TRAIN_FILE is required (json/jsonl). Needs fields: audio, text, optional prompt")

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    quant_config = None
    if args_cli.load_in_4bit == 1:
        if BitsAndBytesConfig is None:
            raise ImportError("bitsandbytes/transformers are required for QLoRA. Install bitsandbytes.")
        if args_cli.bnb_4bit_compute_dtype == "fp16":
            compute_dtype = torch.float16
        elif args_cli.bnb_4bit_compute_dtype == "fp32":
            compute_dtype = torch.float32
        else:
            if not use_bf16:
                print("[warn] bf16 not supported on this GPU; falling back to fp16 for 4-bit compute")
                compute_dtype = torch.float16
            else:
                compute_dtype = torch.bfloat16
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=args_cli.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=(args_cli.bnb_4bit_use_double_quant == 1),
        )

    asr_wrapper = Qwen3ASRModel.from_pretrained(
        args_cli.model_path,
        dtype=compute_dtype,
        device_map=None,
        **({"quantization_config": quant_config} if quant_config is not None else {}),
    )
    model = asr_wrapper.model
    processor = asr_wrapper.processor

    if args_cli.gradient_checkpointing == 1 and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "config"):
        model.config.use_cache = False

    if args_cli.load_in_4bit == 1:
        if prepare_model_for_kbit_training is None:
            raise ImportError("peft is required for QLoRA. Install with: pip install -U peft")
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=(args_cli.gradient_checkpointing == 1),
        )

    model.generation_config = GenerationConfig.from_model_config(model.config)

    if args_cli.lora == 1:
        if get_peft_model is None or LoraConfig is None:
            raise ImportError("peft is required for LoRA. Install with: pip install -U peft")
        if args_cli.lora_scope not in ("thinker", "all"):
            raise ValueError("--lora_scope must be 'thinker' or 'all'")
        targets = parse_lora_targets(args_cli.lora_target_modules)
        found = find_lora_targets(model, targets, args_cli.lora_scope)
        if not found:
            raise ValueError(
                "No LoRA target modules found. "
                "Check --lora_target_modules or set --lora_scope=all."
            )
        lora_kwargs = dict(
            r=args_cli.lora_r,
            lora_alpha=args_cli.lora_alpha,
            lora_dropout=args_cli.lora_dropout,
            target_modules=found,
            bias=args_cli.lora_bias,
            task_type="CAUSAL_LM",
        )
        if args_cli.lora_use_dora == 1:
            lora_kwargs["use_dora"] = True

        if args_cli.lora_use_adalora == 1:
            if AdaLoraConfig is None:
                raise ImportError("AdaLoRA is not available in your PEFT version")
            lora_cfg = AdaLoraConfig(**_filter_kwargs_for(AdaLoraConfig, lora_kwargs))
        else:
            lora_cfg = LoraConfig(**_filter_kwargs_for(LoraConfig, lora_kwargs))
        adapter_name = str(args_cli.lora_adapter_name or "default")
        try:
            model = get_peft_model(model, lora_cfg, adapter_name=adapter_name)
        except TypeError as exc:
            msg = str(exc)
            if "module name should be a string" in msg:
                raise RuntimeError(
                    "LoRA injection failed with adapter_name type error. "
                    "This is usually a PEFT/Transformers version mismatch. "
                    "Try: pip install -U peft==0.18.1 transformers==4.57.6"
                ) from exc
            raise
        if args_cli.lora_scope == "thinker":
            print(f"[lora] scope=thinker targets={found}")
        else:
            print(f"[lora] scope=all targets={found}")
        model.print_trainable_parameters()
        asr_wrapper.model = model

    # Patch forward AFTER potential PEFT wrapping to ensure proper gradient flow
    patch_outer_forward(model)

    # Load train and eval separately to allow different column schemas
    train_ds = load_dataset("json", data_files=args_cli.train_file, split="train")
    raw_ds = DatasetDict({"train": train_ds})
    if args_cli.eval_file:
        eval_ds = load_dataset("json", data_files=args_cli.eval_file, split="train")
        raw_ds["validation"] = eval_ds
    ds = raw_ds.map(make_preprocess_fn_prefix_only(processor), num_proc=1)

    keep = {"prompt", "audio", "target", "prefix_text", "augment"}
    for split in ds.keys():
        drop = [c for c in ds[split].column_names if c not in keep]
        if drop:
            ds[split] = ds[split].remove_columns(drop)

    collator = DataCollatorForQwen3ASRFinetuning(processor=processor, sampling_rate=args_cli.sr)

    do_hf_eval = bool(args_cli.eval_file) and args_cli.disable_hf_eval == 0
    eval_strategy = "steps" if do_hf_eval else "no"

    use_fp16 = compute_dtype == torch.float16
    use_bf16_flag = compute_dtype == torch.bfloat16

    training_args = TrainingArguments(
        output_dir=args_cli.output_dir,
        per_device_train_batch_size=args_cli.batch_size,
        per_device_eval_batch_size=args_cli.eval_batch_size if args_cli.eval_batch_size > 0 else args_cli.batch_size,
        gradient_accumulation_steps=args_cli.grad_acc,
        learning_rate=args_cli.lr,
        num_train_epochs=args_cli.epochs,
        logging_steps=args_cli.log_steps,
        lr_scheduler_type=args_cli.lr_scheduler_type,
        warmup_ratio=args_cli.warmup_ratio,
        weight_decay=args_cli.weight_decay,
        label_smoothing_factor=args_cli.label_smoothing_factor,
        gradient_checkpointing=(args_cli.gradient_checkpointing == 1),
        dataloader_num_workers=args_cli.num_workers,
        dataloader_pin_memory=(args_cli.pin_memory == 1),
        dataloader_persistent_workers=(args_cli.persistent_workers == 1),
        dataloader_prefetch_factor=args_cli.prefetch_factor if args_cli.num_workers > 0 else None,
        save_strategy=args_cli.save_strategy,
        save_steps=args_cli.save_steps,
        save_total_limit=args_cli.save_total_limit,
        save_safetensors=True,
        eval_strategy=eval_strategy,
        eval_steps=args_cli.eval_steps if args_cli.eval_steps > 0 else args_cli.save_steps,
        do_eval=do_hf_eval,
        bf16=use_bf16_flag,
        fp16=use_fp16,
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        report_to="none",
    )

    callbacks = [MakeEveryCheckpointInferableCallback(base_model_path=args_cli.model_path)]

    if args_cli.wer_best == 1 and args_cli.eval_file:
        wer_cb = WERCheckpointCallback(
            asr_wrapper=asr_wrapper,
            eval_file=args_cli.eval_file,
            batch_size=args_cli.wer_batch_size,
            lower=(args_cli.wer_lower == 1),
            remove_punct=(args_cli.wer_remove_punct == 1),
            limit=args_cli.wer_limit,
            dump_pred=args_cli.wer_dump_pred,
            patience=args_cli.wer_patience,
            min_delta=args_cli.wer_min_delta,
            best_dir=args_cli.wer_best_dir,
            base_model_path=args_cli.model_path,
            save_best=True,
            use_hindi_normalizer=(args_cli.wer_use_hindi_normalizer == 1),
        )
        wer_cb.trigger_on_save = (args_cli.wer_on_save == 1) or (not do_hf_eval)
        callbacks.append(wer_cb)

    trainer = CastFloatInputsTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation", None) if do_hf_eval else None,
        data_collator=collator,
        tokenizer=processor.tokenizer,
        callbacks=callbacks,
        loraplus_lr_ratio=args_cli.loraplus_lr_ratio,
    )

    resume_from = (args_cli.resume_from or "").strip()
    if not resume_from and args_cli.resume == 1:
        resume_from = find_latest_checkpoint(training_args.output_dir) or ""

    if resume_from:
        if trainer.args.process_index == 0:
            print(f"[resume] resume_from_checkpoint = {resume_from}")
        trainer.train(resume_from_checkpoint=resume_from)
    else:
        trainer.train()

    if args_cli.lora == 1 and args_cli.lora_merge_on_end == 1:
        if trainer.args.process_index == 0:
            print("[lora] merging adapters into base model for final export")
            merged_dir = os.path.join(args_cli.output_dir, "merged")
            best_dir = args_cli.wer_best_dir or os.path.join(args_cli.output_dir, "best-wer")
            if args_cli.wer_best == 1 and os.path.isdir(best_dir):
                if get_peft_model is None:
                    raise ImportError("peft is required for LoRA merge. Install with: pip install -U peft")
                from peft import PeftModel

                base_wrapper = Qwen3ASRModel.from_pretrained(
                    args_cli.model_path,
                    dtype=torch.bfloat16 if use_bf16 else torch.float16,
                    device_map=None,
                )
                base_model = base_wrapper.model
                if is_adapter_dir(best_dir):
                    merged = PeftModel.from_pretrained(base_model, best_dir).merge_and_unload()
                    fix_generation_config(merged)
                    merged.save_pretrained(merged_dir, safe_serialization=True)
                    copy_required_hf_files_for_qwen_asr(args_cli.model_path, merged_dir)
                else:
                    merged = Qwen3ASRModel.from_pretrained(
                        best_dir,
                        dtype=torch.bfloat16 if use_bf16 else torch.float16,
                        device_map=None,
                    ).model
                    fix_generation_config(merged)
                    merged.save_pretrained(merged_dir, safe_serialization=True)
                    copy_required_hf_files_for_qwen_asr(best_dir, merged_dir)
            else:
                merged = unwrap_model(trainer.model).merge_and_unload()
                fix_generation_config(merged)
                merged.save_pretrained(merged_dir, safe_serialization=True)
                copy_required_hf_files_for_qwen_asr(args_cli.model_path, merged_dir)

    if args_cli.post_eval_wer == 1 and args_cli.eval_file:
        if trainer.args.process_index == 0:
            try:
                asr_wrapper.model = unwrap_model(trainer.model)
                asr_wrapper.model.eval()
                with torch.inference_mode():
                    compute_wer(
                        asr_wrapper,
                        eval_file=args_cli.eval_file,
                        batch_size=max(1, args_cli.wer_batch_size),
                        lower=(args_cli.wer_lower == 1),
                        remove_punct=(args_cli.wer_remove_punct == 1),
                        limit=args_cli.wer_limit,
                        dump_pred=args_cli.wer_dump_pred,
                        use_hindi_normalizer=(args_cli.wer_use_hindi_normalizer == 1),
                    )
            except Exception as exc:
                print(f"[wer] failed: {exc}")


if __name__ == "__main__":
    main()
