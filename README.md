# Vaani ASR — Hindi Fine-Tuning for Qwen3-ASR-0.6B

Fine-tuning, evaluation, and benchmarking codebase for improving Hindi Speech-to-Text (STT) on [`Qwen/Qwen3-ASR-0.6B`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) using LoRA on the [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) dataset.

- **Blog post:** [Finetuning Qwen STT Model for Hindi Language](https://antash.dev/blog/finetuning-qwen-stt)
- **Fine-tuned model (merged):** [`antash420/qwen3-asr-0.6b-hindi`](https://huggingface.co/antash420/qwen3-asr-0.6b-hindi)

## Benchmark Results (IndicVoices Hindi — 4,740 samples)

| System | WER | CER |
|---|---:|---:|
| Sarvam Saaras v3 | **17.12%** | 8.82% |
| **Qwen3-ASR-0.6B + LoRA (5hr optimized, merged)** | **24.67%** | **12.43%** |
| Azure Speech | 29.22% | 20.06% |
| Qwen3-ASR-0.6B Base | 31.17% | 18.57% |
| Whisper Large v3 | 44.58% | 28.73% |
| Whisper Medium | 113.53% | 101.59% |

## Best Fine-Tuning Configuration

Trained on a ~5-hour Hindi subset (2,215 utterances) of `ai4bharat/IndicVoices` on a single 24 GB VRAM GPU:

- **Method:** LoRA (`r=64`, `alpha=128`, `dropout=0.1`, target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)
- **Learning rate:** `1e-4` (linear schedule)
- **Epochs:** 3 (`batch_size=4`, `grad_acc=4`)
- **Training command:**

```bash
python Qwen3-ASR/finetuning/qwen3_asr_sft.py \
    --model_path Qwen/Qwen3-ASR-0.6B \
    --train_file data/hindi_5hr/train.jsonl \
    --eval_file data/hindi/eval.jsonl \
    --output_dir ./output/hindi-5hr-optimized \
    --batch_size 4 \
    --grad_acc 4 \
    --lr 1e-4 \
    --epochs 3 \
    --lora 1 \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_dropout 0.1 \
    --save_steps 100 \
    --wer_best 1 \
    --wer_batch_size 4 \
    --wer_patience 3 \
    --lora_merge_on_end 1
```

## Repository Structure

```text
.
├── Qwen3-ASR/                # Qwen3-ASR codebase (based on upstream c17a131) with LoRA/WER SFT extensions
├── patches/
│   └── qwen3-asr-local.patch # Exact diff of local modifications on top of QwenLM/Qwen3-ASR@c17a131
├── scripts/                  # Data preparation, experiment runner, and benchmark evaluation scripts
├── docs/                     # Experiment logs, optimization journey, runbook, and blog draft
├── results/                  # Full evaluation outputs (IndicVoices & FLEURS JSONs + markdown analyses)
├── eval_base_wer.py          # Early baseline WER script
└── stt.ipynb                 # Exploratory notebook
```

## Quick Inference

```python
import torch
from qwen_asr import Qwen3ASRModel

model = Qwen3ASRModel.from_pretrained(
    "antash420/qwen3-asr-0.6b-hindi",
    dtype=torch.bfloat16,
    device_map="cuda:0",
)

results = model.transcribe(audio="sample.wav", language="Hindi")
print(results[0].text)
```

## Documentation

- [`docs/optimization_journey_simple.md`](docs/optimization_journey_simple.md) — Chronological summary of all experiments (LoRA, QLoRA, 10hr scaling, punctuation, short-utterance balancing, decoding controls)
- [`docs/model.md`](docs/model.md) — Hyperparameters, training/eval commands, and experiment comparison table
- [`docs/benchmarking.md`](docs/benchmarking.md) — Evaluation setup across IndicVoices and FLEURS
- [`docs/iv_optimization_runbook.md`](docs/iv_optimization_runbook.md) — Reproducible experiment runbook
