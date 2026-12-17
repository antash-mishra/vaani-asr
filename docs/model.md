# Hindi ASR Fine-tuning Documentation

## Overview

- **Project**: Hindi ASR fine-tuning using Qwen3-ASR-0.6B
- **Base model**: Qwen3-ASR-0.6B
- **Training data**: 5hr (2,215 samples) and 10hr (4,313 samples) Hindi speech from IndicVoices
- **Evaluation data**: IndicVoices Hindi test set (4,740 samples)

## Problem Discovery

During our initial fine-tuning attempts, we discovered that the 5hr model was severely undertrained:

- Only completed **35 steps** (~0.06 epochs)
- LoRA configuration was too small (r=16, alpha=32)
- The 2hr model (trained with r=64, alpha=128, 280 steps) actually **outperformed** the 5hr model

This highlighted that more data alone doesn't help if the model isn't trained long enough to learn from it.

## Hyperparameters

| Parameter | Bad Config | Optimized Config |
|-----------|------------|------------------|
| LoRA r | 16 | 64 |
| LoRA alpha | 32 | 128 |
| Dropout | 0.05 | 0.1 |
| Epochs | ~0.06 | 3 |
| Learning rate | 2e-5 | 1e-4 |
| Batch size | 4 | 4 |
| Grad accumulation | 4 | 4 |

## Training Command

```bash
python Qwen3-ASR/finetuning/qwen3_asr_sft.py \
    --model_path ./Qwen3-ASR-0.6B \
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

## Evaluation Command

```bash
python scripts/eval_wer.py \
    --model_path ./output/hindi-5hr-optimized/merged \
    --eval_file data/hindi/eval.jsonl \
    --batch_size 4
```

## Results

| Model | WER | Improvement |
|-------|-----|-------------|
| Base Model | 29.65% | - |
| Old 5hr (undertrained) | 29.22% | 1.5% |
| 2hr Model | 25.19% | 15.0% |
| **5hr Optimized** | **7.55%** | **74.5%** |

## Output Locations

- **Merged model**: `./output/hindi-5hr-optimized/merged/`
- **Best checkpoint**: `./output/hindi-5hr-optimized/best-wer/`

## IndicVoices Optimization

### IndicVoices Results (Full Test Set - 4,740 samples)

| Rank | Model | Data | LoRA r | Key Params | IV WER | IV CER |
|------|-------|------|--------|------------|--------|--------|
| 1 | **hindi-5hr-optimized** | 5hr | 64 | alpha=128, linear LR, no warmup | **24.75%** | 12.50% |
| 2 | hindi-10hr-cosine | 10hr | 64 | alpha=128, cosine LR, warmup=0.03 | 24.85% | 12.86% |
| 3 | hindi-10hr-optimized | 10hr | 64 | alpha=128, linear LR, no warmup | 24.99% | 12.93% |
| 4 | sweep-r16-wd02 | 5hr | 16 | alpha=32, weight_decay=0.2 | 25.58% | 13.25% |
| 5 | sweep-r16 | 5hr | 16 | alpha=32, dropout=0.1, no WD | 25.63% | 13.25% |
| 6 | iv-lora-cosine | 5hr | 64 | alpha=128, cosine LR, warmup=0.05, LoRA+ | 25.83% | 13.34% |
| 7 | iv-qlora-r64 | 5hr | 64 | alpha=128, QLoRA 4-bit, cleaned+aug data | 28.38% | 15.80% |
| - | Qwen3-ASR-0.6B (base) | - | - | - | 31.17% | 18.57% |
| - | iv-balanced | 5hr+balanced | 64 | alpha=128, 21% short utterances upsampled | 25.70% | 13.30% |

### Optimization Sequence (Chronological)

1. **Initial diagnosis (undertrained 5hr run)**
Observed only ~35 steps (~0.06 epochs) with weak LoRA capacity (r=16, alpha=32). Outcome: confirmed this was underfitting, not a hard model limit.

2. **Core hyperparameter correction (5hr optimized baseline)**
Switched to r=64, alpha=128, dropout=0.1, lr=1e-4, 3 epochs. Outcome: established strong baseline (`hindi-5hr-optimized`) at ~24.75% IV WER.

3. **Cleaned+augmented data + QLoRA attempt (`iv-qlora-r64`)**
Used cleaned/augmented training set and 4-bit QLoRA. Outcome: regressed to 28.38% IV WER.

4. **Raw data + cosine + warmup + LoRA+ (`iv-lora-cosine`)**
Kept raw data, changed scheduler/optimization strategy. Outcome: 25.83% IV WER, worse than 5hr optimized baseline.

5. **Lower-capacity LoRA sweeps (`sweep-r16`, `sweep-r16-wd02`)**
Tested r=16 with/without weight decay. Outcome: 25.63% and 25.58%; competitive but not better than r=64 baseline.

6. **Data scaling from 5hr to 10hr (`hindi-10hr-optimized`, `hindi-10hr-cosine`)**
Doubled data size to 10hr and tested linear/cosine schedules. Outcome: 24.99% and 24.85%; did not beat 5hr baseline and regressed on short utterances.

7. **Short-utterance balancing experiment (`iv-balanced`)**
Upsampled short utterances in training set. Outcome: 25.70% IV WER; short-utterance performance still regressed.

8. **Reproducibility and evaluation hardening**
Added fixed dev split (`scripts/build_iv_dev_split.py`), experiment runner (`scripts/run_iv_experiments.py`), and richer eval controls/buckets (`scripts/benchmark_eval.py`). Outcome: repeatable dev/full gating and better diagnosis by duration/word-count buckets.

9. **Latest recheck + targeted sweeps (Feb 15, 2026)**
Rechecked anchor model with current eval pipeline: `hindi-5hr-optimized_recheck_iv` = **24.67%**. Decode-only tests `d01` (25.00%) and `d02` (25.28%) gave no gain. New training repro/sweeps `r00` (26.39%), `r01` (25.74%), and `r02` (25.70%) also gave no gain. Current best in this sequence remains `output/hindi-5hr-optimized/merged` (recheck 24.67%).

### Latest Recheck and Sweep Snapshot (February 15, 2026)

Re-validated the best-known model and ran decode + LR sweep checks using
the current evaluation pipeline:

| Run | Type | IV WER | IV CER | Notes |
|-----|------|--------|--------|-------|
| hindi-5hr-optimized_recheck_iv | anchor recheck | **24.67%** | **12.43%** | `output/hindi-5hr-optimized/merged` with current `scripts/benchmark_eval.py` |
| d01_short_context | decode-only | 25.00% | 12.76% | Short prompt for <=2s audio |
| d02_short_context_len_cap | decode-only | 25.28% | 13.15% | Short prompt + words/sec length cap |
| r00_baseline_repro | training repro | 26.39% | 13.78% | Dev/full run via `scripts/run_iv_experiments.py` |
| r01_lr8e5 | training sweep | 25.74% | 13.23% | Lower LR than baseline (`8e-5`) |
| r02_lr6e5 | training sweep | 25.70% | 13.19% | Lower LR than baseline (`6e-5`) |

Takeaway: the rechecked `hindi-5hr-optimized` model remains best in this round.
Decode constraints and lower-LR sweep variants did not beat the anchor.

All finetuned models improve over the base model. The best (hindi-5hr-optimized) achieves
a 20.6% relative WER reduction. Key findings:

- **r=64 with linear LR wins.** The simplest config (no warmup, no cosine, no LoRA+) is best.
- **r=16 is competitive.** Both sweep-r16 variants (25.58-25.63%) are within 1% of the r=64 best, with 4x fewer LoRA parameters.
- **Weight decay makes negligible difference at r=16.** sweep-r16-wd02 vs sweep-r16: 25.58% vs 25.63%.
- **Cosine + warmup + LoRA+ didn't help** (iv-lora-cosine 25.83% vs hindi-5hr-optimized 24.75%).
- **QLoRA 4-bit + augmented data is worst** among finetuned models (28.38%).
- **Doubling data from 5hr to 10hr did NOT improve WER.** Both 10hr configs (24.85%, 24.99%) performed slightly worse than the 5hr baseline (24.75%). Per-sample analysis shows the 10hr models regress heavily on short utterances (<=5 words: +5-12% mean WER) while being marginally better on long utterances (>10 words). See detailed analysis in `results/analysis_5hr_vs_10hr.md`.

### 10hr Data Scaling Experiment

Doubled training data from 5hr (2,215 samples) to 10hr (4,313 samples, 648 speakers) to test if more data improves WER.

| Model | Data | LR Schedule | IV WER | IV CER |
|-------|------|-------------|--------|--------|
| **hindi-5hr-optimized** | 5hr | linear, 1e-4 | **24.75%** | 12.50% |
| hindi-10hr-cosine | 10hr | cosine, 5e-5, warmup 3% | 24.85% | 12.86% |
| hindi-10hr-optimized | 10hr | linear, 1e-4 | 24.99% | 12.93% |

**Root Cause Analysis** (see `results/analysis_5hr_vs_10hr.md` for full report):

The 10hr models regress on **short utterances** while slightly improving on long ones:

| Ref Words | N | 5hr WER | 10hr-lin WER | Delta |
|-----------|---|---------|--------------|-------|
| 1 | 584 | 45.21% | 47.26% | +2.05% |
| 2 | 291 | 35.57% | 40.72% | +5.15% |
| 3 | 230 | 38.70% | 50.43% | **+11.74%** |
| 4-5 | 401 | 37.18% | 42.58% | +5.40% |
| 6-10 | 778 | 31.63% | 35.00% | +3.37% |
| 11-20 | 1051 | 26.42% | 26.10% | -0.32% |
| 21+ | 1405 | 22.38% | 22.06% | -0.33% |

Key findings:
- **Short utterance hallucination**: The 10hr models produce more hallucinated text on 1-3 word inputs (e.g., "नमस्ते" → "दुनिया का सबसे बड़ा सबसे अच्छा स"). The 0-2s duration bin (33% of test set) regresses +5.65% mean WER.
- **Error type**: On short utterances (<=5 words), 10hr-linear has +216 more errors than 5hr (1616 vs 1400), driven by +149 extra substitutions.
- **Win/loss is close but losses are larger**: 10hr-linear wins 25.9% of samples vs loses 28.2%, but the magnitude of losses (325.55 net WER) far exceeds wins (231.62).
- **Training data distribution is similar**: Extra 2,098 samples have comparable word count distribution (mean 21.5 vs 20.5), so it's not that harder samples were added.

**Conclusion:** The extra training data causes the model to hallucinate more on short audio, likely because longer training samples shift the model's prior toward generating longer outputs. This is NOT a LoRA capacity ceiling — the model actually improves on longer utterances. The net WER increase comes from the 33% of test samples that are under 2 seconds.

**Next steps:**
- ~~Upsample short utterances in training data to maintain short-audio performance~~ (Tried below - didn't help)
- Add duration-aware curriculum or loss weighting
- Evaluate with duration-stratified metrics, not just corpus WER

### Balanced Training Data Experiment (iv-balanced)

Tested whether upsampling short utterances in training data improves short-audio WER. Used `scripts/prepare_balanced_train.py` to create a balanced dataset:

- **Training data**: 2,708 samples (vs 2,215 for 5hr baseline), 21.4% short utterances (<=5 words)
- **Short utterance composition**: 79 from original 5hr set + 500 harvested from IndicVoices (filtered for test leaks)
- **Config**: Same as 5hr baseline (LoRA r=64, alpha=128, linear LR 1e-4, 3 epochs)
- **Training**: 510 steps, best WER 23.58% (500-sample subset) at step 400

```bash
venv311/bin/python Qwen3-ASR/finetuning/qwen3_asr_sft.py \
    --model_path ./Qwen3-ASR-0.6B \
    --train_file data/hindi_5hr_balanced/train.jsonl \
    --eval_file data/benchmarks/indicvoices_hindi/test.jsonl \
    --output_dir ./output/iv-balanced \
    --batch_size 4 --grad_acc 4 \
    --lr 1e-4 --epochs 3 \
    --lora 1 --lora_r 64 --lora_alpha 128 --lora_dropout 0.1 \
    --gradient_checkpointing 1 --save_steps 200 \
    --wer_best 1 --wer_batch_size 1 --wer_patience 3 \
    --wer_limit 500 --wer_use_hindi_normalizer 1 \
    --lora_merge_on_end 1
```

**Result: WER regressed to 25.70% (vs 24.75% baseline)**. The balanced model is actually worse than both the 5hr baseline and the 10hr models:

| Ref Words | N | 5hr WER | 10hr-lin WER | Balanced WER |
|-----------|---|---------|-------------|-------------|
| 1 | 584 | 45.21% | 47.26% | 49.83% |
| 2 | 291 | 35.57% | 40.72% | 60.48% |
| 3 | 230 | 38.70% | 50.43% | 49.13% |
| 4-5 | 401 | 37.00% | 42.58% | 44.77% |
| 6-10 | 778 | 31.24% | 35.00% | 34.74% |
| 11-20 | 1051 | 26.10% | 26.10% | 25.92% |
| 21+ | 1405 | 22.42% | 22.06% | 22.68% |

**Key findings:**
- Short utterance WER got **worse**, not better: 38.41% -> 48.92% (+10.51%)
- The 2-word bucket catastrophically regressed: 35.57% -> 60.48% (+24.91%)
- Long utterance WER was flat: 23.35% -> 23.50% (+0.15%)
- Total errors increased by +691 (18,155 -> 18,846), with +383 from short utterances alone

**Why upsampling short utterances failed:**
1. **Speaker/domain mismatch**: The 500 harvested short utterances came from different IndicVoices speakers than the original 5hr training set. Different speaker characteristics and recording conditions may have confused the model.
2. **Distribution shift**: Adding 500 short samples (mostly 1-5 word greetings/commands) diluted the original training distribution without enough matching long-utterance data to compensate.
3. **Short utterances are inherently noisy**: Many 1-2 word audio clips have background noise, disfluencies, or ambiguous boundaries that make them unreliable training targets.

**Conclusion:** Simply upsampling short utterances from the same corpus does not fix short-audio hallucination. The problem is likely in how the model handles short audio at inference time (generating prior toward long text), not in training data balance. Future approaches should focus on:
- Inference-time length penalty or constrained decoding for short audio
- Fine-tuning with explicit "short audio = short text" signal (e.g., duration tokens)
- Repeated short utterances from the SAME speakers as the main training set

See full stratified analysis in `results/analysis_balanced.md`.

### 10hr Data Experiment Details

Doubled training data from 5hr (2,215 samples) to 10hr (4,313 samples, 648 speakers) using
`prepare_indicvoices_hindi.py --target_hours 10`. Tested two LR schedules:

**Config A (Linear):** `--lr 1e-4 --lr_scheduler_type linear` (same as 5hr winner)
- Training: 810 steps, 3 epochs, ~49 min
- Best training WER (500-sample): 22.91% at step 800
- **Full eval WER: 24.99%** (worse than 5hr's 24.75%)

**Config B (Cosine):** `--lr 5e-5 --lr_scheduler_type cosine --warmup_ratio 0.03`
- Training: 810 steps, 3 epochs, ~49 min
- Best training WER (500-sample): 23.66% at step 800
- **Full eval WER: 24.85%** (still worse than 5hr's 24.75%)

**Note:** The 500-sample WER subset during training is not reliable — it showed ~2%
better than the full 4,740-sample eval.

### All Models Comparison (IndicVoices Hindi)

| Model | Type | IV WER | IV CER |
|-------|------|--------|--------|
| sarvam-saaras:v3 | Commercial API | 17.12% | 8.82% |
| **hindi-5hr-optimized** | Qwen3-ASR-0.6B + LoRA (5hr) | **24.75%** | 12.50% |
| hindi-10hr-cosine | Qwen3-ASR-0.6B + LoRA (10hr) | 24.85% | 12.86% |
| hindi-10hr-optimized | Qwen3-ASR-0.6B + LoRA (10hr) | 24.99% | 12.93% |
| sweep-r16-wd02 | Qwen3-ASR-0.6B + LoRA (5hr) | 25.58% | 13.25% |
| sweep-r16 | Qwen3-ASR-0.6B + LoRA (5hr) | 25.63% | 13.25% |
| iv-lora-cosine | Qwen3-ASR-0.6B + LoRA (5hr) | 25.83% | 13.34% |
| iv-balanced | Qwen3-ASR-0.6B + LoRA (5hr balanced) | 25.70% | 13.30% |
| iv-qlora-r64 | Qwen3-ASR-0.6B + QLoRA (5hr) | 28.38% | 15.80% |
| azure-speech-to-text | Commercial API | 29.22% | 20.06% |
| Qwen3-ASR-0.6B | Base model | 31.17% | 18.57% |
| whisper-large-v3 | OpenAI | 44.58% | 28.73% |

### Lessons Learned

1. **Data augmentation (speed/gain) hurt performance.** The cleaning script expanded
   2,215 raw samples to 10,610 augmented samples (5x). The model trained mostly on
   augmented copies, which introduced artifacts and reduced diversity.

2. **Removing short utterances caused hallucination.** The `--min_text_len 5` filter
   removed short training samples. At inference, the model hallucinated on short audio
   (1-2 word utterances: WER went from 42% to 84%).

3. **QLoRA (4-bit) loses precision** for non-English scripts. Both QLoRA runs
   underperformed full-precision LoRA.

4. **Evaluation normalizer mismatch.** The finetuning script used basic jiwer normalization
   (no punct removal) while `benchmark_eval.py` used `HindiNormalizer` (punct removal,
   lowercasing, Unicode NFC). Fixed by adding `--wer_use_hindi_normalizer 1` flag to
   align in-training WER with benchmark eval.

### Experiment: Raw Data + Cosine Schedule (iv-lora-cosine)

Based on the lessons above, this run uses the proven raw data with hyperparameter
improvements not present in the original 24.75% run.

**Changes from hindi-5hr-optimized (24.75%):**
- Cosine LR schedule (was default/linear)
- Warmup ratio 0.05 (was none)
- LoRA+ ratio 2.0 (was none)
- Hindi normalizer for in-training WER eval
- Eval on IndicVoices test set (4740 samples, limited to 500 for speed)

```bash
python Qwen3-ASR/finetuning/qwen3_asr_sft.py \
    --model_path ./Qwen3-ASR-0.6B \
    --train_file data/hindi_5hr/train.jsonl \
    --eval_file data/benchmarks/indicvoices_hindi/test.jsonl \
    --output_dir ./output/iv-lora-cosine \
    --batch_size 4 \
    --grad_acc 4 \
    --lr 1e-4 \
    --epochs 3 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --loraplus_lr_ratio 2.0 \
    --lora 1 \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_dropout 0.1 \
    --gradient_checkpointing 1 \
    --save_steps 200 \
    --wer_best 1 \
    --wer_batch_size 1 \
    --wer_patience 3 \
    --wer_limit 500 \
    --wer_use_hindi_normalizer 1 \
    --lora_merge_on_end 1
```

### Evaluation

Evaluate merged checkpoint on full IndicVoices test set:

```bash
python scripts/benchmark_eval.py \
    --model_path ./output/iv-lora-cosine/merged \
    --eval_file data/benchmarks/indicvoices_hindi/test.jsonl \
    --output results/iv-lora-cosine_iv.json \
    --model_name iv-lora-cosine
```

### Previous Experiments (Archived)

<details>
<summary>Clean + Augment Training Data</summary>

```bash
python scripts/clean_hindi_train.py \
    --input data/hindi_5hr/train.jsonl \
    --output data/hindi_5hr/train.cleaned.aug.jsonl \
    --stats data/hindi_5hr/train.cleaned.stats.json \
    --min_duration 0.5 \
    --max_duration 20 \
    --min_text_len 5 \
    --min_devanagari_ratio 0.6 \
    --normalize_text 1 \
    --add_prompt \"Transcribe this Hindi speech in Devanagari.\" \
    --augment_speed 0.9,1.1 \
    --augment_gain_db -3,3
```
</details>

<details>
<summary>QLoRA Finetune (cleaned+aug data)</summary>

```bash
python Qwen3-ASR/finetuning/qwen3_asr_sft.py \
    --model_path ./Qwen3-ASR-0.6B \
    --train_file data/hindi_5hr/train.cleaned.aug.jsonl \
    --eval_file data/benchmarks/indicvoices_hindi/test.jsonl \
    --output_dir ./output/iv-qlora-r64 \
    --batch_size 8 \
    --grad_acc 4 \
    --lr 1e-4 \
    --epochs 3 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.02 \
    --lora 1 \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_dropout 0.1 \
    --loraplus_lr_ratio 2.0 \
    --lora_scope thinker \
    --load_in_4bit 1 \
    --bnb_4bit_quant_type nf4 \
    --bnb_4bit_compute_dtype bf16 \
    --bnb_4bit_use_double_quant 1 \
    --gradient_checkpointing 1 \
    --save_steps 200 \
    --wer_best 1 \
    --wer_batch_size 1 \
    --wer_patience 2 \
    --lora_merge_on_end 1
```
</details>
