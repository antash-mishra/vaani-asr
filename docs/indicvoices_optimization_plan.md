  # IndicVoices WER Optimization Plan (Qwen3-ASR-0.6B)

  This document captures the end-to-end plan, scripts, and commands to improve IndicVoices WER under a 1x 24GB GPU budget. It is designed to be
  executed step by step with minimal guesswork.

  ## Goals

  - Primary: Reduce IndicVoices WER below the current 24.75%.
  - Secondary: Keep training stable and reproducible while allowing quick sweeps.
  - Non-goal: Optimize FLEURS WER (it may regress).

  ## Summary Of Changes Already In Repo

  - New data cleaning/augmentation script: `scripts/clean_hindi_train.py`
  - Finetuning script upgraded with QLoRA/DoRA/AdaLoRA/LoRA+ and augmentation support: `Qwen3-ASR/finetuning/qwen3_asr_sft.py`
  - Example commands documented in `docs/model.md`

  ## Data Cleaning + Augmentation

  We clean training JSONL to remove low-quality samples, normalize text, enforce Hindi script ratio, and optionally add mild augmentation.

  ### Script

  - `scripts/clean_hindi_train.py`

  ### Important: `language Hindi<asr_text>` prefix

  The training JSONL `text` field has the format `language Hindi<asr_text>actual transcript...`.
  The finetuning script (`qwen3_asr_sft.py`) **expects** this prefix. The cleaning script
  strips it internally for quality checks (Devanagari ratio, text length) but preserves
  it in the output so finetuning works correctly.

  ### Command

  Use the project venv (`venv311/`) which has `soundfile` and `librosa` for duration loading:

  ```bash
  venv311/bin/python scripts/clean_hindi_train.py \
    --input data/hindi_5hr/train.jsonl \
    --output data/hindi_5hr/train.cleaned.aug.jsonl \
    --stats data/hindi_5hr/train.cleaned.stats.json \
    --min_duration 0.5 \
    --max_duration 20 \
    --min_text_len 5 \
    --min_devanagari_ratio 0.6 \
    --normalize_text 1 \
    --add_prompt "Transcribe this Hindi speech in Devanagari." \
    --augment_speed 0.9,1.1 \
    --augment_gain_db -3,3

  ### Outputs

  - data/hindi_5hr/train.cleaned.aug.jsonl
  - data/hindi_5hr/train.cleaned.stats.json

  ### Augmentation Format

  Each augmented row adds:

  {
    "augment": { "speed": 0.9, "gain_db": -3 }
  }

  The finetuning collator applies speed/gain at load time.

  ## Finetuning (LoRA / QLoRA)

  The finetuning script supports:

  - LoRA (baseline)
  - QLoRA (4-bit)
  - DoRA (optional)
  - AdaLoRA (optional)
  - LoRA+ (via --loraplus_lr_ratio)

  ### Script

  - Qwen3-ASR/finetuning/qwen3_asr_sft.py

  ### Example QLoRA Run

  venv311/bin/python Qwen3-ASR/finetuning/qwen3_asr_sft.py \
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

  ### LoRA Baseline (No 4-bit)

  venv311/bin/python Qwen3-ASR/finetuning/qwen3_asr_sft.py \
    --model_path ./Qwen3-ASR-0.6B \
    --train_file data/hindi_5hr/train.cleaned.aug.jsonl \
    --eval_file data/benchmarks/indicvoices_hindi/test.jsonl \
    --output_dir ./output/iv-lora-r64 \
    --batch_size 4 \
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
    --gradient_checkpointing 1 \
    --save_steps 200 \
    --wer_best 1 \
    --wer_batch_size 1 \
    --wer_patience 2 \
    --lora_merge_on_end 1

  ### Optional PEFT Variants

  - DoRA: add --lora_use_dora 1
  - AdaLoRA: add --lora_use_adalora 1

  ## Evaluation

  Evaluate the merged checkpoint on IndicVoices:

  venv311/bin/python scripts/benchmark_eval.py \
    --model_path ./output/iv-qlora-r64/merged \
    --eval_file data/benchmarks/indicvoices_hindi/test.jsonl \
    --output results/iv-qlora-r64.json

  ## Minimal Sweep Plan

  Recommended quick sweep:

  1. r=32, alpha=64, dropout=0.05
  2. r=64, alpha=128, dropout=0.1
  3. r=96, alpha=192, dropout=0.1

  Keep everything else constant. Use QLoRA for all three runs if GPU memory is tight.

  ## Notes On Dependencies

  - QLoRA requires bitsandbytes.
  - DoRA/AdaLoRA/LoRA+ require recent peft.

  ## Expected Artifacts

  - Clean/aug manifest: data/hindi_5hr/train.cleaned.aug.jsonl
  - Training outputs: output/iv-*/
  - Evaluation metrics: results/iv-*.json

  ## Troubleshooting

  - If you see dtype errors, ensure --bnb_4bit_compute_dtype bf16 is supported by your GPU.
  - If LoRA injection fails with adapter errors, upgrade peft and transformers as suggested in the finetuning script error.