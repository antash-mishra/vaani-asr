# Hindi ASR Optimization Journey (Simple Overview)

This document explains, in simple words:
- what we tried,
- how we measured progress,
- how we reached our best WER,
- and what decisions we took.

Date of this summary: **February 15, 2026**.

## 1) Goal

Our goal was to reduce Hindi ASR errors on the IndicVoices Hindi benchmark.
We measure this with:
- **WER** (Word Error Rate): lower is better.
- **CER** (Character Error Rate): lower is better.

Main benchmark used for decisions:
- `data/benchmarks/indicvoices_hindi/test.jsonl` (4,740 samples)

## 2) How we evaluated every run

We kept the process consistent:
1. Train or load a model.
2. Evaluate with `scripts/benchmark_eval.py`.
3. Use Hindi text normalization (same style each time).
4. Save full results in `results/*.json`.
5. Check bucket reports (short audio, duration buckets, word-count buckets) to understand where errors come from.

Important reports we used:
- `results/analysis_5hr_vs_10hr.md`
- `results/analysis_balanced.md`
- `results/r01_lr8e5_summary.md`
- `results/r02_lr6e5_summary.md`

## 3) Quick timeline (date -> result -> decision)

| Date | Main run(s) | Main result | Decision |
|------|-------------|-------------|----------|
| Feb 12, 2026 | `qwen_base_iv` -> `qwen_finetuned_iv` | 31.17% -> 24.75% WER | Keep 5hr optimized setup as anchor |
| Feb 13, 2026 | `iv-qlora-r64`, `iv-lora-cosine` | 28.38% and 25.83% | Reject these directions |
| Feb 14, 2026 | `sweep-r16*`, `hindi-10hr-*`, `iv-balanced` | 25.58-25.70% range (except 10hr-cos 24.85%) | More data / balancing did not beat 24.75 |
| Feb 15, 2026 | recheck + `d01`/`d02` + `r00`/`r01`/`r02` | Best recheck 24.67%, others worse | Keep rechecked anchor as best |

## 4) Timeline details (what we did and why)

## Early baseline and first big win (Feb 12)

- Base model (`qwen_base_iv.json`) was around **31.17% WER**.
- We found an undertraining issue in earlier 5hr attempts.
- We changed to stronger LoRA + proper training length:
  - LoRA r=64, alpha=128, dropout=0.1
  - lr=1e-4, 3 epochs
- This gave `qwen_finetuned_iv.json` with around **24.75% WER**.

Decision:
- Keep this 5hr optimized setup as the main anchor.

## Alternative training strategies (Feb 13 to Feb 14)

### QLoRA + cleaned/augmented data
- File: `results/iv-qlora-r64_merged_iv.json`
- Result: **28.38% WER** (much worse)

Decision:
- Do not use this direction.

### Raw data + cosine/warmup/LoRA+
- File: `results/iv-lora-cosine_iv.json`
- Result: **25.83% WER** (worse than 24.75)

Decision:
- No gain; keep linear baseline preference.

### Lower LoRA rank sweeps (r16)
- Files:
  - `results/sweep-r16-wd02_iv.json`
  - `results/sweep-r16_iv.json`
- Results: **25.58%** and **25.63% WER**

Decision:
- Good but still below best. Keep r=64 as primary.

### Increase data from 5hr to 10hr
- Files:
  - `results/hindi-10hr-optimized_iv.json` -> **24.99%**
  - `results/hindi-10hr-cosine_iv.json` -> **24.85%**
- From `results/analysis_5hr_vs_10hr.md`:
  - 10hr models got worse on short utterances (especially 1-5 word clips).
  - Small gains on long utterances did not offset short-utterance losses.

Decision:
- More data alone did not help. Stop blind scaling.

### Balanced short-utterance training
- File: `results/iv-balanced_iv.json`
- Result: **25.70% WER**
- From `results/analysis_balanced.md`:
  - Short utterance WER became worse, not better.

Decision:
- Simple short-utterance upsampling is not enough.

## Recheck + reproducible sweeps (Feb 15)

We improved the experiment pipeline for repeatability:
- fixed dev split builder: `scripts/build_iv_dev_split.py`
- run launcher/gating: `scripts/run_iv_experiments.py`
- richer eval controls and bucket reporting: `scripts/benchmark_eval.py`

Then we ran:
- Anchor recheck:
  - `results/hindi-5hr-optimized_recheck_iv.json` -> **24.67% WER** (best current verified score)
- Decode-only tests:
  - `results/d01_short_context_iv.json` -> **25.00%**
  - `results/d02_short_context_len_cap_iv.json` -> **25.28%**
- New training sweeps:
  - `results/r00_baseline_repro_iv.json` -> **26.39%**
  - `results/r01_lr8e5_iv.json` -> **25.74%**
  - `results/r02_lr6e5_iv.json` -> **25.70%**

Decision:
- Keep `output/hindi-5hr-optimized/merged` as the best model.
- Decode-only constraints and lower-LR sweeps did not beat the anchor.

## 5) How we got to the best WER

Best current verified result:
- **24.67% WER, 12.43% CER**
- File: `results/hindi-5hr-optimized_recheck_iv.json`
- Model path: `output/hindi-5hr-optimized/merged`

Why this worked best:
- Strong enough LoRA capacity (r=64, alpha=128).
- Sufficient training duration (3 epochs).
- Simple and stable training setup (linear schedule, no extra tricks).
- Consistent evaluation and normalization.

## 6) Key decisions we took (final)

1. **Use 5hr optimized model as anchor** because it consistently beats alternatives.
2. **Do not rely on "more data" alone** because 10hr runs hurt short-utterance accuracy.
3. **Do not rely on decode tricks alone** because `d01/d02` increased WER.
4. **Track short-audio behavior explicitly** (<=2s buckets), not just overall WER.

## 7) Current status

- Best verified model today: `output/hindi-5hr-optimized/merged`
- Best verified benchmark file: `results/hindi-5hr-optimized_recheck_iv.json`
- Best verified score: **24.67% WER**
- In the new sweep plan, runs through `r02` are completed; `r03` to `r06` are not completed yet.

This is the model to use as baseline for any next experiment.
