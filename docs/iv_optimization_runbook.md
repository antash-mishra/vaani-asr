# IndicVoices Optimization Runbook (0.6B)

## 1) Build fixed dev split (one-time)

```bash
venv311/bin/python scripts/build_iv_dev_split.py \
  --input data/benchmarks/indicvoices_hindi/test.jsonl \
  --output data/benchmarks/indicvoices_hindi/dev_960.jsonl \
  --size 960 \
  --seed 42 \
  --stats data/benchmarks/indicvoices_hindi/dev_960.stats.json
```

## 2) Run baseline repro

```bash
venv311/bin/python scripts/run_iv_experiments.py \
  --run_id r00_baseline_repro \
  --python_exec venv311/bin/python
```

## 3) Run stage-1 sweeps (promotion gate enabled by default)

```bash
for run in \
  r01_lr8e5 \
  r02_lr6e5 \
  r03_lr8e5_wd_ls \
  r04_ep2p5_lr1e4 \
  r05_r48_alpha96_drop05 \
  r06_r96_alpha192_drop10; do
  venv311/bin/python scripts/run_iv_experiments.py \
    --run_id "$run" \
    --python_exec venv311/bin/python
done
```

## 4) Run DoRA pivot and decoding runs

```bash
venv311/bin/python scripts/run_iv_experiments.py \
  --run_id r07_best_plus_dora \
  --python_exec venv311/bin/python \
  --r07_base_run_id auto
```

```bash
venv311/bin/python scripts/run_iv_experiments.py \
  --run_id d01_short_context \
  --python_exec venv311/bin/python \
  --decode_source_run r00_baseline_repro
```

```bash
venv311/bin/python scripts/run_iv_experiments.py \
  --run_id d02_short_context_len_cap \
  --python_exec venv311/bin/python \
  --decode_source_run r00_baseline_repro
```

## Notes

- Dev/full outputs are written in `results/` as:
  - `<run_id>_dev.json`
  - `<run_id>_iv.json` (if promoted by gate)
  - `<run_id>_summary.md`
- Gate defaults:
  - dev WER improvement >= 0.30 absolute vs `r00_baseline_repro_dev.json`
  - short-audio (<=2s) dev WER regression <= +0.50 absolute
- Override gate with `--force_full_eval`.
