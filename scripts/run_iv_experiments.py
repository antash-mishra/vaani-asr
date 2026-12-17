#!/usr/bin/env python3
"""
Run reproducible IndicVoices optimization experiments for Qwen3-ASR-0.6B.

This launcher implements the planned run matrix:
- Training runs: r00..r07
- Decode-only runs: d01, d02

Each run writes:
- output/<run_id>/... (for training runs)
- results/<run_id>_dev.json
- results/<run_id>_iv.json
- results/<run_id>_summary.md
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TRAIN_RUNS = {
    "r00_baseline_repro": {},
    "r01_lr8e5": {"--lr": "8e-5"},
    "r02_lr6e5": {"--lr": "6e-5"},
    "r03_lr8e5_wd_ls": {"--lr": "8e-5", "--weight_decay": "0.01", "--label_smoothing_factor": "0.05"},
    "r04_ep2p5_lr1e4": {"--epochs": "2.5", "--lr": "1e-4"},
    "r05_r48_alpha96_drop05": {"--lora_r": "48", "--lora_alpha": "96", "--lora_dropout": "0.05"},
    "r06_r96_alpha192_drop10": {"--lora_r": "96", "--lora_alpha": "192", "--lora_dropout": "0.1"},
}

STAGE1_RUN_IDS = [
    "r01_lr8e5",
    "r02_lr6e5",
    "r03_lr8e5_wd_ls",
    "r04_ep2p5_lr1e4",
    "r05_r48_alpha96_drop05",
    "r06_r96_alpha192_drop10",
]

DECODE_RUNS = {
    "d01_short_context": {
        "--context_mode": "short_prompt",
    },
    "d02_short_context_len_cap": {
        "--context_mode": "short_prompt",
        "--enable_length_cap": "1",
    },
}


def run_cmd(cmd: List[str], dry_run: bool) -> None:
    print("+", " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_best_stage1_run(results_dir: Path) -> Optional[str]:
    best = None
    best_wer = None
    for run_id in STAGE1_RUN_IDS:
        dev_file = results_dir / f"{run_id}_dev.json"
        full_file = results_dir / f"{run_id}_iv.json"
        candidate = dev_file if dev_file.exists() else full_file
        if not candidate.exists():
            continue
        try:
            data = load_json(candidate)
            wer = float(data["metrics"]["wer_percent"])
        except Exception:
            continue
        if best_wer is None or wer < best_wer:
            best_wer = wer
            best = run_id
    return best


def resolve_model_for_eval(output_dir: Path, allow_missing: bool = False) -> Path:
    merged = output_dir / "merged"
    best_wer = output_dir / "best-wer"
    if merged.exists():
        return merged
    if best_wer.exists():
        return best_wer
    if allow_missing:
        return merged
    raise FileNotFoundError(f"Could not find merged or best-wer model under {output_dir}")


def write_summary(
    run_id: str,
    dev_result_path: Path,
    full_result_path: Optional[Path],
    summary_path: Path,
    baseline_path: Optional[Path] = None,
    gate_note: str = "",
) -> None:
    dev = load_json(dev_result_path)
    full = load_json(full_result_path) if full_result_path and full_result_path.exists() else None

    lines: List[str] = []
    lines.append(f"# {run_id} Summary")
    lines.append("")
    lines.append("## Metrics")
    lines.append("")
    lines.append("| Split | WER | CER | Samples |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        f"| Dev | {dev['metrics']['wer_percent']:.2f}% | {dev['metrics']['cer_percent']:.2f}% | {dev['stats']['total_samples']} |"
    )
    if full is not None:
        lines.append(
            f"| IndicVoices full | {full['metrics']['wer_percent']:.2f}% | {full['metrics']['cer_percent']:.2f}% | {full['stats']['total_samples']} |"
        )
    else:
        lines.append("| IndicVoices full | skipped | skipped | skipped |")
    lines.append("")

    dev_short = dev.get("bucket_report", {}).get("short_audio", {})
    full_short = (full or {}).get("bucket_report", {}).get("short_audio", {})
    lines.append("## Short Audio (<=2s)")
    lines.append("")
    lines.append("| Split | Count | Mean WER |")
    lines.append("|---|---:|---:|")
    lines.append(f"| Dev | {dev_short.get('count', 0)} | {100 * (dev_short.get('wer_mean') or 0):.2f}% |")
    if full is not None:
        lines.append(f"| IndicVoices full | {full_short.get('count', 0)} | {100 * (full_short.get('wer_mean') or 0):.2f}% |")
    else:
        lines.append("| IndicVoices full | skipped | skipped |")
    lines.append("")

    if gate_note:
        lines.append(f"_Gate decision: {gate_note}_")
        lines.append("")

    if full is not None and baseline_path and baseline_path.exists():
        try:
            baseline = load_json(baseline_path)
            base_map = {str(x["id"]): x.get("wer") for x in baseline.get("per_sample", []) if x.get("wer") is not None}
            cur_map = {str(x["id"]): x.get("wer") for x in full.get("per_sample", []) if x.get("wer") is not None}
            deltas = []
            for sid, cur_wer in cur_map.items():
                if sid in base_map:
                    deltas.append((sid, float(cur_wer) - float(base_map[sid]), float(base_map[sid]), float(cur_wer)))
            deltas.sort(key=lambda x: x[1], reverse=True)

            regressions = deltas[:20]
            improvements = sorted(deltas, key=lambda x: x[1])[:20]

            lines.append(f"## Top Regressions vs {baseline_path.name}")
            lines.append("")
            lines.append("| ID | Delta WER | Baseline | Current |")
            lines.append("|---|---:|---:|---:|")
            for sid, delta, base_wer, cur_wer in regressions:
                lines.append(f"| {sid} | {100 * delta:+.2f}% | {100 * base_wer:.2f}% | {100 * cur_wer:.2f}% |")
            lines.append("")

            lines.append(f"## Top Improvements vs {baseline_path.name}")
            lines.append("")
            lines.append("| ID | Delta WER | Baseline | Current |")
            lines.append("|---|---:|---:|---:|")
            for sid, delta, base_wer, cur_wer in improvements:
                lines.append(f"| {sid} | {100 * delta:+.2f}% | {100 * base_wer:.2f}% | {100 * cur_wer:.2f}% |")
            lines.append("")
        except Exception as exc:
            lines.append(f"_Could not compute baseline deltas: {exc}_")
            lines.append("")

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def get_dev_metrics(dev_result_path: Path) -> Tuple[float, float]:
    data = load_json(dev_result_path)
    wer_percent = float(data["metrics"]["wer_percent"])
    short_wer = data.get("bucket_report", {}).get("short_audio", {}).get("wer_mean")
    short_wer_percent = float(short_wer * 100.0) if short_wer is not None else float("inf")
    return wer_percent, short_wer_percent


def passes_dev_gate(
    current_dev_path: Path,
    baseline_dev_path: Path,
    min_wer_gain_abs: float,
    max_short_reg_abs: float,
) -> Tuple[bool, str]:
    if not baseline_dev_path.exists():
        return True, f"baseline dev file not found at {baseline_dev_path}, gate bypassed"

    cur_wer, cur_short = get_dev_metrics(current_dev_path)
    base_wer, base_short = get_dev_metrics(baseline_dev_path)

    cond_wer = cur_wer <= (base_wer - min_wer_gain_abs)
    cond_short = cur_short <= (base_short + max_short_reg_abs)
    passed = cond_wer and cond_short

    note = (
        f"cur_dev_wer={cur_wer:.2f} vs base_dev_wer={base_wer:.2f} "
        f"(need <= {base_wer - min_wer_gain_abs:.2f}); "
        f"cur_short_wer={cur_short:.2f} vs base_short_wer={base_short:.2f} "
        f"(need <= {base_short + max_short_reg_abs:.2f})"
    )
    return passed, note


def build_base_train_args(args: argparse.Namespace, output_dir: Path, run_overrides: Dict[str, str]) -> List[str]:
    base = {
        "--model_path": args.model_path,
        "--train_file": args.train_file,
        "--eval_file": args.eval_dev_file,
        "--output_dir": str(output_dir),
        "--batch_size": "4",
        "--grad_acc": "4",
        "--lr": "1e-4",
        "--epochs": "3",
        "--lr_scheduler_type": "linear",
        "--warmup_ratio": "0.0",
        "--gradient_checkpointing": "1",
        "--save_steps": "200",
        "--lora": "1",
        "--lora_scope": "thinker",
        "--lora_r": "64",
        "--lora_alpha": "128",
        "--lora_dropout": "0.1",
        "--wer_best": "1",
        "--wer_batch_size": str(args.train_wer_batch_size),
        "--wer_patience": "3",
        "--wer_use_hindi_normalizer": "1",
        "--wer_limit": str(args.train_wer_limit),
        "--lora_merge_on_end": "1",
        "--num_workers": str(args.train_num_workers),
        "--pin_memory": str(args.train_pin_memory),
        "--persistent_workers": str(args.train_persistent_workers),
        "--prefetch_factor": str(args.train_prefetch_factor),
    }
    base.update(run_overrides)

    arg_list: List[str] = []
    for k, v in base.items():
        arg_list.extend([k, str(v)])
    return arg_list


def evaluate(
    python_exec: str,
    benchmark_script: Path,
    model_path: Path,
    eval_file: str,
    output_file: Path,
    bucket_file: Path,
    model_name: str,
    decode_overrides: Dict[str, str],
    batch_size: int,
    dry_run: bool,
) -> None:
    cmd = [
        python_exec,
        str(benchmark_script),
        "--model_path",
        str(model_path),
        "--eval_file",
        eval_file,
        "--output",
        str(output_file),
        "--bucket_report",
        str(bucket_file),
        "--model_name",
        model_name,
        "--batch_size",
        str(batch_size),
    ]

    for k, v in decode_overrides.items():
        cmd.extend([k, str(v)])
    run_cmd(cmd, dry_run=dry_run)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IndicVoices finetuning/eval experiments")
    parser.add_argument("--run_id", required=True, help="Run id from matrix")
    parser.add_argument("--python_exec", default=sys.executable, help="Python executable to use")
    parser.add_argument("--model_path", default="./Qwen3-ASR-0.6B", help="Base model path for training")
    parser.add_argument("--train_file", default="data/hindi_5hr/train.jsonl", help="Training manifest")
    parser.add_argument(
        "--eval_dev_file",
        default="data/benchmarks/indicvoices_hindi/dev_960.jsonl",
        help="Dev split JSONL",
    )
    parser.add_argument(
        "--eval_full_file",
        default="data/benchmarks/indicvoices_hindi/test.jsonl",
        help="Full IndicVoices JSONL",
    )
    parser.add_argument("--results_dir", default="results", help="Results directory")
    parser.add_argument("--output_root", default="output", help="Training output root")
    parser.add_argument("--batch_size_eval", type=int, default=1, help="Eval batch size")
    parser.add_argument("--train_num_workers", type=int, default=4, help="Training dataloader workers")
    parser.add_argument("--train_pin_memory", type=int, default=1, help="Training dataloader pin_memory (0/1)")
    parser.add_argument("--train_persistent_workers", type=int, default=1, help="Training dataloader persistent_workers (0/1)")
    parser.add_argument("--train_prefetch_factor", type=int, default=2, help="Training dataloader prefetch_factor")
    parser.add_argument("--train_wer_batch_size", type=int, default=1, help="In-training WER callback batch size")
    parser.add_argument("--train_wer_limit", type=int, default=0, help="In-training WER callback sample limit (0=all)")
    parser.add_argument("--dry_run", action="store_true", help="Print commands without running")
    parser.add_argument("--force_full_eval", action="store_true", help="Ignore promotion gate and always run full eval")
    parser.add_argument("--gate_min_wer_gain_abs", type=float, default=0.30, help="Required absolute dev WER improvement to promote")
    parser.add_argument("--gate_max_short_reg_abs", type=float, default=0.50, help="Allowed absolute short-audio (<=2s) WER regression on dev")
    parser.add_argument(
        "--gate_baseline_dev",
        default="results/r00_baseline_repro_dev.json",
        help="Baseline dev result JSON used for promotion gate",
    )
    parser.add_argument(
        "--decode_model_path",
        default="",
        help="Model path for decode-only runs (required for d01/d02 unless --decode_source_run is set)",
    )
    parser.add_argument(
        "--decode_source_run",
        default="",
        help="Use output/<decode_source_run>/merged as model for decode-only runs",
    )
    parser.add_argument(
        "--r07_base_run_id",
        default="auto",
        help="For r07: one of stage1 run ids, or 'auto' to pick best from results",
    )
    parser.add_argument(
        "--baseline_results",
        default="",
        help="Optional baseline full-IV result json for summary deltas",
    )
    args = parser.parse_args()

    train_script = Path("Qwen3-ASR/finetuning/qwen3_asr_sft.py")
    benchmark_script = Path("scripts/benchmark_eval.py")
    results_dir = Path(args.results_dir)
    output_root = Path(args.output_root)
    results_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    run_id = args.run_id
    decode_overrides: Dict[str, str] = {}

    if run_id == "r07_best_plus_dora":
        if args.r07_base_run_id == "auto":
            selected = get_best_stage1_run(results_dir)
            if selected is None:
                raise SystemExit(
                    "Could not auto-select stage1 base for r07. Run r01-r06 first or set --r07_base_run_id explicitly."
                )
            base_overrides = dict(TRAIN_RUNS[selected])
            print(f"[r07] auto-selected base config from {selected}")
        else:
            if args.r07_base_run_id not in TRAIN_RUNS:
                raise SystemExit(f"Invalid --r07_base_run_id: {args.r07_base_run_id}")
            base_overrides = dict(TRAIN_RUNS[args.r07_base_run_id])

        base_overrides["--lora_use_dora"] = "1"
        TRAIN_RUNS["r07_best_plus_dora"] = base_overrides

    if run_id in TRAIN_RUNS:
        output_dir = output_root / run_id
        train_cmd = [args.python_exec, str(train_script)] + build_base_train_args(
            args=args,
            output_dir=output_dir,
            run_overrides=TRAIN_RUNS[run_id],
        )
        run_cmd(train_cmd, dry_run=args.dry_run)
        model_for_eval = resolve_model_for_eval(output_dir, allow_missing=args.dry_run)
    elif run_id in DECODE_RUNS:
        decode_overrides = dict(DECODE_RUNS[run_id])
        if args.decode_model_path:
            model_for_eval = Path(args.decode_model_path)
        elif args.decode_source_run:
            model_for_eval = resolve_model_for_eval(
                output_root / args.decode_source_run,
                allow_missing=args.dry_run,
            )
        else:
            raise SystemExit(
                "Decode-only runs require --decode_model_path or --decode_source_run."
            )
    else:
        available = list(TRAIN_RUNS.keys()) + list(DECODE_RUNS.keys())
        raise SystemExit(f"Unknown run_id={run_id}. Choices: {', '.join(available)}")

    dev_result = results_dir / f"{run_id}_dev.json"
    dev_buckets = results_dir / f"{run_id}_dev_buckets.json"
    full_result = results_dir / f"{run_id}_iv.json"
    full_buckets = results_dir / f"{run_id}_iv_buckets.json"
    summary_md = results_dir / f"{run_id}_summary.md"

    evaluate(
        python_exec=args.python_exec,
        benchmark_script=benchmark_script,
        model_path=model_for_eval,
        eval_file=args.eval_dev_file,
        output_file=dev_result,
        bucket_file=dev_buckets,
        model_name=run_id,
        decode_overrides=decode_overrides,
        batch_size=args.batch_size_eval,
        dry_run=args.dry_run,
    )

    run_full_eval = True
    gate_note = ""
    is_train_non_baseline = run_id in TRAIN_RUNS and run_id != "r00_baseline_repro"
    if is_train_non_baseline and not args.force_full_eval and not args.dry_run:
        passed, gate_note = passes_dev_gate(
            current_dev_path=dev_result,
            baseline_dev_path=Path(args.gate_baseline_dev),
            min_wer_gain_abs=args.gate_min_wer_gain_abs,
            max_short_reg_abs=args.gate_max_short_reg_abs,
        )
        run_full_eval = passed
        print(f"[gate] {'PASS' if passed else 'FAIL'}: {gate_note}")

    if run_full_eval:
        evaluate(
            python_exec=args.python_exec,
            benchmark_script=benchmark_script,
            model_path=model_for_eval,
            eval_file=args.eval_full_file,
            output_file=full_result,
            bucket_file=full_buckets,
            model_name=run_id,
            decode_overrides=decode_overrides,
            batch_size=args.batch_size_eval,
            dry_run=args.dry_run,
        )
    elif not args.dry_run:
        print("[gate] Skipping full IndicVoices eval for this run.")

    if not args.dry_run:
        baseline = Path(args.baseline_results) if args.baseline_results else None
        if baseline is None and run_id != "r00_baseline_repro":
            candidate = results_dir / "r00_baseline_repro_iv.json"
            baseline = candidate if candidate.exists() else None
        write_summary(
            run_id=run_id,
            dev_result_path=dev_result,
            full_result_path=full_result if run_full_eval else None,
            summary_path=summary_md,
            baseline_path=baseline,
            gate_note=gate_note,
        )
        print(f"Wrote summary: {summary_md}")


if __name__ == "__main__":
    main()
