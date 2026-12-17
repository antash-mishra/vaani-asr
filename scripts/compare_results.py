#!/usr/bin/env python3
"""
Compare ASR benchmark results across multiple models.

Generates comparison tables from evaluation result JSON files.

Usage:
    python scripts/compare_results.py --results_dir results/
    python scripts/compare_results.py --results results/*.json
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_result(path: Path) -> Optional[Dict]:
    """Load a result JSON file."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"Failed to load {path}: {e}")
        return None


def format_percent(value: float, decimals: int = 2) -> str:
    """Format a decimal value as percentage string."""
    return f"{value * 100:.{decimals}f}%"


def compare_results(
    results_files: List[Path],
    output_format: str = "table",
    sort_by: str = "wer",
) -> str:
    """
    Compare results from multiple evaluation files.

    Args:
        results_files: List of result JSON file paths
        output_format: Output format (table, markdown, csv, json)
        sort_by: Metric to sort by (wer, cer)

    Returns:
        Formatted comparison string
    """
    results = []

    for path in results_files:
        result = load_result(path)
        if result and "metrics" in result:
            results.append({
                "model": result.get("model_name", path.stem),
                "wer": result["metrics"].get("wer", 0),
                "cer": result["metrics"].get("cer", 0),
                "samples": result.get("stats", {}).get("total_samples", 0),
                "speed": result.get("stats", {}).get("samples_per_second", 0),
                "eval_file": Path(result.get("eval_file", "")).name,
                "path": str(path),
            })

    if not results:
        return "No valid results found."

    # Sort by specified metric
    results.sort(key=lambda x: x.get(sort_by, 0))

    if output_format == "table":
        return format_table(results)
    elif output_format == "markdown":
        return format_markdown(results)
    elif output_format == "csv":
        return format_csv(results)
    elif output_format == "json":
        return json.dumps(results, indent=2)
    else:
        return format_table(results)


def format_table(results: List[Dict]) -> str:
    """Format results as ASCII table."""
    # Column widths
    name_width = max(len(r["model"]) for r in results)
    name_width = max(name_width, len("Model"))

    lines = []

    # Header
    header = f"{'Model':<{name_width}} | {'WER':>10} | {'CER':>10} | {'Samples':>8} | {'Speed':>12}"
    separator = "-" * len(header)

    lines.append("")
    lines.append("=" * len(header))
    lines.append("ASR MODEL COMPARISON")
    lines.append("=" * len(header))
    lines.append("")
    lines.append(header)
    lines.append(separator)

    # Data rows
    for r in results:
        wer_str = format_percent(r["wer"])
        cer_str = format_percent(r["cer"])
        speed_str = f"{r['speed']:.1f} s/s" if r["speed"] > 0 else "N/A"
        lines.append(
            f"{r['model']:<{name_width}} | {wer_str:>10} | {cer_str:>10} | {r['samples']:>8} | {speed_str:>12}"
        )

    lines.append(separator)
    lines.append("")

    # Best model highlight
    best = results[0]
    lines.append(f"Best WER: {best['model']} ({format_percent(best['wer'])})")

    return "\n".join(lines)


def format_markdown(results: List[Dict]) -> str:
    """Format results as Markdown table."""
    lines = []

    lines.append("# ASR Model Comparison")
    lines.append("")
    lines.append("| Model | WER | CER | Samples | Speed |")
    lines.append("|-------|-----|-----|---------|-------|")

    for r in results:
        wer_str = format_percent(r["wer"])
        cer_str = format_percent(r["cer"])
        speed_str = f"{r['speed']:.1f} s/s" if r["speed"] > 0 else "N/A"
        lines.append(f"| {r['model']} | {wer_str} | {cer_str} | {r['samples']} | {speed_str} |")

    lines.append("")
    lines.append(f"**Best WER:** {results[0]['model']} ({format_percent(results[0]['wer'])})")

    return "\n".join(lines)


def format_csv(results: List[Dict]) -> str:
    """Format results as CSV."""
    lines = ["model,wer,cer,samples,speed_samples_per_sec"]

    for r in results:
        lines.append(f"{r['model']},{r['wer']:.6f},{r['cer']:.6f},{r['samples']},{r['speed']:.2f}")

    return "\n".join(lines)


def analyze_samples(results_files: List[Path], output_path: Optional[Path] = None) -> str:
    """
    Analyze per-sample results to find patterns.

    Args:
        results_files: List of result JSON file paths
        output_path: Optional path to save detailed analysis

    Returns:
        Analysis summary
    """
    all_results = {}

    for path in results_files:
        result = load_result(path)
        if result and "per_sample" in result:
            model_name = result.get("model_name", path.stem)
            all_results[model_name] = {
                s.get("id", s.get("audio", i)): s
                for i, s in enumerate(result["per_sample"])
            }

    if len(all_results) < 2:
        return "Need at least 2 models for comparison analysis."

    lines = []
    lines.append("")
    lines.append("=" * 60)
    lines.append("PER-SAMPLE ANALYSIS")
    lines.append("=" * 60)

    model_names = list(all_results.keys())

    # Find samples where models differ significantly
    first_model = model_names[0]
    sample_ids = list(all_results[first_model].keys())

    diff_samples = []
    for sample_id in sample_ids:
        wers = {}
        for model_name in model_names:
            if sample_id in all_results[model_name]:
                sample = all_results[model_name][sample_id]
                if sample.get("wer") is not None:
                    wers[model_name] = sample["wer"]

        if len(wers) >= 2:
            wer_values = list(wers.values())
            wer_diff = max(wer_values) - min(wer_values)
            if wer_diff > 0.3:  # Significant difference
                diff_samples.append({
                    "id": sample_id,
                    "wers": wers,
                    "diff": wer_diff,
                })

    diff_samples.sort(key=lambda x: x["diff"], reverse=True)

    lines.append(f"\nSamples with significant WER differences (>30%): {len(diff_samples)}")
    lines.append("")

    # Show top 10 differing samples
    for i, sample in enumerate(diff_samples[:10]):
        lines.append(f"\n{i+1}. Sample: {sample['id']}")
        for model_name, wer_val in sorted(sample["wers"].items(), key=lambda x: x[1]):
            lines.append(f"   {model_name}: WER={format_percent(wer_val)}")

    analysis = "\n".join(lines)

    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(analysis)
        logger.info(f"Analysis saved to {output_path}")

    return analysis


def main():
    parser = argparse.ArgumentParser(
        description="Compare ASR benchmark results across multiple models"
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=None,
        help="Directory containing result JSON files"
    )
    parser.add_argument(
        "--results",
        type=str,
        nargs="*",
        default=None,
        help="Specific result JSON files to compare"
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["table", "markdown", "csv", "json"],
        default="table",
        help="Output format"
    )
    parser.add_argument(
        "--sort",
        type=str,
        choices=["wer", "cer"],
        default="wer",
        help="Metric to sort by"
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Show per-sample analysis"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path (prints to stdout if not specified)"
    )

    args = parser.parse_args()

    # Collect result files
    results_files = []

    if args.results:
        results_files = [Path(p) for p in args.results]
    elif args.results_dir:
        results_dir = Path(args.results_dir)
        if results_dir.exists():
            results_files = list(results_dir.glob("*.json"))
    else:
        # Default to results/ directory
        results_dir = Path("results")
        if results_dir.exists():
            results_files = list(results_dir.glob("*.json"))

    if not results_files:
        logger.error("No result files found. Specify --results_dir or --results")
        return

    logger.info(f"Found {len(results_files)} result files")

    # Generate comparison
    comparison = compare_results(
        results_files,
        output_format=args.format,
        sort_by=args.sort,
    )

    # Add per-sample analysis if requested
    if args.analyze:
        comparison += "\n" + analyze_samples(results_files)

    # Output
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(comparison)
        logger.info(f"Comparison saved to {output_path}")
    else:
        print(comparison)


if __name__ == "__main__":
    main()
