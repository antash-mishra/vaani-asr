#!/usr/bin/env python3
"""
Analyze why the 5hr finetuned model beats both 10hr models.

Loads per-sample evaluation results from all 3 models and produces a
markdown report with 7 analyses plus qualitative review of top regressions.

Usage:
    python scripts/analyze_5hr_vs_10hr.py \
      --results_5hr results/qwen_finetuned_iv.json \
      --results_10hr_linear results/hindi-10hr-optimized_iv.json \
      --results_10hr_cosine results/hindi-10hr-cosine_iv.json \
      --test_manifest data/benchmarks/indicvoices_hindi/test.jsonl \
      --train_5hr data/hindi_5hr/train.jsonl \
      --train_10hr data/hindi_10hr/train.jsonl \
      --output results/analysis_5hr_vs_10hr.md
"""

import argparse
import json
import logging
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from jiwer import process_words

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_results(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def pct(val: float, decimals: int = 2) -> str:
    return f"{val * 100:.{decimals}f}%"


def extract_train_text(raw_text: str) -> str:
    """Extract actual text from training format 'language Hindi<asr_text>...'."""
    marker = "<asr_text>"
    idx = raw_text.find(marker)
    if idx >= 0:
        return raw_text[idx + len(marker):]
    return raw_text


def word_count(text: str) -> int:
    return len(text.split())


def duration_bin(dur: float) -> str:
    bins = [(2, "0-2s"), (4, "2-4s"), (6, "4-6s"), (8, "6-8s"),
            (10, "8-10s"), (15, "10-15s"), (30, "15-30s")]
    for upper, label in bins:
        if dur < upper:
            return label
    return "30s+"


def wc_bin(wc: int) -> str:
    if wc <= 3:
        return str(wc)
    if wc <= 5:
        return "4-5"
    if wc <= 10:
        return "6-10"
    if wc <= 20:
        return "11-20"
    return "21+"


def percentile(data: list, p: float) -> float:
    """Simple percentile (nearest-rank)."""
    if not data:
        return 0.0
    s = sorted(data)
    k = int(math.ceil(p / 100 * len(s))) - 1
    return s[max(k, 0)]


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------

def section_summary(models: dict) -> str:
    """Section 1: Summary statistics."""
    lines = ["## 1. Summary Statistics", ""]
    header = "| Metric | 5hr | 10hr-linear | 10hr-cosine |"
    sep = "|--------|-----|-------------|-------------|"
    lines += [header, sep]

    rows = []
    for label, fn in [
        ("Corpus WER", lambda m: pct(m["metrics"]["wer"])),
        ("Corpus CER", lambda m: pct(m["metrics"]["cer"])),
        ("Mean WER", lambda m: pct(statistics.mean(s["wer"] for s in m["per_sample"] if s["wer"] is not None))),
        ("Median WER", lambda m: pct(statistics.median(s["wer"] for s in m["per_sample"] if s["wer"] is not None))),
        ("P25 WER", lambda m: pct(percentile([s["wer"] for s in m["per_sample"] if s["wer"] is not None], 25))),
        ("P75 WER", lambda m: pct(percentile([s["wer"] for s in m["per_sample"] if s["wer"] is not None], 75))),
        ("Perfect (WER=0)", lambda m: str(sum(1 for s in m["per_sample"] if s["wer"] == 0.0))),
        ("Samples", lambda m: str(len(m["per_sample"]))),
    ]:
        vals = [fn(models[k]) for k in ["5hr", "10hr_linear", "10hr_cosine"]]
        rows.append(f"| {label} | {vals[0]} | {vals[1]} | {vals[2]} |")
    lines += rows
    lines.append("")
    return "\n".join(lines)


def section_wer_distribution(models: dict) -> str:
    """Section 2: WER distribution histogram."""
    lines = ["## 2. WER Distribution", ""]
    edges = [0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.0, 2.0, float("inf")]
    labels = []
    for i in range(len(edges) - 1):
        lo = f"{edges[i]*100:.0f}%"
        hi = f"{edges[i+1]*100:.0f}%" if edges[i+1] != float("inf") else "inf"
        labels.append(f"{lo}-{hi}")

    header = "| WER Bucket | 5hr | 10hr-linear | 10hr-cosine |"
    sep = "|------------|-----|-------------|-------------|"
    lines += [header, sep]

    for model_key in ["5hr", "10hr_linear", "10hr_cosine"]:
        wers = [s["wer"] for s in models[model_key]["per_sample"] if s["wer"] is not None]
        counts = [0] * (len(edges) - 1)
        for w in wers:
            for j in range(len(edges) - 1):
                if edges[j] <= w < edges[j + 1]:
                    counts[j] += 1
                    break
        if model_key == "5hr":
            row_data = {l: [c] for l, c in zip(labels, counts)}
        else:
            for l, c in zip(labels, counts):
                row_data[l].append(c)

    for label in labels:
        vals = row_data[label]
        lines.append(f"| {label} | {vals[0]} | {vals[1]} | {vals[2]} |")
    lines.append("")
    return "\n".join(lines)


def section_win_loss_tie(models: dict) -> str:
    """Section 3: Win/Loss/Tie per-sample comparison."""
    lines = ["## 3. Win/Loss/Tie Analysis (10hr vs 5hr)", ""]

    samples_5hr = {s["id"]: s for s in models["5hr"]["per_sample"] if s["wer"] is not None}

    for variant, key in [("10hr-linear", "10hr_linear"), ("10hr-cosine", "10hr_cosine")]:
        wins, losses, ties = 0, 0, 0
        win_delta, loss_delta = 0.0, 0.0
        for s in models[key]["per_sample"]:
            if s["wer"] is None or s["id"] not in samples_5hr:
                continue
            w10 = s["wer"]
            w5 = samples_5hr[s["id"]]["wer"]
            diff = w5 - w10  # positive = 10hr is better
            if abs(diff) <= 0.01:
                ties += 1
            elif diff > 0:
                wins += 1
                win_delta += diff
            else:
                losses += 1
                loss_delta += abs(diff)

        total = wins + losses + ties
        lines.append(f"### {variant} vs 5hr")
        lines.append("")
        lines.append(f"| Outcome | Count | % | Net WER delta |")
        lines.append(f"|---------|-------|---|---------------|")
        lines.append(f"| 10hr wins (lower WER) | {wins} | {wins/total*100:.1f}% | -{win_delta:.2f} |")
        lines.append(f"| 10hr loses (higher WER) | {losses} | {losses/total*100:.1f}% | +{loss_delta:.2f} |")
        lines.append(f"| Tie (within 1% abs) | {ties} | {ties/total*100:.1f}% | - |")
        lines.append(f"| **Total** | **{total}** | | net={loss_delta - win_delta:+.2f} |")
        lines.append("")
    return "\n".join(lines)


def section_duration(models: dict, test_manifest: list) -> str:
    """Section 4: Duration-based analysis."""
    lines = ["## 4. Duration-Based Analysis", ""]

    dur_map = {e["id"]: e["duration"] for e in test_manifest if "duration" in e}

    bin_order = ["0-2s", "2-4s", "4-6s", "6-8s", "8-10s", "10-15s", "15-30s", "30s+"]
    header = "| Duration | N | 5hr WER | 10hr-lin WER | 10hr-cos WER | Delta (lin-5hr) |"
    sep = "|----------|---|---------|--------------|--------------|-----------------|"
    lines += [header, sep]

    # Collect per-bin WERs
    bin_wers = {b: {k: [] for k in ["5hr", "10hr_linear", "10hr_cosine"]} for b in bin_order}
    bin_counts = Counter()

    for model_key in ["5hr", "10hr_linear", "10hr_cosine"]:
        for s in models[model_key]["per_sample"]:
            if s["wer"] is None or s["id"] not in dur_map:
                continue
            b = duration_bin(dur_map[s["id"]])
            bin_wers[b][model_key].append(s["wer"])
            if model_key == "5hr":
                bin_counts[b] += 1

    for b in bin_order:
        n = bin_counts[b]
        if n == 0:
            continue
        w5 = statistics.mean(bin_wers[b]["5hr"]) if bin_wers[b]["5hr"] else 0
        wl = statistics.mean(bin_wers[b]["10hr_linear"]) if bin_wers[b]["10hr_linear"] else 0
        wc = statistics.mean(bin_wers[b]["10hr_cosine"]) if bin_wers[b]["10hr_cosine"] else 0
        delta = wl - w5
        sign = "+" if delta >= 0 else ""
        lines.append(f"| {b} | {n} | {pct(w5)} | {pct(wl)} | {pct(wc)} | {sign}{pct(delta)} |")

    lines.append("")
    return "\n".join(lines)


def section_word_count(models: dict) -> str:
    """Section 5: Reference word-count analysis."""
    lines = ["## 5. Reference Word-Count Analysis", ""]

    wc_order = ["1", "2", "3", "4-5", "6-10", "11-20", "21+"]
    header = "| Ref Words | N | 5hr WER | 10hr-lin WER | 10hr-cos WER | Delta (lin-5hr) |"
    sep = "|-----------|---|---------|--------------|--------------|-----------------|"
    lines += [header, sep]

    bin_wers = {b: {k: [] for k in ["5hr", "10hr_linear", "10hr_cosine"]} for b in wc_order}
    bin_counts = Counter()

    for model_key in ["5hr", "10hr_linear", "10hr_cosine"]:
        for s in models[model_key]["per_sample"]:
            if s["wer"] is None:
                continue
            wc = word_count(s["reference_normalized"])
            b = wc_bin(wc)
            bin_wers[b][model_key].append(s["wer"])
            if model_key == "5hr":
                bin_counts[b] += 1

    for b in wc_order:
        n = bin_counts[b]
        if n == 0:
            continue
        w5 = statistics.mean(bin_wers[b]["5hr"]) if bin_wers[b]["5hr"] else 0
        wl = statistics.mean(bin_wers[b]["10hr_linear"]) if bin_wers[b]["10hr_linear"] else 0
        wc_ = statistics.mean(bin_wers[b]["10hr_cosine"]) if bin_wers[b]["10hr_cosine"] else 0
        delta = wl - w5
        sign = "+" if delta >= 0 else ""
        lines.append(f"| {b} | {n} | {pct(w5)} | {pct(wl)} | {pct(wc_)} | {sign}{pct(delta)} |")

    lines.append("")
    return "\n".join(lines)


def section_error_types(models: dict) -> str:
    """Section 6: Error type breakdown (S/I/D) via jiwer.process_words()."""
    lines = ["## 6. Error Type Breakdown", ""]

    header = "| Scope | Model | Sub | Ins | Del | Total Errors | Words |"
    sep = "|-------|-------|-----|-----|-----|--------------|-------|"
    lines += [header, sep]

    for scope_label, filter_fn in [
        ("All", lambda s: True),
        ("Short (<=5 words)", lambda s: word_count(s["reference_normalized"]) <= 5),
    ]:
        for model_label, model_key in [("5hr", "5hr"), ("10hr-lin", "10hr_linear"), ("10hr-cos", "10hr_cosine")]:
            total_s, total_i, total_d, total_w = 0, 0, 0, 0
            refs, hyps = [], []
            for s in models[model_key]["per_sample"]:
                if s["wer"] is None or not filter_fn(s):
                    continue
                refs.append(s["reference_normalized"])
                hyps.append(s["hypothesis_normalized"])
            if refs:
                result = process_words(refs, hyps)
                total_s = result.substitutions
                total_i = result.insertions
                total_d = result.deletions
                total_w = total_s + total_i + total_d + result.hits
            lines.append(
                f"| {scope_label} | {model_label} | {total_s} | {total_i} | {total_d} "
                f"| {total_s + total_i + total_d} | {total_w} |"
            )

    lines.append("")
    return "\n".join(lines)


def section_training_data(train_5hr: list, train_10hr: list) -> str:
    """Section 7: Training data characterization."""
    lines = ["## 7. Training Data Characterization", ""]

    # Identify extra samples (match by audio filename since directories differ)
    from pathlib import PurePosixPath
    basenames_5hr = {PurePosixPath(e["audio"]).name for e in train_5hr}
    extra_samples = [e for e in train_10hr if PurePosixPath(e["audio"]).name not in basenames_5hr]

    texts_5hr = [extract_train_text(e["text"]) for e in train_5hr]
    texts_extra = [extract_train_text(e["text"]) for e in extra_samples]

    lines.append(f"- **5hr set**: {len(train_5hr)} samples")
    lines.append(f"- **10hr set**: {len(train_10hr)} samples")
    lines.append(f"- **Extra samples (10hr - 5hr)**: {len(extra_samples)}")
    lines.append("")

    # Word count stats
    wc_5hr = [word_count(t) for t in texts_5hr]
    wc_extra = [word_count(t) for t in texts_extra]

    lines.append("### Word Count Distribution")
    lines.append("")
    header = "| Stat | 5hr set | Extra samples |"
    sep = "|------|---------|---------------|"
    lines += [header, sep]
    for label, fn in [
        ("Mean", lambda d: f"{statistics.mean(d):.1f}" if d else "N/A"),
        ("Median", lambda d: f"{statistics.median(d):.1f}" if d else "N/A"),
        ("Min", lambda d: str(min(d)) if d else "N/A"),
        ("Max", lambda d: str(max(d)) if d else "N/A"),
        ("Std", lambda d: f"{statistics.stdev(d):.1f}" if len(d) > 1 else "N/A"),
        ("<=3 words", lambda d: f"{sum(1 for w in d if w <= 3)} ({sum(1 for w in d if w <= 3)/len(d)*100:.1f}%)" if d else "N/A"),
        ("<=5 words", lambda d: f"{sum(1 for w in d if w <= 5)} ({sum(1 for w in d if w <= 5)/len(d)*100:.1f}%)" if d else "N/A"),
        (">20 words", lambda d: f"{sum(1 for w in d if w > 20)} ({sum(1 for w in d if w > 20)/len(d)*100:.1f}%)" if d else "N/A"),
    ]:
        lines.append(f"| {label} | {fn(wc_5hr)} | {fn(wc_extra)} |")

    lines.append("")

    # Character count stats
    cc_5hr = [len(t) for t in texts_5hr]
    cc_extra = [len(t) for t in texts_extra]

    lines.append("### Character Count Distribution")
    lines.append("")
    header = "| Stat | 5hr set | Extra samples |"
    sep = "|------|---------|---------------|"
    lines += [header, sep]
    for label, fn in [
        ("Mean", lambda d: f"{statistics.mean(d):.1f}" if d else "N/A"),
        ("Median", lambda d: f"{statistics.median(d):.1f}" if d else "N/A"),
        ("Min", lambda d: str(min(d)) if d else "N/A"),
        ("Max", lambda d: str(max(d)) if d else "N/A"),
    ]:
        lines.append(f"| {label} | {fn(cc_5hr)} | {fn(cc_extra)} |")

    lines.append("")
    return "\n".join(lines)


def section_top_regressions(models: dict) -> str:
    """Top 20 worst regressions (samples where 10hr-linear is much worse than 5hr)."""
    lines = ["## 8. Top 20 Worst Regressions (10hr-linear vs 5hr)", ""]

    samples_5hr = {s["id"]: s for s in models["5hr"]["per_sample"] if s["wer"] is not None}

    regressions = []
    for s in models["10hr_linear"]["per_sample"]:
        if s["wer"] is None or s["id"] not in samples_5hr:
            continue
        w5 = samples_5hr[s["id"]]["wer"]
        w10 = s["wer"]
        delta = w10 - w5
        if delta > 0:
            regressions.append({
                "id": s["id"],
                "wer_5hr": w5,
                "wer_10hr": w10,
                "delta": delta,
                "ref": s["reference_normalized"],
                "hyp_5hr": samples_5hr[s["id"]]["hypothesis_normalized"],
                "hyp_10hr": s["hypothesis_normalized"],
            })

    regressions.sort(key=lambda x: x["delta"], reverse=True)

    for i, r in enumerate(regressions[:20]):
        ref_wc = word_count(r["ref"])
        lines.append(f"### {i+1}. `{r['id']}` (ref: {ref_wc} words, delta: +{pct(r['delta'])})")
        lines.append(f"- **5hr WER**: {pct(r['wer_5hr'])} → **10hr WER**: {pct(r['wer_10hr'])}")
        lines.append(f"- **Reference**: {r['ref']}")
        lines.append(f"- **5hr hypothesis**: {r['hyp_5hr']}")
        lines.append(f"- **10hr hypothesis**: {r['hyp_10hr']}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Analyze why 5hr model beats 10hr models"
    )
    parser.add_argument(
        "--results_5hr", type=str,
        default="results/qwen_finetuned_iv.json",
        help="5hr model results JSON"
    )
    parser.add_argument(
        "--results_10hr_linear", type=str,
        default="results/hindi-10hr-optimized_iv.json",
        help="10hr linear model results JSON"
    )
    parser.add_argument(
        "--results_10hr_cosine", type=str,
        default="results/hindi-10hr-cosine_iv.json",
        help="10hr cosine model results JSON"
    )
    parser.add_argument(
        "--test_manifest", type=str,
        default="data/benchmarks/indicvoices_hindi/test.jsonl",
        help="Test manifest JSONL with duration field"
    )
    parser.add_argument(
        "--train_5hr", type=str,
        default="data/hindi_5hr/train.jsonl",
        help="5hr training data JSONL"
    )
    parser.add_argument(
        "--train_10hr", type=str,
        default="data/hindi_10hr/train.jsonl",
        help="10hr training data JSONL"
    )
    parser.add_argument(
        "--output", type=str,
        default="results/analysis_5hr_vs_10hr.md",
        help="Output markdown report path"
    )

    args = parser.parse_args()

    logger.info("Loading result files...")
    models = {
        "5hr": load_results(args.results_5hr),
        "10hr_linear": load_results(args.results_10hr_linear),
        "10hr_cosine": load_results(args.results_10hr_cosine),
    }

    for k, m in models.items():
        n = len(m.get("per_sample", []))
        logger.info(f"  {k}: {n} samples, WER={m['metrics']['wer']:.4f}")

    logger.info("Loading test manifest...")
    test_manifest = list(read_jsonl(args.test_manifest))
    logger.info(f"  {len(test_manifest)} test entries")

    logger.info("Loading training data...")
    train_5hr = list(read_jsonl(args.train_5hr))
    train_10hr = list(read_jsonl(args.train_10hr))
    logger.info(f"  5hr: {len(train_5hr)}, 10hr: {len(train_10hr)}")

    # Build report
    report_parts = [
        "# Analysis: Why 5hr Model Beats 10hr Models",
        "",
        "Comparing 3 LoRA-finetuned Qwen3-ASR-0.6B models on 4,740 IndicVoices Hindi test samples.",
        "",
        f"- **5hr** ({models['5hr']['model_name']}): WER {pct(models['5hr']['metrics']['wer'])}",
        f"- **10hr-linear** ({models['10hr_linear']['model_name']}): WER {pct(models['10hr_linear']['metrics']['wer'])}",
        f"- **10hr-cosine** ({models['10hr_cosine']['model_name']}): WER {pct(models['10hr_cosine']['metrics']['wer'])}",
        "",
    ]

    logger.info("Computing Section 1: Summary Statistics...")
    report_parts.append(section_summary(models))

    logger.info("Computing Section 2: WER Distribution...")
    report_parts.append(section_wer_distribution(models))

    logger.info("Computing Section 3: Win/Loss/Tie...")
    report_parts.append(section_win_loss_tie(models))

    logger.info("Computing Section 4: Duration-Based Analysis...")
    report_parts.append(section_duration(models, test_manifest))

    logger.info("Computing Section 5: Word-Count Analysis...")
    report_parts.append(section_word_count(models))

    logger.info("Computing Section 6: Error Types (this may take a moment)...")
    report_parts.append(section_error_types(models))

    logger.info("Computing Section 7: Training Data Characterization...")
    report_parts.append(section_training_data(train_5hr, train_10hr))

    logger.info("Computing Section 8: Top Regressions...")
    report_parts.append(section_top_regressions(models))

    report = "\n".join(report_parts)

    # Write output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    logger.info(f"Report saved to {output_path}")
    logger.info(f"Report length: {len(report)} chars, {report.count(chr(10))} lines")


if __name__ == "__main__":
    main()
