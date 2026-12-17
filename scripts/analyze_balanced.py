#!/usr/bin/env python3
"""Compare iv-balanced vs 5hr baseline by word-count buckets."""
import json
import sys
from collections import defaultdict

def load_results(path):
    with open(path) as f:
        data = json.load(f)
    # Build dict: id -> per_sample entry
    return {s["id"]: s for s in data["per_sample"]}

def word_count(text):
    return len(text.split())

def bucket(wc):
    if wc == 1: return "1"
    if wc == 2: return "2"
    if wc == 3: return "3"
    if wc <= 5: return "4-5"
    if wc <= 10: return "6-10"
    if wc <= 20: return "11-20"
    return "21+"

BUCKET_ORDER = ["1", "2", "3", "4-5", "6-10", "11-20", "21+"]

def main():
    baseline_path = "results/qwen_finetuned_iv.json"
    balanced_path = "results/iv-balanced_iv.json"

    baseline = load_results(baseline_path)
    balanced = load_results(balanced_path)

    # Ensure same IDs
    common_ids = set(baseline.keys()) & set(balanced.keys())
    print(f"Common samples: {len(common_ids)}")

    # Group by word-count bucket
    bucket_data = defaultdict(lambda: {"n": 0, "baseline_errors": 0, "balanced_errors": 0,
                                        "baseline_words": 0, "balanced_words": 0,
                                        "baseline_wers": [], "balanced_wers": [],
                                        "wins": 0, "losses": 0, "ties": 0})

    total_baseline_errors = 0
    total_balanced_errors = 0
    total_words = 0

    for sid in sorted(common_ids):
        b = baseline[sid]
        a = balanced[sid]
        ref = b.get("reference_normalized", b["reference"])
        wc = word_count(ref)
        bk = bucket(wc)

        b_wer = b["wer"]
        a_wer = a["wer"]

        bd = bucket_data[bk]
        bd["n"] += 1
        bd["baseline_wers"].append(b_wer)
        bd["balanced_wers"].append(a_wer)

        # Count errors (wer * word_count)
        b_err = round(b_wer * wc)
        a_err = round(a_wer * wc)
        bd["baseline_errors"] += b_err
        bd["balanced_errors"] += a_err
        bd["baseline_words"] += wc
        bd["balanced_words"] += wc

        total_baseline_errors += b_err
        total_balanced_errors += a_err
        total_words += wc

        # Win/loss (balanced wins = lower WER)
        diff = b_wer - a_wer
        if abs(diff) < 0.01:
            bd["ties"] += 1
        elif diff > 0:
            bd["wins"] += 1  # balanced is better
        else:
            bd["losses"] += 1  # balanced is worse

    # Print summary
    print(f"\n## Overall")
    print(f"| Model | Corpus WER |")
    print(f"|-------|-----------|")
    print(f"| 5hr baseline | 24.75% |")
    print(f"| **iv-balanced** | **25.70%** |")
    print(f"| Delta | +0.95% |")

    # Print word-count bucket table
    print(f"\n## WER by Word-Count Bucket")
    print(f"| Ref Words | N | 5hr WER | Balanced WER | Delta | Wins | Losses | Ties |")
    print(f"|-----------|---|---------|-------------|-------|------|--------|------|")

    for bk in BUCKET_ORDER:
        bd = bucket_data[bk]
        if bd["n"] == 0:
            continue
        b_wer = bd["baseline_errors"] / bd["baseline_words"] * 100 if bd["baseline_words"] > 0 else 0
        a_wer = bd["balanced_errors"] / bd["balanced_words"] * 100 if bd["balanced_words"] > 0 else 0
        delta = a_wer - b_wer
        sign = "+" if delta >= 0 else ""
        print(f"| {bk} | {bd['n']} | {b_wer:.2f}% | {a_wer:.2f}% | {sign}{delta:.2f}% | {bd['wins']} | {bd['losses']} | {bd['ties']} |")

    # Short utterance summary (<=5 words)
    short_baseline_err = sum(bucket_data[b]["baseline_errors"] for b in ["1", "2", "3", "4-5"])
    short_balanced_err = sum(bucket_data[b]["balanced_errors"] for b in ["1", "2", "3", "4-5"])
    short_words = sum(bucket_data[b]["baseline_words"] for b in ["1", "2", "3", "4-5"])
    short_n = sum(bucket_data[b]["n"] for b in ["1", "2", "3", "4-5"])

    print(f"\n## Short Utterance Summary (<=5 words)")
    print(f"| Metric | 5hr | Balanced | Delta |")
    print(f"|--------|-----|----------|-------|")
    if short_words > 0:
        sb_wer = short_baseline_err / short_words * 100
        sa_wer = short_balanced_err / short_words * 100
        delta = sa_wer - sb_wer
        sign = "+" if delta >= 0 else ""
        print(f"| WER (<=5 words) | {sb_wer:.2f}% | {sa_wer:.2f}% | {sign}{delta:.2f}% |")
    print(f"| Samples | {short_n} | {short_n} | - |")

    short_wins = sum(bucket_data[b]["wins"] for b in ["1", "2", "3", "4-5"])
    short_losses = sum(bucket_data[b]["losses"] for b in ["1", "2", "3", "4-5"])
    short_ties = sum(bucket_data[b]["ties"] for b in ["1", "2", "3", "4-5"])
    print(f"| Wins/Losses/Ties | {short_wins} | {short_losses} | {short_ties} |")

    # Long utterance summary (>10 words)
    long_baseline_err = sum(bucket_data[b]["baseline_errors"] for b in ["11-20", "21+"])
    long_balanced_err = sum(bucket_data[b]["balanced_errors"] for b in ["11-20", "21+"])
    long_words = sum(bucket_data[b]["baseline_words"] for b in ["11-20", "21+"])
    long_n = sum(bucket_data[b]["n"] for b in ["11-20", "21+"])

    print(f"\n## Long Utterance Summary (>10 words)")
    print(f"| Metric | 5hr | Balanced | Delta |")
    print(f"|--------|-----|----------|-------|")
    if long_words > 0:
        lb_wer = long_baseline_err / long_words * 100
        la_wer = long_balanced_err / long_words * 100
        delta = la_wer - lb_wer
        sign = "+" if delta >= 0 else ""
        print(f"| WER (>10 words) | {lb_wer:.2f}% | {la_wer:.2f}% | {sign}{delta:.2f}% |")
    print(f"| Samples | {long_n} | {long_n} | - |")

    # Error type analysis for short utterances
    print(f"\n## Error Counts")
    print(f"| Scope | 5hr errors | Balanced errors | Delta |")
    print(f"|-------|-----------|----------------|-------|")
    print(f"| Short (<=5 words) | {short_baseline_err} | {short_balanced_err} | {short_balanced_err - short_baseline_err:+d} |")
    long_b = sum(bucket_data[b]["baseline_errors"] for b in ["6-10", "11-20", "21+"])
    long_a = sum(bucket_data[b]["balanced_errors"] for b in ["6-10", "11-20", "21+"])
    print(f"| Long (>5 words) | {long_b} | {long_a} | {long_a - long_b:+d} |")
    print(f"| Total | {total_baseline_errors} | {total_balanced_errors} | {total_balanced_errors - total_baseline_errors:+d} |")

    # Also compare with 10hr models
    print(f"\n## Comparison with 10hr Models (from previous analysis)")
    print(f"| Ref Words | N | 5hr WER | 10hr-lin WER | Balanced WER |")
    print(f"|-----------|---|---------|-------------|-------------|")

    tenhr_wers = {"1": 47.26, "2": 40.72, "3": 50.43, "4-5": 42.58,
                  "6-10": 35.00, "11-20": 26.10, "21+": 22.06}

    for bk in BUCKET_ORDER:
        bd = bucket_data[bk]
        if bd["n"] == 0:
            continue
        b_wer = bd["baseline_errors"] / bd["baseline_words"] * 100 if bd["baseline_words"] > 0 else 0
        a_wer = bd["balanced_errors"] / bd["balanced_words"] * 100 if bd["balanced_words"] > 0 else 0
        t_wer = tenhr_wers.get(bk, 0)
        print(f"| {bk} | {bd['n']} | {b_wer:.2f}% | {t_wer:.2f}% | {a_wer:.2f}% |")

if __name__ == "__main__":
    main()
