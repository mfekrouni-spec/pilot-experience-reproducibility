"""Reproduce Table 7 from saved scores; no fitting, rescoring or inference.

Python 3.9+; standard library only. Example:
python reproduce_table7.py --metrics-file metrics_by_repeat_seed.csv \
  --intervals-file performance_cluster_intervals.csv \
  --original-tables original_tables.json --output-dir tables_reproduced
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_record(path: Path):
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def reproduce(metrics_file: Path, intervals_file: Path, original_tables: Path, output_dir: Path):
    metrics = read_csv(metrics_file)
    intervals = read_csv(intervals_file)
    with original_tables.open(encoding="utf-8-sig") as stream:
        original = json.load(stream)
    family_names = {"XGB": "xgboost", "RF": "random_forest", "SVM": "rbf_svm"}
    budgets = (3, 5, 7, 9)
    methods = {f"subset_{rule}_k{k}" for rule in ("accuracy", "robust") for k in budgets}
    methods.add("weight_only")
    grouped = defaultdict(list)
    for row in metrics:
        if row["rule"] == "primary" and row["family"] in family_names.values() and row["method"] in methods:
            grouped[row["family"], row["method"], row["scenario"]].append(row)
    indexed_intervals = {(r["family"], r["method"], r["outcome"]): r for r in intervals}
    expected_evaluations = {(str(repeat), str(seed)) for repeat in range(3) for seed in range(5)}
    original_rows = original[3][2:]
    require(len(original_rows) == 12, "The original all-budget table must have 12 data rows")
    require({(r[0], int(r[1])) for r in original_rows} == {(family, k) for family in family_names for k in budgets},
            "Unexpected family/budget rows in original table")
    display = [["Family", "Groups", "Accuracy BA", "Accuracy worst paired BA", "Accuracy ROC AUC",
                "Loss-aware BA", "Loss-aware worst paired BA", "Loss-aware ROC AUC"]]
    long_rows = []
    for old in original_rows:
        short, k = old[0], int(old[1])
        family = family_names[short]
        display_row = [short, str(k)]
        for selector, offset in (("accuracy", 2), ("robust", 5)):
            method = f"subset_{selector}_k{k}"
            full = grouped[family, method, "full"]
            require(len(full) == 15 and {(r["repeat"], r["search_seed"]) for r in full} == expected_evaluations,
                    f"Incomplete or duplicate complete-input scores: {family}/{method}")
            require(all(math.isfinite(float(r[m])) for r in full for m in ("balanced_accuracy", "roc_auc")),
                    f"Nonfinite complete-input scores: {family}/{method}")
            complete_ba = 100 * statistics.mean(float(r["balanced_accuracy"]) for r in full)
            auc = statistics.mean(float(r["roc_auc"]) for r in full)
            require(0 <= auc <= 1, f"AUC outside 0–1: {family}/{method}")
            pair_means = []
            for (f, m, scenario), values in grouped.items():
                if f != family or m != method or "+" not in scenario:
                    continue
                require(len(values) == 15 and {(r["repeat"], r["search_seed"]) for r in values} == expected_evaluations,
                        f"Incomplete paired-loss scores: {family}/{method}/{scenario}")
                require(all(r["missing_count"] == "2" and math.isfinite(float(r["balanced_accuracy"])) for r in values),
                        f"Invalid paired-loss scores: {family}/{method}/{scenario}")
                pair_means.append(100 * statistics.mean(float(r["balanced_accuracy"]) for r in values))
            require(len(pair_means) == 36, f"Expected 36 paired-loss scenarios: {family}/{method}")
            worst_pair_from_scores = min(pair_means)
            worst_pair = float(indexed_intervals[family, method, "pair_worst"]["balanced_accuracy_pct"])
            stored_complete = float(indexed_intervals[family, method, "complete"]["balanced_accuracy_pct"])
            require(abs(worst_pair_from_scores - worst_pair) < 1e-10, f"Paired-loss mismatch: {family}/{method}")
            require(abs(complete_ba - stored_complete) < 1e-10, f"Complete BA mismatch: {family}/{method}")
            require(f"{complete_ba:.2f}" == old[offset], f"Original table complete BA mismatch: {family}/{method}")
            require(f"{worst_pair:.2f}" == old[offset + 1], f"Original table worst BA mismatch: {family}/{method}")
            if k == 9:
                reference = grouped[family, "weight_only", "full"]
                require(len(reference) == 15, f"Missing nine-group reference: {family}")
                reference_auc = statistics.mean(float(r["roc_auc"]) for r in reference)
                require(abs(auc - reference_auc) < 1e-14, f"Nine-group AUC reference mismatch: {family}/{selector}")
            long_rows.append(dict(family=family, family_short=short, groups=k, selector=selector, method=method,
                                  n_evaluations=15, complete_ba_pct=complete_ba, worst_paired_ba_pct=worst_pair,
                                  complete_roc_auc=auc))
            display_row.extend([f"{complete_ba:.2f}", f"{worst_pair:.2f}", f"{auc:.4f}"])
        display.append(display_row)
    verification = {
        "all_24_complete_ba_roundings_match_original_table": True,
        "all_24_worst_paired_ba_roundings_match_original_table": True,
        "all_24_complete_ba_match_saved_interval_scores": True,
        "all_24_worst_paired_ba_match_minimum_of_36_scenario_means": True,
        "nine_group_auc_equals_learned_reference_for_both_selectors": True,
    }
    payload = dict(rows=display, data=long_rows, verification=verification,
                   notes="Complete-input AUC is the arithmetic mean across 15 saved evaluations. BA is percent; AUC is on 0–1 scale. Worst paired BA is the minimum of mask-specific repeated means, taken from the saved interval summary and independently checked against scenario scores. No new models, predictions, significance tests or confidence intervals were computed.",
                   sources={"metrics": source_record(metrics_file), "intervals": source_record(intervals_file),
                            "original_tables": source_record(original_tables)})
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "table7_saved_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(display)
    with (output_dir / "table7_saved_metrics_long.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(long_rows[0]))
        writer.writeheader()
        writer.writerows(long_rows)
    (output_dir / "table7_saved_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics-file", type=Path, required=True, help="Saved metrics_by_repeat_seed.csv")
    parser.add_argument("--intervals-file", type=Path, required=True, help="Saved performance_cluster_intervals.csv")
    parser.add_argument("--original-tables", type=Path, required=True, help="Original manuscript tables JSON")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the three Table 7 files")
    args = parser.parse_args()
    payload = reproduce(args.metrics_file, args.intervals_file, args.original_tables, args.output_dir)
    print(json.dumps({"output_directory": str(args.output_dir.resolve()), "data_rows": len(payload["rows"]) - 1,
                      "verification": payload["verification"]}, indent=2))


if __name__ == "__main__":
    main()
