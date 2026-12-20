"""Verify manuscript Table 9 or reproduce the archived Table 7 from saved aggregate results."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "statistical_analysis" / "table7"
AGGREGATES = ROOT / "results" / "classification_aggregates"
INTERVALS = AGGREGATES / "performance_cluster_intervals.csv"
REFERENCE = ROOT / "results" / "tables" / "Table_9.csv"
FAMILIES = {"XGB": "xgboost", "RF": "random_forest", "SVM": "rbf_svm"}


def reconstruct(out, quiet=False):
    """Use the original check of 15 complete scores and 36 paired-loss means."""
    subprocess.run([
        sys.executable, "-B", str(ARCHIVE / "reproduce_table7.py"),
        "--metrics-file", str(AGGREGATES / "metrics_by_repeat_seed.csv"),
        "--intervals-file", str(INTERVALS),
        "--original-tables", str(ARCHIVE / "original_tables.json"),
        "--output-dir", str(out),
    ], check=True, stdout=subprocess.DEVNULL if quiet else None)


def read_records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def current_table(out):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        reconstruct(work, quiet=True)
        scores = read_records(work / "table7_saved_metrics_long.csv")
    index = {(s["family"], s["method"]): s for s in scores}
    if len(scores) != 24 or len(index) != 24:
        raise ValueError("Expected 24 distinct classifier and selection combinations.")
    intervals = {}
    for record in read_records(INTERVALS):
        key = record["family"], record["method"], record["outcome"]
        if key[:2] not in index or key[-1] not in ("complete", "pair_worst"):
            continue
        if key in intervals or [record[k] for k in (
                "independent_pilots", "outer_repeats", "search_seeds")] != ["35", "3", "5"]:
            raise ValueError(f"Duplicate or incompatible interval for {key}")
        intervals[key] = record
    if len(intervals) != 48:
        raise ValueError("Expected 48 intervals for Table 9.")
    rows = [["Model and\ngroups", "Accuracy rule\nFull [95% CI]", "Accuracy rule\nLoss [95% CI]",
             "Loss-aware rule\nFull [95% CI]", "Loss-aware rule\nLoss [95% CI]"]]
    for short, family in FAMILIES.items():
        for size in (3, 5, 7, 9):
            row = [f"{short}, {size}"]
            for rule in ("accuracy", "robust"):
                method = f"subset_{rule}_k{size}"
                score = index[family, method]
                for outcome, field in (("complete", "complete_ba_pct"),
                                       ("pair_worst", "worst_paired_ba_pct")):
                    record = intervals[family, method, outcome]
                    value = float(score[field])
                    low = float(record["ci95_low_pct"])
                    high = float(record["ci95_high_pct"])
                    if not (0 <= low <= high <= 100 and 0 <= value <= 100 and
                            abs(value - float(record["balanced_accuracy_pct"])) < 1e-10):
                        raise ValueError(f"Invalid summary for {family}, {method}, {outcome}")
                    row.append(f"{value:.2f} [{low:.2f}, {high:.2f}]")
            rows.append(row)
    with REFERENCE.open(encoding="utf-8-sig", newline="") as stream:
        reference = list(csv.reader(stream))
    if rows != reference:
        raise ValueError("The reconstructed values or labels differ from results/tables/Table_9.csv.")
    out.mkdir(parents=True, exist_ok=False)
    target = out / "Table_9.csv"
    with target.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)
    print(f"Table 9 verified. All 48 estimates and saved 95% intervals match. Wrote {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["table9", "table7"],
                        help="table9 for the current comparison, table7 for archived BA and AUC")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error("Choose an output directory that does not already exist.")
    if args.step == "table7":
        reconstruct(out)
    else:
        current_table(out)


if __name__ == "__main__":
    main()
