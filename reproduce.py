from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TABLE7 = ROOT / "statistical_analysis" / "table7"
AGGREGATES = ROOT / "results" / "classification_aggregates"

parser = argparse.ArgumentParser(description="Reconstruct Table 7 from saved aggregate results.")
parser.add_argument("step", choices=["table7"])
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
out = args.out.resolve()
if out.exists():
    parser.error("Choose an output directory that does not already exist.")
subprocess.run([
    sys.executable, "-B", str(TABLE7 / "reproduce_table7.py"),
    "--metrics-file", str(AGGREGATES / "metrics_by_repeat_seed.csv"),
    "--intervals-file", str(AGGREGATES / "performance_cluster_intervals.csv"),
    "--original-tables", str(TABLE7 / "original_tables.json"),
    "--output-dir", str(out),
], check=True)
