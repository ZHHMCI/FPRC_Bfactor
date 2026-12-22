"""Display three CAL-style tables for a completed 24D FPRC blind run."""

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"small": 30, "medium": 36, "large": 34, "superset": 346}
PROTOCOLS = {"atom": "Atom-level 10-fold", "protein": "Protein-level 10-fold", "lopo": "LOPO"}
MODELS = ("RF", "GBDT")


def read_summary(run):
    path = run / "all_datasets_summary.csv"
    if not path.is_file():
        evaluator = ROOT / "code/evaluate_fprc_blind_all_24d.py"
        subprocess.run([sys.executable, str(evaluator), "--summarize",
                        "--output-dir", str(run)], check=True)

    records = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["dataset"], row["protocol"], row["model"])
            if key in records:
                raise ValueError(f"Duplicate entry: {key}")
            records[key] = row
    expected = {(d, p, m) for d in DATASETS for p in PROTOCOLS for m in MODELS}
    if records.keys() != expected:
        raise ValueError(f"Missing or unexpected groups: {sorted(expected ^ records.keys())}")
    for (dataset, protocol, model), row in records.items():
        count = DATASETS[dataset] if protocol == "lopo" else 100
        if int(row["n_runs"]) != count:
            raise ValueError(f"{dataset} {protocol} {model}: expected {count} runs, got {row['n_runs']}")
        missing = int(row["n_undefined_pcc"])
        if missing:
            print(f"WARNING: {dataset} {protocol} {model}: {missing} undefined PCC values")
        for field in ("mean_rmse", "std_rmse", "mean_pcc", "std_pcc"):
            value = float(row[field])
            if missing and field.endswith("pcc") and math.isnan(value):
                continue
            if not math.isfinite(value):
                raise ValueError(f"{dataset} {protocol} {model}: invalid {field}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Path to one run.XXXXXXXX directory")
    args = parser.parse_args()
    run = args.run_dir
    if run is None:
        runs = sorted(p for p in (ROOT / "results/blind_all_24d").glob("run.*") if p.is_dir())
        if len(runs) != 1:
            parser.error("Specify --run-dir. Available runs:\n" + "\n".join(map(str, runs)))
        run = runs[0]
    if not run.is_dir():
        parser.error(f"Run directory does not exist: {run}")
    print(f"Run: {run.resolve()}", flush=True)
    records = read_summary(run)
    print(f"Verified {len(records)} groups, {sum(int(r['n_runs']) for r in records.values())} fits")
    columns = ["Dataset", "RF PCC", "RF RMSE", "GBDT PCC", "GBDT RMSE"]
    table = []
    for protocol, title in PROTOCOLS.items():
        print(f"\n{title} (mean ± SD)")
        print("".join(f"{name:<19}" for name in columns))
        for dataset in DATASETS:
            cells = [dataset.capitalize()]
            for model in MODELS:
                row = records[dataset, protocol, model]
                for metric in ("pcc", "rmse"):
                    mean = float(row["mean_" + metric])
                    sd = float(row["std_" + metric])
                    cells.append(f"{mean:.3f} ± {sd:.3f}" if math.isfinite(mean) else "undefined")
            table.append([title, *cells])
            print("".join(f"{cell:<19}" for cell in cells))
    output = run / "blind_tables.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Protocol", *columns])
        writer.writerows(table)
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
