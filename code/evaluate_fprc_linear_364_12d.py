import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_LISTS = {
    "small": "list-small.txt",
    "medium": "list-medium.txt",
    "large": "list-large.txt",
    "full364": "list-364.txt",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate per-protein least-squares B-factor fitting."
    )
    parser.add_argument(
        "--list-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "lists"
    )
    parser.add_argument(
        "--ca-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "ca"
    )
    parser.add_argument(
        "--feature-dir",
        type=Path,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
    )
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    args.feature_dir = args.feature_dir or PROJECT_ROOT / "data" / "features_fprc_linear_12d"
    args.output_dir = args.output_dir or PROJECT_ROOT / "results" / "linear" / "ca_mean_sum_variance_12d"
    return args


def protein_id(name):
    """Normalize a list entry to its protein ID."""
    return Path(name).stem.split("_")[0].upper()


def read_ids(path):
    entries = [
        line.strip()
        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

    ids = [protein_id(entry) for entry in entries]

    if not ids:
        raise ValueError(f"Empty protein list: {path}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate protein IDs: {path}")

    return ids


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()

    datasets = {
        name: read_ids(args.list_dir / filename)
        for name, filename in DATASET_LISTS.items()
    }

    full_ids = datasets["full364"]
    if len(full_ids) != 364:
        raise ValueError(f"Expected 364 fitting proteins, got {len(full_ids)}")
    full_id_set = set(full_ids)

    # Ensure every dataset is contained in the full protein collection.
    for name, ids in datasets.items():
        outside = set(ids) - full_id_set

        if outside:
            raise ValueError(
                f"{name}: IDs absent from the full list: "
                + ", ".join(sorted(outside))
            )

    # Check all required files before starting any fits.
    missing = []

    for pid in full_ids:
        for path in [
            args.feature_dir / f"{pid}_features.npy",
            args.ca_dir / f"{pid}_bfactors.npy",
        ]:
            if not path.is_file():
                missing.append(str(path))

    if missing:
        raise FileNotFoundError(
            "Required files are missing:\n" + "\n".join(missing)
        )

    prediction_dir = args.output_dir / "predictions"

    print(f"Feature directory: {args.feature_dir}", flush=True)
    print(f"Output directory: {args.output_dir}", flush=True)

    metrics = {}
    protein_rows = []

    # Fit each protein independently using all its CA atoms.
    for index, pid in enumerate(full_ids, start=1):
        X = np.load(
            args.feature_dir / f"{pid}_features.npy",
            allow_pickle=False
        )
        y = np.load(
            args.ca_dir / f"{pid}_bfactors.npy",
            allow_pickle=False
        )

        if X.ndim != 2 or X.shape[1] != 12:
            raise ValueError(
                f"{pid}: expected an N-by-12 feature matrix, got {X.shape}"
            )
        if y.shape != (len(X),) or len(y) < 2:
            raise ValueError(f"{pid}: invalid or mismatched label array")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError(f"{pid}: non-finite features or labels")

        if args.check_data:
            continue

        model = LinearRegression(fit_intercept=True)
        model.fit(X, y)
        y_pred = model.predict(X)

        # PCC is undefined for a constant target or fitted profile.
        if np.ptp(y) == 0 or np.ptp(y_pred) == 0:
            pcc = float("nan")
            print(
                f"WARNING: {pid}: PCC is undefined for a constant profile.",
                flush=True
            )
        else:
            pcc = float(pearsonr(y, y_pred)[0])

        rmse = float(np.sqrt(mean_squared_error(y, y_pred)))

        # Avoid assigning an artificial R-squared to constant targets.
        r_squared = (
            float(r2_score(y, y_pred))
            if np.ptp(y) != 0
            else float("nan")
        )

        row = {
            "pdb_id": pid,
            "n_ca": len(y),
            "pcc": pcc,
            "rmse": rmse,
            "r2": r_squared,
        }

        metrics[pid] = row
        protein_rows.append(row)

        # CA indices follow the order used during coordinate extraction.
        write_csv(
            prediction_dir / f"{pid}_predictions.csv",
            ["ca_index", "experimental_bfactor", "fitted_bfactor"],
            (
                {
                    "ca_index": i + 1,
                    "experimental_bfactor": float(y[i]),
                    "fitted_bfactor": float(y_pred[i]),
                }
                for i in range(len(y))
            )
        )

        print(
            f"[{index}/{len(full_ids)}] {pid} | "
            f"CA={len(y)} | PCC={pcc:.6f} | "
            f"RMSE={rmse:.6f} | R2={r_squared:.6f}",
            flush=True
        )

    if args.check_data:
        print(f"PASS: {len(full_ids)} proteins, exactly 12 columns per protein.", flush=True)
        return

    write_csv(
        args.output_dir / "per_protein_metrics.csv",
        ["pdb_id", "n_ca", "pcc", "rmse", "r2"],
        protein_rows
    )

    summary_rows = []

    # Average per-protein metrics with equal weight for each protein.
    # Undefined metrics remain NaN rather than being silently excluded.
    for name, ids in datasets.items():
        rows = [metrics[pid] for pid in ids]

        summary_rows.append({
            "dataset": name,
            "n_proteins": len(rows),
            "n_ca": sum(row["n_ca"] for row in rows),
            "mean_pcc": float(np.mean([row["pcc"] for row in rows])),
            "mean_rmse": float(np.mean([row["rmse"] for row in rows])),
            "mean_r2": float(np.mean([row["r2"] for row in rows])),
        })

    write_csv(
        args.output_dir / "dataset_summary.csv",
        [
            "dataset",
            "n_proteins",
            "n_ca",
            "mean_pcc",
            "mean_rmse",
            "mean_r2",
        ],
        summary_rows
    )

    print("\nDATASET SUMMARY", flush=True)

    for row in summary_rows:
        print(
            f"{row['dataset']:<10} | "
            f"Proteins={row['n_proteins']} | "
            f"PCC={row['mean_pcc']:.6f} | "
            f"RMSE={row['mean_rmse']:.6f} | "
            f"R2={row['mean_r2']:.6f}",
            flush=True
        )

    print(f"\nResults saved to: {args.output_dir}", flush=True)
    print("Finished.", flush=True)


if __name__ == "__main__":
    main()
