"""Compare two four-radius FPRC representations on the 30 small proteins."""

import argparse
import csv
import importlib.util
import os
from pathlib import Path
from tempfile import mkdtemp

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


BASELINE_RADII = (5, 10, 15, 20)
SMALL_RADII = (5, 7, 9, 11)
FEATURE_DIM = 12
N_PROTEINS = 30
N_CA = 907


def load_generator(source):
    path = source / "code/generate_fprc_features_12d.py"
    spec = importlib.util.spec_from_file_location("fprc_generator_12d", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load production generator: {path}")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    if generator.RADII != BASELINE_RADII or generator.FEATURE_DIM != FEATURE_DIM:
        raise ValueError(f"Unexpected production configuration in {path}")
    return generator


def generate_features(generator, coords, radii):
    # Reuse the production implementation with the chosen four-radius bank.
    original_radii = generator.RADII
    try:
        generator.RADII = radii
        return generator.compute_features(coords)
    finally:
        generator.RADII = original_radii


def fit(features, labels):
    if features.shape != (len(labels), FEATURE_DIM) or labels.ndim != 1 or len(labels) < 2:
        raise ValueError(f"Unexpected feature or target shape: {features.shape}, {labels.shape}")
    if not np.isfinite(features).all() or not np.isfinite(labels).all():
        raise ValueError("Non-finite features or B-factors")
    model = LinearRegression(fit_intercept=True)
    prediction = model.fit(features, labels).predict(features)
    return {
        "pcc": float(pearsonr(labels, prediction)[0]) if np.ptp(labels) and np.ptp(prediction) else float("nan"),
        "rmse": float(np.sqrt(mean_squared_error(labels, prediction))),
        "r2": float(r2_score(labels, prediction)) if np.ptp(labels) else float("nan"),
        "rank": int(model.rank_),
        "residual_df": int(len(labels) - model.rank_ - 1),
    }


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, radii, group):
    return {
        "configuration": group,
        "radii": " ".join(map(str, radii)),
        "n_features": FEATURE_DIM,
        "n_proteins": len(rows),
        "n_ca": sum(row["n_ca"] for row in rows),
        "mean_pcc": float(np.mean([row["pcc"] for row in rows])),
        "mean_rmse": float(np.mean([row["rmse"] for row in rows])),
        "mean_r2": float(np.mean([row["r2"] for row in rows])),
        "mean_rank": float(np.mean([row["rank"] for row in rows])),
        "mean_residual_df": float(np.mean([row["residual_df"] for row in rows])),
        "saturated_fits": sum(row["residual_df"] == 0 for row in rows),
        "undefined_pcc": sum(not np.isfinite(row["pcc"]) for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--source", type=Path, default=root)
    parser.add_argument("--output-dir", type=Path, default=root / "results/small_radii_12d")
    args = parser.parse_args()
    generator = load_generator(args.source)
    data = args.source / "data"
    ids = generator.read_ids(data / "lists/list-small.txt", N_PROTEINS)
    baseline_path = args.source / "results/linear/ca_mean_sum_variance_12d/per_protein_metrics.csv"
    with baseline_path.open(newline="", encoding="utf-8-sig") as handle:
        saved = {row["pdb_id"]: row for row in csv.DictReader(handle)}

    baseline_rows = []
    small_rows = []
    for pid in ids:
        coords = np.load(data / "ca" / f"{pid}_coords.npy", allow_pickle=False)
        labels = np.load(data / "ca" / f"{pid}_bfactors.npy", allow_pickle=False)
        stored = np.load(data / "features_fprc_linear_12d" / f"{pid}_features.npy", allow_pickle=False)
        baseline = generate_features(generator, coords, BASELINE_RADII)
        np.testing.assert_allclose(baseline, stored, rtol=1e-12, atol=1e-12,
                                   err_msg=f"{pid}: baseline features differ from the production data")
        if int(saved[pid]["n_ca"]) != len(labels):
            raise ValueError(f"{pid}: mismatched CA count")
        original_metrics = fit(baseline, labels)
        for metric in ("pcc", "rmse", "r2"):
            np.testing.assert_allclose(original_metrics[metric], float(saved[pid][metric]),
                                       rtol=1e-7, atol=1e-8, equal_nan=True,
                                       err_msg=f"{pid}: baseline {metric} differs from the production fit")
        reduced = generate_features(generator, coords, SMALL_RADII)
        baseline_rows.append({"pdb_id": pid, "n_ca": len(labels), **original_metrics})
        small_rows.append({"pdb_id": pid, "n_ca": len(labels), **fit(reduced, labels)})

    if sum(row["n_ca"] for row in baseline_rows) != N_CA:
        raise ValueError(f"Expected {N_CA} C-alpha rows")

    results = [summarize(baseline_rows, BASELINE_RADII, "baseline"),
               summarize(small_rows, SMALL_RADII, "smaller_radii")]
    comparison = []
    for old, new in zip(baseline_rows, small_rows):
        row = {"pdb_id": old["pdb_id"], "n_ca": old["n_ca"]}
        for metric in ("pcc", "rmse", "r2", "rank", "residual_df"):
            row[f"baseline_{metric}"] = old[metric]
            row[f"smaller_{metric}"] = new[metric]
        row["delta_pcc"] = new["pcc"] - old["pcc"]
        comparison.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="run.", dir=args.output_dir))
    save_csv(run / "per_protein_metrics.csv", comparison)
    save_csv(run / "summary.csv", results)

    print(f"Small: {N_PROTEINS} proteins, {N_CA} CA atoms; {FEATURE_DIM} features in both groups.")
    print(f"{'Radii':<16} {'PCC':>9} {'RMSE':>9} {'R2':>9} {'Rank':>9} {'Mean df':>9} {'Zero df':>9}")
    for row in results:
        print(f"{row['radii']:<16} {row['mean_pcc']:9.6f} {row['mean_rmse']:9.3f} "
              f"{row['mean_r2']:9.3f} {row['mean_rank']:9.2f} "
              f"{row['mean_residual_df']:9.2f} {row['saturated_fits']:9d}")
    n_improved = sum(row["delta_pcc"] > 0 for row in comparison)
    print(f"Proteins with higher PCC: {n_improved}/{N_PROTEINS}")
    print(f"Results: {run}")


if __name__ == "__main__":
    main()
