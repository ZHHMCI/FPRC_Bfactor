"""Summarize the diameter and edge density of the 30 small proteins."""

import argparse
import csv
from pathlib import Path

import numpy as np

from generate_fprc_features_12d import read_ids


ROOT = Path(__file__).resolve().parents[1]
RADII = (15, 20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "small_geometry")
    args = parser.parse_args()
    ids = read_ids(args.data_dir / "lists" / "list-small.txt", 30)
    rows = []
    for pid in ids:
        coords = np.load(args.data_dir / "ca" / f"{pid}_coords.npy", allow_pickle=False)
        n_ca = len(coords)
        if coords.shape != (n_ca, 3) or n_ca < 2 or not np.isfinite(coords).all():
            raise ValueError(f"{pid}: invalid CA coordinates")
        squared = sum((a[:, None] - a[None, :]) ** 2 for a in coords.T)
        distances = squared[np.triu_indices(n_ca, 1)]
        row = {"pdb_id": pid, "n_ca": n_ca, "diameter_angstrom": float(np.sqrt(distances.max()))}
        for radius in RADII:
            row[f"edge_density_{radius}A"] = float(np.mean(distances <= radius ** 2))
        rows.append(row)

    if sum(row["n_ca"] for row in rows) != 907:
        raise ValueError("Expected 907 CA atoms in the small dataset")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "per_protein_geometry.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    diameter = float(np.mean([row["diameter_angstrom"] for row in rows]))
    print(f"Mean diameter: {diameter:.2f} angstrom")
    for radius in RADII:
        densities = np.asarray([row[f"edge_density_{radius}A"] for row in rows])
        print(f"{radius} angstrom: mean edge density {densities.mean():.2%}; complete graphs {np.count_nonzero(densities == 1.0)}/30")


if __name__ == "__main__":
    main()
