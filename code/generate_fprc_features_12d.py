"""Generate 12D FPRC features for both production datasets."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RADII = (5, 10, 15, 20)
FEATURE_DIM = len(RADII) * 3
DATASETS = {
    "linear": ("list-364.txt", "ca", "features_fprc_linear_12d", 364, 78419),
    "blind": ("list-superset.txt", "ca_blind", "features_fprc_blind_12d", 346, 74652),
}


def compute_features(coords):
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or not len(coords) or not np.isfinite(coords).all():
        raise ValueError(f"Expected finite nonempty N-by-3 coordinates, got {coords.shape}")

    squared_distances = np.zeros((len(coords), len(coords)), dtype=np.float64)
    for axis in coords.T:
        squared_distances += (axis[:, None] - axis[None, :]) ** 2

    features = np.zeros((len(coords), len(RADII), 3))
    for column, cutoff in enumerate(RADII):
        adjacency = squared_distances <= cutoff**2
        np.fill_diagonal(adjacency, False)
        degrees = adjacency.sum(axis=1)
        for node in np.flatnonzero(degrees):
            neighbors = np.flatnonzero(adjacency[node])
            triangles = adjacency[np.ix_(neighbors, neighbors)].sum(axis=1)
            curvatures = 4 - degrees[node] - degrees[neighbors] + 3 * triangles
            total = curvatures.sum()
            features[node, column] = (total / len(neighbors), total, curvatures.var(ddof=0))
    return features.reshape(len(coords), -1)


def read_ids(path, count):
    ids = [Path(line.strip()).stem.split("_")[0].upper()
           for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError(f"Expected {count} distinct IDs in {path}")
    return ids


def save_array(path, matrix):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.save(handle, matrix, allow_pickle=False)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def generate_dataset(data, name):
    list_name, ca_name, feature_name, n_proteins, n_ca = DATASETS[name]
    ids = read_ids(data / "lists" / list_name, n_proteins)
    ca_dir = data / ca_name
    output = data / feature_name
    matrices = {}

    print(f"{name}: {n_proteins} proteins, radii {RADII}", flush=True)
    for pid in ids:
        coords = np.load(ca_dir / f"{pid}_coords.npy", allow_pickle=False)
        labels = np.load(ca_dir / f"{pid}_bfactors.npy", allow_pickle=False)
        if (coords.ndim != 2 or coords.shape[1] != 3 or not len(coords)
                or labels.shape != (len(coords),)):
            raise ValueError(f"{pid}: inconsistent coordinates {coords.shape} and labels {labels.shape}")
        if not np.isfinite(coords).all() or not np.isfinite(labels).all():
            raise ValueError(f"{pid}: non-finite coordinates or labels")

        matrices[pid] = compute_features(coords)

    count = sum(map(len, matrices.values()))
    if count != n_ca:
        raise ValueError(f"{name}: expected {n_ca} CA rows, got {count}")

    # Complete validation before saving the new feature matrices.
    for pid in ids:
        save_array(output / f"{pid}_features.npy", matrices[pid])
    print(f"Saved {n_proteins} proteins, {count} CA rows, {FEATURE_DIM} columns to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("linear", "blind", "both"), default="both")
    args = parser.parse_args()
    selected = DATASETS if args.dataset == "both" else (args.dataset,)
    for name in selected:
        generate_dataset(ROOT / "data", name)


if __name__ == "__main__":
    main()
