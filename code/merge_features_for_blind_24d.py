"""Join 12 FPRC columns and 12 additional descriptors by PDB ID and CA row."""

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "data"


def index_files(folder, suffix):
    files = {}
    for path in folder.iterdir():
        if not path.is_file() or not path.name.lower().endswith(suffix):
            continue
        pid = path.name[:-len(suffix)].upper()
        if len(pid) != 4 or not pid.isalnum() or pid in files:
            raise ValueError(f"Unexpected or duplicate ID: {path}")
        files[pid] = path
    return files


def merge_one(feature_path, csv_path, label_path):
    features = np.load(feature_path, allow_pickle=False)
    labels = np.load(label_path, allow_pickle=False)
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = [name.strip() for name in next(reader, [])]
        keys = [name.lower().replace("-", "").replace("_", "").replace(" ", "") for name in header]
        if len(header) != 13 or keys.count("bfactor") != 1:
            raise ValueError(f"Expected 12 descriptors and B-factor, found {header}")
        target = keys.index("bfactor")
        values = np.asarray([row for row in reader if row], dtype=float)
    if (labels.ndim != 1 or not len(labels) or features.shape != (len(labels), 12)
            or values.shape != (len(labels), 13)):
        raise ValueError(f"FPRC {features.shape}, CSV {values.shape}, labels {labels.shape}")
    if not all(np.isfinite(array).all() for array in (features, labels, values)):
        raise ValueError("Non-finite data")
    mismatch = np.flatnonzero(~np.isclose(values[:, target], labels, rtol=0, atol=1e-6))
    if len(mismatch):
        raise ValueError(f"B-factor mismatch at CA row {mismatch[0] + 1}")
    header.pop(target)
    return np.column_stack((features, np.delete(values, target, axis=1))), header


def main():
    features = index_files(DATA / "features_fprc_blind_12d", "_features.npy")
    additional = index_files(DATA / "features_additional", ".csv")
    labels = index_files(DATA / "ca_blind", "_bfactors.npy")
    if len(features) != 346 or features.keys() != additional.keys() or features.keys() != labels.keys():
        raise ValueError(f"Expected 346 matching IDs. FPRC={len(features)}, CSV={len(additional)}, "
                         f"labels={len(labels)}, CSV differences={sorted(features.keys() ^ additional.keys())}, "
                         f"label differences={sorted(features.keys() ^ labels.keys())}")

    matrices = {}
    expected_header = None
    errors = []
    for pid in sorted(features):
        try:
            matrix, header = merge_one(features[pid], additional[pid], labels[pid])
            if expected_header is None:
                expected_header = header
            if header != expected_header:
                raise ValueError(f"Different descriptor names or order: {header}")
            matrices[pid] = matrix
        except (ValueError, OSError, csv.Error) as error:
            errors.append(f"{pid}: {error}")
    if errors:
        raise SystemExit(f"Failed for {len(errors)} proteins.\n" + "\n".join(errors[:10]))

    n_ca = sum(map(len, matrices.values()))
    if n_ca != 74652:
        raise ValueError(f"Expected 74652 CA rows, got {n_ca}")

    output = DATA / "features_blind_24d"
    output.mkdir(parents=True, exist_ok=True)
    for pid, matrix in matrices.items():
        handle = NamedTemporaryFile(dir=output, suffix=".tmp", delete=False)
        temporary = Path(handle.name)
        try:
            with handle:
                np.save(handle, matrix, allow_pickle=False)
            temporary.replace(output / f"{pid}_features.npy")
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Proteins: {len(matrices)}, CA rows: {sum(map(len, matrices.values()))}, columns: 12 + 12 = 24")
    for pid in sorted(matrices)[:3]:
        print(pid, matrices[pid].shape)
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
