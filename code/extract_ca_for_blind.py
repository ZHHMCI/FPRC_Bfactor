import argparse
import csv
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def protein_id(name):
    """Normalize a filename or list entry to its protein ID."""
    return Path(name).stem.split("_")[0].upper()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract CA coordinates and B-factors for blind prediction."
    )
    parser.add_argument(
        "--list-file",
        type=Path,
        default=PROJECT_ROOT / "data" / "lists" / "list-superset.txt"
    )
    parser.add_argument(
        "--pdb-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "pdbs_blind"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "ca_blind"
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "ca_extraction_blind"
    )
    return parser.parse_args()


def read_ids(path):
    """Read protein IDs in the order specified by the list."""
    ids = [
        protein_id(line.strip())
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    if not ids:
        raise ValueError("The protein list is empty.")

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate protein IDs in the list.")

    return ids


def find_pdb_files(folder):
    """Map filenames such as 1ABA_CA.pdb to protein IDs."""
    files = {}

    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() == ".pdb":
            pid = protein_id(path.name)

            if pid in files:
                raise ValueError(f"Multiple PDB files found for {pid}")

            files[pid] = path

    return files


def extract_ca(path):
    """Extract coordinates and B-factors from the same ATOM CA records."""
    coordinates = []
    bfactors = []

    with path.open() as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue

            if line[12:16].strip() != "CA":
                continue

            coordinates.append([
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            ])
            bfactors.append(float(line[60:66]))

    coordinates = np.asarray(coordinates, dtype=float)
    bfactors = np.asarray(bfactors, dtype=float)

    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError(f"{path.name}: no valid CA coordinates.")

    if bfactors.shape != (len(coordinates),):
        raise ValueError(f"{path.name}: coordinates and labels are not aligned.")

    if not np.isfinite(coordinates).all():
        raise ValueError(f"{path.name}: non-finite coordinates.")

    if not np.isfinite(bfactors).all():
        raise ValueError(f"{path.name}: non-finite B-factors.")

    return coordinates, bfactors


def main():
    args = parse_args()

    ids = read_ids(args.list_file)
    pdb_files = find_pdb_files(args.pdb_dir)

    # Check that the input folder matches the requested protein collection.
    missing = sorted(set(ids) - set(pdb_files))
    extra = sorted(set(pdb_files) - set(ids))

    if missing or extra:
        raise ValueError(
            f"Missing PDB IDs: {missing}\n"
            f"Extra PDB IDs: {extra}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for index, pid in enumerate(ids, start=1):
        pdb_path = pdb_files[pid]
        coordinates, bfactors = extract_ca(pdb_path)

        # Preserve CA record order for both coordinates and labels.
        np.save(
            args.output_dir / f"{pid}_coords.npy",
            coordinates
        )
        np.save(
            args.output_dir / f"{pid}_bfactors.npy",
            bfactors
        )

        summary_rows.append({
            "pdb_id": pid,
            "pdb_file": pdb_path.name,
            "n_ca": len(coordinates),
            "n_zero_bfactor": int(np.count_nonzero(bfactors == 0)),
            "n_negative_bfactor": int(np.count_nonzero(bfactors < 0)),
            "bfactor_min": float(bfactors.min()),
            "bfactor_max": float(bfactors.max()),
        })

        print(
            f"[{index}/{len(ids)}] {pid} | "
            f"CA atoms: {len(coordinates)} | Saved",
            flush=True
        )

    report_path = args.report_dir / "ca_extraction_summary.csv"

    with report_path.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "pdb_id",
                "pdb_file",
                "n_ca",
                "n_zero_bfactor",
                "n_negative_bfactor",
                "bfactor_min",
                "bfactor_max",
            ]
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nSUMMARY", flush=True)
    print(f"Proteins: {len(summary_rows)}", flush=True)
    print(
        f"Total CA atoms: {sum(row['n_ca'] for row in summary_rows)}",
        flush=True
    )
    print(f"Coordinates and labels: {args.output_dir}", flush=True)
    print(f"Extraction report: {report_path}", flush=True)
    print("Finished.", flush=True)


if __name__ == "__main__":
    main()