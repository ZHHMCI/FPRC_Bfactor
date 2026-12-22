"""Extract every protein C-alpha ATOM record for the 364 linear-model entries."""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def pdb_id(name):
    return Path(name.strip()).stem.split("_")[0].upper()


def find_inputs(list_file, pdb_dir):
    ids = [pdb_id(line) for line in list_file.read_text(encoding="utf-8-sig").splitlines()
           if line.strip()]
    if len(ids) != 364 or len(set(ids)) != 364:
        raise ValueError(f"Expected exactly 364 distinct PDB IDs in {list_file}")
    invalid = [pid for pid in ids if not re.fullmatch(r"[0-9][A-Z0-9]{3}", pid)]
    if invalid:
        raise ValueError("Invalid PDB IDs: " + ", ".join(invalid))

    candidates = defaultdict(list)
    for path in pdb_dir.iterdir():
        if path.is_file() and path.suffix.lower() == ".pdb":
            candidates[pdb_id(path.name)].append(path)
    missing = [pid for pid in ids if not candidates[pid]]
    duplicates = [pid for pid in ids if len(candidates[pid]) > 1]
    print(f"PDB coverage: {len(ids) - len(missing)}/{len(ids)} in {pdb_dir}", flush=True)
    if missing or duplicates:
        raise ValueError(f"Missing PDB IDs: {', '.join(missing) or 'none'}\n"
                         f"IDs with multiple PDB files: {', '.join(duplicates) or 'none'}")
    return [(pid, candidates[pid][0]) for pid in ids]


def extract_ca(path, altloc_a_only=False, first_model=False):
    rows = []
    model_seen = False
    with path.open(encoding="ascii", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            record = line[:6].strip()
            if first_model and record == "MODEL":
                if model_seen:
                    break
                model_seen = True
            if first_model and model_seen and record == "ENDMDL":
                break
            if record != "ATOM" or line[12:16].strip() != "CA":
                continue
            if altloc_a_only and line[16:17].strip() not in ("", "A"):
                continue
            try:
                rows.append([float(line[start:end]) for start, end in
                             ((30, 38), (38, 46), (46, 54), (60, 66))])
            except ValueError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid C-alpha coordinates or B-factor") from error

    if not rows:
        raise ValueError(f"{path.name}: no C-alpha ATOM records after applying the selection")
    array = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{path.name}: non-finite C-alpha coordinates or B-factors")
    return array[:, :3], array[:, 3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-file", type=Path, default=ROOT / "data/lists/list-364.txt")
    parser.add_argument("--pdb-dir", type=Path, default=ROOT / "data/PDBs_364")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/ca")
    parser.add_argument("--check-only", action="store_true", help="Read and validate inputs without saving arrays")
    parser.add_argument("--altloc-a-only", action="store_true", help="Keep blank and A alternate-location codes")
    parser.add_argument("--first-model", action="store_true", help="Use only the first model in each PDB")
    args = parser.parse_args()

    try:
        inputs = find_inputs(args.list_file, args.pdb_dir)
        extracted = [(pid, *extract_ca(path, altloc_a_only=args.altloc_a_only, first_model=args.first_model))
                     for pid, path in inputs]
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    n_ca = sum(len(coords) for _, coords, _ in extracted)
    print(f"Validated {len(extracted)} proteins and {n_ca} C-alpha ATOM records.")
    if args.check_only:
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for pid, coords, bfactors in extracted:
        np.save(args.output_dir / f"{pid}_coords.npy", coords, allow_pickle=False)
        np.save(args.output_dir / f"{pid}_bfactors.npy", bfactors, allow_pickle=False)
    print(f"Saved C-alpha coordinates and B-factors in {args.output_dir}")


if __name__ == "__main__":
    main()