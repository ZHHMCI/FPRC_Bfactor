import argparse
import csv
import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURE_DIM = 24

MODELS = ("RF", "GBDT")
N_FOLDS = 10
N_SEEDS = 10
LOPO_SEED = 0
DATASETS = {"small": 30, "medium": 36, "large": 34, "superset": 346}
BATCH_SIZE = 4


def protein_id(name):
    """Normalize a list entry to its protein ID."""
    return Path(name).stem.split("_")[0].upper()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate FPRC blind prediction on all four datasets."
    )
    parser.add_argument(
        "--list-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "lists"
    )
    parser.add_argument(
        "--feature-dir",
        type=Path,
        default=(
            PROJECT_ROOT / "data" / "features_blind_24d"
        )
    )
    parser.add_argument(
        "--ca-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "ca_blind"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            PROJECT_ROOT / "results" / "blind_all_24d" / "manual"
        )
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
        help="Number of CPU workers for Random Forest."
    )

    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--batch-index", type=int)
    action.add_argument("--summarize", action="store_true")
    action.add_argument("--show-tasks", action="store_true")

    return parser.parse_args()


def read_ids(path):
    ids = [
        protein_id(line.strip())
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    if not ids or len(ids) != len(set(ids)):
        raise ValueError("The protein list is empty or contains duplicates.")
    if len(ids) < N_FOLDS:
        raise ValueError("Not enough proteins for 10-fold cross-validation.")

    return ids


def build_tasks(ids):
    """Assign a stable index to every model evaluation."""
    tasks = []

    for protocol in ("atom", "protein"):
        for model in MODELS:
            for seed in range(N_SEEDS):
                for fold in range(N_FOLDS):
                    tasks.append({
                        "protocol": protocol,
                        "model": model,
                        "seed": seed,
                        "fold": fold,
                        "test_protein": "",
                    })

    for model in MODELS:
        for pid in ids:
            tasks.append({
                "protocol": "lopo",
                "model": model,
                "seed": LOPO_SEED,
                "fold": -1,
                "test_protein": pid,
            })

    for index, task in enumerate(tasks):
        task["task_index"] = index

    return tasks


def task_name(task):
    if task["protocol"] == "lopo":
        return f"lopo_{task['model']}_{task['test_protein']}"
    return (
        f"{task['protocol']}_{task['model']}"
        f"_seed{task['seed']}_fold{task['fold']}"
    )


def load_data(ids, feature_dir, ca_dir):
    """Load aligned per-CA feature matrices and saved labels."""
    data = {}

    for pid in ids:
        X = np.load(
            feature_dir / f"{pid}_features.npy",
            allow_pickle=False
        )
        y = np.load(
            ca_dir / f"{pid}_bfactors.npy",
            allow_pickle=False
        )

        if X.ndim != 2 or X.shape[1] != FEATURE_DIM:
            raise ValueError(
                f"{pid}: expected an N-by-{FEATURE_DIM} matrix, got {X.shape}."
            )
        if not len(X) or y.shape != (len(X),):
            raise ValueError(f"{pid}: features and labels are not aligned.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError(f"{pid}: non-finite features or labels.")

        data[pid] = (X, y)

    return data


def pool_data(ids, data):
    """Pool CA rows while retaining protein IDs and within-protein indices."""
    X = np.concatenate([data[pid][0] for pid in ids], axis=0)
    y = np.concatenate([data[pid][1] for pid in ids])

    pdb_ids = np.concatenate([
        np.full(len(data[pid][1]), pid, dtype="U4")
        for pid in ids
    ])
    ca_indices = np.concatenate([
        np.arange(1, len(data[pid][1]) + 1, dtype=np.int64)
        for pid in ids
    ])

    return X, y, pdb_ids, ca_indices


def prepare_split(task, ids, data):
    """Construct the requested train-test split."""
    if task["protocol"] == "atom":
        X, y, pdb_ids, ca_indices = pool_data(ids, data)

        kfold = KFold(
            n_splits=N_FOLDS,
            shuffle=True,
            random_state=task["seed"]
        )
        train_index, test_index = list(
            kfold.split(X)
        )[task["fold"]]

        return (
            X[train_index],
            y[train_index],
            X[test_index],
            y[test_index],
            pdb_ids[test_index],
            ca_indices[test_index],
            list(dict.fromkeys(pdb_ids[train_index].tolist())),
            list(dict.fromkeys(pdb_ids[test_index].tolist())),
        )

    if task["protocol"] == "protein":
        kfold = KFold(
            n_splits=N_FOLDS,
            shuffle=True,
            random_state=task["seed"]
        )
        train_index, test_index = list(
            kfold.split(ids)
        )[task["fold"]]

        train_ids = [ids[index] for index in train_index]
        test_ids = [ids[index] for index in test_index]

    else:
        test_ids = [task["test_protein"]]
        train_ids = [pid for pid in ids if pid != task["test_protein"]]

    X_train, y_train, _, _ = pool_data(train_ids, data)
    X_test, y_test, pdb_ids, ca_indices = pool_data(test_ids, data)

    return (
        X_train,
        y_train,
        X_test,
        y_test,
        pdb_ids,
        ca_indices,
        train_ids,
        test_ids,
    )


def make_model(name, seed, n_jobs):
    """Use the advisor's RF and GBDT parameters."""
    if name == "RF":
        return RandomForestRegressor(
            n_estimators=1000,
            max_depth=8,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=n_jobs
        )

    return GradientBoostingRegressor(
        n_estimators=1000,
        max_depth=7,
        min_samples_split=5,
        learning_rate=0.002,
        subsample=0.8,
        max_features="sqrt",
        random_state=seed
    )


def run_task(args, ids, task):
    data = load_data(ids, args.feature_dir, args.ca_dir)

    (
        X_train,
        y_train,
        X_test,
        y_test,
        pdb_ids,
        ca_indices,
        train_ids,
        test_ids,
    ) = prepare_split(task, ids, data)

    print(f"Task: {task_name(task)}", flush=True)
    print(f"Training matrix: {X_train.shape}", flush=True)
    print(f"Testing matrix: {X_test.shape}", flush=True)

    model = make_model(task["model"], task["seed"], args.n_jobs)

    # Use the merged features directly, without additional scaling.
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)

    if len(y_test) < 2 or np.ptp(y_test) == 0 or np.ptp(prediction) == 0:
        pcc = float("nan")
        print("WARNING: PCC is undefined for this test profile.", flush=True)
    else:
        pcc = float(pearsonr(y_test, prediction)[0])

    rmse = float(np.sqrt(mean_squared_error(y_test, prediction)))

    result_dir = args.output_dir / task["protocol"]
    result_dir.mkdir(parents=True, exist_ok=True)
    name = task_name(task)

    metric_path = result_dir / f"{name}_metrics.json"
    metric_path.unlink(missing_ok=True)
    np.savez_compressed(
        result_dir / f"{name}_predictions.npz",
        pdb_id=pdb_ids,
        ca_index=ca_indices,
        experimental_bfactor=y_test,
        predicted_bfactor=prediction
    )

    result = {
        **task,
        "n_train_ca": len(y_train),
        "n_test_ca": len(y_test),
        "n_train_proteins": len(train_ids),
        "n_test_proteins": len(test_ids),
        "train_proteins": train_ids,
        "test_proteins": test_ids,
        "pcc": pcc,
        "rmse": rmse,
        "model_parameters": model.get_params(),
        "feature_dim": FEATURE_DIM,
        "feature_dir": str(args.feature_dir.resolve()),
        "ca_dir": str(args.ca_dir.resolve()),
        "protein_list": ids,
    }

    # Write metrics last, after predictions have been saved.
    with NamedTemporaryFile(mode="w", dir=result_dir, delete=False) as handle:
        json.dump(result, handle, indent=2)
    Path(handle.name).replace(metric_path)

    print(f"PCC: {pcc:.6f} | RMSE: {rmse:.6f}", flush=True)
    print(f"Results saved to: {result_dir}", flush=True)
    print("Finished.", flush=True)


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(args, ids, tasks):
    results = []
    missing = []

    for task in tasks:
        result_dir = args.output_dir / task["protocol"]
        name = task_name(task)
        metric_path = result_dir / f"{name}_metrics.json"
        prediction_path = result_dir / f"{name}_predictions.npz"

        if not metric_path.is_file() or not prediction_path.is_file():
            missing.append(task)
            continue

        with metric_path.open() as handle:
            result = json.load(handle)

        for key in task:
            if result.get(key) != task[key]:
                raise ValueError(f"{metric_path}: task metadata mismatch.")
        if result.get("protein_list") != ids:
            raise ValueError(f"{metric_path}: protein list mismatch.")
        if result.get("feature_dim") != FEATURE_DIM:
            raise ValueError(f"{metric_path}: feature dimension mismatch.")
        if result.get("feature_dir") != str(args.feature_dir.resolve()):
            raise ValueError(f"{metric_path}: feature directory mismatch.")
        if result.get("ca_dir") != str(args.ca_dir.resolve()):
            raise ValueError(f"{metric_path}: label directory mismatch.")

        results.append(result)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if missing:
        write_csv(
            args.output_dir / "missing_tasks.csv",
            [
                "task_index", "protocol", "model",
                "seed", "fold", "test_protein"
            ],
            missing
        )
        raise RuntimeError(
            f"{len(missing)} tasks are incomplete. "
            f"See {args.output_dir / 'missing_tasks.csv'}"
        )

    missing_report = args.output_dir / "missing_tasks.csv"
    if missing_report.exists():
        missing_report.unlink()

    metric_fields = [
        "task_index", "protocol", "model", "seed", "fold",
        "test_protein", "n_train_ca", "n_test_ca",
        "n_train_proteins", "n_test_proteins", "pcc", "rmse"
    ]
    write_csv(
        args.output_dir / "all_run_metrics.csv",
        metric_fields,
        [
            {key: result[key] for key in metric_fields}
            for result in results
        ]
    )

    summary_rows = []

    for protocol in ("atom", "protein", "lopo"):
        for model in MODELS:
            group = [
                result for result in results
                if result["protocol"] == protocol
                and result["model"] == model
            ]
            pcc = np.asarray([result["pcc"] for result in group])
            rmse = np.asarray([result["rmse"] for result in group])

            # Use equal weight per run and population standard deviation.
            # Undefined PCC values are not silently removed.
            row = {
                "protocol": protocol,
                "model": model,
                "n_runs": len(group),
                "n_undefined_pcc": int(np.count_nonzero(~np.isfinite(pcc))),
                "mean_pcc": float(np.mean(pcc)),
                "std_pcc": float(np.std(pcc, ddof=0)),
                "mean_rmse": float(np.mean(rmse)),
                "std_rmse": float(np.std(rmse, ddof=0)),
            }
            summary_rows.append(row)

            print(
                f"{protocol:<8} {model:<4} | runs={len(group)} | "
                f"PCC={row['mean_pcc']:.6f} +/- {row['std_pcc']:.6f} | "
                f"RMSE={row['mean_rmse']:.6f} +/- {row['std_rmse']:.6f}",
                flush=True
            )

    write_csv(
        args.output_dir / "summary.csv",
        list(summary_rows[0]),
        summary_rows
    )

    return summary_rows


def main():
    args = parse_args()
    output_root = args.output_dir
    datasets = {}
    jobs = []
    for name, expected in DATASETS.items():
        ids = read_ids(args.list_dir / f"list-{name}.txt")
        if len(ids) != expected:
            raise ValueError(f"{name}: expected {expected} proteins, got {len(ids)}")
        tasks = build_tasks(ids)
        datasets[name] = (ids, tasks)
        jobs.extend((name, task) for task in tasks)

    full = set(datasets["superset"][0])
    for name, (ids, _) in datasets.items():
        outside = set(ids) - full
        if outside:
            raise ValueError(f"{name}: IDs outside the superset: {sorted(outside)}")

    batches = (len(jobs) + BATCH_SIZE - 1) // BATCH_SIZE
    if args.show_tasks:
        data = load_data(datasets["superset"][0], args.feature_dir, args.ca_dir)
        n_ca = sum(len(y) for _, y in data.values())
        if n_ca != 74652:
            raise ValueError(f"Expected 74652 CA rows in the processed Superset, got {n_ca}")
        print(f"Superset: {n_ca} CA rows, {FEATURE_DIM} features")
        for name, (ids, tasks) in datasets.items():
            print(f"{name}: {len(ids)} proteins, {len(tasks)} fits")
        print(f"Total: {len(jobs)} fits, array range 0-{batches - 1}")
        return

    if args.summarize:
        combined = []
        failures = []
        for name, (ids, tasks) in datasets.items():
            args.output_dir = output_root / name
            print(name, flush=True)
            try:
                rows = summarize(args, ids, tasks)
            except RuntimeError as error:
                failures.append(str(error))
                continue
            combined.extend({"dataset": name, **row} for row in rows)
        if failures:
            raise SystemExit("\n".join(failures))
        path = output_root / "all_datasets_summary.csv"
        write_csv(path, list(combined[0]), combined)
        print(f"Saved {len(combined)} rows to {path}")
        return

    if not 0 <= args.batch_index < batches or args.n_jobs < 1:
        raise ValueError(f"Expected batch index 0..{batches - 1} and positive --n-jobs")
    # Striding distributes the larger superset fits across the array.
    for name, task in jobs[args.batch_index::batches]:
        args.output_dir = output_root / name
        print(f"Dataset: {name}", flush=True)
        run_task(args, datasets[name][0], task)


if __name__ == "__main__":
    main()
