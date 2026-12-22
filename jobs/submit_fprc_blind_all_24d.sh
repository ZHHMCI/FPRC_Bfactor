#!/bin/bash
set -euo pipefail
program=code/evaluate_fprc_blind_all_24d.py
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

if [[ $# == 0 ]]; then
    script=$(realpath -- "$0")
    cd "$(dirname "$script")/.."
    FPRC_PYTHON=$(command -v python)
    export FPRC_PYTHON
    "$FPRC_PYTHON" "$program" --show-tasks
    mkdir -p logs results/blind_all_24d
    output=$(mktemp -d results/blind_all_24d/run.XXXXXXXX)
    resources=(--parsable --export=ALL --partition=Orion --nodes=1 --ntasks=1)
    printf 'Run directory: %s\n' "$output"
    job=$(sbatch "${resources[@]}" --array=0-622%20 --job-name=fprc_all24d \
        --cpus-per-task=4 --mem=8G --time=12:00:00 \
        --output=logs/fprc_all24d_%A_%a.out --error=logs/fprc_all24d_%A_%a.err \
        "$script" fit "$output")
    printf 'Training array: %s\n' "$job"
    summary=$(sbatch "${resources[@]}" --dependency="afterany:${job%%;*}" \
        --job-name=fprc24d_summary --cpus-per-task=1 --mem=4G --time=00:30:00 \
        --output=logs/fprc24d_summary_%j.out --error=logs/fprc24d_summary_%j.err \
        "$script" summarize "$output")
    printf 'Summary job: %s\nSummary CSV: %s/all_datasets_summary.csv\n' "$summary" "$output"
    exit 0
fi

cd "${SLURM_SUBMIT_DIR:?Missing Slurm submission directory}"
case "$1" in
    fit)
        exec "$FPRC_PYTHON" -u "$program" --output-dir "$2" \
            --batch-index "$SLURM_ARRAY_TASK_ID" --n-jobs "$SLURM_CPUS_PER_TASK"
        ;;
    summarize)
        exec "$FPRC_PYTHON" -u "$program" --output-dir "$2" --summarize
        ;;
    *)
        echo "Unknown stage: $1" >&2
        exit 2
        ;;
esac
