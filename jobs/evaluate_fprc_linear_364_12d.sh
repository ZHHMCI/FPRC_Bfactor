#!/bin/bash
#SBATCH --job-name=fprc364_12d_fit
#SBATCH --partition=Orion
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/fprc364_12d_fit_%j.out
#SBATCH --error=logs/fprc364_12d_fit_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec python -u code/evaluate_fprc_linear_364_12d.py \
    --feature-dir data/features_fprc_linear_12d \
    --output-dir results/linear/ca_mean_sum_variance_12d
