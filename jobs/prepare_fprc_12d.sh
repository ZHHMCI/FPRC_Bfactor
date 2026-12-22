#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath -- "$0")")/.."

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p logs
python -u code/extract_ca_364_from_pdb.py --pdb-dir data/pdbs
python -u code/extract_ca_for_blind.py
python -u code/generate_fprc_features_12d.py
python -u code/merge_features_for_blind_24d.py
python -u code/evaluate_fprc_linear_364_12d.py --check-data
python -u code/evaluate_fprc_math_12d.py --show-tasks
python -u code/evaluate_fprc_blind_all_24d.py --show-tasks
