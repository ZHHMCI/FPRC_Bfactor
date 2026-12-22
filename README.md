# Forman Persistent Ricci Curvature for Protein B-factor Modeling

## Introduction

This repository contains the programs and datasets for protein B-factor modeling using Forman persistent Ricci curvature (FPRC). The experiments include per-protein linear regression and blind prediction using Random Forest (RF) and Gradient Boosting Decision Tree (GBDT).

## Requirements

- Python 3.10.20
- NumPy 2.2.6
- SciPy 1.15.3
- scikit-learn 1.7.2

## Data and Directory Structure

| Directory | Description |
| --- | --- |
| `code/` | Feature generation and model evaluation programs |
| `jobs/` | HPC job submission scripts |
| `data/pdbs/` | PDB structures for linear regression |
| `data/pdbs_blind/` | PDB structures for blind prediction |
| `data/features_additional/` | Additional descriptors for blind prediction |
| `data/lists/` | Protein dataset lists |

The datasets used in this study are:

| Dataset | Number of proteins |
| --- | ---: |
| Small | 30 |
| Medium | 36 |
| Large | 34 |
| Full | 364 |
| Superset | 346 |

## FPRC Feature Generation and Model Evaluation

### I. Cα Coordinate and B-factor Extraction

The Cα coordinates and experimental B-factors are extracted from the PDB files of the 364 proteins.

```bash
python code/extract_ca_364_from_pdb.py --pdb-dir data/pdbs
```

Output: `data/ca/`

### II. FPRC Feature Generation

FPRC features are constructed at four filtration radii of 5, 10, 15, and 20 Å. At each radius, the mean, sum, and variance of the incident edge curvatures are calculated for each Cα atom, resulting in a 12-dimensional feature representation.

```bash
python code/generate_fprc_features_12d.py --dataset linear
```

Output: `data/features_fprc_linear_12d/`

### III. Linear Regression

A least-squares regression model is constructed independently for each protein using the 12-dimensional FPRC features. Model performance is evaluated using PCC, RMSE, and R².

```bash
python code/evaluate_fprc_linear_364_12d.py
```

Results: `results/linear/ca_mean_sum_variance_12d/`

### IV. Data Preparation for Blind Prediction

Cα coordinates, experimental B-factors, and FPRC features are generated for the 346 proteins in the Superset dataset.

```bash
python code/extract_ca_for_blind.py
python code/generate_fprc_features_12d.py --dataset blind
```

Outputs:

- `data/ca_blind/`
- `data/features_fprc_blind_12d/`

### V. Blind Prediction Using FPRC Features

RF and GBDT are evaluated using the 12-dimensional FPRC features through atom-level ten-fold cross-validation on the Superset dataset.

```bash
bash jobs/submit_fprc_math_12d.sh
```

Evaluation program: `code/evaluate_fprc_math_12d.py`

Results: `results/blind_math_12d/`

### VI. Feature Fusion

The 12-dimensional FPRC features are combined with 12 additional descriptors to construct a 24-dimensional feature representation.

```bash
python code/merge_features_for_blind_24d.py
```

Output: `data/features_blind_24d/`

### VII. Blind Prediction Using Combined Features

RF and GBDT models are evaluated on the Small, Medium, Large, and Superset datasets using three validation protocols:

- Atom-level ten-fold cross-validation.
- Protein-level ten-fold cross-validation.
- Leave-one-protein-out (LOPO) validation.

```bash
bash jobs/submit_fprc_blind_all_24d.sh
```

Evaluation program: `code/evaluate_fprc_blind_all_24d.py`

Results: `results/blind_all_24d/`

## Additional Filtration-radius Analysis

The effect of filtration radii on linear regression performance is investigated using the Small dataset.

```bash
python code/test_small_radii_12d.py
python code/analyze_small_geometry.py
```

## License

This repository is distributed under the [MIT License](LICENSE).
