# Machine Learning Surrogate for PEMFC Performance Prediction

## Overview

This module provides two complementary tools for the PEMFC data-driven surrogate pipeline:

1. **`lhs_doe.py`** — Latin Hypercube Sampling (LHS) for space-filling Design of Experiments
2. **`ann_train.py`** — Deep ANN trained on CFD data (with SMOTE augmentation) to predict cell voltage

---

## 1. Latin Hypercube Sampling (`lhs_doe.py`)

LHS divides each design variable axis into *n* equal intervals and samples exactly once from each interval per variable. The result is a projection-balanced design: any 1-D projection of the sample is perfectly uniform.

**Why LHS over random sampling?**  
With only 50 CFD runs available (each taking ~12 h on a workstation), sample efficiency is critical. LHS achieves significantly better space coverage than simple random sampling at the same budget.

```bash
python lhs_doe.py -n 50 --output doe_table.xlsx
```

The script also plots a scatter matrix for visual inspection of the design.

---

## 2. ANN Surrogate (`ann_train.py`)

### Data

The training dataset was obtained from Ansys Fluent PEMFC simulations at the 50 LHS design points. Because the DOE budget was limited, **SMOTE** (Synthetic Minority Oversampling Technique) was applied to augment the dataset before training.

### Architecture

```
Input (4) → Dense(20) → BN → Dense(20) → BN → Dense(20) → Dropout(0.3)
          → BN → Dense(20) → BN → Dense(20) → BN → Dense(20) → BN → Dense(1)
```

- Activation: ReLU
- Loss: Mean Absolute Error (MAE)
- Optimizer: Adam + exponential LR decay
- Regularization: Batch Normalization + Dropout

### Usage

```bash
# Train a new model
python ann_train.py --mode train --data smote_data.xlsx

# Predict at a new design point (normalized [0,1])
python ann_train.py --mode predict --model best_model.keras \
    --input "0.462,0.005,0.405,0.040"
```

### Comparison: ANN vs. Kriging

| Property | ANN | Kriging |
|---|---|---|
| Prediction speed | Very fast (batch) | Fast (matrix ops) |
| Uncertainty estimate | ✗ | ✓ (σ²) |
| Requires tuning | Many hyperparams | θ via MLE |
| Extrapolation | Poor | Poor (GP assumption) |
| Best use | Screening large spaces | Sequential optimization |

---

## Requirements

```
pip install numpy pandas matplotlib tensorflow scikit-learn openpyxl
```

---

## References

1. McKay, M.D., Beckman, R.J., Conover, W.J. (1979). A comparison of three methods for selecting values of input variables. *Technometrics*, 21(2), 239–245.
2. Chawla, N.V. et al. (2002). SMOTE: Synthetic minority over-sampling technique. *JAIR*, 16, 321–357.
