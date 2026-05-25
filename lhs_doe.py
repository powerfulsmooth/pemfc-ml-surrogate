# =============================================================================
# Author  : Yohan Cha
# License : MIT License — free to use, modify, and distribute with credit.
#           See LICENSE file in the repository root for full terms.
# =============================================================================
"""
lhs_doe.py
==========
Latin Hypercube Sampling (LHS) for Design of Experiments (DoE).

Generates a space-filling design of n sample points in a d-dimensional
design space, ensuring each row and column in the hypercube is sampled
exactly once. Compared to random sampling, LHS achieves better coverage
with fewer samples — ideal for expensive CFD-based optimization studies.

Usage
-----
    python lhs_doe.py            # generates 50 samples, 4 variables
    python lhs_doe.py -n 100 -d 4 --output doe_table.xlsx

Design variable bounds (PEMFC channel geometry)
-----------------------------------------------
    x1 : GDL thickness      [m]    in [0.05, 0.40]
    x2 : Channel height     [mm]   in [0.30, 2.00]
    x3 : Channel length     [mm]   in [0.30, 2.00]
    x4 : Land width ratio   [-]    in [0.30, 1.00]
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations


# ---------------------------------------------------------------------------
# LHS implementation (without external pyDOE dependency)
# ---------------------------------------------------------------------------

def lhs(n_samples: int, n_vars: int, seed: int = 42) -> np.ndarray:
    """
    Generate a Latin Hypercube Sample in [0, 1]^n_vars.

    Parameters
    ----------
    n_samples : int   Number of sample points.
    n_vars    : int   Number of design variables (dimensions).
    seed      : int   Random seed for reproducibility.

    Returns
    -------
    X : ndarray of shape (n_samples, n_vars), values in [0, 1].
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, n_vars))
    for j in range(n_vars):
        perms = rng.permutation(n_samples)
        X[:, j] = (perms + rng.uniform(size=n_samples)) / n_samples
    return X


def scale_to_bounds(X: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Scale normalized [0,1] LHS samples to physical bounds [lb, ub]."""
    return lb + X * (ub - lb)


# ---------------------------------------------------------------------------
# Quality metric: maximum projection distance
# ---------------------------------------------------------------------------

def max_min_distance(X: np.ndarray) -> float:
    """
    Compute the maximum minimum inter-point distance (space-fillingness).
    Higher is better — indicates well-spread samples.
    """
    min_dists = []
    for i, j in combinations(range(len(X)), 2):
        d = np.linalg.norm(X[i] - X[j])
        min_dists.append(d)
    return min(min_dists)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_doe(X_phys: np.ndarray, var_names: list, bounds: np.ndarray) -> None:
    """Scatter matrix of the DoE samples for visual inspection."""
    n_vars = X_phys.shape[1]
    fig, axes = plt.subplots(n_vars, n_vars, figsize=(10, 10))
    fig.suptitle("LHS Design of Experiments — Scatter Matrix", fontsize=13)

    for i in range(n_vars):
        for j in range(n_vars):
            ax = axes[i, j]
            if i == j:
                ax.hist(X_phys[:, i], bins=10, color="steelblue", edgecolor="white")
                ax.set_xlabel(var_names[i], fontsize=8)
            else:
                ax.scatter(X_phys[:, j], X_phys[:, i], s=15, alpha=0.7,
                           color="steelblue")
                ax.set_xlabel(var_names[j], fontsize=8)
                ax.set_ylabel(var_names[i], fontsize=8)
            ax.tick_params(labelsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("lhs_doe_scatter.png", dpi=150)
    plt.show()
    print("Scatter matrix saved to lhs_doe_scatter.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# PEMFC design variable configuration
PEMFC_BOUNDS = {
    "x1_GDL_thickness_m":   (0.05e-3, 0.40e-3),
    "x2_channel_height_mm":  (0.30e-3, 2.00e-3),
    "x3_channel_length_mm":  (0.30e-3, 2.00e-3),
    "x4_land_width_ratio":   (0.30,    1.00),
}


def main(n_samples: int, output_path: str, plot: bool = True) -> None:
    var_names = list(PEMFC_BOUNDS.keys())
    lb = np.array([v[0] for v in PEMFC_BOUNDS.values()])
    ub = np.array([v[1] for v in PEMFC_BOUNDS.values()])

    # Generate LHS
    X_norm = lhs(n_samples, len(var_names), seed=42)
    X_phys = scale_to_bounds(X_norm, lb, ub)

    # Quality metric
    mmd = max_min_distance(X_norm)
    print(f"LHS: {n_samples} samples × {len(var_names)} variables")
    print(f"Max-min distance (space-fillingness): {mmd:.4f}")

    # Save to Excel
    df = pd.DataFrame(X_phys, columns=var_names)
    df.index.name = "case_id"
    df.to_excel(output_path)
    print(f"DoE table saved to {output_path}")

    # Visualize
    if plot:
        plot_doe(X_phys, var_names, np.stack([lb, ub]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LHS Design of Experiments for PEMFC")
    parser.add_argument("-n", "--n_samples", type=int, default=50,
                        help="Number of sample points (default: 50)")
    parser.add_argument("-d", "--n_vars", type=int, default=4,
                        help="Number of design variables (default: 4)")
    parser.add_argument("--output", default="doe_table.xlsx",
                        help="Output Excel file path")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip scatter matrix plot")
    args = parser.parse_args()

    main(args.n_samples, args.output, plot=not args.no_plot)
