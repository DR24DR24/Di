"""
Testing the computation of Projection Correlation (PC)
on the data pairs data_20261109_195329_x.csv / data_20261109_195329_y.csv.

Uses the existing projection_correlation.py module from the same project.
The result is written to the text file pc_test_result_20261109_195329.txt
and printed to the console.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Import the projection correlation function from the project module
try:
    from projection_correlation import projection_correlation
except ImportError as exc:
    print(f"Projection_correlation import error: {exc}")
    sys.exit(1)


X_FILE = "data_20261109_195329_x.csv"
Y_FILE = "data_20261109_195329_y.csv"
OUT_FILE = "pc_test_result_20261109_195329.txt"

# Number of random directions for the Monte Carlo approximate method
APPROX_K = 50
APPROX_SEED = 42


def load_csv(path: str) -> np.ndarray:
    """Loads a CSV file into a numeric numpy array."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"File is empty: {path}")
    # Convert all columns to numeric (errors -> NaN)
    df = df.apply(pd.to_numeric, errors="coerce")
    if df.isna().any().any():
        bad_cols = [c for c in df.columns if df[c].isna().any()]
        raise ValueError(f"Non-numeric/missing values in columns {path}: {bad_cols}")
    return df.to_numpy(dtype=np.float32)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    x_path = base_dir / X_FILE
    y_path = base_dir / Y_FILE
    out_path = base_dir / OUT_FILE

    # 1. Data loading
    print(f"Loading X: {x_path}")
    X = load_csv(str(x_path))
    print(f"Loading Y: {y_path}")
    Y = load_csv(str(y_path))

    print(f"X shape: {X.shape}")
    print(f"Y shape: {Y.shape}")

    # 2. Validate that the number of samples matches
    if X.shape[0] != Y.shape[0]:
        raise ValueError(
            f"Row counts do not match: X={X.shape[0]}, Y={Y.shape[0]}"
        )

    n_samples = X.shape[0]
    print(f"Number of samples: n={n_samples}")

    # 3. Compute the projection correlation
    X_t = torch.as_tensor(X, dtype=torch.float32)
    Y_t = torch.as_tensor(Y, dtype=torch.float32)

    # 3a. Exact method - used when n <= 1000
    pc_exact = projection_correlation(X_t, Y_t, mode="exact")
    print(f"Projection Correlation PC_exact(X, Y) = {pc_exact:.6f}")

    # 3b. Monte Carlo approximate method (approximate)
    pc_approx = projection_correlation(X_t, Y_t, mode="approximate", K=APPROX_K, seed=APPROX_SEED)
    print(f"Projection Correlation PC_approx(X, Y) = {pc_approx:.6f} (K={APPROX_K}, seed={APPROX_SEED})")

    # 4. Write the results to a file
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "Projection Correlation Test Results",
        "====================================", 
        f"Timestamp: {timestamp}",
        f"X file: {X_FILE}  shape: {X.shape[0]}x{X.shape[1]}",
        f"Y file: {Y_FILE}  shape: {Y.shape[0]}x{Y.shape[1]}",
        f"n_samples: {n_samples}",
        f"Exact PC(X, Y): {pc_exact:.10f}",
        f"Approximate PC(X, Y) (K={APPROX_K}, seed={APPROX_SEED}): {pc_approx:.10f}",
        f"Difference |exact - approx|: {abs(pc_exact - pc_approx):.10f}",
        f"Exact PC in [0, 1]: {0.0 <= pc_exact <= 1.0}",
        f"Approx PC in [0, 1]: {0.0 <= pc_approx <= 1.0}",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Result written to: {out_path}")

if __name__ == "__main__":
    main()
