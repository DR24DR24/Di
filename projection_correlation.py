"""
Projection Correlation (PC) for Convolutional Layer Selection in Transfer Learning.


"""


import math
import os
from datetime import datetime
from typing import Optional, Tuple, Union, Dict
import numpy as np
import torch
import pcor_ipcor


def _get_data_dimensions(
    X: torch.Tensor,
    Y: torch.Tensor
) -> Tuple[int, int, int]:
    """
    Compute data dimensions for projection correlation.

    Parameters
    ---------
    X : torch.Tensor
        Feature matrix (already converted to 2D if it was 1D).
    Y : torch.Tensor
        Target matrix (may be 1D or 2D).

    Returns
    -------
    Tuple[int, int, int]
        (n, p, q) - number of samples, number of features in X, number of targets in Y.
    """
    n = X.shape[0]
    p = X.shape[1] if X.dim() == 2 else 1
    q = Y.shape[1] if Y.dim() == 2 else 1
    return n, p, q

def projection_correlation(X: Union[torch.Tensor, np.ndarray],
                           Y: Union[torch.Tensor, np.ndarray],
                           mode: str = 'ipcor',
                           chunk_size: int = 64,
                           device: Optional[Union[str, torch.device]] = None,
                           Debug_Info: int = 0) -> float:
    """
    Main entry point for computing Projection Correlation PC(X, Y).

    Parameters
    ----------
    X : (n, p) or (n,)
    Y : (n, q) or (n,)
    mode : pcor or ipcor (defoult)
    chunk_size : int, default 64
        Chunk size for pcor mode.
        seed : int, optional
    device : str or torch.device, optional
    Debug_Info: int, default 0
        0: no debug info
        1: print mode and chunk_size    
    Returns
    -------
    float : PC value in [0, 1]
    """
    n, p, q = _get_data_dimensions(X, Y)
    if mode == 'pcor':
        if Debug_Info != 0:
            print(f"Using {mode} with chunk_size={chunk_size} for n={n}.p={p},q={q}")
        return pcor_ipcor.pcor(X, Y, chunk_size=chunk_size, device=device)
    elif mode == 'ipcor':
        if Debug_Info != 0:
            print(f"Using {mode}  for n={n}.p={p},q={q}")
        return pcor_ipcor.ipcor(X, Y, device=device)
    else:
        raise ValueError(f"Unknown mode '{mode}'. Choose 'pcor', or 'ipcor'.")


def save_experiment_results(
    experiment_name: str,
    X,
    Y,
    pc: Dict[str, float],
    output_dir: str = "results",
    pc_filename_suffix: str = "pc",
) -> Dict[str, str]:
    """
    Saves experiment results (matrices X, Y and the scalar projection correlation PC)
    to files with a timestamp in the name.

    Parameters
    ----------
    experiment_name : str
        Experiment name, used in the file names.
    X : numpy.ndarray or torch.Tensor
        Feature/input data matrix.
    Y : numpy.ndarray or torch.Tensor
        Target/label matrix.
    pc : float
        Scalar value of the projection correlation.
    output_dir : str, default "results"
        Folder for saving the files.
    pc_filename_suffix : str, default "pc"
        Suffix for the PC file name.

    Returns
    -------
    Dict[str, str]
        Dictionary with paths to the saved files: {'x': ..., 'y': ..., 'pc': ...}

    Example file names (experiment_name="layer_selection", timestamp="20261109_195329"):
        results/layer_selection_20261109_195329_x.csv
        results/layer_selection_20261109_195329_y.csv
        results/layer_selection_20261109_195329_pc.txt
    """
    # Generate the timestamp YYYYMMDD_HHMMSS
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create the save folder if it does not exist
    os.makedirs(output_dir, exist_ok=True)

    # Helper: tensor -> numpy, otherwise as is
    def _to_numpy(arr):
        if isinstance(arr, torch.Tensor):
            return arr.detach().cpu().numpy()
        return np.asarray(arr)

    # Convert X and Y to numpy
    X_np = _to_numpy(X)
    Y_np = _to_numpy(Y)

    # If 1D array (n,), reshape to (n, 1) - save as a single column
    if X_np.ndim == 1:
        X_np = X_np.reshape(-1, 1)
    if Y_np.ndim == 1:
        Y_np = Y_np.reshape(-1, 1)

    # File names
    base = f"{experiment_name}_{timestamp}"
    x_path = os.path.join(output_dir, f"{base}_x.csv")
    y_path = os.path.join(output_dir, f"{base}_y.csv")
    pc_path = os.path.join(output_dir, f"{base}_{pc_filename_suffix}.txt")

    # Save X and Y to CSV (comma separator, UTF-8 encoding)
    with open(x_path, "w", encoding="utf-8") as f:
        np.savetxt(f, X_np, delimiter=",", fmt="%.10f")
    with open(y_path, "w", encoding="utf-8") as f:
        np.savetxt(f, Y_np, delimiter=",", fmt="%.10f")

    # Save PC to a separate text file
    with open(pc_path, "w", encoding="utf-8") as f:
        for key, value in pc.items():
            f.write(f"{key} = {value:.10f}\n")
        

    return {
        "x": x_path,
        "y": y_path,
        "pc": pc_path,
    }
