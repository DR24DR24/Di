"""
pc_statistics.py
================
Computation of PC/IPC statistics per pc_stat.txt based on the logs of
run_stage1_pretraining (file pc_ipc_layer_profiles.csv).

Notation (per pc_stat.txt):
    r - run number (LR x seed); here r = 1 (single run).
    t - epoch.
    i - layer index,  L - number of layers.
    b - bootstrap sample index (in this implementation b = replication index),
        B - number of bootstrap repetitions (num_replications).

All statistics are computed for each epoch t separately from the already saved
CSV file pc_ipc_layer_profiles.csv (does not require model retraining).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from typing import Any, Dict, List, Optional

import numpy as np


def short_hash_from_params(params: Dict[str, Any]) -> str:
    """Same short hash (up to 8 alphanumeric characters) as in the notebook:
    sha256(json.dumps(params, sort_keys=True))[:8]."""
    param_str = json.dumps(params, sort_keys=True)
    return hashlib.sha256(param_str.encode("utf-8")).hexdigest()[:8]


def _layer_names_from_csv_fieldnames(fieldnames: List[str]) -> List[str]:
    """Extracts layer names from CSV headers: pc_<layer>, ipc_<layer>."""
    layers: List[str] = []
    for fn in fieldnames:
        if fn.startswith("pc_"):
            layer = fn[len("pc_"):]
            if layer not in layers:
                layers.append(layer)
    return layers


def load_pc_ipc_csv(csv_path: str) -> Dict[str, Any]:
    """Loads pc_ipc_layer_profiles.csv.

    Returns:
        {
            'fieldnames': [...],
            'layer_names': [...],
            'epochs': [int, ...],
            'by_epoch': {
                epoch: {
                    'replications': { layer: {'pc': [...], 'ipc': [...]} },
                    'n_replications': int,
                }
            }
        }
    """
    rows: List[Dict[str, str]] = []
    fieldnames: List[str] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        for row in reader:
            rows.append(row)

    layer_names = _layer_names_from_csv_fieldnames(fieldnames)

    by_epoch: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        try:
            epoch = int(row["epoch"])
            dataset_id = int(row["dataset_id"])
        except (ValueError, KeyError):
            continue
        if dataset_id < 0:
            continue
        if epoch not in by_epoch:
            by_epoch[epoch] = {"replications": {}}
        rep_entries = by_epoch[epoch]["replications"]
        for layer in layer_names:
            pc_key = f"pc_{layer}"
            ipc_key = f"ipc_{layer}"
            try:
                pc_val = float(row[pc_key])
                ipc_val = float(row[ipc_key])
            except (ValueError, KeyError):
                continue
            entry = rep_entries.setdefault(layer, {"pc": [], "ipc": []})
            entry["pc"].append(pc_val)
            entry["ipc"].append(ipc_val)

    epochs = sorted(by_epoch.keys())
    for ep in epochs:
        rep_entries = by_epoch[ep]["replications"]
        n_reps = 0
        for layer in layer_names:
            if layer in rep_entries:
                n_reps = len(rep_entries[layer]["pc"])
                break
        by_epoch[ep]["n_replications"] = n_reps

    return {
        "fieldnames": fieldnames,
        "layer_names": layer_names,
        "epochs": epochs,
        "by_epoch": by_epoch,
    }


def _rankdata(values: List[float]) -> List[float]:
    """Ranks with ties handling (average rank for equal values)."""
    n = len(values)
    sorted_pairs = sorted((v, idx) for idx, v in enumerate(values))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_pairs[j + 1][0] == sorted_pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[sorted_pairs[k][1]] = avg_rank
        i = j + 1
    return ranks


def _spearman(x: List[float], y: List[float]) -> Optional[float]:
    """Spearman correlation (Pearson on ranks)."""
    n = len(x)
    if n < 2:
        return None
    rx = _rankdata(x)
    ry = _rankdata(y)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((rx[k] - mx) * (ry[k] - my) for k in range(n))
    den_x = math.sqrt(sum((v - mx) ** 2 for v in rx))
    den_y = math.sqrt(sum((v - my) ** 2 for v in ry))
    if den_x == 0.0 or den_y == 0.0:
        return None
    return num / (den_x * den_y)


def _pearson(x: List[float], y: List[float]) -> Optional[float]:
    """Ordinary (linear) Pearson correlation."""
    n = len(x)
    if n < 2:
        return None
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((x[k] - mx) * (y[k] - my) for k in range(n))
    den_x = math.sqrt(sum((v - mx) ** 2 for v in x))
    den_y = math.sqrt(sum((v - my) ** 2 for v in y))
    if den_x == 0.0 or den_y == 0.0:
        return None
    return num / (den_x * den_y)


def _empty_epoch_stats(layer_names: List[str]) -> Dict[str, Any]:
    return {
        "mu_pc": None, "se_mu_pc": None,
        "mu_ipc": None, "se_mu_ipc": None,
        "S_pc": None, "se_S_pc": None,
        "S_ipc": None, "se_S_ipc": None,
        "rho_pc_ipc": None,
        "pearson_pc_ipc": None,
        "max_pc_layer": None,
        "per_layer": {
            l: {
                "pc_mean": None, "se_pc": None,
                "ipc_mean": None, "se_ipc": None,
                "delta_pc": None, "se_delta_pc": None,
                "delta_ipc": None, "se_delta_ipc": None,
                "diff_from_max_pc": None,
                "se_vs_max_pc": None,
            }
            for l in layer_names
        },
        "per_boundary": {},
        "n_replications": 0,
        "n_layers": len(layer_names),
    }


def compute_epoch_statistics(
    pc_by_layer: Dict[str, List[float]],
    ipc_by_layer: Dict[str, List[float]],
    layer_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """pc_stat.txt statistics for a single epoch t."""
    if layer_names is None:
        layer_names = list(pc_by_layer.keys())
    L = len(layer_names)

    B_pc = len(pc_by_layer.get(layer_names[0], [])) if layer_names else 0
    B_ipc = len(ipc_by_layer.get(layer_names[0], [])) if layer_names else 0
    B = min(B_pc, B_ipc)
    if B == 0 or L == 0:
        return _empty_epoch_stats(layer_names)

    # Matrices [b][i]
    pc_matrix: List[List[float]] = []
    ipc_matrix: List[List[float]] = []
    for b in range(B):
        pc_row = []
        ipc_row = []
        for layer in layer_names:
            pvals = pc_by_layer.get(layer, [])
            ivals = ipc_by_layer.get(layer, [])
            pc_row.append(pvals[b] if b < len(pvals) else float("nan"))
            ipc_row.append(ivals[b] if b < len(ivals) else float("nan"))
        pc_matrix.append(pc_row)
        ipc_matrix.append(ipc_row)

    # --- Section 2: Overall level across layers ---
    mu_pc_per_b = [float(np.mean(row)) for row in pc_matrix]
    mu_ipc_per_b = [float(np.mean(row)) for row in ipc_matrix]
    mu_pc = float(np.mean(mu_pc_per_b))
    se_mu_pc = float(np.std(mu_pc_per_b, ddof=0))
    mu_ipc = float(np.mean(mu_ipc_per_b))
    se_mu_ipc = float(np.std(mu_ipc_per_b, ddof=0))

    # --- Section 3: Centered interlayer profile ---
    delta_pc_matrix: List[List[float]] = []
    delta_ipc_matrix: List[List[float]] = []
    for b in range(B):
        delta_pc_matrix.append([pc_matrix[b][i] - mu_pc_per_b[b] for i in range(L)])
        delta_ipc_matrix.append([ipc_matrix[b][i] - mu_ipc_per_b[b] for i in range(L)])

    # Per-layer means and SE + difference errors relative to the layer with maximum PC
    mean_pc_per_layer = [
        float(np.mean([pc_matrix[b][i] for b in range(B)])) for i in range(L)
    ]
    mean_ipc_per_layer = [
        float(np.mean([ipc_matrix[b][i] for b in range(B)])) for i in range(L)
    ]

    max_pc_idx = int(np.argmax(mean_pc_per_layer))
    max_pc_layer = layer_names[max_pc_idx]
    max_pc_vec = np.array([pc_matrix[b][max_pc_idx] for b in range(B)], dtype=float)
    se_max_pc = float(np.std(max_pc_vec, ddof=0))

    per_layer: Dict[str, Dict[str, Optional[float]]] = {}
    for i, layer in enumerate(layer_names):
        pc_vec = np.array([pc_matrix[b][i] for b in range(B)], dtype=float)
        ipc_vec = np.array([ipc_matrix[b][i] for b in range(B)], dtype=float)
        se_pc_layer = float(np.std(pc_vec, ddof=0))
        se_ipc_layer = float(np.std(ipc_vec, ddof=0))

        dp_vals = [delta_pc_matrix[b][i] for b in range(B)]
        di_vals = [delta_ipc_matrix[b][i] for b in range(B)]

        if i == max_pc_idx:
            diff_from_max = 0.0
            se_vs_max = se_max_pc
        else:
            diff_from_max = float(mean_pc_per_layer[i] - mean_pc_per_layer[max_pc_idx])
            se_vs_max = float(np.std(pc_vec - max_pc_vec, ddof=0))

        per_layer[layer] = {
            "pc_mean": mean_pc_per_layer[i],
            "se_pc": se_pc_layer,
            "ipc_mean": mean_ipc_per_layer[i],
            "se_ipc": se_ipc_layer,
            "delta_pc": float(np.mean(dp_vals)),
            "se_delta_pc": float(np.std(dp_vals, ddof=0)),
            "delta_ipc": float(np.mean(di_vals)),
            "se_delta_ipc": float(np.std(di_vals, ddof=0)),
            "diff_from_max_pc": diff_from_max,
            "se_vs_max_pc": se_vs_max,
        }

    # --- Section 4: Interlayer spread ---
    S_pc_per_b = [
        float(np.sqrt(np.mean([d ** 2 for d in row]))) for row in delta_pc_matrix
    ]
    S_ipc_per_b = [
        float(np.sqrt(np.mean([d ** 2 for d in row]))) for row in delta_ipc_matrix
    ]
    S_pc = float(np.mean(S_pc_per_b))
    se_S_pc = float(np.std(S_pc_per_b, ddof=0))
    S_ipc = float(np.mean(S_ipc_per_b))
    se_S_ipc = float(np.std(S_ipc_per_b, ddof=0))

    # --- Section 7: Consistency of PC and IPC profiles (Pearson and Spearman) ---
    pearson_pc_ipc = _pearson(mean_pc_per_layer, mean_ipc_per_layer)
    rho_pc_ipc = _spearman(mean_pc_per_layer, mean_ipc_per_layer)

    # --- Sections 8-10: Distance between adjacent layers ---
    per_boundary: Dict[str, Dict[str, Optional[float]]] = {}
    for i in range(L - 1):
        boundary_key = f"{layer_names[i]}->{layer_names[i + 1]}"
        D_pc_per_b = [abs(pc_matrix[b][i + 1] - pc_matrix[b][i]) for b in range(B)]
        D_ipc_per_b = [abs(ipc_matrix[b][i + 1] - ipc_matrix[b][i]) for b in range(B)]
        D_pc = float(np.mean(D_pc_per_b))
        D_ipc = float(np.mean(D_ipc_per_b))

        diff_pc_per_b = [pc_matrix[b][i + 1] - pc_matrix[b][i] for b in range(B)]
        diff_ipc_per_b = [ipc_matrix[b][i + 1] - ipc_matrix[b][i] for b in range(B)]
        se_delta_pc = float(np.std(diff_pc_per_b, ddof=0))
        se_delta_ipc = float(np.std(diff_ipc_per_b, ddof=0))

        Q_pc = (D_pc / se_delta_pc) if se_delta_pc > 0 else None
        Q_ipc = (D_ipc / se_delta_ipc) if se_delta_ipc > 0 else None

        per_boundary[boundary_key] = {
            "D_pc": D_pc,
            "se_delta_pc": se_delta_pc,
            "Q_pc": Q_pc,
            "D_ipc": D_ipc,
            "se_delta_ipc": se_delta_ipc,
            "Q_ipc": Q_ipc,
        }

    return {
        "mu_pc": mu_pc,
        "se_mu_pc": se_mu_pc,
        "mu_ipc": mu_ipc,
        "se_mu_ipc": se_mu_ipc,
        "S_pc": S_pc,
        "se_S_pc": se_S_pc,
        "S_ipc": S_ipc,
        "se_S_ipc": se_S_ipc,
        "pearson_pc_ipc": pearson_pc_ipc,
        "rho_pc_ipc": rho_pc_ipc,
        "max_pc_layer": max_pc_layer,
        "per_layer": per_layer,
        "per_boundary": per_boundary,
        "n_replications": B,
        "n_layers": L,
    }


def compute_statistics_report(
    csv_path: str,
    reference_epochs: Optional[List[int]] = None,
    params: Optional[Dict[str, Any]] = None,
    detailed_per_epoch: bool = False,
) -> Dict[str, Any]:
    """Full report over all epochs from CSV."""
    data = load_pc_ipc_csv(csv_path)
    layer_names = data["layer_names"]
    epochs = data["epochs"]
    by_epoch = data["by_epoch"]

    if reference_epochs is None:
        reference_epochs = list(epochs)
    ref_set = set(reference_epochs)

    epoch_stats: Dict[str, Any] = {}
    for ep in epochs:
        rep = by_epoch[ep]["replications"]
        pc_by_layer = {l: rep[l]["pc"] for l in layer_names if l in rep}
        ipc_by_layer = {l: rep[l]["ipc"] for l in layer_names if l in rep}
        stats = compute_epoch_statistics(pc_by_layer, ipc_by_layer, layer_names=layer_names)
        # Statistics are computed for ALL epochs (not only reference ones) -
        # one row per epoch in the final report.
        epoch_stats[str(ep)] = stats

    return {
        "spec": "pc_stat.txt",
        "note": (
            "r = 1 (single run); b = replication index (bootstrap sample); "
            "B = num_replications; t = epoch; i = layer; L = number of layers. "
            "std is computed as np.std (ddof=0)."
        ),
        "params": params or {},
        "csv_path": csv_path,
        "layer_names": layer_names,
        "n_layers": len(layer_names),
        "n_replications": by_epoch[epochs[0]]["n_replications"] if epochs else 0,
        "epochs": epochs,
        "reference_epochs": sorted(ref_set),
        "epoch_stats": epoch_stats,
        "legend": format_legend(layer_names=layer_names),
    }


def _fmt(v: Optional[float], fmt: str = ".4f") -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return "inf" if v == float("inf") else ("-inf" if v == -float("inf") else "nan")
    return format(v, fmt)


def _agg(values: List[Optional[float]]) -> Optional[float]:
    """Mean over a list, ignoring None."""
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def format_legend(
    layer_names: Optional[List[str]] = None,
    bounds: Optional[List[str]] = None,
) -> List[str]:
    """Formats the legend for all report column notations (Sections 2-10 of pc_stat.txt)."""
    if layer_names is None:
        layer_names = ["conv1", "conv2", "conv3", "conv4", "conv5", "conv6"]
    if bounds is None:
        bounds = [f"{layer_names[i]}->{layer_names[i+1]}" for i in range(len(layer_names) - 1)]

    lines: List[str] = []
    lines.append("=" * 130)
    lines.append("REPORT METRIC NOTATION LEGEND (per pc_stat.txt)")
    lines.append("=" * 130)
    lines.append("Value format in the table: <estimate> +/- <SE>, where SE is the standard error over bootstrap samples (B = 10).")
    lines.append("Base indices: r = 1 (run number); t = epoch; i = layer (1..L); b = bootstrap sample index (1..B).")
    lines.append("PC_i(t)  - Projection Correlation of layer i at epoch t.")
    lines.append("IPC_i(t) - Inverse Projection Correlation of layer i at epoch t.")
    lines.append("")
    lines.append("1. Summary metrics of overall level, spread and network consistency:")
    lines.append("   t                  : Stage 1 (source) pretraining epoch number.")
    lines.append("   mu_PC              : Overall mean PC level across all network layers: mu_PC = (1/L) * sum(PC_i) (value +/- SE).")
    lines.append("   mu_IPC             : Overall mean IPC level across all network layers: mu_IPC = (1/L) * sum(IPC_i) (value +/- SE).")
    lines.append("   S_PC               : Interlayer PC spread: sample standard deviation of the per-layer profile,")
    lines.append("                        S_PC = sqrt((1/L) * sum((PC_i - mu_PC)^2)) (value +/- SE).")
    lines.append("   S_IPC              : Interlayer IPC spread: sample standard deviation of the per-layer profile,")
    lines.append("                        S_IPC = sqrt((1/L) * sum((IPC_i - mu_IPC)^2)) (value +/- SE).")
    lines.append("   rho                : Spearman rank correlation coefficient between PC and IPC profiles:")
    lines.append("                        rho = Spearman(PC, IPC). Measures consistency of layer ranking.")
    lines.append("   mean_dPC           : Mean of the centered PC profile over all layers (theoretically 0 +/- SE).")
    lines.append("   mean_dIPC          : Mean of the centered IPC profile over all layers (theoretically 0 +/- SE).")
    lines.append("   mean_D_PC          : Mean absolute interlayer distance for PC: mean |PC_{i+1} - PC_i| over all boundaries (value +/- SE).")
    lines.append("   mean_Q_PC          : Mean resolution capability of PC transitions: mean Q_PC = D_PC / SE_delta_PC.")
    lines.append("   mean_D_IPC         : Mean absolute interlayer distance for IPC: mean |IPC_{i+1} - IPC_i| over all boundaries (value +/- SE).")
    lines.append("   mean_Q_IPC         : Mean resolution capability of IPC transitions: mean Q_IPC = D_IPC / SE_delta_IPC.")
    lines.append("")
    lines.append("2. Centered delta profiles per layer (layer deviation from the network mean, d_i = Val_i - mu):")
    for layer in layer_names:
        lines.append(f"   dPC_{layer:<15}: Centered PC value of layer {layer}: dPC = PC_{layer} - mu_PC (value +/- SE).")
        lines.append(f"   dIPC_{layer:<14}: Centered IPC value of layer {layer}: dIPC = IPC_{layer} - mu_IPC (value +/- SE).")
    lines.append("")
    lines.append("3. Interlayer distances D and resolution capability Q between adjacent layers:")
    lines.append("   (In the table, boundaries are denoted with an arrow convX->convY or a hyphen convX-convY):")
    for b in bounds:
        b_dash = b.replace("->", "-")
        l1, l2 = b.split("->") if "->" in b else b.split("-")
        lines.append(f"   D_PC_{b_dash:<14}: Absolute PC distance between {l1} and {l2}: D = |PC_{l2} - PC_{l1}| (value +/- SE).")
        lines.append(f"   Q_PC_{b_dash:<14}: Resolution capability of transition {b} for PC: Q = D_PC / SE_delta_PC.")
        lines.append(f"   D_IPC_{b_dash:<13}: Absolute IPC distance between {l1} and {l2}: D = |IPC_{l2} - IPC_{l1}| (value +/- SE).")
        lines.append(f"   Q_IPC_{b_dash:<13}: Resolution capability of transition {b} for IPC: Q = D_IPC / SE_delta_IPC.")
    lines.append("=" * 130)
    return lines


def format_report(report: Dict[str, Any], detailed_per_epoch: bool = False) -> str:
    """Human-readable text report: one row per epoch with all metrics.

    If detailed_per_epoch=True, adds detailed per-epoch breakdown
    (Sections 2-10) after the compact table.
    """
    lines: List[str] = []
    layer_names: List[str] = report["layer_names"]
    epochs: List[int] = report["epochs"]

    lines.append("=" * 78)
    lines.append("PC/IPC STATISTICS per pc_stat.txt")
    lines.append("=" * 78)
    lines.append(f"Notation: r = 1 (single run); t = epoch; i = layer; L = {report['n_layers']};")
    lines.append(f"             b = replication index (bootstrap sample); B = {report['n_replications']}.")
    lines.append(f"Layers: {', '.join(layer_names)}")
    lines.append(f"Epochs: {epochs}")
    if report.get("params"):
        lines.append("")
        lines.append("Launch parameters:")
        for k in sorted(report["params"].keys()):
            lines.append(f"  {k}: {report['params'][k]}")
    lines.append("")

    # ---- One row per epoch -------------------------------------------
    lines.append("-" * 130)
    lines.append("One row per epoch (all pc_stat.txt statistics)")
    lines.append("-" * 130)

    def _fmt_pm(val, se, se_fmt=".4f"):
        """Format: value +/- SE in a single field."""
        if val is None or se is None:
            return "n/a +/- n/a"
        return f"{_fmt(val):>7} +/- {_fmt(se, se_fmt):>7}"

    # Base header - metric names only (without SE_)
    header_parts = [
        f"{'t':>4} | ",
        f"{'mu_PC':>19} | ",
        f"{'mu_IPC':>19} | ",
        f"{'S_PC':>19} | ",
        f"{'S_IPC':>19} | ",
        f"{'rho':>19} | ",
        f"{'mean_dPC':>19} | ",
        f"{'mean_dIPC':>19} | ",
        f"{'mean_D_PC':>19} | ",
        f"{'mean_Q_PC':>19} | ",
        f"{'mean_D_IPC':>19} | ",
        f"{'mean_Q_IPC':>19} | ",
    ]

    # Per-layer columns (Section 3 detailed) - metric names only
    for layer in layer_names:
        header_parts.append(
            f"{'dPC_' + layer:>19} | "
            f"{'dIPC_' + layer:>19} | "
        )

    # Per-boundary columns (Sections 8-10 detailed) - metric names only
    first_epoch_stats = report["epoch_stats"][str(epochs[0])]
    for boundary in sorted(first_epoch_stats["per_boundary"].keys()):
        header_parts.append(
            f"{'D_PC_' + boundary:>19} | "
            f"{'Q_PC_' + boundary:>19} | "
            f"{'D_IPC_' + boundary:>19} | "
            f"{'Q_IPC_' + boundary:>19} | "
        )

    header = "".join(header_parts)


    # ---- Localized header (above English) -------------------------------
    def _rlabel(label):
        return label.rjust(19)

    russian_parts = [
        '' + _rlabel('t') + ' | ',
        '' + _rlabel('MEAN PC') + ' | ',
        '' + _rlabel('MEAN IPC') + ' | ',
        '' + _rlabel('S PC') + ' | ',
        '' + _rlabel('S IPC') + ' | ',
        '' + _rlabel('CORRELATION') + ' | ',
        '' + _rlabel('MEAN d(PC)') + ' | ',
        '' + _rlabel('MEAN d(IPC)') + ' | ',
        '' + _rlabel('MEAN D(PC)') + ' | ',
        '' + _rlabel('MEAN Q(PC)') + ' | ',
        '' + _rlabel('MEAN D(IPC)') + ' | ',
        '' + _rlabel('MEAN Q(IPC)') + ' | ',
    ]
    for layer in layer_names:
        russian_parts.append('' + _rlabel('d(PC)_' + layer) + ' | ')
        russian_parts.append('' + _rlabel('d(IPC)_' + layer) + ' | ')
    for boundary in sorted(first_epoch_stats['per_boundary'].keys()):
        for prefix in ['D(PC)_', 'Q(PC)_', 'D(IPC)_', 'Q(IPC)_']:
            russian_parts.append('' + _rlabel(prefix + boundary) + ' | ')
    russian_header = ''.join(russian_parts)
    lines.append(russian_header)

    lines.append(header)
    lines.append("-" * len(header))

    for ep in epochs:
        st = report["epoch_stats"][str(ep)]

        row_parts = [
            f"{ep:>4} | ",
            _fmt_pm(st['mu_pc'], st['se_mu_pc']) + " | ",
            _fmt_pm(st['mu_ipc'], st['se_mu_ipc']) + " | ",
            _fmt_pm(st['S_pc'], st['se_S_pc']) + " | ",
            _fmt_pm(st['S_ipc'], st['se_S_ipc']) + " | ",
            f"{_fmt(st['rho_pc_ipc'], '.3f'):>19} | ",
            _fmt_pm(
                _agg([pl.get('delta_pc') for pl in st['per_layer'].values()]),
                _agg([pl.get('se_delta_pc') for pl in st['per_layer'].values()]),
            ) + " | ",
            _fmt_pm(
                _agg([pl.get('delta_ipc') for pl in st['per_layer'].values()]),
                _agg([pl.get('se_delta_ipc') for pl in st['per_layer'].values()]),
            ) + " | ",
            _fmt_pm(
                _agg([pb.get('D_pc') for pb in st['per_boundary'].values()]),
                _agg([pb.get('se_delta_pc') for pb in st['per_boundary'].values()]),
            ) + " | ",
            f"{_fmt(_agg([pb.get('Q_pc') for pb in st['per_boundary'].values()])):>19} | ",
            _fmt_pm(
                _agg([pb.get('D_ipc') for pb in st['per_boundary'].values()]),
                _agg([pb.get('se_delta_ipc') for pb in st['per_boundary'].values()]),
            ) + " | ",
            f"{_fmt(_agg([pb.get('Q_ipc') for pb in st['per_boundary'].values()])):>19} | ",
        ]

        # Per-layer details (§3)
        for layer in layer_names:
            pl = st["per_layer"].get(layer, {})
            row_parts.append(
                _fmt_pm(pl.get('delta_pc'), pl.get('se_delta_pc')) + " | "
                + _fmt_pm(pl.get('delta_ipc'), pl.get('se_delta_ipc')) + " | "
            )

        # Per-boundary details (§8–§10)
        for boundary in sorted(st["per_boundary"].keys()):
            pb = st["per_boundary"][boundary]
            row_parts.append(
                _fmt_pm(pb.get('D_pc'), pb.get('se_delta_pc')) + " | "
                + f"{_fmt(pb.get('Q_pc')):>19} | "
                + _fmt_pm(pb.get('D_ipc'), pb.get('se_delta_ipc')) + " | "
                + f"{_fmt(pb.get('Q_ipc')):>19} | "
            )

        lines.append("".join(row_parts))
    lines.append("")

    # ---- Detailed per-epoch breakdown ---------------------------------
    if detailed_per_epoch:
        for ep in epochs:
            st = report["epoch_stats"][str(ep)]
            lines.append("=" * 78)
            lines.append(f"Epoch t = {ep} - detailed")
            lines.append("=" * 78)

            lines.append("")
            lines.append("Section 2: Overall level across layers (mean and SE over replications):")
            lines.append(
                f"  mu_PC    = {_fmt(st['mu_pc']):>10}   SE_mu_PC = {_fmt(st['se_mu_pc'])}")
            lines.append(
                f"  mu_IPC   = {_fmt(st['mu_ipc']):>10}   SE_mu_IPC = {_fmt(st['se_mu_ipc'])}")

            lines.append("")
            lines.append("Section 4: Interlayer spread:")
            lines.append(
                f"  S_PC     = {_fmt(st['S_pc']):>10}   SE_S_PC  = {_fmt(st['se_S_pc'])}")
            lines.append(
                f"  S_IPC    = {_fmt(st['S_ipc']):>10}   SE_S_IPC = {_fmt(st['se_S_ipc'])}")

            lines.append("")
            lines.append("Section 7: Ranking consistency (Spearman):")
            lines.append(f"  rho_PC,IPC = {_fmt(st['rho_pc_ipc'], '.4f')}")

            lines.append("")
            lines.append("Section 3: Centered interlayer profile (per layer):")
            lines.append(
                f"  {'layer':<12} | {'delta_PC':>10} {'SE_delta_PC':>10} | "
                f"{'delta_IPC':>10} {'SE_delta_IPC':>10}"
            )
            lines.append("  " + "-" * 56)
            for layer in layer_names:
                pl = st["per_layer"].get(layer, {})
                lines.append(
                    f"  {layer:<12} | {_fmt(pl.get('delta_pc')):>10} {_fmt(pl.get('se_delta_pc')):>10} | "
                    f"{_fmt(pl.get('delta_ipc')):>10} {_fmt(pl.get('se_delta_ipc')):>10}"
                )

            lines.append("")
            lines.append("Sections 8-10: Distance between adjacent layers and Q:")
            lines.append(
                f"  {'boundary':<18} | {'D_PC':>8} {'SE_dPC':>8} {'Q_PC':>8} | "
                f"{'D_IPC':>8} {'SE_dIPC':>8} {'Q_IPC':>8}"
            )
            lines.append("  " + "-" * 70)
            for boundary in sorted(st["per_boundary"].keys()):
                pb = st["per_boundary"][boundary]
                lines.append(
                    f"  {boundary:<18} | {_fmt(pb.get('D_pc')):>8} {_fmt(pb.get('se_delta_pc')):>8} "
                    f"{_fmt(pb.get('Q_pc')):>8} | {_fmt(pb.get('D_ipc')):>8} "
                    f"{_fmt(pb.get('se_delta_ipc')):>8} {_fmt(pb.get('Q_ipc')):>8}"
                )
            lines.append("")

    # ---- Legend of report metric notations (Sections 2-10 of pc_stat.txt) ------
    first_epoch_stats = report["epoch_stats"][str(epochs[0])]
    bounds = sorted(first_epoch_stats.get("per_boundary", {}).keys())
    lines.extend(format_legend(layer_names=layer_names, bounds=bounds))
    lines.append("")

    lines.append("=" * 78)
    lines.append("End of report.")
    lines.append("=" * 78)
    return "\n".join(lines)


def save_report(
    report: Dict[str, Any],
    log_dir: str,
    basename: str = "pc_statistics_report",
    detailed_per_epoch: bool = False,
) -> Dict[str, str]:
    """Saves the report to log_dir: .txt and .json.
    With identical parameters (same log_dir) the files are overwritten."""
    os.makedirs(log_dir, exist_ok=True)
    txt_path = os.path.join(log_dir, f"{basename}.txt")
    json_path = os.path.join(log_dir, f"{basename}.json")

    text = format_report(report, detailed_per_epoch=detailed_per_epoch)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)
        f.write("\n")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    return {"txt_path": txt_path, "json_path": json_path, "text": text}


def compute_and_save(
    log_dir: str,
    csv_path: Optional[str] = None,
    reference_epochs: Optional[List[int]] = None,
    params: Optional[Dict[str, Any]] = None,
    basename: str = "pc_statistics_report",
    detailed_per_epoch: bool = False,
) -> Dict[str, Any]:
    """Convenience entry point: load CSV, compute statistics, print, save."""
    if csv_path is None:
        csv_path = os.path.join(log_dir, "pc_ipc_layer_profiles.csv")

    report = compute_statistics_report(
        csv_path=csv_path,
        reference_epochs=reference_epochs,
        params=params,
        detailed_per_epoch=detailed_per_epoch,
    )

    paths = save_report(report, log_dir=log_dir, basename=basename,
                        detailed_per_epoch=detailed_per_epoch)

    print(paths["text"])
    print(f"\nPC statistics saved: {paths['txt_path']}")
    print(f"PC statistics (JSON):    {paths['json_path']}")

    return {"report": report, "txt_path": paths["txt_path"],
            "json_path": paths["json_path"], "text": paths["text"]}


# =============================================================================
# Computation of PC and IPC covariance matrices per epoch (matrix written to a row)
# =============================================================================

def compute_pc_ipc_covariance(
    csv_path: str,
    ddof: int = 0,
) -> Dict[str, Any]:
    """Computes per-epoch interlayer covariance matrices for original PC and for IPC over bootstrap samples."""
    data = load_pc_ipc_csv(csv_path)
    layers = data["layer_names"]
    epochs = data["epochs"]
    by_epoch = data["by_epoch"]
    L = len(layers)

    epoch_cov_pc: Dict[str, Any] = {}
    epoch_cov_ipc: Dict[str, Any] = {}

    for ep in epochs:
        reps_dict = by_epoch[ep]["replications"]
        mat_pc = np.array([reps_dict[l]["pc"] for l in layers], dtype=float).T  # (B, L)
        mat_ipc = np.array([reps_dict[l]["ipc"] for l in layers], dtype=float).T  # (B, L)
        B = mat_pc.shape[0]

        # Covariance matrix for original PC (L x L)
        cov_pc = np.cov(mat_pc, rowvar=False, ddof=ddof)
        var_mu_pc = float(np.sum(cov_pc) / (L * L))
        se_mu_pc = float(np.sqrt(max(0.0, var_mu_pc)))
        cov_pc_flat = [float(x) for x in cov_pc.flatten()]

        pairs_pc: Dict[str, float] = {}
        for i in range(L):
            for j in range(L):
                pairs_pc[f"cov_{layers[i]}_{layers[j]}"] = float(cov_pc[i, j])

        epoch_cov_pc[str(ep)] = {
            "epoch": ep,
            "cov_matrix": cov_pc.tolist(),
            "cov_flat": cov_pc_flat,
            "cov_pairs": pairs_pc,
            "var_mu": var_mu_pc,
            "se_mu": se_mu_pc,
            "n_replications": B,
        }

        # Covariance matrix for IPC (L x L)
        cov_ipc = np.cov(mat_ipc, rowvar=False, ddof=ddof)
        var_mu_ipc = float(np.sum(cov_ipc) / (L * L))
        se_mu_ipc = float(np.sqrt(max(0.0, var_mu_ipc)))
        cov_ipc_flat = [float(x) for x in cov_ipc.flatten()]

        pairs_ipc: Dict[str, float] = {}
        for i in range(L):
            for j in range(L):
                pairs_ipc[f"cov_{layers[i]}_{layers[j]}"] = float(cov_ipc[i, j])

        epoch_cov_ipc[str(ep)] = {
            "epoch": ep,
            "cov_matrix": cov_ipc.tolist(),
            "cov_flat": cov_ipc_flat,
            "cov_pairs": pairs_ipc,
            "var_mu": var_mu_ipc,
            "se_mu": se_mu_ipc,
            "n_replications": B,
        }

    return {
        "csv_path": csv_path,
        "ddof": ddof,
        "layer_names": layers,
        "n_layers": L,
        "epochs": epochs,
        "pc": epoch_cov_pc,
        "ipc": epoch_cov_ipc,
    }


def format_covariance_report(cov_data: Dict[str, Any]) -> str:
    """Formats the covariance-matrix report: each matrix written to one row per epoch."""
    lines: List[str] = []
    layers = cov_data["layer_names"]
    L = cov_data["n_layers"]
    epochs = cov_data["epochs"]
    ddof = cov_data["ddof"]
    B = cov_data["pc"][str(epochs[0])]["n_replications"] if epochs else 0

    lines.append("=" * 130)
    lines.append("REPORT: INTERLAYER COVARIANCE MATRICES OF PC AND IPC BY EPOCH (over bootstrap samples)")
    lines.append("=" * 130)
    lines.append(f"Layers: {', '.join(layers)} (L = {L});  Size of each matrix: {L}x{L} = {L*L} elements")
    lines.append(f"Number of bootstrap replications: B = {B};  Degrees of freedom: ddof = {ddof}")
    lines.append(f"Epochs: {epochs}")
    lines.append("")
    lines.append("Theoretical relation of covariance matrices to overall-level uncertainties:")
    lines.append("  Var(mu_PC)  = (1 / L^2) * sum_{i=1}^L sum_{j=1}^L Cov(PC_i, PC_j)   ==>  SE(mu_PC)  = sqrt(Var(mu_PC))")
    lines.append("  Var(mu_IPC) = (1 / L^2) * sum_{i=1}^L sum_{j=1}^L Cov(IPC_i, IPC_j) ==>  SE(mu_IPC) = sqrt(Var(mu_IPC))")
    lines.append("")

    # --- 1. PC covariance matrix as one row per epoch ---
    lines.append("-" * 130)
    lines.append(f"1. Covariance matrix of original PC as a row per epoch (vector view: all {L*L} elements):")
    lines.append("-" * 130)
    for ep in epochs:
        st = cov_data["pc"][str(ep)]
        flat_str = ", ".join(f"{x:.6f}" for x in st["cov_flat"])
        lines.append(
            f"t = {ep:>2} | Cov_PC row = [{flat_str}] | "
            f"Var(mu_PC) = {st['var_mu']:.6f} | SE(mu_PC) = {st['se_mu']:.4f}"
        )
    lines.append("")

    # --- 2. IPC covariance matrix as one row per epoch ---
    lines.append("-" * 130)
    lines.append(f"2. Covariance matrix of IPC as a row per epoch (vector view: all {L*L} elements):")
    lines.append("-" * 130)
    for ep in epochs:
        st = cov_data["ipc"][str(ep)]
        flat_str = ", ".join(f"{x:.6f}" for x in st["cov_flat"])
        lines.append(
            f"t = {ep:>2} | Cov_IPC row = [{flat_str}] | "
            f"Var(mu_IPC) = {st['var_mu']:.6f} | SE(mu_IPC) = {st['se_mu']:.4f}"
        )
    lines.append("")

    # --- 3. Table of layer-pair covariances for PC (unique pairs i <= j) ---
    unique_pairs = []
    for i in range(L):
        for j in range(i, L):
            unique_pairs.append((layers[i], layers[j]))

    header_cols = [f"{'t':>4} | "]
    for l1, l2 in unique_pairs:
        idx1 = l1.replace("conv", "c")
        idx2 = l2.replace("conv", "c")
        header_cols.append(f"{f'c({idx1},{idx2})':>11} | ")
    header_cols.append(f"{'Var_mu':>10} | ")
    header_cols.append(f"{'SE_mu':>8} |")
    tbl_header = "".join(header_cols)

    lines.append("-" * 130)
    lines.append(f"3. Table of layer-pair covariances for original PC as a row per epoch (unique pairs i <= j):")
    lines.append("-" * 130)
    lines.append(tbl_header)
    lines.append("-" * len(tbl_header))
    for ep in epochs:
        st = cov_data["pc"][str(ep)]
        row_cols = [f"{ep:>4} | "]
        for l1, l2 in unique_pairs:
            row_cols.append(f"{st['cov_pairs'][f'cov_{l1}_{l2}']:>11.6f} | ")
        row_cols.append(f"{st['var_mu']:>10.6f} | ")
        row_cols.append(f"{st['se_mu']:>8.4f} |")
        lines.append("".join(row_cols))
    lines.append("")

    # --- 4. Table of layer-pair covariances for IPC (unique pairs i <= j) ---
    lines.append("-" * 130)
    lines.append(f"4. Table of layer-pair covariances for IPC as a row per epoch (unique pairs i <= j):")
    lines.append("-" * 130)
    lines.append(tbl_header)
    lines.append("-" * len(tbl_header))
    for ep in epochs:
        st = cov_data["ipc"][str(ep)]
        row_cols = [f"{ep:>4} | "]
        for l1, l2 in unique_pairs:
            row_cols.append(f"{st['cov_pairs'][f'cov_{l1}_{l2}']:>11.6f} | ")
        row_cols.append(f"{st['var_mu']:>10.6f} | ")
        row_cols.append(f"{st['se_mu']:>8.4f} |")
        lines.append("".join(row_cols))
    lines.append("")

    # --- 5. Notation legend ---
    lines.append("=" * 130)
    lines.append("NOTATION LEGEND:")
    lines.append("=" * 130)
    lines.append("  t               : Stage 1 (source) pretraining epoch number.")
    lines.append("  Cov_PC row      : All 36 elements of the original-PC interlayer covariance matrix at epoch t, written as a row.")
    lines.append("  Cov_IPC row     : All 36 elements of the IPC interlayer covariance matrix at epoch t, written as a row.")
    lines.append("                    Element order in the row: row 1 (conv1 with conv1..conv6), ..., row L (conv6 with conv1..conv6).")
    lines.append("  c(ci,cj)        : Sample covariance between layers conv_i and conv_j over B bootstrap replications:")
    lines.append("                    c(ci,cj) = (1/B) * sum_{b=1}^B (X_i^(b) - mean_X_i) * (X_j^(b) - mean_X_j).")
    lines.append("  c(ci,ci)        : Diagonal elements - layer sample variances Var(X_i) = (SE(X_i))^2.")
    lines.append("  Var(mu_PC/IPC)  : Variance of the network mean level: Var(mu) = (1 / L^2) * sum_{i,j} Cov(X_i, X_j).")
    lines.append("  SE(mu_PC/IPC)   : Standard error of the mean level: SE(mu) = sqrt(Var(mu)) (exactly matches SE in the mu_PC / mu_IPC columns).")
    lines.append("=" * 130)
    lines.append("End of the PC and IPC covariance-matrix report.")
    lines.append("=" * 130)

    return "\n".join(lines)


def save_covariance_report(
    cov_data: Dict[str, Any],
    log_dir: str,
    basename: str = "pc_ipc_covariance_report",
) -> Dict[str, str]:
    """Saves the covariance report to log_dir (.txt, .json, and .csv for PC and IPC)."""
    os.makedirs(log_dir, exist_ok=True)
    txt_path = os.path.join(log_dir, f"{basename}.txt")
    json_path = os.path.join(log_dir, f"{basename}.json")
    pc_csv_path = os.path.join(log_dir, "pc_covariance_by_epoch.csv")
    ipc_csv_path = os.path.join(log_dir, "ipc_covariance_by_epoch.csv")

    text = format_covariance_report(cov_data)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)
        f.write("\n")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(cov_data, f, indent=2, ensure_ascii=False, default=str)

    layers = cov_data["layer_names"]
    L = cov_data["n_layers"]
    epochs = cov_data["epochs"]

    # Save the PC covariance table to CSV
    with open(pc_csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["epoch"] + [f"cov_{layers[i]}_{layers[j]}" for i in range(L) for j in range(L)] + ["var_mu_pc", "se_mu_pc"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ep in epochs:
            st = cov_data["pc"][str(ep)]
            row = {"epoch": ep, "var_mu_pc": st["var_mu"], "se_mu_pc": st["se_mu"]}
            row.update(st["cov_pairs"])
            writer.writerow(row)

    # Save the IPC covariance table to CSV
    with open(ipc_csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["epoch"] + [f"cov_{layers[i]}_{layers[j]}" for i in range(L) for j in range(L)] + ["var_mu_ipc", "se_mu_ipc"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ep in epochs:
            st = cov_data["ipc"][str(ep)]
            row = {"epoch": ep, "var_mu_ipc": st["var_mu"], "se_mu_ipc": st["se_mu"]}
            row.update(st["cov_pairs"])
            writer.writerow(row)

    return {
        "txt_path": txt_path,
        "json_path": json_path,
        "pc_csv_path": pc_csv_path,
        "ipc_csv_path": ipc_csv_path,
        "text": text,
    }


def compute_and_save_covariance(
    log_dir: str,
    csv_path: Optional[str] = None,
    ddof: int = 0,
    basename: str = "pc_ipc_covariance_report",
) -> Dict[str, Any]:
    """Entry point: computes PC and IPC covariance matrices, formats, prints and saves the report."""
    if csv_path is None:
        csv_path = os.path.join(log_dir, "pc_ipc_layer_profiles.csv")

    cov_data = compute_pc_ipc_covariance(csv_path=csv_path, ddof=ddof)
    paths = save_covariance_report(cov_data, log_dir=log_dir, basename=basename)

    print(paths["text"])
    print(f"\nCovariance report saved: {paths['txt_path']}")
    print(f"Covariance report (JSON):   {paths['json_path']}")
    print(f"PC covariance table (CSV):   {paths['pc_csv_path']}")
    print(f"IPC covariance table (CSV):  {paths['ipc_csv_path']}")

    return {"cov_data": cov_data, "paths": paths, "text": paths["text"]}


# =============================================================================
# Computation of PC and IPC correlation matrices per epoch (matrix written to a row)
# =============================================================================

def compute_pc_ipc_correlation(
    csv_path: str,
) -> Dict[str, Any]:
    """Computes per-epoch interlayer correlation matrices for original PC and for IPC over bootstrap samples."""
    data = load_pc_ipc_csv(csv_path)
    layers = data["layer_names"]
    epochs = data["epochs"]
    by_epoch = data["by_epoch"]
    L = len(layers)

    triu_idx = np.triu_indices(L, k=1)
    off_diag_pairs = [(layers[i], layers[j]) for i, j in zip(triu_idx[0], triu_idx[1])]

    epoch_corr_pc: Dict[str, Any] = {}
    epoch_corr_ipc: Dict[str, Any] = {}

    for ep in epochs:
        reps_dict = by_epoch[ep]["replications"]
        mat_pc = np.array([reps_dict[l]["pc"] for l in layers], dtype=float).T  # (B, L)
        mat_ipc = np.array([reps_dict[l]["ipc"] for l in layers], dtype=float).T  # (B, L)
        B = mat_pc.shape[0]

        # PC Correlation
        corr_pc = np.corrcoef(mat_pc, rowvar=False)
        corr_pc_flat = [float(x) for x in corr_pc.flatten()]
        off_pc = corr_pc[triu_idx]
        mean_r_pc = float(np.mean(off_pc))
        min_r_pc = float(np.min(off_pc))
        max_r_pc = float(np.max(off_pc))

        pairs_pc: Dict[str, float] = {}
        for l1, l2 in off_diag_pairs:
            i1, i2 = layers.index(l1), layers.index(l2)
            pairs_pc[f"corr_{l1}_{l2}"] = float(corr_pc[i1, i2])

        epoch_corr_pc[str(ep)] = {
            "epoch": ep,
            "corr_matrix": corr_pc.tolist(),
            "corr_flat": corr_pc_flat,
            "corr_pairs": pairs_pc,
            "mean_r": mean_r_pc,
            "min_r": min_r_pc,
            "max_r": max_r_pc,
            "n_replications": B,
        }

        # IPC Correlation
        corr_ipc = np.corrcoef(mat_ipc, rowvar=False)
        corr_ipc_flat = [float(x) for x in corr_ipc.flatten()]
        off_ipc = corr_ipc[triu_idx]
        mean_r_ipc = float(np.mean(off_ipc))
        min_r_ipc = float(np.min(off_ipc))
        max_r_ipc = float(np.max(off_ipc))

        pairs_ipc: Dict[str, float] = {}
        for l1, l2 in off_diag_pairs:
            i1, i2 = layers.index(l1), layers.index(l2)
            pairs_ipc[f"corr_{l1}_{l2}"] = float(corr_ipc[i1, i2])

        epoch_corr_ipc[str(ep)] = {
            "epoch": ep,
            "corr_matrix": corr_ipc.tolist(),
            "corr_flat": corr_ipc_flat,
            "corr_pairs": pairs_ipc,
            "mean_r": mean_r_ipc,
            "min_r": min_r_ipc,
            "max_r": max_r_ipc,
            "n_replications": B,
        }

    return {
        "csv_path": csv_path,
        "layer_names": layers,
        "n_layers": L,
        "epochs": epochs,
        "off_diag_pairs": off_diag_pairs,
        "pc": epoch_corr_pc,
        "ipc": epoch_corr_ipc,
    }


def format_correlation_report(corr_data: Dict[str, Any]) -> str:
    """Formats the correlation-matrix report: each matrix written to one row per epoch."""
    lines: List[str] = []
    layers = corr_data["layer_names"]
    L = corr_data["n_layers"]
    epochs = corr_data["epochs"]
    off_diag_pairs = corr_data["off_diag_pairs"]
    B = corr_data["pc"][str(epochs[0])]["n_replications"] if epochs else 0

    lines.append("=" * 130)
    lines.append("REPORT: INTERLAYER CORRELATION MATRICES OF PC AND IPC BY EPOCH (over bootstrap samples)")
    lines.append("=" * 130)
    lines.append(f"Layers: {', '.join(layers)} (L = {L});  Size of each matrix: {L}x{L} = {L*L} elements")
    lines.append(f"Number of bootstrap replications: B = {B};  Number of off-diagonal pairs: {len(off_diag_pairs)}")
    lines.append(f"Epochs: {epochs}")
    lines.append("")
    lines.append("Physical meaning of the interlayer correlation matrix:")
    lines.append("  r_{i,j} = Cov(X_i, X_j) / sqrt(Var(X_i) * Var(X_j))")
    lines.append("  High mean interlayer correlation (mean_r ~ 0.85-0.90) shows that the network layers")
    lines.append("  move almost in phase across bootstrap samples. This explains why the uncertainty")
    lines.append("  of the overall level mu_PC is large, while the centered profile delta_PC is determined ~3x more precisely.")
    lines.append("")

    # --- 1. PC correlation matrix as one row per epoch ---
    lines.append("-" * 130)
    lines.append(f"1. Correlation matrix of original PC as a row per epoch (vector view: all {L*L} elements):")
    lines.append("-" * 130)
    for ep in epochs:
        st = corr_data["pc"][str(ep)]
        flat_str = ", ".join(f"{x:.6f}" for x in st["corr_flat"])
        lines.append(
            f"t = {ep:>2} | Corr_PC row = [{flat_str}] | "
            f"mean_r = {st['mean_r']:.4f} | min_r = {st['min_r']:.4f} | max_r = {st['max_r']:.4f}"
        )
    lines.append("")

    # --- 2. IPC correlation matrix as one row per epoch ---
    lines.append("-" * 130)
    lines.append(f"2. Correlation matrix of IPC as a row per epoch (vector view: all {L*L} elements):")
    lines.append("-" * 130)
    for ep in epochs:
        st = corr_data["ipc"][str(ep)]
        flat_str = ", ".join(f"{x:.6f}" for x in st["corr_flat"])
        lines.append(
            f"t = {ep:>2} | Corr_IPC row = [{flat_str}] | "
            f"mean_r = {st['mean_r']:.4f} | min_r = {st['min_r']:.4f} | max_r = {st['max_r']:.4f}"
        )
    lines.append("")

    # --- 3. Table of layer-pair correlations for PC (15 unique pairs i < j) ---
    header_cols = [f"{'t':>4} | "]
    for l1, l2 in off_diag_pairs:
        idx1 = l1.replace("conv", "c")
        idx2 = l2.replace("conv", "c")
        header_cols.append(f"{f'r({idx1},{idx2})':>10} | ")
    header_cols.append(f"{'mean_r':>8} | ")
    header_cols.append(f"{'min_r':>8} | ")
    header_cols.append(f"{'max_r':>8} |")
    tbl_header = "".join(header_cols)

    lines.append("-" * 130)
    lines.append(f"3. Table of layer-pair correlations for original PC as a row per epoch (unique pairs i < j):")
    lines.append("-" * 130)
    lines.append(tbl_header)
    lines.append("-" * len(tbl_header))
    for ep in epochs:
        st = corr_data["pc"][str(ep)]
        row_cols = [f"{ep:>4} | "]
        for l1, l2 in off_diag_pairs:
            row_cols.append(f"{st['corr_pairs'][f'corr_{l1}_{l2}']:>10.4f} | ")
        row_cols.append(f"{st['mean_r']:>8.4f} | ")
        row_cols.append(f"{st['min_r']:>8.4f} | ")
        row_cols.append(f"{st['max_r']:>8.4f} |")
        lines.append("".join(row_cols))
    lines.append("")

    # --- 4. Table of layer-pair correlations for IPC (15 unique pairs i < j) ---
    lines.append("-" * 130)
    lines.append(f"4. Table of layer-pair correlations for IPC as a row per epoch (unique pairs i < j):")
    lines.append("-" * 130)
    lines.append(tbl_header)
    lines.append("-" * len(tbl_header))
    for ep in epochs:
        st = corr_data["ipc"][str(ep)]
        row_cols = [f"{ep:>4} | "]
        for l1, l2 in off_diag_pairs:
            row_cols.append(f"{st['corr_pairs'][f'corr_{l1}_{l2}']:>10.4f} | ")
        row_cols.append(f"{st['mean_r']:>8.4f} | ")
        row_cols.append(f"{st['min_r']:>8.4f} | ")
        row_cols.append(f"{st['max_r']:>8.4f} |")
        lines.append("".join(row_cols))
    lines.append("")

    # --- 5. Notation legend ---
    lines.append("=" * 130)
    lines.append("NOTATION LEGEND:")
    lines.append("=" * 130)
    lines.append("  t               : Stage 1 (source) pretraining epoch number.")
    lines.append("  Corr_PC row     : All 36 elements of the original-PC interlayer correlation matrix at epoch t (as one row).")
    lines.append("  Corr_IPC row    : All 36 elements of the IPC interlayer correlation matrix at epoch t (as one row).")
    lines.append("                    Element order in the row: row 1 (conv1 with conv1..conv6), ..., row L (conv6 with conv1..conv6).")
    lines.append("  r(ci,cj)        : Pairwise Pearson correlation coefficient between layers conv_i and conv_j over B bootstrap replications:")
    lines.append("                    r(ci,cj) = Cov(X_i, X_j) / (std(X_i) * std(X_j)).")
    lines.append("  mean_r          : Mean correlation coefficient over all 15 off-diagonal layer pairs (i < j).")
    lines.append("  min_r / max_r   : Minimum and maximum pairwise interlayer correlation at the given epoch.")
    lines.append("=" * 130)
    lines.append("End of the PC and IPC correlation-matrix report.")
    lines.append("=" * 130)

    return "\n".join(lines)


def save_correlation_report(
    corr_data: Dict[str, Any],
    log_dir: str,
    basename: str = "pc_ipc_correlation_report",
) -> Dict[str, str]:
    """Saves the correlation report to log_dir (.txt, .json, and .csv for PC and IPC)."""
    os.makedirs(log_dir, exist_ok=True)
    txt_path = os.path.join(log_dir, f"{basename}.txt")
    json_path = os.path.join(log_dir, f"{basename}.json")
    pc_csv_path = os.path.join(log_dir, "pc_correlation_by_epoch.csv")
    ipc_csv_path = os.path.join(log_dir, "ipc_correlation_by_epoch.csv")

    text = format_correlation_report(corr_data)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)
        f.write("\n")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(corr_data, f, indent=2, ensure_ascii=False, default=str)

    layers = corr_data["layer_names"]
    L = corr_data["n_layers"]
    epochs = corr_data["epochs"]

    # Save PC CSV (all 36 elements + summary metrics)
    with open(pc_csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["epoch"] + [f"corr_{layers[i]}_{layers[j]}" for i in range(L) for j in range(L)] + ["mean_r", "min_r", "max_r"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ep in epochs:
            st = corr_data["pc"][str(ep)]
            row = {"epoch": ep, "mean_r": st["mean_r"], "min_r": st["min_r"], "max_r": st["max_r"]}
            cov_mat_2d = st["corr_matrix"]
            for i in range(L):
                for j in range(L):
                    row[f"corr_{layers[i]}_{layers[j]}"] = cov_mat_2d[i][j]
            writer.writerow(row)

    # Save IPC CSV (all 36 elements + summary metrics)
    with open(ipc_csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["epoch"] + [f"corr_{layers[i]}_{layers[j]}" for i in range(L) for j in range(L)] + ["mean_r", "min_r", "max_r"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ep in epochs:
            st = corr_data["ipc"][str(ep)]
            row = {"epoch": ep, "mean_r": st["mean_r"], "min_r": st["min_r"], "max_r": st["max_r"]}
            cov_mat_2d = st["corr_matrix"]
            for i in range(L):
                for j in range(L):
                    row[f"corr_{layers[i]}_{layers[j]}"] = cov_mat_2d[i][j]
            writer.writerow(row)

    return {
        "txt_path": txt_path,
        "json_path": json_path,
        "pc_csv_path": pc_csv_path,
        "ipc_csv_path": ipc_csv_path,
        "text": text,
    }


def compute_and_save_correlation(
    log_dir: str,
    csv_path: Optional[str] = None,
    basename: str = "pc_ipc_correlation_report",
) -> Dict[str, Any]:
    """Entry point: computes PC and IPC correlation matrices, formats, prints and saves the report."""
    if csv_path is None:
        csv_path = os.path.join(log_dir, "pc_ipc_layer_profiles.csv")

    corr_data = compute_pc_ipc_correlation(csv_path=csv_path)
    paths = save_correlation_report(corr_data, log_dir=log_dir, basename=basename)

    print(paths["text"])
    print(f"\nCorrelation report saved: {paths['txt_path']}")
    print(f"Correlation report (JSON):   {paths['json_path']}")
    print(f"PC correlation table (CSV):   {paths['pc_csv_path']}")
    print(f"IPC correlation table (CSV):  {paths['ipc_csv_path']}")

    return {"corr_data": corr_data, "paths": paths, "text": paths["text"]}



# =============================================================================
# Computation of the Top-1 vs Top-2 layer difference and errors (naive and correlation-aware)
# =============================================================================

def _layer_to_num(name: str, layers: List[str]) -> int:
    """Extracts the integer layer number (e.g., 'conv1' -> 1)."""
    digits = "".join(c for c in name if c.isdigit())
    return int(digits) if digits else (layers.index(name) + 1)


def _swap_prob_from_snr(snr: float, diff: float, se: float) -> float:
    """Probability that Top-2 will be >= Top-1 (layer rank swap)."""
    if se <= 0.0:
        if diff > 0.0:
            return 0.0
        if diff < 0.0:
            return 1.0
        return 0.5
    return 0.5 * math.erfc(float(snr) / math.sqrt(2.0))


def compute_top1_top2_difference(
    csv_path: str,
    ddof: int = 0,
) -> Dict[str, Any]:
    """For each epoch, finds the maximum value (Top-1) and the second largest (Top-2)
    across layers for original PC and for IPC.

    Computes:
      - difference: diff = val_top1 - val_top2
      - naive error: se_naive = sqrt(var1 + var2)
      - correlation-aware error: se_corr = sqrt(var1 + var2 - 2 * cov12)
      - difference-to-error ratio (SNR / t-statistic):
          snr_naive = diff / se_naive
          snr_corr  = diff / se_corr
      - probability of Top-1 and Top-2 rank swap:
          p_swap_naive = Phi(-snr_naive)
          p_swap_corr  = Phi(-snr_corr)
      - refinement (gain) factor: gain_factor = se_naive / se_corr
    """
    data = load_pc_ipc_csv(csv_path)
    layers = data["layer_names"]
    epochs = data["epochs"]
    by_epoch = data["by_epoch"]

    epoch_diff_pc: Dict[str, Any] = {}
    epoch_diff_ipc: Dict[str, Any] = {}

    for ep in epochs:
        reps = by_epoch[ep]["replications"]
        B = by_epoch[ep]["n_replications"]

        # --- PC ---
        pc_means = {l: float(np.mean(reps[l]["pc"])) for l in layers}
        sorted_pc = sorted(pc_means.items(), key=lambda x: x[1], reverse=True)
        l1_pc, v1_pc = sorted_pc[0]
        l2_pc, v2_pc = sorted_pc[1]
        diff_pc = v1_pc - v2_pc

        vec1_pc = np.array(reps[l1_pc]["pc"], dtype=float)
        vec2_pc = np.array(reps[l2_pc]["pc"], dtype=float)
        var1_pc = float(np.var(vec1_pc, ddof=ddof))
        var2_pc = float(np.var(vec2_pc, ddof=ddof))
        cov12_pc = float(np.cov(vec1_pc, vec2_pc, ddof=ddof)[0, 1])
        r12_pc = cov12_pc / (math.sqrt(var1_pc) * math.sqrt(var2_pc)) if var1_pc > 0 and var2_pc > 0 else 0.0

        se_top1_pc = math.sqrt(var1_pc)
        se_top2_pc = math.sqrt(var2_pc)
        se_naive_pc = math.sqrt(var1_pc + var2_pc)
        var_corr_pc = max(0.0, var1_pc + var2_pc - 2.0 * cov12_pc)
        se_corr_pc = math.sqrt(var_corr_pc)

        snr_naive_pc = diff_pc / se_naive_pc if se_naive_pc > 0 else 0.0
        snr_corr_pc = diff_pc / se_corr_pc if se_corr_pc > 0 else 0.0
        p_swap_naive_pc = _swap_prob_from_snr(snr_naive_pc, diff_pc, se_naive_pc)
        p_swap_corr_pc = _swap_prob_from_snr(snr_corr_pc, diff_pc, se_corr_pc)
        gain_pc = se_naive_pc / se_corr_pc if se_corr_pc > 0 else 0.0

        epoch_diff_pc[str(ep)] = {
            "epoch": ep,
            "top1_layer": l1_pc,
            "top1_num": _layer_to_num(l1_pc, layers),
            "top1_val": v1_pc,
            "top2_layer": l2_pc,
            "top2_num": _layer_to_num(l2_pc, layers),
            "top2_val": v2_pc,
            "diff": diff_pc,
            "se_top1": se_top1_pc,
            "se_top2": se_top2_pc,
            "cov12": cov12_pc,
            "r12": r12_pc,
            "se_naive": se_naive_pc,
            "se_corr": se_corr_pc,
            "snr_naive": snr_naive_pc,
            "snr_corr": snr_corr_pc,
            "p_swap_naive": p_swap_naive_pc,
            "p_swap_corr": p_swap_corr_pc,
            "gain_factor": gain_pc,
            "n_replications": B,
        }

        # --- IPC ---
        ipc_means = {l: float(np.mean(reps[l]["ipc"])) for l in layers}
        sorted_ipc = sorted(ipc_means.items(), key=lambda x: x[1], reverse=True)
        l1_ipc, v1_ipc = sorted_ipc[0]
        l2_ipc, v2_ipc = sorted_ipc[1]
        diff_ipc = v1_ipc - v2_ipc

        vec1_ipc = np.array(reps[l1_ipc]["ipc"], dtype=float)
        vec2_ipc = np.array(reps[l2_ipc]["ipc"], dtype=float)
        var1_ipc = float(np.var(vec1_ipc, ddof=ddof))
        var2_ipc = float(np.var(vec2_ipc, ddof=ddof))
        cov12_ipc = float(np.cov(vec1_ipc, vec2_ipc, ddof=ddof)[0, 1])
        r12_ipc = cov12_ipc / (math.sqrt(var1_ipc) * math.sqrt(var2_ipc)) if var1_ipc > 0 and var2_ipc > 0 else 0.0

        se_top1_ipc = math.sqrt(var1_ipc)
        se_top2_ipc = math.sqrt(var2_ipc)
        se_naive_ipc = math.sqrt(var1_ipc + var2_ipc)
        var_corr_ipc = max(0.0, var1_ipc + var2_ipc - 2.0 * cov12_ipc)
        se_corr_ipc = math.sqrt(var_corr_ipc)

        snr_naive_ipc = diff_ipc / se_naive_ipc if se_naive_ipc > 0 else 0.0
        snr_corr_ipc = diff_ipc / se_corr_ipc if se_corr_ipc > 0 else 0.0
        p_swap_naive_ipc = _swap_prob_from_snr(snr_naive_ipc, diff_ipc, se_naive_ipc)
        p_swap_corr_ipc = _swap_prob_from_snr(snr_corr_ipc, diff_ipc, se_corr_ipc)
        gain_ipc = se_naive_ipc / se_corr_ipc if se_corr_ipc > 0 else 0.0

        epoch_diff_ipc[str(ep)] = {
            "epoch": ep,
            "top1_layer": l1_ipc,
            "top1_num": _layer_to_num(l1_ipc, layers),
            "top1_val": v1_ipc,
            "top2_layer": l2_ipc,
            "top2_num": _layer_to_num(l2_ipc, layers),
            "top2_val": v2_ipc,
            "diff": diff_ipc,
            "se_top1": se_top1_ipc,
            "se_top2": se_top2_ipc,
            "cov12": cov12_ipc,
            "r12": r12_ipc,
            "se_naive": se_naive_ipc,
            "se_corr": se_corr_ipc,
            "snr_naive": snr_naive_ipc,
            "snr_corr": snr_corr_ipc,
            "p_swap_naive": p_swap_naive_ipc,
            "p_swap_corr": p_swap_corr_ipc,
            "gain_factor": gain_ipc,
            "n_replications": B,
        }

    return {
        "csv_path": csv_path,
        "layer_names": layers,
        "epochs": epochs,
        "pc": epoch_diff_pc,
        "ipc": epoch_diff_ipc,
        "ddof": ddof,
    }


def format_top1_top2_difference_report(diff_data: Dict[str, Any]) -> str:
    """Formats the Top-1 vs Top-2 layer difference report: errors, SNR and rank-swap probability."""
    lines: List[str] = []
    layers = diff_data["layer_names"]
    epochs = diff_data["epochs"]
    B = diff_data["pc"][str(epochs[0])]["n_replications"] if epochs else 0

    header_cols = (
        f"{'t':>4} | {'Top-1 Layer (#)':>16} | {'Val Top-1':>10} | "
        f"{'Top-2 Layer (#)':>16} | {'Val Top-2':>10} | "
        f"{'Diff':>8} | {'SE_naive':>9} | {'SE_corr':>9} | {'r_12':>7} | "
        f"{'SNR_naive':>10} | {'SNR_corr':>9} | {'P_swap_n':>9} | {'P_swap_c':>9} | {'Gain':>6}"
    )
    divider = "-" * len(header_cols)

    lines.append("=" * len(header_cols))
    lines.append("REPORT: STATISTICAL ANALYSIS OF TOP-1 vs TOP-2 LAYER DIFFERENCE FOR PC AND IPC (BY EPOCH)")
    lines.append("=" * len(header_cols))
    lines.append(f"Layers: {', '.join(layers)} (L = {len(layers)});  Number of bootstrap replications: B = {B};  Epochs: {epochs}")
    lines.append("")
    lines.append("Mathematical formulas:")
    lines.append("  1. Difference of means:   Diff = Val(Top-1) - Val(Top-2) = X_1 - X_2 >= 0")
    lines.append("  2. 'Naive' error:        SE_naive = sqrt(Var(X_1) + Var(X_2)) = sqrt(s_1^2 + s_2^2)  [ignoring correlation]")
    lines.append("  3. Correlation-aware error: SE_corr = sqrt(Var(X_1) + Var(X_2) - 2 * Cov(X_1, X_2)) = sqrt(s_1^2 + s_2^2 - 2*r_12*s_1*s_2)")
    lines.append("  4. Difference-to-error ratio (SNR): SNR_naive = Diff / SE_naive;  SNR_corr = Diff / SE_corr")
    lines.append("  5. Rank-swap probability: P_swap = Phi(-SNR) = 0.5 * erfc(SNR / sqrt(2))")
    lines.append("  6. Gain factor:          Gain = SE_naive / SE_corr = SNR_corr / SNR_naive")
    lines.append("")

    # --- 1. Table for PC ---
    lines.append("=" * len(header_cols))
    lines.append("1. PROJECTION CORRELATION (PC) - TOP-1 vs TOP-2 LAYER DIFFERENCE BY EPOCH:")
    lines.append("=" * len(header_cols))
    lines.append(header_cols)
    lines.append(divider)
    for ep in epochs:
        st = diff_data["pc"][str(ep)]
        top1_str = f"{st['top1_layer']} ({st['top1_num']})"
        top2_str = f"{st['top2_layer']} ({st['top2_num']})"
        p_n = st.get("p_swap_naive", _swap_prob_from_snr(st["snr_naive"], st["diff"], st["se_naive"]))
        p_c = st.get("p_swap_corr", _swap_prob_from_snr(st["snr_corr"], st["diff"], st["se_corr"]))
        lines.append(
            f"{ep:>4} | {top1_str:>16} | {st['top1_val']:>10.4f} | "
            f"{top2_str:>16} | {st['top2_val']:>10.4f} | "
            f"{st['diff']:>8.4f} | {st['se_naive']:>9.4f} | {st['se_corr']:>9.4f} | {st['r12']:>7.4f} | "
            f"{st['snr_naive']:>10.2f} | {st['snr_corr']:>9.2f} | {p_n:>9.4f} | {p_c:>9.4f} | {st['gain_factor']:>5.1f}x"
        )
    lines.append("")

    # --- 2. Table for IPC ---
    lines.append("=" * len(header_cols))
    lines.append("2. INVERSE PROJECTION CORRELATION (IPC) - TOP-1 vs TOP-2 LAYER DIFFERENCE BY EPOCH:")
    lines.append("=" * len(header_cols))
    lines.append(header_cols)
    lines.append(divider)
    for ep in epochs:
        st = diff_data["ipc"][str(ep)]
        top1_str = f"{st['top1_layer']} ({st['top1_num']})"
        top2_str = f"{st['top2_layer']} ({st['top2_num']})"
        p_n = st.get("p_swap_naive", _swap_prob_from_snr(st["snr_naive"], st["diff"], st["se_naive"]))
        p_c = st.get("p_swap_corr", _swap_prob_from_snr(st["snr_corr"], st["diff"], st["se_corr"]))
        lines.append(
            f"{ep:>4} | {top1_str:>16} | {st['top1_val']:>10.4f} | "
            f"{top2_str:>16} | {st['top2_val']:>10.4f} | "
            f"{st['diff']:>8.4f} | {st['se_naive']:>9.4f} | {st['se_corr']:>9.4f} | {st['r12']:>7.4f} | "
            f"{st['snr_naive']:>10.2f} | {st['snr_corr']:>9.2f} | {p_n:>9.4f} | {p_c:>9.4f} | {st['gain_factor']:>5.1f}x"
        )
    lines.append("")

    return "\n".join(lines)


def save_top1_top2_difference_report(
    diff_data: Dict[str, Any],
    log_dir: str,
    basename: str = "top1_top2_diff_report",
) -> Dict[str, str]:
    """Saves the Top-1 vs Top-2 report to log_dir (.txt, .json, and .csv for PC and IPC)."""
    os.makedirs(log_dir, exist_ok=True)
    txt_path = os.path.join(log_dir, f"{basename}.txt")
    json_path = os.path.join(log_dir, f"{basename}.json")
    pc_csv_path = os.path.join(log_dir, "top1_top2_diff_pc.csv")
    ipc_csv_path = os.path.join(log_dir, "top1_top2_diff_ipc.csv")

    text = format_top1_top2_difference_report(diff_data)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)
        f.write("\n")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(diff_data, f, indent=2, ensure_ascii=False, default=str)

    epochs = diff_data["epochs"]
    fieldnames = [
        "epoch",
        "top1_layer",
        "top1_num",
        "top1_val",
        "top2_layer",
        "top2_num",
        "top2_val",
        "diff",
        "se_top1",
        "se_top2",
        "cov12",
        "r12",
        "se_naive",
        "se_corr",
        "snr_naive",
        "snr_corr",
        "p_swap_naive",
        "p_swap_corr",
        "gain_factor",
    ]

    with open(pc_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ep in epochs:
            st = diff_data["pc"][str(ep)]
            row = {k: st.get(k) for k in fieldnames}
            writer.writerow(row)

    with open(ipc_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ep in epochs:
            st = diff_data["ipc"][str(ep)]
            row = {k: st.get(k) for k in fieldnames}
            writer.writerow(row)

    return {
        "txt_path": txt_path,
        "json_path": json_path,
        "pc_csv_path": pc_csv_path,
        "ipc_csv_path": ipc_csv_path,
        "text": text,
    }


def compute_and_save_top1_top2_difference(
    log_dir: str,
    csv_path: Optional[str] = None,
    ddof: int = 0,
    basename: str = "top1_top2_diff_report",
) -> Dict[str, Any]:
    """Entry point: computes the Top-1 vs Top-2 layer difference, errors (naive and correlation-aware),
    SNR, formats, prints and saves the report."""
    if csv_path is None:
        csv_path = os.path.join(log_dir, "pc_ipc_layer_profiles.csv")

    diff_data = compute_top1_top2_difference(csv_path=csv_path, ddof=ddof)
    paths = save_top1_top2_difference_report(diff_data, log_dir=log_dir, basename=basename)

    print(paths["text"])
    print(f"\nTop-1 vs Top-2 report saved: {paths['txt_path']}")
    print(f"Top-1 vs Top-2 report (JSON):   {paths['json_path']}")
    print(f"PC difference table (CSV):                {paths['pc_csv_path']}")
    print(f"IPC difference table (CSV):               {paths['ipc_csv_path']}")

    return {"diff_data": diff_data, "paths": paths, "text": paths["text"]}
