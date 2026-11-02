#!/usr/bin/env python3
import argparse
import json
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import pandas as pd

# -----------------------
# Transforms
# -----------------------

def logit_transform(x_pct: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    x = np.clip(x_pct / 100.0, 0.0, 1.0)
    x = (x + eps) / (1 - x + eps)
    return np.log(x)

def ln1p_transform(x_pct: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(x_pct, 0.0))

def ln1p_ln1p_transform(x_pct: np.ndarray) -> np.ndarray:
    return np.log1p(np.log1p(np.maximum(x_pct, 0.0)))

def ln1p3_transform(x_pct: np.ndarray) -> np.ndarray:
    return np.log1p(np.log1p(np.log1p(np.maximum(x_pct, 0.0))))

def apply_transform(X: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return X.copy()
    elif mode == "logit":
        return logit_transform(X)
    elif mode == "ln1p":
        return ln1p_transform(X)
    elif mode == "ln1p_ln1p":
        return ln1p_ln1p_transform(X)
    elif mode == "ln1p3":
        return ln1p3_transform(X)
    else:
        raise ValueError(f"Unknown transform: {mode}")

# -----------------------
# Gaussian thresholds and params
# -----------------------

EPS_SIGMA = 1e-8

def _gaussian_intersection(mu0: float, s0: float, mu1: float, s1: float) -> float:
    # Solve f0(x) = f1(x) for two Gaussians N(mu0, s0^2) and N(mu1, s1^2)
    if mu0 > mu1:
        mu0, s0, mu1, s1 = mu1, s1, mu0, s0
    s0 = max(float(s0), EPS_SIGMA)
    s1 = max(float(s1), EPS_SIGMA)
    if np.isclose(s0, s1, atol=EPS_SIGMA):
        return (mu0 + mu1) / 2.0
    s0sq, s1sq = s0**2, s1**2
    a = 1.0/(2*s0sq) - 1.0/(2*s1sq)
    b = mu1/s1sq - mu0/s0sq
    c = (mu0**2)/(2*s0sq) - (mu1**2)/(2*s1sq) + np.log(s0/s1)
    disc = b**2 - 4*a*c
    if disc < 0 or np.isclose(a, 0.0):
        return (mu0 + mu1) / 2.0
    sqrt_disc = np.sqrt(disc)
    r1 = (-b + sqrt_disc) / (2*a)
    r2 = (-b - sqrt_disc) / (2*a)
    between = [r for r in (r1, r2) if mu0 <= r <= mu1]
    if len(between) == 1:
        return float(between[0])
    mid = (mu0 + mu1) / 2.0
    candidates = between if len(between) == 2 else [r1, r2]
    return float(min(candidates, key=lambda r: abs(r - mid)))

def _safe_mean_std(vals: np.ndarray) -> Tuple[float, float]:
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan, np.nan
    return float(vals.mean()), float(vals.std(ddof=0))

def _class_priors(y: np.ndarray) -> Tuple[float, float]:
    y = y[np.isfinite(y)]
    if y.size == 0:
        return 0.5, 0.5
    p1 = np.mean(y == 1)
    p0 = 1.0 - p1
    eps = 1e-6
    return max(p0, eps), max(p1, eps)

def gaussian_threshold_train(X: np.ndarray, y: np.ndarray, mode: str):
    """
    Compute threshold(s) where the two class-conditional Gaussian PDFs intersect.
    mode:
      - 'global': one threshold using all positions
      - 'local' : per-position thresholds
    Returns:
      - global: (threshold: float, params: dict)
      - local : (thresholds: List[Optional[float]], params_list: List[dict])
    """
    def compute_params(xf, yf):
        v0 = xf[yf == 0]; v1 = xf[yf == 1]
        mu0, s0 = _safe_mean_std(v0); mu1, s1 = _safe_mean_std(v1)
        p0, p1 = _class_priors(yf)  # stored for reference; not used in threshold equation
        return mu0, s0, mu1, s1, p0, p1

    if mode == "global":
        xf = X.reshape(-1); yf = y.reshape(-1)
        m = np.isfinite(xf) & np.isfinite(yf)
        xf, yf = xf[m], yf[m].astype(int)
        mu0, s0, mu1, s1, p0, p1 = compute_params(xf, yf)
        t = np.nan if (not np.isfinite(mu0) or not np.isfinite(mu1)) else _gaussian_intersection(mu0, s0, mu1, s1)
        params = {"mu0": mu0, "s0": s0, "mu1": mu1, "s1": s1, "p0": p0, "p1": p1}
        return t, params

    elif mode == "local":
        P = X.shape[1]
        ts: List[Optional[float]] = []
        params_list: List[Dict[str, Any]] = []
        for i in range(P):
            xi = X[:, i]; yi = y[:, i]
            m = np.isfinite(xi) & np.isfinite(yi)
            xi, yi = xi[m], yi[m].astype(int)
            v0 = xi[yi == 0]; v1 = xi[yi == 1]
            mu0, s0 = _safe_mean_std(v0); mu1, s1 = _safe_mean_std(v1)
            p0, p1 = _class_priors(yi)
            t = np.nan if (not np.isfinite(mu0) or not np.isfinite(mu1)) else _gaussian_intersection(mu0, s0, mu1, s1)
            ts.append(float(t) if np.isfinite(t) else None)
            params_list.append({"mu0": mu0, "s0": s0, "mu1": mu1, "s1": s1, "p0": p0, "p1": p1})
        return ts, params_list
    else:
        raise ValueError("mode must be 'global' or 'local'")

# -----------------------
# CLI
# -----------------------

def main():
    parser = argparse.ArgumentParser(description="Compute global and local Gaussian thresholds.")
    parser.add_argument("--rates", required=True, help="CSV of rates (samples x positions, %)")
    parser.add_argument("--true", required=True, help="CSV of true labels (samples x positions, 0/1)")
    parser.add_argument("--transform", default="none",
                        choices=["none", "logit", "ln1p", "ln1p_ln1p", "ln1p3"],
                        help="Optional transform applied to rates before fitting Gaussians")
    parser.add_argument("--out_json", required=True, help="Where to save thresholds JSON")
    args = parser.parse_args()

    rates_df = pd.read_csv(args.rates, index_col=0)
    true_df = pd.read_csv(args.true, index_col=0)

    # Align rows/columns
    common_rows = rates_df.index.intersection(true_df.index)
    common_cols = rates_df.columns.intersection(true_df.columns)
    rates_df = rates_df.loc[common_rows, common_cols]
    true_df = true_df.loc[common_rows, common_cols]

    X = rates_df.to_numpy().astype(float)
    y = true_df.to_numpy().astype(int)

    # Transform
    X_t = apply_transform(X, args.transform)

    # Gaussian thresholds and params
    g_glob_t, g_glob_params = gaussian_threshold_train(X_t, y, mode="global")
    g_loc_t, g_loc_params = gaussian_threshold_train(X_t, y, mode="local")

    out = {
        "transform": args.transform,
        "gaussian": {
            "global_thr": float(g_glob_t) if np.isfinite(g_glob_t) else None,
            "global_params": g_glob_params,
            "local_thrs": [None if (t is None or not np.isfinite(t)) else float(t) for t in g_loc_t],
            "local_params": g_loc_params
        },
        "positions": list(common_cols)
    }

    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote thresholds JSON: {args.out_json}")

if __name__ == "__main__":
    main()
