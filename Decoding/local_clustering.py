#!/usr/bin/env python3
import numpy as np
import pandas as pd
import json
import argparse

from typing import Dict, Any

from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans, DBSCAN, OPTICS, MeanShift, estimate_bandwidth
from sklearn.preprocessing import StandardScaler

# Optional: HDBSCAN
try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
except Exception:
    HDBSCAN_AVAILABLE = False

# -----------------------
# Transforms and mapping
# -----------------------

def logit_transform(x_pct: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    x = np.clip(x_pct / 100.0, 0.0, 1.0)
    x = (x + eps) / (1 - x + eps)
    return np.log(x)

def ln1p_transform(x_pct: np.ndarray) -> np.ndarray:
    return np.log1p(x_pct)

def ln1p_ln1p_transform(x_pct: np.ndarray) -> np.ndarray:
    x = np.maximum(x_pct, 0.0)
    return np.log1p(np.log1p(x))

def apply_transform(values: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return values.copy()
    elif mode == "logit":
        return logit_transform(values)
    elif mode == "ln1p":
        return ln1p_transform(values)
    elif mode in ("ln1p_ln1p", "ln1p2"):
        return ln1p_ln1p_transform(values)
    else:
        raise ValueError(f"Unknown transform: {mode}")

def map_clusters_to_binary(labels: np.ndarray, values_for_mean: np.ndarray) -> np.ndarray:
    unique = np.unique(labels)
    non_noise = [u for u in unique if u != -1]
    if len(non_noise) <= 1:
        median_val = np.median(values_for_mean)
        return (values_for_mean >= median_val).astype(int)

    cluster_means = {c: values_for_mean[labels == c].mean()
                     for c in non_noise if np.any(labels == c)}
    if not cluster_means:
        return np.zeros_like(values_for_mean, dtype=int)

    edited_cluster = max(cluster_means, key=cluster_means.get)
    unedited_cluster = min(cluster_means, key=cluster_means.get)

    bin_labels = np.zeros_like(labels, dtype=int)
    for i, lab in enumerate(labels):
        if lab == edited_cluster:
            bin_labels[i] = 1
        elif lab == -1:
            de = abs(values_for_mean[i] - cluster_means[edited_cluster])
            du = abs(values_for_mean[i] - cluster_means[unedited_cluster])
            bin_labels[i] = 1 if de < du else 0
        else:
            de = abs(values_for_mean[i] - cluster_means[edited_cluster])
            du = abs(values_for_mean[i] - cluster_means[unedited_cluster])
            bin_labels[i] = 1 if de < du else 0
    return bin_labels

# -----------------------
# Adaptive parameter rules (no labels needed)
# -----------------------

def gmm_params_from_data(values: np.ndarray, random_state: int = 42) -> Dict[str, Any]:
    best_bic = np.inf
    best_cov = 'full'
    X = values.reshape(-1, 1)
    for cov in ['full', 'diag']:
        gm = GaussianMixture(n_components=2, covariance_type=cov, reg_covar=1e-6, random_state=random_state)
        gm.fit(X)
        bic = gm.bic(X)
        if bic < best_bic:
            best_bic = bic
            best_cov = cov
    return {"n_components": 2, "covariance_type": best_cov, "reg_covar": 1e-6, "random_state": random_state}

def kmeans_params_fixed(random_state: int = 42) -> Dict[str, Any]:
    return {"n_clusters": 2, "init": "k-means++", "n_init": 20, "random_state": random_state}

def dbscan_params_from_data(values: np.ndarray) -> Dict[str, Any]:
    n = len(values)
    vals = values.reshape(-1, 1)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(vals)
    if n < 10:
        return {"eps": 0.3, "min_samples": 3, "metric": "euclidean"}
    from sklearn.neighbors import NearestNeighbors
    k = min(5, max(2, n // 10))
    nn = NearestNeighbors(n_neighbors=k).fit(Xs)
    distances, _ = nn.kneighbors(Xs)
    kth = distances[:, -1]
    eps = np.percentile(kth, 90)
    min_samples = max(3, int(np.log1p(n)))
    return {"eps": float(eps), "min_samples": int(min_samples), "metric": "euclidean"}

def optics_params_from_data(values: np.ndarray) -> Dict[str, Any]:
    n = len(values)
    min_samples = max(5, int(np.sqrt(n)))
    min_cluster_size = max(2, int(0.03 * n))
    xi = 0.1
    return {"min_samples": int(min_samples), "xi": float(xi), "min_cluster_size": int(min_cluster_size), "metric": "euclidean"}

def hdbscan_params_from_data(values: np.ndarray) -> Dict[str, Any]:
    n = len(values)
    min_cluster_size = max(5, int(0.03 * n))
    min_samples = max(3, int(np.sqrt(n)))
    return {"min_cluster_size": int(min_cluster_size), "min_samples": int(min_samples), "metric": "euclidean", "cluster_selection_epsilon": 0.0}

def meanshift_params_from_data(values: np.ndarray) -> Dict[str, Any]:
    vals = values.reshape(-1, 1)
    try:
        bw = estimate_bandwidth(vals, quantile=0.2, n_samples=min(len(values), 500))
        if bw and bw > 0:
            return {"bandwidth": float(bw), "bin_seeding": True}
        else:
            return {"bandwidth": 0.1, "bin_seeding": True}
    except Exception:
        return {"bandwidth": 0.1, "bin_seeding": True}

# -----------------------
# Run chosen algorithm on a single position
# -----------------------

def run_single_algo_on_position(values_pct: np.ndarray, algo: str, transform: str, random_state: int = 42):
    v = apply_transform(values_pct, transform)
    X = v.reshape(-1, 1)

    algo = algo.strip()
    if algo == "GMM":
        params = gmm_params_from_data(v, random_state=random_state)
        model = GaussianMixture(**params).fit(X)
        raw_labels = model.predict(X)

    elif algo == "KMeans":
        params = kmeans_params_fixed(random_state=random_state)
        model = KMeans(**params).fit(X)
        raw_labels = model.labels_

    elif algo == "DBSCAN":
        params = dbscan_params_from_data(v)
        model = DBSCAN(**params).fit(X)
        raw_labels = model.labels_

    elif algo == "OPTICS":
        params = optics_params_from_data(v)
        model = OPTICS(**params).fit(X)
        raw_labels = model.labels_

    elif algo == "HDBSCAN":
        if not HDBSCAN_AVAILABLE:
            raise RuntimeError("HDBSCAN not installed; install with 'pip install hdbscan' or choose another algorithm.")
        params = hdbscan_params_from_data(v)
        model = hdbscan.HDBSCAN(**params).fit(X)
        raw_labels = model.labels_

    elif algo == "MeanShift":
        params = meanshift_params_from_data(v)
        model = MeanShift(**params).fit(X)
        raw_labels = model.labels_

    else:
        raise ValueError(f"Unknown algorithm: {algo}")

    bin_labels = map_clusters_to_binary(raw_labels, v)
    return {"params": params, "raw_labels": raw_labels, "labels": bin_labels}

# -----------------------
# CLI
# -----------------------

def main():
    parser = argparse.ArgumentParser(description="Inference: apply a single chosen clustering algorithm to all positions")
    parser.add_argument("--rates", required=True, help="CSV of editing rates (samples x positions, %)")
    parser.add_argument("--algorithm", required=True, choices=["GMM", "KMeans", "DBSCAN", "OPTICS", "HDBSCAN", "MeanShift"],
                        help="Clustering algorithm to use for all positions")
    parser.add_argument("--transform", default="none", choices=["none", "logit", "ln1p", "ln1p_ln1p"],
                        help="Transform to apply to rates before clustering")
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--out_predictions", required=True, help="Path to write predictions.csv")
    parser.add_argument("--out_raw", required=True, help="Path to write raw_labels.csv")
    parser.add_argument("--out_params", required=True, help="Path to write params.json")
    args = parser.parse_args()

    # Read rates
    rates_df = pd.read_csv(args.rates, index_col=0)

    predictions = pd.DataFrame(index=rates_df.index)
    raw_labels = pd.DataFrame(index=rates_df.index)
    params_used: Dict[str, Any] = {}

    for pos in rates_df.columns:
        col_values = rates_df[pos].to_numpy()
        # Drop NaNs in this position to avoid failures
        mask = np.isfinite(col_values)
        col_values_valid = col_values[mask]
        # If nothing valid, fill with zeros and continue
        if col_values_valid.size == 0:
            predictions[pos] = np.zeros_like(col_values, dtype=int)
            raw_labels[pos] = -1 * np.ones_like(col_values, dtype=int)
            params_used[pos] = {"algorithm": args.algorithm, "params": None, "note": "all NaN in input"}
            continue

        out = run_single_algo_on_position(col_values_valid, args.algorithm, args.transform, args.random_state)
        # Reinsert into full-length arrays
        bin_full = np.zeros_like(col_values, dtype=int)
        raw_full = -1 * np.ones_like(col_values, dtype=int)
        bin_full[mask] = out["labels"]
        raw_full[mask] = out["raw_labels"]

        predictions[pos] = bin_full
        raw_labels[pos] = raw_full
        params_used[pos] = {"algorithm": args.algorithm, "params": out["params"]}

    predictions.to_csv(args.out_predictions)
    raw_labels.to_csv(args.out_raw)
    with open(args.out_params, "w") as f:
        json.dump(params_used, f, indent=2)
    print(f"Wrote: {args.out_predictions}, {args.out_raw}, {args.out_params}")

if __name__ == "__main__":
    main()
