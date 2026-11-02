#!/usr/bin/env python3
"""
Standalone global clustering on new (unlabeled) datasets.

- Pools all positions and samples into a single 1D array, runs clustering once,
  maps clusters to binary labels (0/1) by comparing cluster means on the
  transformed values, then reshapes labels back to samples x positions.

- Lets you choose the clustering algorithm via --algorithm instead of reading
  any stored best configuration.

Dependencies:
- Python 3.9+
- pip install numpy pandas scikit-learn
- Optional: pip install hdbscan

Transforms:
- none          : no transform
- logit         : logit on fraction (x in [0,100] scaled to [0,1], with epsilon)
- ln1p          : ln(1 + x)
- ln1p_ln1p     : ln( ln(1 + x) + 1 )  [strictly this definition]

Outputs:
- predictions CSV (binary labels 0/1, shape samples x positions)
- raw labels CSV (cluster IDs from the chosen algorithm, same shape)
- params JSON with the algorithm and parameters used
"""

import argparse
import json
from typing import Any, Dict

import numpy as np
import pandas as pd

from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans, DBSCAN, OPTICS, MeanShift, estimate_bandwidth
from sklearn.preprocessing import StandardScaler

try:
    import hdbscan  # optional
    HDBSCAN_AVAILABLE = True
except Exception:
    HDBSCAN_AVAILABLE = False


# -----------------------
# Transforms
# -----------------------

def logit_transform(x_pct: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    # x in percent [0,100] -> fraction [0,1], apply stabilized logit
    x = np.clip(x_pct / 100.0, 0.0, 1.0)
    x = (x + eps) / (1 - x + eps)
    return np.log(x)

def ln1p_transform(x_pct: np.ndarray) -> np.ndarray:
    # ln(1 + x)
    return np.log1p(x_pct)

def ln1p_ln1p_transform(x_pct: np.ndarray) -> np.ndarray:
    # Strictly ln( ln(1 + x) + 1 )
    # Guard against tiny negatives: x is rates so ensure >= 0
    x = np.maximum(x_pct, 0.0)
    return np.log1p(np.log1p(x))

def apply_transform(values: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return values.copy()
    elif mode == "logit":
        return logit_transform(values)
    elif mode == "ln1p":
        return ln1p_transform(values)
    elif mode == "ln1p_ln1p":
        return ln1p_ln1p_transform(values)
    else:
        raise ValueError(f"Unknown transform: {mode}")


# -----------------------
# Mapping clusters -> binary labels
# -----------------------

def map_clusters_to_binary(labels: np.ndarray, values_for_mean: np.ndarray) -> np.ndarray:
    """
    Map multi-cluster labels to binary 0/1 by comparing cluster means
    on the transformed values. Noise labels (-1) are assigned based on
    nearest mean among the two extreme clusters (min vs max mean).
    """
    unique = np.unique(labels)
    non_noise = [u for u in unique if u != -1]

    # If <= 1 non-noise cluster, fallback to median split
    if len(non_noise) <= 1:
        median_val = np.median(values_for_mean)
        return (values_for_mean >= median_val).astype(int)

    cluster_means = {
        c: values_for_mean[labels == c].mean()
        for c in non_noise if np.any(labels == c)
    }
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
# Heuristic parameter selection for adaptive policy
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
# Global clustering runner
# -----------------------

def run_global_algorithm(rates_df: pd.DataFrame, algo: str, transform: str, random_state: int = 42) -> Dict[str, Any]:
    """
    Pool all values across positions into one vector, run clustering once,
    map to binary via cluster means, and reshape labels back.
    """
    values = rates_df.to_numpy().astype(float)
    flat = values.flatten(order="F")  # columns stacked to preserve mapping

    v = apply_transform(flat, transform)
    X = v.reshape(-1, 1)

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
            raise RuntimeError("HDBSCAN is not installed. Install with: pip install hdbscan")
        params = hdbscan_params_from_data(v)
        model = hdbscan.HDBSCAN(**params).fit(X)
        raw_labels = model.labels_

    elif algo == "MeanShift":
        params = meanshift_params_from_data(v)
        model = MeanShift(**params).fit(X)
        raw_labels = model.labels_

    else:
        raise ValueError(f"Unknown algorithm: {algo}")

    bin_flat = map_clusters_to_binary(raw_labels, v)

    bin_matrix = bin_flat.reshape(values.shape, order="F")
    raw_matrix = raw_labels.reshape(values.shape, order="F")

    bin_df = pd.DataFrame(bin_matrix, index=rates_df.index, columns=rates_df.columns)
    raw_df = pd.DataFrame(raw_matrix, index=rates_df.index, columns=rates_df.columns)

    return {"params": params, "labels_df": bin_df, "raw_labels_df": raw_df}


# -----------------------
# CLI
# -----------------------

def main():
    parser = argparse.ArgumentParser(description="Standalone global clustering on new unlabeled datasets")
    parser.add_argument("--rates", required=True, help="CSV of new editing rates (samples x positions, %)")
    parser.add_argument("--algorithm", required=True,
                        choices=["GMM", "KMeans", "DBSCAN", "OPTICS", "MeanShift"] + (["HDBSCAN"] if HDBSCAN_AVAILABLE else []),
                        help="Clustering algorithm to use")
    parser.add_argument("--transform", default="none", choices=["none", "logit", "ln1p", "ln1p_ln1p"],
                        help="Value transform before clustering")
    parser.add_argument("--random_state", type=int, default=42, help="Random state for stochastic algorithms")
    parser.add_argument("--out_predictions", required=True, help="Path to write predictions.csv (binary 0/1)")
    parser.add_argument("--out_raw", required=True, help="Path to write raw_labels.csv (cluster IDs)")
    parser.add_argument("--out_params", required=True, help="Path to write params.json (algorithm and params used)")
    args = parser.parse_args()

    rates_df = pd.read_csv(args.rates, index_col=0)

    out = run_global_algorithm(rates_df, args.algorithm, args.transform, random_state=args.random_state)

    out["labels_df"].to_csv(args.out_predictions)
    out["raw_labels_df"].to_csv(args.out_raw)
    with open(args.out_params, "w") as f:
        json.dump({"algorithm": args.algorithm, "transform": args.transform, "params": out["params"]}, f, indent=2)

    print(f"Wrote: {args.out_predictions}, {args.out_raw}, {args.out_params}")


if __name__ == "__main__":
    main()
