#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np

# -----------------------
# Core math
# -----------------------

def logn(x: float, mu: float, s: float) -> float:
    return -0.5 * math.log(2.0 * math.pi) - math.log(s) - 0.5 * ((x - mu) / s) ** 2

def llr_gaussians(x: float, mu0: float, s0: float, mu1: float, s1: float) -> float:
    return logn(x, mu1, s1) - logn(x, mu0, s0)

def logistic_from_logit(z: float) -> float:
    if not np.isfinite(z):
        return float("nan")
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    else:
        ez = math.exp(z)
        return ez / (1.0 + ez)

def posterior_two_gaussians(x: float, mu0: float, s0: float, mu1: float, s1: float,
                            p0: Optional[float], p1: Optional[float]) -> float:
    vals = [x, mu0, s0, mu1, s1]
    if not all(np.isfinite(v) for v in vals) or s0 <= 0 or s1 <= 0:
        return float("nan")
    if p0 is None or p1 is None or not np.isfinite(p0) or not np.isfinite(p1) or p0 <= 0 or p1 <= 0:
        p0 = 0.5
        p1 = 0.5
    lp1 = math.log(p1) + logn(x, mu1, s1)
    lp0 = math.log(p0) + logn(x, mu0, s0)
    m = max(lp0, lp1)
    num = math.exp(lp1 - m)
    den = math.exp(lp0 - m) + math.exp(lp1 - m)
    return num / den

# -----------------------
# Transforms and JSON extraction
# -----------------------

def apply_transform_scalar(x: float, mode: str) -> float:
    if mode == "ln1p":
        return float(np.log1p(x)) if (np.isfinite(x) and x > -1.0) else float("nan")
    elif mode == "ln1p_ln1p":
        domain_threshold = float(np.exp(-1.0) - 1.0)
        return float(np.log1p(np.log1p(x))) if (np.isfinite(x) and x > domain_threshold) else float("nan")
    else:
        raise ValueError(f"Unknown transform: {mode}. Use 'ln1p' or 'ln1p_ln1p'.")

def extract_global(thr_json: Dict[str, Any]) -> Tuple[str, Optional[float], Dict[str, Optional[float]]]:
    transform = thr_json.get("transform")
    if transform not in ("ln1p", "ln1p_ln1p"):
        raise ValueError("Transform in JSON must be 'ln1p' or 'ln1p_ln1p'.")
    g = thr_json.get("gaussian", {}) or {}
    T = g.get("global_thr", None)
    params = g.get("global_params", {}) or {}
    mu0 = params.get("mu0"); s0 = params.get("s0")
    mu1 = params.get("mu1"); s1 = params.get("s1")
    p0  = params.get("p0");  p1 = params.get("p1")
    return transform, T, {"mu0": mu0, "s0": s0, "mu1": mu1, "s1": s1, "p0": p0, "p1": p1}

def extract_local(thr_json: Dict[str, Any], position: Optional[str]) -> Tuple[str, Optional[float], Dict[str, Optional[float]]]:
    transform = thr_json.get("transform")
    if transform not in ("ln1p", "ln1p_ln1p"):
        raise ValueError("Transform in JSON must be 'ln1p' or 'ln1p_ln1p'.")
    g = thr_json.get("gaussian", {}) or {}
    T_local = None
    params = {}
    if position is not None:
        positions = thr_json.get("positions", []) or []
        if position in positions:
            idx = positions.index(position)
            local_thrs = g.get("local_thrs", [])
            if idx < len(local_thrs):
                T_candidate = local_thrs[idx]
                if T_candidate is not None and np.isfinite(T_candidate):
                    T_local = T_candidate
            local_params_list = g.get("local_params", [])
            if idx < len(local_params_list) and local_params_list[idx]:
                params = local_params_list[idx]
    mu0 = params.get("mu0"); s0 = params.get("s0")
    mu1 = params.get("mu1"); s1 = params.get("s1")
    p0  = params.get("p0");  p1 = params.get("p1")
    return transform, T_local, {"mu0": mu0, "s0": s0, "mu1": mu1, "s1": s1, "p0": p0, "p1": p1}

def valid_params(p: Dict[str, Optional[float]]) -> bool:
    return (p.get("mu0") is not None and p.get("mu1") is not None and
            p.get("s0") is not None and p.get("s1") is not None and
            np.isfinite(p["mu0"]) and np.isfinite(p["mu1"]) and
            np.isfinite(p["s0"]) and np.isfinite(p["s1"]) and
            p["s0"] > 0 and p["s1"] > 0)

# -----------------------
# Combination logic
# -----------------------

def combine_llrs(llrs, weights, prior_edited: float) -> Tuple[float, float]:
    if not (0 < prior_edited < 1):
        return float("nan"), float("nan")
    if any(not np.isfinite(L) for L in llrs):
        return float("nan"), float("nan")
    log_prior_odds = math.log(prior_edited) - math.log(1 - prior_edited)
    logit_post = log_prior_odds + sum(w * L for w, L in zip(weights, llrs))
    return logit_post, logistic_from_logit(logit_post)

def decision_from_prob(p: float, prob_threshold: float, gray_width: float) -> str:
    if not np.isfinite(p):
        return "undetermined"
    lower = prob_threshold - gray_width
    upper = prob_threshold + gray_width
    if p < lower:
        return "unedited"
    elif p > upper:
        return "edited"
    else:
        return "ambiguous"

# -----------------------
# Main compute for one run
# -----------------------

def compute_all(
    thr_json_1: Dict[str, Any], x1_raw: float, position1: Optional[str],
    thr_json_2: Dict[str, Any], x2_raw: float, position2: Optional[str],
    prior_edited: float, w1: float, w2: float, prefer_local: bool,
    prob_threshold: float, gray_width: float
) -> Dict[str, Any]:

    # Extract global and local for both experiments
    tr1_g, T1_g, p1_g = extract_global(thr_json_1)
    tr2_g, T2_g, p2_g = extract_global(thr_json_2)
    tr1_l, T1_l, p1_l = extract_local(thr_json_1, position1)
    tr2_l, T2_l, p2_l = extract_local(thr_json_2, position2)

    # Ensure transforms are present and consistent for transforming x
    if tr1_l is None:
        tr1_l = tr1_g
    if tr2_l is None:
        tr2_l = tr2_g
    tr1 = tr1_l or tr1_g
    tr2 = tr2_l or tr2_g
    if tr1 is None or tr2 is None:
        raise ValueError("Missing transform in one of the JSON files.")

    # Transform x values
    x1_t = apply_transform_scalar(x1_raw, tr1)
    x2_t = apply_transform_scalar(x2_raw, tr2)

    # Per-experiment posteriors and LLRs under local and global params
    post1_local = posterior_two_gaussians(x1_t, p1_l["mu0"], p1_l["s0"], p1_l["mu1"], p1_l["s1"], p1_l["p0"], p1_l["p1"]) if valid_params(p1_l) else float("nan")
    post1_global = posterior_two_gaussians(x1_t, p1_g["mu0"], p1_g["s0"], p1_g["mu1"], p1_g["s1"], p1_g["p0"], p1_g["p1"]) if valid_params(p1_g) else float("nan")
    post2_local = posterior_two_gaussians(x2_t, p2_l["mu0"], p2_l["s0"], p2_l["mu1"], p2_l["s1"], p2_l["p0"], p2_l["p1"]) if valid_params(p2_l) else float("nan")
    post2_global = posterior_two_gaussians(x2_t, p2_g["mu0"], p2_g["s0"], p2_g["mu1"], p2_g["s1"], p2_g["p0"], p2_g["p1"]) if valid_params(p2_g) else float("nan")

    L1_local = llr_gaussians(x1_t, p1_l["mu0"], p1_l["s0"], p1_l["mu1"], p1_l["s1"]) if valid_params(p1_l) and np.isfinite(x1_t) else float("nan")
    L1_global = llr_gaussians(x1_t, p1_g["mu0"], p1_g["s0"], p1_g["mu1"], p1_g["s1"]) if valid_params(p1_g) and np.isfinite(x1_t) else float("nan")
    L2_local = llr_gaussians(x2_t, p2_l["mu0"], p2_l["s0"], p2_l["mu1"], p2_l["s1"]) if valid_params(p2_l) and np.isfinite(x2_t) else float("nan")
    L2_global = llr_gaussians(x2_t, p2_g["mu0"], p2_g["s0"], p2_g["mu1"], p2_g["s1"]) if valid_params(p2_g) and np.isfinite(x2_t) else float("nan")

    # Threshold calls
    exp1_local_thr_call = None
    exp1_global_thr_call = None
    exp2_local_thr_call = None
    exp2_global_thr_call = None
    if T1_l is not None and np.isfinite(T1_l) and np.isfinite(x1_t):
        exp1_local_thr_call = "edited" if x1_t > T1_l else "unedited"
    if T1_g is not None and np.isfinite(T1_g) and np.isfinite(x1_t):
        exp1_global_thr_call = "edited" if x1_t > T1_g else "unedited"
    if T2_l is not None and np.isfinite(T2_l) and np.isfinite(x2_t):
        exp2_local_thr_call = "edited" if x2_t > T2_l else "unedited"
    if T2_g is not None and np.isfinite(T2_g) and np.isfinite(x2_t):
        exp2_global_thr_call = "edited" if x2_t > T2_g else "unedited"

    # Combined posteriors
    # Preferred (local) combination if local params present, else fall back to global
    if prefer_local and np.isfinite(L1_local) and np.isfinite(L2_local):
        logit_local, p_comb_local = combine_llrs([L1_local, L2_local], [w1, w2], prior_edited)
    else:
        logit_local, p_comb_local = float("nan"), float("nan")

    logit_global, p_comb_global = (combine_llrs([L1_global, L2_global], [w1, w2], prior_edited)
                                   if np.isfinite(L1_global) and np.isfinite(L2_global) else (float("nan"), float("nan")))

    dec_local = decision_from_prob(p_comb_local, prob_threshold, gray_width)
    dec_global = decision_from_prob(p_comb_global, prob_threshold, gray_width)

    # Which experiment stronger evidence (local; fallback to global if needed)
    which_evidence = "undetermined"
    if np.isfinite(L1_local) and np.isfinite(L2_local):
        s1 = abs(w1 * L1_local); s2 = abs(w2 * L2_local)
        which_evidence = "experiment_1" if s1 > s2 else ("experiment_2" if s2 > s1 else "tie")
    elif np.isfinite(L1_global) and np.isfinite(L2_global):
        s1 = abs(w1 * L1_global); s2 = abs(w2 * L2_global)
        which_evidence = "experiment_1" if s1 > s2 else ("experiment_2" if s2 > s1 else "tie")

    # Assemble results (both for JSON and CSV flattening)
    res = {
        "position1": position1,
        "position2": position2,
        "x1_raw": x1_raw, "x2_raw": x2_raw,
        "transform1": tr1, "transform2": tr2,
        "x1_transformed": x1_t, "x2_transformed": x2_t,
        "exp1_local_thr": T1_l, "exp1_global_thr": T1_g,
        "exp2_local_thr": T2_l, "exp2_global_thr": T2_g,
        "exp1_post_local": post1_local, "exp1_post_global": post1_global,
        "exp2_post_local": post2_local, "exp2_post_global": post2_global,
        "exp1_LLR_local": L1_local, "exp1_LLR_global": L1_global,
        "exp2_LLR_local": L2_local, "exp2_LLR_global": L2_global,
        "exp1_local_thr_call": exp1_local_thr_call,
        "exp1_global_thr_call": exp1_global_thr_call,
        "exp2_local_thr_call": exp2_local_thr_call,
        "exp2_global_thr_call": exp2_global_thr_call,
        "prior_edited": prior_edited, "w1": w1, "w2": w2,
        "combined_logit_local": logit_local, "combined_p_local": p_comb_local, "decision_local": dec_local,
        "combined_logit_global": logit_global, "combined_p_global": p_comb_global, "decision_global": dec_global,
        "which_experiment_contributed_stronger_evidence": which_evidence,
    }
    return res

# -----------------------
# CSV writing
# -----------------------

CSV_COLUMNS = [
    "position1", "position2",
    "x1_raw", "x2_raw",
    "transform1", "transform2",
    "x1_transformed", "x2_transformed",
    "exp1_local_thr", "exp1_global_thr",
    "exp2_local_thr", "exp2_global_thr",
    "exp1_post_local", "exp1_post_global",
    "exp2_post_local", "exp2_post_global",
    "exp1_LLR_local", "exp1_LLR_global",
    "exp2_LLR_local", "exp2_LLR_global",
    "exp1_local_thr_call", "exp1_global_thr_call",
    "exp2_local_thr_call", "exp2_global_thr_call",
    "prior_edited", "w1", "w2",
    "combined_logit_local", "combined_p_local", "decision_local",
    "combined_logit_global", "combined_p_global", "decision_global",
    "which_experiment_contributed_stronger_evidence"
]

def write_csv_row(path: str, row: Dict[str, Any], append: bool) -> None:
    file_exists = os.path.isfile(path)
    mode = "a" if (append and file_exists) else "w"
    with open(path, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if mode == "w":
            writer.writeheader()
        # Ensure all fields exist
        safe_row = {k: row.get(k, "") for k in CSV_COLUMNS}
        writer.writerow(safe_row)

# -----------------------
# CLI
# -----------------------

def main():
    parser = argparse.ArgumentParser(
        description="Combine two independent experiments' evidence (Gaussian) using local/global params, compare global thresholds, and write CSV."
    )
    parser.add_argument("--json1", required=True, help="Thresholds/params JSON for experiment 1")
    parser.add_argument("--json2", required=True, help="Thresholds/params JSON for experiment 2")
    parser.add_argument("--x1", type=float, required=True, help="Datapoint (rate) for experiment 1 in ORIGINAL units")
    parser.add_argument("--x2", type=float, required=True, help="Datapoint (rate) for experiment 2 in ORIGINAL units")

    # Positions: shared or separate
    parser.add_argument("--position", default=None, help="Shared position label for both experiments")
    parser.add_argument("--position1", default=None, help="Position label for experiment 1 (overrides --position)")
    parser.add_argument("--position2", default=None, help="Position label for experiment 2 (overrides --position)")

    # Priors/weights and decision
    parser.add_argument("--prior_edited", type=float, default=0.5, help="Shared prior probability of being edited (default 0.5)")
    parser.add_argument("--w1", type=float, default=1.0, help="Weight for experiment 1 LLR (default 1.0)")
    parser.add_argument("--w2", type=float, default=1.0, help="Weight for experiment 2 LLR (default 1.0)")
    parser.add_argument("--prob_threshold", type=float, default=0.5, help="Decision threshold on combined posterior (default 0.5)")
    parser.add_argument("--gray_width", type=float, default=0.1, help="Gray zone half-width around threshold (default 0.1)")
    parser.add_argument("--global_only", action="store_true", help="Ignore local params; use global-only for combining")
    parser.add_argument("--csv_out", required=True, help="Path to output CSV file")
    parser.add_argument("--append", action="store_true", help="Append to CSV if exists; otherwise overwrite")
    parser.add_argument("--pretty", action="store_true", help="Also print pretty JSON of the run to stdout")

    args = parser.parse_args()

    # Resolve positions
    pos1 = args.position1 if args.position1 is not None else args.position
    pos2 = args.position2 if args.position2 is not None else args.position

    # Load JSONs
    try:
        with open(args.json1, "r") as f:
            thr_json_1 = json.load(f)
        with open(args.json2, "r") as f:
            thr_json_2 = json.load(f)
    except Exception as e:
        print(f"[ERROR] Failed to load JSONs: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        res = compute_all(
            thr_json_1=thr_json_1, x1_raw=args.x1, position1=pos1,
            thr_json_2=thr_json_2, x2_raw=args.x2, position2=pos2,
            prior_edited=args.prior_edited, w1=args.w1, w2=args.w2,
            prefer_local=(not args.global_only),
            prob_threshold=args.prob_threshold, gray_width=args.gray_width
        )
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(2)

    # Write CSV
    try:
        write_csv_row(args.csv_out, res, append=args.append)
    except Exception as e:
        print(f"[ERROR] Failed to write CSV: {e}", file=sys.stderr)
        sys.exit(3)

    # Optional pretty JSON print
    if args.pretty:
        print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
