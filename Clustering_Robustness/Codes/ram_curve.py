#!/usr/bin/env python3
"""Decoding accuracy of the RAM samples versus the number of populations used
for clustering (Referee #1, comment 5: minimum populations for stable
clustering).

Design, per the author's specification:
  * local clustering per position with GMM, HDBSCAN and KMeans, consensus by
    majority vote per datapoint, using the reported local_clustering code
    unmodified;
  * phase 1 - RAM samples alone, n = 2..6;
  * phase 2 - all 6 RAM samples padded with n_ref randomly drawn reference
    populations, n_ref increasing;
  * accuracy is scored on the RAM datapoints only (the reference populations
    are padding and are never scored);
  * rates are float64 as given in the CSVs and are never rounded.

n = 1 is not simulated: two-component GMM and k=2 KMeans both require at least
two samples and raise.

Truth: pass --truth with 0/1 CSVs once available.  Without it the script falls
back to the calls obtained by co-clustering the RAM samples with the FULL
reference set - the configuration used for the published RAM analysis - and
labels every output PROXY.  Swapping in real truth does not change any code
path, only the matrix that predictions are scored against.
"""
import argparse, itertools, sys, os, warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from local_clustering import run_single_algo_on_position
from concord_io import load, load_truth

warnings.filterwarnings("ignore")

ALGOS = ("GMM", "HDBSCAN", "KMeans")
TRANSFORM = "ln1p_ln1p"          # the manuscript's "shifted double-log"
RAM_FILE = {"178": "Voyager178_RAM.csv", "179": "Voyager179_RAM.csv"}
# Measured programmed codes for the RAM samples. Used automatically when
# present; --truth overrides, and without either the PROXY is used.
TRUTH_FILE = {"178": "Voyager178_RAM_ground_truth.csv",
              "179": "Voyager179_RAM_ground_truth.csv"}
REFERENCES = {
    "voyager": {"178": "Voyager178.csv", "179": "Voyager179.csv"},
    "training": {"178": "rates_train_178exclStandards.csv",
                 "179": "179exlStandards.csv"},
}


def call_column(values: np.ndarray) -> dict:
    """Cluster one position. Returns {algo: labels} plus 'consensus'.

    NaNs are excluded from the fit and returned as -1 so they can be dropped
    from scoring rather than silently counted as '0'.
    """
    out, mask = {}, np.isfinite(values)
    for algo in ALGOS:
        full = np.full(len(values), -1, dtype=int)
        if mask.sum() >= 2:
            try:
                full[mask] = run_single_algo_on_position(
                    values[mask], algo, TRANSFORM)["labels"]
            except Exception:
                full[:] = -1
        out[algo] = full
    stack = np.stack([out[a] for a in ALGOS])
    ok = stack >= 0
    votes, n_ok = (stack * ok).sum(0), ok.sum(0)
    cons = np.where(n_ok == 0, -1, (votes * 2 > n_ok).astype(int))
    out["consensus"] = cons
    return out


def score(block: pd.DataFrame, truth: pd.DataFrame, n_scored: int) -> list[dict]:
    """Cluster every position of `block`; score its first `n_scored` rows.

    Returns one record per position (hit counts, not rates) so that the same
    run yields both the pooled curve and the per-position breakdown.
    """
    out = []
    for pos in block.columns:
        calls = call_column(block[pos].to_numpy(dtype="float64"))
        t = truth[pos].to_numpy()[:n_scored]
        valid = t >= 0
        rec = {"position": int(pos), "n_bits": int(valid.sum())}
        for k, lab in calls.items():
            p = lab[:n_scored]
            rec[k] = int(((p == t) & valid & (p >= 0)).sum())
        out.append(rec)
    return out


def resolve_truth(writer: str, ram: pd.DataFrame, reference: str = "voyager",
                  path: str | None = None) -> tuple[pd.DataFrame, bool]:
    """Measured programmed codes if available, else the co-clustering proxy.

    Returns (truth aligned to `ram`, is_proxy).
    """
    p = path or TRUTH_FILE.get(writer)
    if p and os.path.exists(p):
        t = load_truth(p, writer)
        t = t.loc[[str(i) for i in ram.index], list(ram.columns)]
        t.index = ram.index
        return t, False
    return proxy_truth(ram, load(REFERENCES[reference][writer], writer)), True


def proxy_truth(ram: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Calls for the RAM rows when co-clustered with the entire reference set."""
    block = pd.concat([ram, ref])
    cols = {pos: call_column(block[pos].to_numpy(dtype="float64"))["consensus"][:len(ram)]
            for pos in block.columns}
    return pd.DataFrame(cols, index=ram.index)


# Padding sizes to evaluate. "log" is the original 1-2-3-5 progression, cheap
# but coarse: every reported reach is a grid point, so a threshold can only be
# bracketed between neighbouring steps. "dense" walks every integer, which
# resolves the threshold exactly at ~17x the cost.
LOG_GRID = (1, 2, 3, 5, 8, 12, 20, 30, 50, 75, 100, 150, 200, 250)


def default_jobs(fraction: float = 0.8) -> int:
    """Worker count that leaves the machine usable while a sweep runs.

    joblib's n_jobs=-1 takes every core, which pins the box for the length of a
    dense sweep.  Default to ~80% so there is always headroom.  Pass --jobs -1
    explicitly to use everything.
    """
    return max(1, int((os.cpu_count() or 2) * fraction))


def padding_grid(n_ref: int, mode: str) -> list[int]:
    if mode == "dense":
        return list(range(1, n_ref + 1))
    return sorted({g for g in LOG_GRID if g <= n_ref} | {n_ref})


def run(writer: str, ref_name: str, truth: pd.DataFrame, is_proxy: bool,
        draws: int, seed: int, jobs: int,
        pad_grid: str = "log") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ram = load(RAM_FILE[writer], writer)
    ref = load(REFERENCES[ref_name][writer], writer)
    assert list(ram.columns) == list(ref.columns)
    # One truth matrix is shared by every reference, so the voyager-vs-training
    # curves are scored against a common yardstick rather than one each.
    truth = truth.loc[ram.index, ram.columns]

    tasks, metas = [], []
    # Phase 1: RAM only. Exhaustive over subsets of each size, so the curve
    # does not depend on an arbitrary ordering of the six samples.
    for k in range(2, len(ram) + 1):
        for subset in itertools.combinations(range(len(ram)), k):
            idx = list(subset)
            tasks.append((ram.iloc[idx], truth.iloc[idx], k))
            metas.append({"phase": "ram_only", "n_total": k, "n_ref": 0,
                          "draw": str(subset)})

    # Phase 2: all six RAM samples padded with reference populations.
    for m in padding_grid(len(ref), pad_grid):
        for d in range(draws):
            pick = rng.choice(len(ref), size=m, replace=False)
            tasks.append((pd.concat([ram, ref.iloc[pick]]), truth, len(ram)))
            metas.append({"phase": "ram+ref", "n_total": len(ram) + m,
                          "n_ref": m, "draw": d})

    out = Parallel(n_jobs=jobs, verbose=1)(delayed(score)(*t) for t in tasks)
    df = pd.DataFrame([m | rec for m, recs in zip(metas, out) for rec in recs])
    df.insert(0, "writer", f"pLF{writer}")
    df.insert(1, "reference", ref_name)
    df.insert(2, "truth", "PROXY" if is_proxy else "measured")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", default="179", choices=["178", "179"])
    ap.add_argument("--references", default="voyager,training")
    ap.add_argument("--truth", default=None,
                    help="0/1 CSV for the RAM samples; omit to use the proxy")
    ap.add_argument("--truth-ref", default="voyager", choices=list(REFERENCES),
                    help="which reference defines the proxy truth")
    ap.add_argument("--draws", type=int, default=25,
                    help="random reference draws per grid point")
    ap.add_argument("--pad-grid", default="log", choices=["log", "dense"],
                    help="padding sizes: the 1-2-3-5 progression, or every "
                         "integer up to the pool size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=default_jobs(),
                    help="parallel workers (default ~80%% of cores; "
                         "-1 uses all)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    truth, is_proxy = resolve_truth(a.writer, load(RAM_FILE[a.writer], a.writer),
                                    a.truth_ref, a.truth)
    print("PROXY truth from co-clustering - no measured codes found"
          if is_proxy else
          f"measured ground truth from {a.truth or TRUTH_FILE[a.writer]}")

    parts = []
    for ref_name in a.references.split(","):
        print(f"pLF{a.writer} x {ref_name} ...", flush=True)
        parts.append(run(a.writer, ref_name, truth, is_proxy,
                         a.draws, a.seed, a.jobs, a.pad_grid))
    df = pd.concat(parts, ignore_index=True)

    # The detail frame holds hit COUNTS per position; pooling over positions
    # and converting to rates reproduces the original per-run schema.
    cols = [*ALGOS, "consensus"]
    keys = ["writer", "reference", "truth", "phase", "n_total",
            "n_ref", "draw"]
    pooled = df.groupby(keys, as_index=False).agg(
        **{c: (c, "sum") for c in cols}, n_bits=("n_bits", "sum"))
    for c in cols:
        pooled[c] = pooled[c] / pooled["n_bits"]

    d_path = os.path.join(a.out, f"ram_curve_detail_pLF{a.writer}.csv")
    p_path = os.path.join(a.out, f"ram_curve_pLF{a.writer}.csv")
    df.to_csv(d_path, index=False)
    pooled.to_csv(p_path, index=False)
    print(f"\nwrote {p_path} ({len(pooled)} rows) and "
          f"{d_path} ({len(df)} rows, per position)")
    if pooled.truth.iloc[0] == "PROXY":
        print("NOTE: scored against PROXY truth (full-reference co-clustering), "
              "not measured ground truth.")

    summary = (pooled.groupby(["reference", "phase", "n_total"])
                     .agg(consensus=("consensus", "mean"),
                          sd=("consensus", "std"),
                          GMM=("GMM", "mean"), HDBSCAN=("HDBSCAN", "mean"),
                          KMeans=("KMeans", "mean"), bits=("n_bits", "mean"))
                     .round(4))
    print(summary.to_string())


if __name__ == "__main__":
    main()
