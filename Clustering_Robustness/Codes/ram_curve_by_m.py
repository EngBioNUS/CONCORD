#!/usr/bin/env python3
"""Decoding accuracy for a random-access query of m samples, padded with
reference populations - the operationally realistic case.

The earlier sweep always grew the RAM set to all six before adding reference
populations.  This one fixes the query size m (2..6) and pads each from the
start, so each m gets its own curve.  That answers "if I retrieve m words, how
much reference depth do I need?", which is the question a user of the archive
actually faces.

Every record carries k_m, the number of true '1's among the m queried samples
AT THAT POSITION.  k_m = 0 and k_m = m are the two degenerate ends: the
clustering is forced to split a single true class, so at least one of the m
bits is necessarily wrong.  Both ends occur in the real data at subset level
even where no position is degenerate across all six samples.
"""
import argparse, itertools, os, sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from local_clustering import run_single_algo_on_position     # noqa: F401
from concord_io import load
from ram_curve import (call_column, resolve_truth, RAM_FILE, REFERENCES,
                       ALGOS, padding_grid, default_jobs)

R_GRID = (1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200)


def score_subset(ram, truth, ref, subset, r, seed):
    rng = np.random.default_rng(seed)
    m = len(subset)
    rows = ram.iloc[list(subset)]
    tru = truth.iloc[list(subset)]
    if r:
        pick = rng.choice(len(ref), r, replace=False)
        block = pd.concat([rows, ref.iloc[pick]])
    else:
        block = rows
    out = []
    for pos in block.columns:
        calls = call_column(block[pos].to_numpy(dtype="float64"))
        tv = tru[pos].to_numpy()
        rec = {"position": int(pos), "m": m, "k_m": int(tv.sum()),
               "n_ref": r, "n_total": m + r, "bits": m}
        for a, lab in calls.items():
            rec[a] = int((lab[:m] == tv).sum())
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", default="179", choices=["178", "179"])
    ap.add_argument("--references", default="voyager,training")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--pad-grid", default="log", choices=["log", "dense"],
                    help="padding sizes: the coarse progression, or every "
                         "integer up to the pool size")
    ap.add_argument("--jobs", type=int, default=default_jobs(),
                    help="parallel workers (default ~80%% of cores; "
                         "-1 uses all)")
    a = ap.parse_args()

    ram = load(RAM_FILE[a.writer], a.writer)
    truth, is_proxy = resolve_truth(a.writer, ram)
    N = len(ram)

    parts = []
    for refname in a.references.split(","):
        ref = load(REFERENCES[refname][a.writer], a.writer)
        assert list(ram.columns) == list(ref.columns) == list(truth.columns)
        rng = np.random.default_rng(0)
        tasks, metas = [], []
        for m in range(2, N + 1):
            # r = 0 is cheap and finite, so enumerate every subset exactly
            for s in itertools.combinations(range(N), m):
                tasks.append((s, 0, 0)); metas.append({"draw": str(s)})
            # r > 0: randomise the subset and the padding together
            for r in (padding_grid(len(ref), "dense") if a.pad_grid == "dense"
                      else [x for x in R_GRID if x <= len(ref)]):
                for d in range(a.draws):
                    s = tuple(rng.choice(N, m, replace=False))
                    tasks.append((s, r, int(rng.integers(1 << 30))))
                    metas.append({"draw": d})

        print(f"pLF{a.writer} x {refname}: "
              f"{len(tasks)} blocks", flush=True)
        out = Parallel(n_jobs=a.jobs, verbose=1)(
            delayed(score_subset)(ram, truth, ref, s, r, sd)
            for s, r, sd in tasks)
        d = pd.DataFrame([meta | rec for meta, recs in zip(metas, out)
                          for rec in recs])
        d.insert(0, "reference", refname)
        parts.append(d)

    df = pd.concat(parts, ignore_index=True)
    df.insert(0, "writer", f"pLF{a.writer}")
    df.insert(2, "truth", "PROXY" if is_proxy else "measured")

    os.makedirs("results", exist_ok=True)
    p = f"results/by_m_pLF{a.writer}.csv"
    df.to_csv(p, index=False)
    print(f"\nwrote {p} ({len(df)} rows)")

    # headline: accuracy by query size, and by degeneracy class
    df["cls"] = np.where(df.k_m == 0, "all '0'",
                 np.where(df.k_m == df.m, "all '1'", "mixed"))
    for by in ("m", "cls"):
        t = (df.groupby([by, "n_total"], as_index=False)[["consensus", "bits"]]
               .sum().assign(acc=lambda d: d.consensus / d.bits)
               .pivot(index="n_total", columns=by, values="acc").round(4))
        print(f"\nconsensus accuracy by {by}:")
        print(t.to_string())
    share = (df.assign(err=df.bits - df.consensus)
               .groupby("cls").err.sum())
    print(f"\nshare of all wrong bits by class:\n"
          f"{(share / share.sum()).round(4).to_string()}")


if __name__ == "__main__":
    main()
