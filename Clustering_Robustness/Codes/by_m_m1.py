#!/usr/bin/env python3
"""m = 1 for the 100-draw by-m figures, run the same way as the stored m = 2..6.

The stored by_m sweep (`ram_curve_by_m.py`, 100 draws per padding size) has no
m = 1 because one value cannot be clustered, so m = 1 needs padding of at least
one population.  This repeats that design for m = 1 only: for every padding size
r = 1..pool and each of 100 draws, one random RAM sample is clustered with r
randomly drawn Voyager populations, and its single bit is scored at every
position.  Same record schema as the stored by_m results.

    python run_nice.py by_m_m1.py --writer 178 --jobs 24
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from concord_io import load
from ram_curve import resolve_truth, RAM_FILE, REFERENCES, default_jobs
from ram_curve_by_m import score_subset

DRAWS, SEED = 100, 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", default="179", choices=["178", "179"])
    ap.add_argument("--jobs", type=int, default=default_jobs())
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    ram = load(RAM_FILE[a.writer], a.writer)
    ref = load(REFERENCES["voyager"][a.writer], a.writer)
    truth, proxy = resolve_truth(a.writer, ram)
    assert not proxy
    N = len(ram)
    rng = np.random.default_rng(SEED)
    tasks, draws = [], []
    for r in range(1, len(ref) + 1):
        for d in range(DRAWS):
            tasks.append(((int(rng.choice(N)),), r, int(rng.integers(1 << 30))))
            draws.append(d)
    print(f"pLF{a.writer} m=1: {len(tasks)} blocks", flush=True)
    out = Parallel(n_jobs=a.jobs, verbose=1, batch_size=8)(
        delayed(score_subset)(ram, truth, ref, s, r, sd) for s, r, sd in tasks)
    df = pd.DataFrame([{"draw": d} | rec for d, recs in zip(draws, out)
                       for rec in recs])
    df.insert(0, "reference", "voyager")
    df.insert(0, "writer", f"pLF{a.writer}")
    df.insert(2, "truth", "measured")
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, f"by_m_m1_pLF{a.writer}.csv")
    df.to_csv(p, index=False)
    print(f"wrote {p} ({len(df)} rows)")


if __name__ == "__main__":
    main()
