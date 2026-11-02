#!/usr/bin/env python3
"""Assemble the 100-draw data every final figure reads, one file per Writer.

Every figure averages over 100 random padding draws per padding size.  The data
come from three runs of the same design (Voyager pool, 100 independent draws at
every integer padding size):

  m = 1       results/by_m_m1_pLF*.csv  (by_m_m1.py)
  m = 2..5    the stored by-m sweep (ram_curve_by_m.py), Voyager rows
  m = 6       the stored RAM-curve sweep (ram_curve.py), per position, so that
              m = 6 is exactly the curve of the method-split figure

Rows are one bit-block: a draw at a padding size, scored at one position.  The
unpadded points (n_ref = 0, n = m) enumerate every subset of that size, one
'draw' code per subset (>= 1000).  Output: results/by_m_100draws_pLF*.csv.xz with
columns position, m, k_m, n_ref, n_total, bits, consensus, draw.

    python build_100draw_views.py --old ../../../results
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from concord_io import load
from ram_curve import resolve_truth, RAM_FILE

COLS = ["position", "m", "k_m", "n_ref", "n_total", "bits", "consensus", "draw"]


def slim(df):
    for c, t in (("position", "int16"), ("m", "int8"), ("k_m", "int8"),
                 ("n_ref", "int16"), ("n_total", "int16"), ("bits", "int8"),
                 ("consensus", "int8"), ("draw", "int16")):
        df[c] = df[c].astype(t)
    return df[COLS]


def subset_codes(draw, n_ref, m):
    """Padded draws keep their index; each unpadded subset gets its own code."""
    code = pd.to_numeric(draw, errors="coerce")
    un = n_ref == 0
    code = code.where(~un, np.nan)
    ids = pd.factorize(draw[un].astype(str) + "|" + m[un].astype(str))[0] + 1000
    code.loc[un] = ids
    return code.astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", nargs="*", default=["178", "179"])
    ap.add_argument("--old", default="../../../results",
                    help="folder holding the stored 100-draw by_m_pLF*.csv and "
                         "ram_curve_detail_pLF*.csv")
    a = ap.parse_args()
    for w in a.writer:
        ram = load(RAM_FILE[w], w)
        truth, _ = resolve_truth(w, ram)
        kmap = {int(p): int(truth[p].sum()) for p in truth.columns}

        # m = 2..5 from the stored by-m sweep
        d = pd.read_csv(os.path.join(a.old, f"by_m_pLF{w}.csv"),
                        usecols=["reference", "draw", "position", "m", "k_m",
                                 "n_ref", "n_total", "bits", "consensus"],
                        dtype={"draw": str})
        d = d[(d.reference == "voyager") & d.m.between(2, 5)].copy()
        d["draw"] = subset_codes(d.draw, d.n_ref, d.m)
        mid = slim(d)

        # m = 6 from the stored RAM-curve sweep (all six RAM samples + padding)
        e = pd.read_csv(os.path.join(a.old, f"ram_curve_detail_pLF{w}.csv"),
                        usecols=["reference", "phase", "n_total", "n_ref",
                                 "draw", "position", "n_bits", "consensus"],
                        dtype={"draw": str})
        e = e[(e.reference == "voyager") &
              (((e.phase == "ram_only") & (e.n_total == 6)) |
               (e.phase == "ram+ref"))].copy()
        e["m"] = 6
        e["k_m"] = e.position.map(kmap)
        e["bits"] = e.n_bits
        e["draw"] = np.where(e.phase == "ram_only", 1000,
                             pd.to_numeric(e.draw, errors="coerce").fillna(0))
        six = slim(e)

        parts = [mid, six]
        m1p = f"results/by_m_m1_pLF{w}.csv"
        if os.path.exists(m1p):
            o = pd.read_csv(m1p)
            o["draw"] = pd.to_numeric(o.draw)
            parts.append(slim(o))
        else:
            print(f"pLF{w}: {m1p} not found, m = 1 left out")
        out = pd.concat(parts, ignore_index=True)
        p = f"results/by_m_100draws_pLF{w}.csv.xz"
        out.to_csv(p, index=False)
        print(f"pLF{w}: wrote {p}, {len(out):,} rows, m = "
              f"{sorted(out.m.unique())}, padded draws per cell "
              f"{out[out.n_ref > 0].groupby(['m', 'n_ref', 'position']).size().median():.0f}")


if __name__ == "__main__":
    main()
