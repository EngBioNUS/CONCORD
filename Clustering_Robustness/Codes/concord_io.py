#!/usr/bin/env python3
"""Canonical loader for CONCORD editing-rate CSVs.

The bulk rate files (Voyager*.csv, *exclStandards.csv) had their unused target
positions deleted and the remainder renumbered 1..N.  The RAM files had the
same positions deleted but kept the TRUE cassette numbering (1..32 with gaps).
Joining the two by column name therefore misaligns every position after the
first gap.  This module relabels the renumbered files onto true cassette
positions so that every frame shares one coordinate system.

Rates are read as float64 and never rounded - the clustering is sensitive to
the full precision given in the files.
"""
import numpy as np
import pandas as pd

# Target positions absent from each Writer's usable set, per the manuscript:
#   pLF178: no targetable adenine at 6, 13, 14, 18, 28
#   pLF179: Guide 8 discarded (8 bp insertion in the sgRNA plasmid oriT)
# Writers are named by their sgRNA plasmid (pLF178 / pLF179) throughout.
DROPPED = {"178": (6, 13, 14, 18, 28), "179": (8,)}


def true_positions(writer: str) -> list[int]:
    """Ascending true cassette positions usable by this Writer."""
    return [p for p in range(1, 33) if p not in DROPPED[writer]]


def load(path: str, writer: str) -> pd.DataFrame:
    """Read a rate CSV and return it indexed by TRUE cassette position.

    Accepts either convention: files already carrying true positions are
    validated and passed through; renumbered files are relabelled by ordinal
    rank, which is valid because deletion preserves ascending order.
    """
    df = pd.read_csv(path, index_col=0).dropna(axis=1, how="all")
    df = df.astype("float64")
    found = [int(c.split()[-1]) for c in df.columns]
    expected = true_positions(writer)

    if found == expected:                      # already true-labelled (RAM)
        pass
    elif found == list(range(1, len(found) + 1)):   # renumbered 1..N (bulk)
        if len(found) != len(expected):
            raise ValueError(
                f"{path}: {len(found)} columns but writer pLF{writer} should "
                f"have {len(expected)}; cannot infer the mapping.")
        df.columns = expected
        return df
    else:
        raise ValueError(f"{path}: unrecognised position labels {found[:6]}...")

    df.columns = found
    return df


def load_truth(path: str, writer: str) -> pd.DataFrame:
    """Read a programmed-code (0/1) file and return it on true positions.

    Handles both .csv and .xlsx, and drops the free-text description column the
    training-set files carry (spelled 'Description' in one and 'Descritpion' in
    the other).  Row ids are normalised to strings so they join to the rate
    frames whether the sample names are integers or well ids.
    """
    rd = pd.read_excel if path.lower().endswith((".xlsx", ".xlsm")) else pd.read_csv
    df = rd(path, index_col=0)
    df = df[[c for c in df.columns if str(c).lower().startswith("position")]]
    df.columns = [int(str(c).split()[-1]) for c in df.columns]
    df.index = [str(i) for i in df.index]
    expected = true_positions(writer)
    if list(df.columns) != expected:
        raise ValueError(f"{path}: positions {list(df.columns)[:6]}... do not "
                         f"match pLF{writer}'s {expected[:6]}...")
    out = df.astype(int)
    bad = set(np.unique(out.to_numpy())) - {0, 1}
    if bad:
        raise ValueError(f"{path}: non-binary values {sorted(bad)}")
    return out


if __name__ == "__main__":
    for w, bulk, ram, train in (
            ("178", "Voyager178.csv", "Voyager178_RAM.csv",
             "rates_train_178exclStandards.csv"),
            ("179", "Voyager179.csv", "Voyager179_RAM.csv",
             "179exlStandards.csv")):
        b, r, t = load(bulk, w), load(ram, w), load(train, w)
        assert list(b.columns) == list(r.columns) == list(t.columns)
        print(f"pLF{w}: bulk {b.shape}, RAM {r.shape}, "
              f"train {t.shape}; positions {list(b.columns)[:5]}..."
              f"{list(b.columns)[-3:]}")
        # after relabelling, a name-join must reproduce the strong row matches
        A, B = r[b.columns].to_numpy(), b.to_numpy()
        la, lb = (np.log1p(np.log1p(np.maximum(x, 0))) for x in (A, B))
        la = (la - la.mean(1, keepdims=True)) / la.std(1, keepdims=True)
        lb = (lb - lb.mean(1, keepdims=True)) / lb.std(1, keepdims=True)
        C = la @ lb.T / la.shape[1]
        print(f"        best row r after relabelling: {np.round(C.max(1), 3)}")
