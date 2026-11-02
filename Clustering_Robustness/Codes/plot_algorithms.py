#!/usr/bin/env python3
"""Pooled accuracy for each method and for the consensus.

GMM, KMeans, HDBSCAN and the majority-vote consensus on the six RAM samples
plus Voyager padding, pooled over all positions and averaged over 100 random
padding draws at every padding size.  RAM-alone points (n = 2..6) are the mean
over every subset of that size.  The dotted line
is where each method reaches 1.000 and stays; the legend gives the n.  No bands.
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from plot_common import mark_reach, reach_suffix, mstyle, XLO, XHI, unclip_markers

# Okabe-Ito, colour-blind safe (see check_colours.py)
BLUE, AQUA, YELLOW = "#0072B2", "#009E73", "#E69F00"
INK, INK2, INK3, SURFACE = "#0b0b0b", "#52514e", "#8a8a85", "#ffffff"
# drawn in this order; the consensus is thick and underneath so that GMM and
# KMeans, which coincide with it almost everywhere, still show on top
SERIES = (("consensus", INK2, 4.0, "consensus"), ("GMM", BLUE, 1.9, "GMM"),
          ("KMeans", AQUA, 1.9, "KMeans"), ("HDBSCAN", YELLOW, 2.2, "HDBSCAN"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", default="179")
    a = ap.parse_args()
    df = pd.read_csv(f"old_100draw_voyager/ram_curve_pLF{a.writer}_voyager_100draws.csv")
    writer = f"pLF{a.writer}"

    fig, ax = plt.subplots(figsize=(7.6, 5.3), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(True, color="#e6e6e2", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK3)
        ax.spines[s].set_linewidth(0.8)
    ax.axhline(1.0, color=INK3, lw=0.8, ls=(0, (4, 3)), zorder=1)

    hs, ls = [], []
    for col_name, col, lw, label in SERIES:
        g = df.groupby("n_total")[col_name].mean().sort_index()
        ln, = ax.plot(g.index, g.values, color=col, lw=lw, zorder=3,
                      **mstyle(g.index, 4.5))
        hs.append(ln)
        ls.append(label + reach_suffix(mark_reach(ax, g.index, g.values, col,
                                                   label=False, lw=1.0)))
    ax.set_xscale("log")
    ax.set_xlim(XLO, XHI)
    ax.set_ylim(0.5, 1.035)
    ax.set_xticks([2, 6, 20, 100])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.tick_params(colors=INK2, labelsize=9, length=3)
    ax.set_xlabel("total populations clustered", fontsize=9.5, color=INK2)
    ax.set_ylabel("RAM decoding accuracy", fontsize=9.5, color=INK2)
    leg = ax.legend(hs, ls, frameon=True, facecolor="white", edgecolor="none",
                    framealpha=0.92, fontsize=9, loc="lower right")
    for t in leg.get_texts():
        t.set_color(INK2)
    unclip_markers(ax)
    fig.suptitle(writer, fontsize=12, color=INK, x=0.012, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = f"results/algorithms_pLF{a.writer}.png"
    fig.savefig(out, bbox_inches="tight", facecolor=SURFACE, edgecolor="none")
    print("wrote", out)


if __name__ == "__main__":
    main()
