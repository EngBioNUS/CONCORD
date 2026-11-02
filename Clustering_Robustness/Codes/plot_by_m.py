#!/usr/bin/env python3
"""Accuracy by retrieval size m, one panel per m, bits split by column class.

For each m = 1..6 the bits are split by k_m, the number of true '1's among the m
retrieved samples at that position: mixed (both classes present), all '0' (no
'1' among the m) and all '1' (no '0').  The number in each panel is where that
curve reaches 1.000 and stays; the number in brackets is how many (subset,
position) cells that class holds (every size-m subset at every position).  m = 1 has no mixed class, because one retrieved
bit is always a single class, so it has no blue line.

Averaged over 100 random padding draws at every padding size (Voyager pool).
No bands: each curve pools the bits of its class over every draw and position.
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from plot_common import mark_reach, mstyle, XLO, XHI, unclip_markers, class_cells

# Okabe-Ito, colour-blind safe (see check_colours.py)
BLUE, ORANGE, AQUA = "#0072B2", "#D55E00", "#009E73"
INK, INK2, INK3, SURFACE = "#0b0b0b", "#52514e", "#8a8a85", "#ffffff"
CLASSES = (("mixed", BLUE), ("all '0'", ORANGE), ("all '1'", AQUA))


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color="#e6e6e2", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK3)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8, length=3)
    ax.axhline(1.0, color=INK3, lw=0.8, ls=(0, (4, 3)), zorder=1)


def acc(df):
    g = df.groupby("n_total", as_index=False)[["consensus", "bits"]].sum()
    g["acc"] = g.consensus / g.bits
    return g.sort_values("n_total")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", default="179")
    a = ap.parse_args()
    df = pd.read_csv(f"results/by_m_100draws_pLF{a.writer}.csv.xz")
    writer = f"pLF{a.writer}"
    df["cls"] = np.where(df.k_m == 0, "all '0'",
                 np.where(df.k_m == df.m, "all '1'", "mixed"))

    cells = class_cells(a.writer)
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 5.3), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    for ax, m in zip(axes.ravel(), sorted(df.m.unique())):
        style(ax)
        r, c = divmod(m - 1, 3)
        k = 0
        for cls, col in CLASSES:
            sub = df[(df.m == m) & (df.cls == cls)]
            if sub.empty:
                continue
            g = acc(sub)
            ax.plot(g.n_total, g.acc, color=col, lw=1.9, zorder=3,
                    **mstyle(g.n_total, 3))
            n_r, _ = mark_reach(ax, g.n_total, g.acc, col, label=False, lw=0.8)
            n_cells = cells[m][cls][0]
            lab = (f"{cls}: n={int(n_r)} ({n_cells})" if n_r
                   else f"{cls}: never ({n_cells})")
            ax.text(0.97, 0.05 + 0.105 * k, lab, transform=ax.transAxes,
                    fontsize=8, color=col, ha="right", va="bottom")
            k += 1
        ax.set_xscale("log")
        ax.set_xlim(XLO, XHI)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks([2, 6, 20, 100])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_title(f"m = {m}", fontsize=10, color=INK, loc="left", pad=5)
        if r == 0:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("total populations clustered", fontsize=9, color=INK2)
        if c > 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("RAM decoding accuracy", fontsize=9, color=INK2)
        unclip_markers(ax)

    h = [plt.Line2D([], [], color=col, lw=2) for _, col in CLASSES]
    fig.legend(h, [cls for cls, _ in CLASSES], frameon=False, fontsize=9,
               ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(writer, fontsize=12, color=INK, x=0.012, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = f"results/by_m_pLF{a.writer}.png"
    fig.savefig(out, bbox_inches="tight", facecolor=SURFACE, edgecolor="none")
    print("wrote", out)


if __name__ == "__main__":
    main()
