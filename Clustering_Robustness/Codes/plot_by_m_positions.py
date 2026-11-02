#!/usr/bin/env python3
"""Accuracy by retrieval size m = 1..6, per position and pooled.

--panel positions   one small multiple per target position (no pooled panel)
--panel pooled      one panel with all positions pooled

Each curve is the mean over 100 random padding draws at every padding size
(Voyager pool).  Per-position panels have a min-max band across those draws
(at n = m, across the subsets); the pooled panel has none.  A dotted line, in
the curve's colour, marks where that m reaches 1.000 and stays.
The exact n is written in the panel, one coloured line of text per m.  The pooled
panel (--panel pooled) has no bands.

Two palettes: "blue", a sequential ramp for the ordered m, and "colour", one
distinct colour per m.  Warm tint marks positions with no '1' among the 6 RAM
samples (k = 0).
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from plot_common import mstyle, mark_reach, XLO, XHI, unclip_markers
from concord_io import load
from ram_curve import resolve_truth, RAM_FILE

# "colour" is the Okabe-Ito colour-blind-safe set (the earlier purple/blue pair
# was nearly indistinguishable under protanopia, see check_colours.py);
# "blue" is a sequential ramp whose lightest step is darker than before.
PALETTES = {
    "blue": {1: "#8fbfe3", 2: "#6aa6d6", 3: "#4a8cc7", 4: "#2f6fb0",
             5: "#1b4f8f", 6: "#0b2f66"},
    "colour": {1: "#CC79A7", 2: "#0072B2", 3: "#D55E00", 4: "#009E73",
               5: "#E69F00", 6: "#56B4E9"},
}
# the lightest blues are hard to read as text on white, so the n labels use a
# darker shade of the same hue
LABEL_BLUE = {1: "#5b93c4", 2: "#4d87c0", 3: "#3f7ab8", 4: "#2f6fb0",
              5: "#1b4f8f", 6: "#0b2f66"}
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8a85"
SURFACE, TINT0, TINTN = "#ffffff", "#fbeee6", "#e6f4ee"
AXBG = "#ffffff"


def acc(df):
    g = df.groupby("n_total", as_index=False)[["consensus", "bits"]].sum()
    g["acc"] = g.consensus / g.bits
    return g.sort_values("n_total")


def draw_range(df):
    """min and max over the draws (rows) at each n_total."""
    a_ = (df.consensus / df.bits).groupby(df.n_total).agg(["min", "max"])
    return a_.reset_index()


def panel(ax, df, ms, pal, lab_pal, k, title, tint, show_x, show_y,
          big=False):
    ax.set_facecolor({0: TINT0, 1: TINTN}.get(tint, AXBG))
    ax.grid(True, color="#e6e6e2", lw=0.8 if big else 0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK3)
        ax.spines[s].set_linewidth(0.8 if big else 0.7)
    ax.axhline(1.0, color=INK3, lw=0.8 if big else 0.7, ls=(0, (3, 3)),
               zorder=1)
    reach = []
    for i, m in enumerate(ms):
        g = acc(df[df.m == m])
        if g.empty:
            continue
        if not big:                # the pooled panel has no bands
            rb = draw_range(df[df.m == m])
            ax.fill_between(rb.n_total, rb["min"], rb["max"], color=pal[m],
                            alpha=0.15, lw=0, zorder=2 + i * 0.1)
        ax.plot(g.n_total, g.acc, color=pal[m], lw=2.0 if big else 1.5,
                zorder=3 + i, **mstyle(g.n_total, 3.4 if big else 2.6))
        n_r, _ = mark_reach(ax, g.n_total, g.acc, pal[m], label=False,
                            lw=1.0 if big else 0.8)
        reach.append((m, n_r))
    ax.set_xscale("log")
    ax.set_xlim(XLO, XHI)
    ax.set_ylim(-0.03, 1.08)
    ax.set_xticks([2, 6, 20, 100])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(colors=INK2, labelsize=9 if big else 7,
                   length=3 if big else 2)
    if not show_x:
        ax.set_xticklabels([])
    if not show_y:
        ax.set_yticklabels([])
    if title:
        ax.set_title(title, fontsize=10 if big else 8, color=INK, loc="left",
                     pad=5 if big else 3)
    # exact n where each m reaches 1.000, stacked in the free lower-right corner
    fs, base, step = (9, 0.05, 0.075) if big else (5.6, 0.15, 0.082)
    for j, (m, n_r) in enumerate(reach):
        lab = f"m={m}  n={int(n_r)}" if n_r else f"m={m}  never"
        ax.text(0.97, base + step * j, lab, transform=ax.transAxes,
                fontsize=fs, color=lab_pal[m], ha="right", va="bottom")
    if k is not None:
        col = {0: "#b4541f", 1: "#0f7a53"}.get(tint, INK2)
        ax.text(0.97, 0.03, f"k={k}", transform=ax.transAxes, fontsize=7.5,
                color=col, ha="right",
                weight="bold" if tint is not None else "normal")


def legend(fig, pal, ms, y):
    handles = [plt.Line2D([], [], color=pal[m], lw=2, marker="o", ms=4)
               for m in ms]
    handles.append(plt.Line2D([], [], color=INK3, lw=1.1, ls=(0, (2, 2.5))))
    leg = fig.legend(handles, [f"m = {m}" for m in ms] + ["reaches 1.000"],
                     frameon=False, fontsize=9, ncol=len(ms) + 1,
                     loc="upper center", bbox_to_anchor=(0.5, y), title=None)
    for t in leg.get_texts():
        t.set_color(INK2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", default="179")
    ap.add_argument("--palette", default="blue", choices=list(PALETTES))
    ap.add_argument("--panel", default="positions",
                    choices=["positions", "pooled"])
    a = ap.parse_args()
    pal = PALETTES[a.palette]
    lab_pal = LABEL_BLUE if a.palette == "blue" else pal
    df = pd.read_csv(f"results/by_m_100draws_pLF{a.writer}.csv.xz")
    writer = f"pLF{a.writer}"
    ms = sorted(df.m.unique())

    if a.panel == "pooled":
        fig, ax = plt.subplots(figsize=(7.6, 5.4), dpi=300)
        fig.patch.set_facecolor(SURFACE)
        panel(ax, df, ms, pal, lab_pal, None, None, None, True, True, big=True)
        unclip_markers(ax)
        ax.set_xlabel("total populations clustered", fontsize=9.5, color=INK2)
        ax.set_ylabel("RAM decoding accuracy", fontsize=9.5, color=INK2)
        legend(fig, pal, ms, 0.965)
        fig.suptitle(writer, fontsize=12, color=INK, x=0.012, ha="left",
                     y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        out = f"results/by_m_pooled_{a.palette}_pLF{a.writer}.png"
    else:
        ram = load(RAM_FILE[a.writer], a.writer)
        truth, _ = resolve_truth(a.writer, ram)
        N = len(ram)
        ks = {int(p): int(truth[p].sum()) for p in truth.columns}
        positions = sorted(ks)
        ncol = 8
        nrow = int(np.ceil(len(positions) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(2.15 * ncol, 2.35 * nrow),
                                 dpi=200)
        fig.patch.set_facecolor(SURFACE)
        flat = axes.ravel()
        for i, pos in enumerate(positions):
            k = ks[pos]
            panel(flat[i], df[df.position == pos], ms, pal, lab_pal, k,
                  f"position {pos}",
                  tint=0 if k == 0 else (1 if k == N else None),
                  show_x=(i + ncol >= len(positions)),
                  show_y=(i % ncol == 0))
            unclip_markers(flat[i])
        for j in range(len(positions), len(flat)):
            flat[j].axis("off")
        legend(fig, pal, ms, 1.005)
        fig.suptitle(writer, fontsize=12, color=INK, x=0.008, ha="left",
                     y=1.028)
        fig.tight_layout(rect=(0, 0.012, 1, 0.985))
        out = f"results/by_m_positions_{a.palette}_pLF{a.writer}.png"
    fig.savefig(out, bbox_inches="tight", facecolor=SURFACE, edgecolor="none")
    print("wrote", out)


if __name__ == "__main__":
    main()
