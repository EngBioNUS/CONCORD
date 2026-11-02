#!/usr/bin/env python3
"""Populations needed to reach 1.000, for every m: pooled against per position.

For each Writer and each m = 1..6:
  pooled n        the smallest total n from which the accuracy pooled over all
                  positions is 1.000 and stays (the dotted line on the pooled
                  figure);
  per-position n  the same rule applied to each position's own mean accuracy
                  (the dotted lines on the per-position grid), then summarised.
Both use the 100-draw data (results/by_m_100draws_pLF*.csv.xz) and drop the trivial
full-pool endpoint, like every other figure.

Writes
  results/n_by_m_tables.xlsx   sheets summary_pLF*, per_position_pLF*, accuracy_pLF*
  results/n_by_m_pLF*.png      grouped bars, pooled vs mean per position, dots = positions
  results/n_by_m_k_pLF*.png    mean per-position n split by k = 0 and k >= 1, pooled as a marker
  results/n_by_m_summary.csv   the summary rows, for the slides

    python n_by_m.py
"""
import os, sys, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from plot_common import reach_n

BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#8a8a85"
INK, INK2, INK3, SURFACE = "#0b0b0b", "#52514e", "#8a8a85", "#ffffff"
MS = (1, 2, 3, 4, 5, 6)


def reach(x, y):
    r = reach_n(np.asarray(x, float), np.asarray(y, float), drop_last=True)
    return np.nan if r is None else float(r)


def tables(w):
    d = pd.read_csv(f"results/by_m_100draws_pLF{w}.csv.xz")
    k = d[d.m == 6].groupby("position").k_m.first()          # '1's among all 6
    pos = (d.groupby(["m", "position", "n_total"])[["consensus", "bits"]].sum()
             .assign(acc=lambda t: t.consensus / t.bits).acc)
    pooled = (d.groupby(["m", "n_total"])[["consensus", "bits"]].sum()
                .assign(acc=lambda t: t.consensus / t.bits).acc)
    per_rows, acc_rows = [], []
    for (m, p), s in pos.groupby(level=[0, 1]):
        s = s.droplevel([0, 1])
        per_rows.append({"m": m, "position": p, "k": int(k[p]),
                         "n_to_1.000": reach(s.index, s.values)})
    per = pd.DataFrame(per_rows)
    pooled_n = {m: reach(s.droplevel(0).index, s.droplevel(0).values)
                for m, s in pooled.groupby(level=0)}
    acc = pooled.reset_index().rename(columns={"acc": "pooled_accuracy"})
    sm = []
    for m in MS:
        g = per[per.m == m]
        v = g["n_to_1.000"]
        lo, hi = g[g.k == 0]["n_to_1.000"], g[g.k > 0]["n_to_1.000"]
        sm.append({"m": m, "pooled_n": pooled_n[m],
                   "mean_per_position_n": v.mean(), "median_per_position_n": v.median(),
                   "min_per_position_n": v.min(), "max_per_position_n": v.max(),
                   "positions": int(v.size), "positions_never_1.000": int(v.isna().sum()),
                   "mean_n_k0_positions": lo.mean(), "positions_k0": int(lo.size),
                   "mean_n_k_ge1_positions": hi.mean(), "positions_k_ge1": int(hi.size)})
    return pd.DataFrame(sm), per, acc


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color="#e6e6e2", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK3)
    ax.tick_params(colors=INK2, labelsize=9, length=3)


def bars(w, sm, per):
    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    x = np.arange(len(MS))
    bw = 0.36
    ax.bar(x - bw / 2, sm.pooled_n, bw, color=GREY, zorder=2)
    ax.bar(x + bw / 2, sm.mean_per_position_n, bw, color=BLUE, alpha=0.9, zorder=2)
    for i, m in enumerate(MS):
        g = per[per.m == m].sort_values("position")
        # dots run left to right in position order (lowest position at the left)
        xs = np.linspace(-0.15, 0.15, len(g))
        for xo, (_, r) in zip(xs, g.iterrows()):
            ax.scatter(i + bw / 2 + xo, r["n_to_1.000"], s=9,
                       color=ORANGE if r.k == 0 else "white",
                       edgecolor=ORANGE if r.k == 0 else BLUE, lw=0.7, zorder=4)
    for i, row in sm.iterrows():
        ax.text(i - bw / 2, row.pooled_n + 1, f"{row.pooled_n:.0f}", ha="center",
                va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"m = {m}\nmean {v:.1f}" for m, v in
                        zip(MS, sm.mean_per_position_n)])
    ax.set_ylabel("populations needed to reach 1.000 (and stay)", fontsize=9.5, color=INK2)
    ax.set_ylim(0, max(per["n_to_1.000"].max(), sm.pooled_n.max()) * 1.32)
    h = [plt.Rectangle((0, 0), 1, 1, color=GREY),
         plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.9),
         plt.Line2D([], [], marker="o", lw=0, mfc="white", mec=BLUE, ms=4),
         plt.Line2D([], [], marker="o", lw=0, color=ORANGE, ms=4)]
    ax.legend(h, ["pooled over all positions", "mean of the per-position values",
                  "one position, k >= 1", "one position, k = 0"], frameon=False,
              fontsize=8.5, loc="upper right", ncol=2)
    fig.suptitle(f"pLF{w}", fontsize=12, color=INK, x=0.012, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = f"results/n_by_m_pLF{w}.png"
    fig.savefig(p, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return p


def bars_k(w, sm):
    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    x = np.arange(len(MS))
    bw = 0.36
    ax.bar(x - bw / 2, sm.mean_n_k_ge1_positions, bw, color="white", edgecolor=BLUE,
           lw=1.4, zorder=2)
    ax.bar(x + bw / 2, sm.mean_n_k0_positions, bw, color=ORANGE, zorder=2)
    ax.scatter(x, sm.pooled_n, marker="D", s=34, color=INK, zorder=5)
    for i, row in sm.iterrows():
        ax.text(i - bw / 2, row.mean_n_k_ge1_positions + 1, f"{row.mean_n_k_ge1_positions:.1f}",
                ha="center", va="bottom", fontsize=8.5, color=BLUE)
        ax.text(i + bw / 2, row.mean_n_k0_positions + 1, f"{row.mean_n_k0_positions:.1f}",
                ha="center", va="bottom", fontsize=8.5, color=ORANGE)
        ax.text(i, row.pooled_n + 2.2, f"{row.pooled_n:.0f}", ha="center",
                va="bottom", fontsize=8, color=INK)
    n0, n1 = int(sm.positions_k0.iloc[0]), int(sm.positions_k_ge1.iloc[0])
    ax.set_xticks(x)
    ax.set_xticklabels([f"m = {m}" for m in MS])
    ax.set_ylabel("populations needed to reach 1.000 (and stay)", fontsize=9.5, color=INK2)
    ax.set_ylim(0, max(sm.pooled_n.max(), sm.mean_n_k0_positions.max()) * 1.18)
    h = [plt.Rectangle((0, 0), 1, 1, fc="white", ec=BLUE, lw=1.4),
         plt.Rectangle((0, 0), 1, 1, color=ORANGE),
         plt.Line2D([], [], marker="D", lw=0, color=INK, ms=5)]
    ax.legend(h, [f"mean over positions with k >= 1 ({n1})",
                  f"mean over positions with k = 0 ({n0})", "pooled over all positions"],
              frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle(f"pLF{w}", fontsize=12, color=INK, x=0.012, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = f"results/n_by_m_k_pLF{w}.png"
    fig.savefig(p, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return p


def main():
    os.makedirs("results", exist_ok=True)
    allsum = []
    with pd.ExcelWriter("results/n_by_m_tables.xlsx") as xl:
        for w in ("178", "179"):
            sm, per, acc = tables(w)
            sm.round(2).to_excel(xl, sheet_name=f"summary_pLF{w}", index=False)
            per.pivot(index=["position", "k"], columns="m", values="n_to_1.000") \
               .rename(columns=lambda m: f"m={m}").reset_index() \
               .to_excel(xl, sheet_name=f"per_position_pLF{w}", index=False)
            acc.round(5).to_excel(xl, sheet_name=f"pooled_accuracy_pLF{w}", index=False)
            print(bars(w, sm, per), bars_k(w, sm))
            s = sm.copy()
            s.insert(0, "writer", f"pLF{w}")
            allsum.append(s)
            print(f"pLF{w}:\n", sm.round(1).to_string(index=False))
    pd.concat(allsum).to_csv("results/n_by_m_summary.csv", index=False)
    print("wrote results/n_by_m_tables.xlsx")


if __name__ == "__main__":
    main()
