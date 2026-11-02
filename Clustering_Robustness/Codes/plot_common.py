#!/usr/bin/env python3
"""Shared marker for "how many populations until decoding is perfect".

Every accuracy-versus-n figure in this directory uses `mark_reach` so the
number means the same thing everywhere: the smallest total population count
from which accuracy is 1.000 AND STAYS 1.000 for every larger count measured.

First-touch would be misleading - several curves hit 1.000, fall back to 0.996,
and only settle later. The sustained value is the one you can act on when
deciding how much reference data a new payload needs.

THE TRIVIAL ENDPOINT.  A padded curve's last point uses the WHOLE reference
pool, so there is exactly one possible draw: it is a single fixed
configuration, not a random sample.  It therefore cannot evidence convergence,
and `drop_last=True` excludes it from both the reach and the best-score.
Without that exclusion pLF179 + training reports "1.000 at n = 81" when its
error rate is still 5.2e-3 at n = 80 and flat from n = 26 - the curve never
converges, and the final point is perfect only because it is deterministic.
A curve with no honest reach gets no dotted line; it is labelled with the best
score it actually achieved.
"""
import numpy as np
import matplotlib

# Nature Portfolio figure style: Arial, text kept as text (editable) in PDF/SVG
matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

THRESH = 0.9999

# Left x-limit of every log-x accuracy plot.  It equals the first tick (2), so
# the y-axis sits exactly on the "2" instead of floating a gap to its left.
XLO, XHI = 2, 300


def wrap_note(text, width):
    """Hard-wrap a figure footnote.  An unwrapped one-line note is wider than
    the figure and silently stretches the saved canvas with empty margin."""
    import textwrap
    return textwrap.fill(text, width=width)


def unclip_markers(ax):
    """Stop markers sitting on the y-axis (n = 2) from being cut in half."""
    for ln in ax.lines:
        if ln.get_marker() not in (None, "None", ""):
            ln.set_clip_on(False)


def subset_range(df, hits, bits, by="draw"):
    """Spread across subsets at each n_total.

    Pools hits/bits over every position within one subset, then returns the
    mean, min and max of those subset-level accuracies at each n_total.  With
    one shared padding trajectory the spread is purely a subset effect, and a
    min-max band is bounded to [0, 1] (a +/-SD band is not).
    """
    g = df.groupby(["n_total", by], as_index=False)[[hits, bits]].sum()
    g["acc"] = g[hits] / g[bits]
    r = g.groupby("n_total").acc.agg(["mean", "min", "max", "size"])
    return r.reset_index().sort_values("n_total")


def _usable(x, y, drop_last):
    """Sorted (x, y), minus the trivial full-pool endpoint if asked."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    if drop_last and len(x) > 1:
        x, y = x[:-1], y[:-1]
    return x, y


def reach_n(x, y, thresh: float = THRESH, drop_last: bool = False):
    """Smallest x from which y is >= thresh for that x and all larger ones."""
    x, y = _usable(x, y, drop_last)
    if not len(x):
        return None
    ok = y >= thresh
    if not ok.any() or not ok[-1]:
        return None
    # walk back from the end while the run of successes is unbroken
    i = len(ok) - 1
    while i > 0 and ok[i - 1]:
        i -= 1
    return float(x[i])


def reach_and_best(x, y, thresh: float = THRESH, drop_last: bool = False):
    """(reach or None, best y) over the points that may evidence convergence."""
    xs, ys = _usable(x, y, drop_last)
    best = float(np.max(ys)) if len(ys) else float("nan")
    return reach_n(x, y, thresh, drop_last), best


def mstyle(x, ms: float = 5.0, limit: int = 30) -> dict:
    """Marker options that survive a dense padding grid.

    The coarse grid puts ~15 points on a padded curve and reads best with
    markers.  A step-1 grid puts one at every integer, where the markers merge
    into a solid band and swallow the line, so past `limit` points the curve is
    drawn unmarked.  Legend proxies keep their markers either way.
    """
    return {"marker": "o", "ms": ms} if len(x) <= limit else {"marker": None}


def reach_suffix(res) -> str:
    """Legend-ready text for a reach value, or for the absence of one.

    Accepts either a bare n (legacy) or the (n, best) pair `mark_reach`
    returns, so a curve that never converges can say what it did achieve
    instead of silently carrying no annotation.
    """
    n, best = res if isinstance(res, tuple) else (res, None)
    if n is not None:
        return f"   1.000 at n={int(n)}"
    if best is None or not np.isfinite(best):
        return "   never reached 1.000"
    # a curve can touch 1.000 and fall back, which fails the sustained test
    # while its best still rounds to 1.0000 - saying "never (best 1.0000)"
    # would read as a contradiction
    if best >= THRESH:
        return "   touches 1.000, not sustained"
    return f"   never reached 1.000 (best {best:.4f})"


def mark_reach(ax, x, y, color, slot=0, thresh: float = THRESH,
               label=True, prefix="", fontsize=7.5, lw=1.0, top=False,
               drop_last: bool = True, note_never: bool = False):
    """Dotted vertical line where the curve reaches 1.000 for good.

    `slot` staggers the label vertically so several curves can be marked in one
    axes without overprinting. Returns (n, best); n is None if the curve never
    converges, in which case NO line is drawn - see the module docstring.
    Call after set_ylim, since the label is placed as a fraction of the range.
    """
    n, best = reach_and_best(x, y, thresh, drop_last)
    lo, hi = ax.get_ylim()
    frac = (0.93 - 0.062 * slot) if top else (0.045 + 0.062 * slot)
    if n is None:
        if label and note_never and np.isfinite(best):
            xs = np.asarray(x, float)
            txt = ("not sustained" if best >= thresh
                   else f"never 1.000 (best {best:.3f})")
            ax.annotate(f"{prefix}{txt}",
                        xy=(xs.max(), lo + frac * (hi - lo)),
                        xytext=(-3, 0), textcoords="offset points",
                        fontsize=fontsize, color=color, va="center",
                        ha="right", zorder=6)
        return n, best
    ax.axvline(n, color=color, lw=lw, ls=(0, (2, 2.5)), zorder=2, alpha=0.85)
    if label:
        ax.annotate(f"{prefix}n={int(n)}", xy=(n, lo + frac * (hi - lo)),
                    xytext=(3, 0), textcoords="offset points",
                    fontsize=fontsize, color=color, va="center", ha="left",
                    zorder=6)
    return n, best


def class_cells(writer, ms=(1, 2, 3, 4, 5, 6)):
    """Exact number of (size-m subset, position) cells per column class.

    At a position with k '1's among the N RAM samples, C(N-k, m) subsets are all
    '0', C(k, m) are all '1' and the rest are mixed.  Returns
    {m: {"all '0': c0, "all '1'": c1, "mixed": cm}} summed over positions, plus
    the number of distinct positions that contribute to each class.
    """
    from math import comb
    from concord_io import load
    from ram_curve import resolve_truth, RAM_FILE
    ram = load(RAM_FILE[writer], writer)
    truth, _ = resolve_truth(writer, ram)
    N = len(ram)
    ks = [int(truth[p].sum()) for p in truth.columns]
    out = {}
    for m in ms:
        c0 = [comb(N - k, m) for k in ks]
        c1 = [comb(k, m) for k in ks]
        cm = [comb(N, m) - a - b for a, b in zip(c0, c1)]
        out[m] = {"all '0'": (sum(c0), sum(v > 0 for v in c0)),
                  "all '1'": (sum(c1), sum(v > 0 for v in c1)),
                  "mixed": (sum(cm), sum(v > 0 for v in cm))}
    return out
