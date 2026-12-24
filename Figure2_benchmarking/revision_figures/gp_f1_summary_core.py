"""Shared machinery for the per-dataset "average F1 per GP" summary panels.

One core, several datasets -- as ``plot_scgraph_bars.py`` serves all four scGraph datasets
from one file -- so panels that sit next to each other share one aggregation, palette and
layout.

What a dataset script has to supply
-----------------------------------
A tidy DataFrame of per-class F1 scores, one row per (method, GP, replicate, class):

    method        display name, e.g. "tripso (Geneformer-512)" or "Expimap"
    method_key    palette key: "tripso" / "Expimap" / "Spectra"
    source        where the row came from (a run dir or seed label), for the CSV only
    gp            GP key as the dataset names it, e.g. "MAPK_all" / "WNT"
    gp_label      how it should read on the figure, e.g. "MAPK (all)" / "WNT (Ciliated
                  vs Secretory)"
    replicate     the replicate axis -- a model seed on one dataset, a training run on
                  another. Whatever it is, the sd below is a spread across these.
    output_class  the class the F1 belongs to
    f1            the score

Everything else -- the palette, the aggregation, the figure -- lives here.

The two aggregations
--------------------
``per_class_table``  one row per (gp, class, method): mean, sd and the per-replicate values.
                     This is the supplementary table; it keeps every GP and class the
                     dataset script loaded, whether or not the figure plots it.
``summary_table``    one row per (method, plotted GP): each replicate is first collapsed to
                     the unweighted mean over that GP's classes, and the mean/sd are taken
                     over those replicate values. Class-mean first, replicate-mean second,
                     so the dots are genuine independent replicates and the sd is a
                     replicate sd. Averaging the other way round gives the same bar when
                     every replicate has every class, but a meaningless spread.

The figure
----------
figsize 4x4. x = method, one bar per GP within each method. **Colour encodes method**
(``perturbseq/plot_f1_cell.py``'s palette verbatim, tripso darkest) so a method keeps one
colour across every F1 panel; that leaves GP without a colour channel, so the
bars inside a group are separated by **fill** -- solid for the first plotted GP, hatched for
the second. Hatch survives greyscale, print and CVD, and the legend names both.

A bar with fewer than the expected number of replicates is annotated ``n=``; a bar with one
replicate is drawn with NO error bar, since a zero-length one reads as measured-and-zero.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402
from matplotlib.patches import Patch     # noqa: E402

matplotlib.rcParams["pdf.fonttype"] = 42       # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["hatch.linewidth"] = 0.7   # the GP fill pattern, see HATCHES

HERE = os.path.dirname(os.path.abspath(__file__))

# Method palette, lifted verbatim from perturbseq/plot_f1_cell.py (which took it from
# plot_f1.ipynb), so every F1 panel gives a method the same colour.
# ``tripso`` is one key for every tripso arm: only one arm is ever on a figure, and giving
# arms different colours would imply they are different methods rather than different
# initialisations of one.
PALETTE = {"tripso": "#25527c", "Expimap": "#9eadcc", "Spectra": "#c1dbed"}

# Fill patterns in plotted-GP order. None = solid.
HATCHES = [None, "///", "\\\\\\"]

# Dot rim, reused from plot_scgraph_bars so the replicate-dot convention is identical
# across the panels.
DOT_COLOR = "#17325C"

N_REPS_EXPECTED = 3


def hatch_ink(fill):
    """Hatch colour for a bar of this fill: white on the dark step, dark ink on the light.

    matplotlib draws a hatch in the patch's *edge* colour, and the method palette spans
    L* ~30 (tripso navy) to ~85 (Spectra), so no single hatch ink is visible on all three.
    Picking per fill by relative luminance keeps the texture legible on every bar; the edge
    is only ever seen as the hatch, since the bars are drawn with linewidth 0.
    """
    r, g, b = (int(fill[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "white" if lum < 0.35 else DOT_COLOR


# ── Aggregation ──────────────────────────────────────────────────────────────

def _agg(vals, reps):
    """mean / sd / joined replicate values for one group. ddof=0 -- these are the runs
    that exist, not a sample from a larger pool, and the reference figures' error bars are
    population sd too."""
    return {
        "n_reps": len(vals),
        "replicates": ";".join(str(r) for r in reps),
        "f1_mean": float(np.mean(vals)) if len(vals) else np.nan,
        "f1_sd": float(np.std(vals)) if len(vals) > 1 else np.nan,
        "f1_per_replicate": ";".join(f"{v:.4f}" for v in vals),
    }


def per_class_table(df):
    """One row per (gp, class, method): the supplementary table over everything loaded."""
    rows = []
    for (gp, cls, method), g in df.groupby(["gp", "output_class", "method"], sort=False):
        g = g.sort_values("replicate")
        rows.append({"gp": gp, "gp_label": g["gp_label"].iloc[0], "output_class": cls,
                     "method": method, "source": ";".join(map(str, g["source"].unique())),
                     **_agg(g["f1"].to_numpy(), g["replicate"])})
    out = pd.DataFrame(rows)
    return out.sort_values(["gp", "output_class", "method"]).reset_index(drop=True)


def summary_table(df, plot_gps, methods):
    """One row per (method, plotted GP): class-mean per replicate, then mean/sd over those.

    ``methods`` fixes the x-axis order; ``plot_gps`` fixes the bar order within a group.
    """
    rows = []
    for method in methods:
        for gp in plot_gps:
            g = df[(df["method"] == method) & (df["gp"] == gp)]
            # Class-mean within each replicate first -- see the module docstring.
            per_rep = g.groupby("replicate")["f1"].mean().sort_index()
            classes = sorted(g["output_class"].unique())
            rows.append({
                "method": method, "gp": gp,
                "gp_label": g["gp_label"].iloc[0] if len(g) else gp,
                "n_classes": len(classes), "classes": ";".join(classes),
                **_agg(per_rep.to_numpy(), per_rep.index),
            })
    return pd.DataFrame(rows)


# ── Figure ───────────────────────────────────────────────────────────────────

def build_figure(summary, methods, plot_gps, method_keys, title, out_stem,
                 ylabel="Mean F1 over the GP's classes", ylim01=False, axis_labels=None,
                 footnote=None):
    """The 4x4 grouped-bar figure. Writes ``{out_stem}.pdf`` and ``.png``.

    ``method_keys`` maps each display name to its palette key; ``axis_labels`` optionally
    overrides the x tick text (e.g. to break a long name over two lines).

    ``footnote`` prints a small caveat under the axes. It exists for caveats that would
    change how the bars should be read and must therefore travel WITH the figure rather
    than living only in a caption the figure can be separated from -- e.g. the endometrium
    panel's unaligned test splits (``--baselines legacy``).
    """
    axis_labels = axis_labels or {}
    labels = [axis_labels.get(m, m) for m in methods]
    colors = [PALETTE[method_keys[m]] for m in methods]
    inks = [hatch_ink(c) for c in colors]

    # Bars within a group are ADJACENT: centres one bar-width apart, so the group spans
    # n*width and the gap to the next group is 1 - n*width. At n=2, width 0.36 gives a
    # 0.72-wide group and a 0.28 gap -- the grouping reads without a separator. Spacing the
    # centres by anything more than `width` opens a hole inside the group and closes the
    # one between groups, which reads as the wrong pairing.
    n_gp = len(plot_gps)
    width = 0.36 if n_gp <= 2 else 0.78 / n_gp
    offsets = (np.arange(n_gp) - (n_gp - 1) / 2) * width
    x = np.arange(len(methods))
    rng = np.random.default_rng(0)      # jitter only, fixed so re-runs cannot move dots

    fig, ax = plt.subplots(figsize=(4, 4))
    tops = []

    for gi, gp in enumerate(plot_gps):
        vals, errs, per_rep, n_reps = [], [], [], []
        for method in methods:
            row = summary[(summary["method"] == method) & (summary["gp"] == gp)].iloc[0]
            vals.append(row["f1_mean"])
            # NaN, not 0: a single-replicate bar has no measured spread, and a zero-length
            # error bar with caps reads as "measured, and it was zero". matplotlib skips a
            # NaN error entirely, so the bar is left bare and its n= mark explains why.
            errs.append(row["f1_sd"])
            per_rep.append([float(v) for v in row["f1_per_replicate"].split(";") if v])
            n_reps.append(int(row["n_reps"]))

        pos = x + offsets[gi]
        # linewidth 0: the edge colour is here only to tint the hatch (matplotlib has no
        # separate hatch colour), so no bar gains a visible outline.
        ax.bar(pos, vals, width=width, color=colors, hatch=HATCHES[gi % len(HATCHES)],
               edgecolor=inks, linewidth=0, zorder=2,
               yerr=errs, capsize=2.5, error_kw=dict(lw=0.8, ecolor="0.25", zorder=3))

        for xi, rep_vals in enumerate(per_rep):
            if len(rep_vals) < 2:
                continue        # a single-replicate bar gets no dot cloud, only its n= mark
            # White fill, dark rim: the dots land on their own bar, and a solid dark fill
            # vanishes into the navy step. Same convention as the scGraph bar figures.
            ax.scatter(pos[xi] + rng.uniform(-0.09, 0.09, size=len(rep_vals)), rep_vals,
                       s=16, facecolor="white", edgecolor=DOT_COLOR, linewidths=0.9,
                       zorder=4)
            tops.extend(rep_vals)
        tops.extend(v + np.nan_to_num(e) for v, e in zip(vals, errs) if np.isfinite(v))

        for xi, (v, k) in enumerate(zip(vals, n_reps)):
            if k >= N_REPS_EXPECTED or k == 0 or not np.isfinite(v):
                continue
            ax.annotate(f"n={k}", (pos[xi], v), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7, color="0.25")

    # 28% headroom for the legend, but never past 1.0: F1 is bounded, and an axis running
    # to 1.2 invites the reader to think the scale has somewhere left to go. Where the cap
    # bites (endometrium, bars at ~0.95) the legend still clears the bars, because the
    # tallest bars are on the left and the legend sits over the shortest ones on the right.
    ax.set_ylim(0, 1) if ylim01 else ax.set_ylim(0, min(max(tops) * 1.28, 1.0))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlim(-0.6, len(methods) - 0.4)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(axis="y", labelsize=9, color="0.6")
    ax.grid(axis="y", color="0.9", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("0.6")

    # The GP key is neutral grey: colour already means method, so a coloured swatch here
    # would claim a second meaning for it. Only the fill pattern is being named.
    gp_labels = {gp: summary.loc[summary["gp"] == gp, "gp_label"].iloc[0]
                 for gp in plot_gps}
    handles = [Patch(facecolor="0.80", edgecolor=DOT_COLOR, linewidth=0,
                     hatch=HATCHES[gi % len(HATCHES)], label=gp_labels[gp])
               for gi, gp in enumerate(plot_gps)]
    handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
                          markeredgecolor=DOT_COLOR, markeredgewidth=0.9, markersize=5,
                          label="individual replicates"))
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=8,
              handlelength=1.4, borderaxespad=0.2, labelspacing=0.3)
    ax.set_title(title, fontsize=10, pad=6)
    fig.tight_layout()
    if footnote:
        # Placed in figure coordinates under the axes, after tight_layout so it cannot be
        # cropped into; bbox_inches='tight' then grows the canvas to include it.
        # No wrap=True: it re-flows against the figure width and fights the explicit line
        # breaks the caller wrote, producing ragged half-lines. The caller owns the breaks.
        fig.text(0.0, -0.01, footnote, fontsize=6.5, color="0.30", ha="left", va="top",
                 linespacing=1.4)

    for ext in ("pdf", "png"):
        path = f"{out_stem}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"  [ok] {os.path.basename(path)}")
    plt.close(fig)
