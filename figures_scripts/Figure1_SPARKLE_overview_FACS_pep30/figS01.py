#!/usr/bin/env python3
"""
Figure S1 -- live-cell HaloTag pulse-chase benchmark of three constructs in U2OS cells
(HaloTag-only, HaloTag-Degron1, HaloTag-Degron2).

Generates one Illustrator-editable PDF:

  figS01_live-cell_HaloTag-degrons_benchmark.pdf

A grid with one row per construct (3 rows) and five columns, against chase time
(hours since the chase started):

  1-3. Per-cell HaloTag ligand / eGFP (whole-cell integrated intensities) for the
       three labeling conditions: JF646 -> 7-BRO (pulse only), 7-BRO -> JF549
       (chase only) and JF646 -> JF549 (pulse and chase). JF646 red, JF549 purple;
       mean +/- SEM over cells at each timepoint (shaded band), replicate well 1
       solid, replicate well 2 dashed. One y scale shared by all nine panels.
  4.   Degradation rate fit: per-replicate mean ln(JF549 / JF646 + 1) in the
       JF646 -> JF549 wells over the first four timepoints (t0, t1, t3, t4;
       0-4.4 h), with the OLS line through those means. Text: slope beta and
       t1/2 = ln2 / beta for each replicate.
  5.   Row 1: steady state = mean +/- SEM of per-cell JF646 / eGFP at t0, over the
       cells of the JF646 -> 7-BRO and JF646 -> JF549 wells (both replicates).
       Row 2: protein half-life = ln2 / beta, with beta the OLS slope of the
       per-timepoint mean ln(JF549 / JF646 + 1) over the cells of both replicate
       wells (t0-t4); error = SE of beta propagated to t1/2.
       Row 3: legend.

"7-BRO" is the non-fluorescent HaloTag ligand ("dark" in the data table).
Each timepoint is an independent sample of cells (new stage positions; cells
are not tracked). Each point sits at the mean chase time of its cells.

Input   (../../data/):
  live-cell_HaloTag-degrons/live-cell_pulse-chase_cells.csv   one row per kept cell
Output  (../../figures_output/Figure_S01/)

Run from anywhere:
  python figS01.py
Requires: numpy, pandas, scipy, matplotlib.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42          # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure1_SPARKLE_overview_FACS_pep30/
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
DATA = ROOT / "data"
OUT_DIR = ROOT / "figures_output" / "Figure_S01"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CELLS = DATA / "live-cell_HaloTag-degrons" / "live-cell_pulse-chase_cells.csv"

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"

# ── Constants ─────────────────────────────────────────────────────────────────
FIT_TPS = ["t0", "t1", "t3", "t4"]                 # beta fit: first ~4 h
RED, PURPLE = "#d8443c", "#9f5691"                 # JF646 / JF549
BLUE, GREEN, LTGREEN = "#1f6e9c", "#2b9b81", "#92c051"
DYE_COLOR = {"JF646": RED, "JF549": PURPLE}
CON_COLOR = {"HaloTag-only": BLUE, "HaloTag-Degron1": GREEN, "HaloTag-Degron2": LTGREEN}
REP_LS = {1: "-", 2: "--"}

CONSTRUCTS = ["HaloTag-only", "HaloTag-Degron1", "HaloTag-Degron2"]
ROW_NAME = {c: c.replace("-", "-\n", 1) for c in CONSTRUCTS}   # two-line labels

DEG = "JF646 -> dark (protein degradation)"        # condition labels in the data table
SYN = "dark -> JF549 (protein synthesis)"
JOINT = "JF646 -> JF549 (joint degradation and synthesis)"
# Plain-text titles (no mathtext), so each label stays one editable text object.
COND = [(DEG, "JF646 → 7-BRO"), (SYN, "7-BRO → JF549"), (JOINT, "JF646 → JF549")]
LNR = "ln_JF549_over_JF646_plus_1"

LW, MS = 1.8, 8.4                                  # data lines / markers
ERR_LW, CAP = 1.2, 3.5                             # error bars
EDGE_LW = 0.9                                      # spines, ticks
BAND_ALPHA = 0.20
FS = 13                                            # one font size for all text
XLAB = "Chase time (h)"


def set_style():
    apply_illustrator_rc(font=FONT)
    matplotlib.rcParams.update({
        "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
        "xtick.labelsize": FS, "ytick.labelsize": FS,
        "axes.linewidth": EDGE_LW, "xtick.major.width": EDGE_LW, "ytick.major.width": EDGE_LW,
        "xtick.major.size": 6, "ytick.major.size": 6,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def summary(g, col):
    """Per timepoint: mean chase time, mean and SEM of `col` over cells."""
    g = g.dropna(subset=[col])
    r = (g.groupby("timepoint")
          .agg(hours=("hours", "mean"), center=(col, "mean"), sem=(col, "sem"))
          .reset_index().sort_values("hours"))
    r["lower"], r["upper"] = r["center"] - r["sem"], r["center"] + r["sem"]
    return r


def draw(ax, p, color, rep, connect=True):
    ax.fill_between(p.hours, p.lower, p.upper, color=color,
                    alpha=BAND_ALPHA / 2 if color == "k" else BAND_ALPHA, lw=0, zorder=1)
    ax.plot(p.hours, p.center, ls=REP_LS[rep] if connect else "none", color=color, lw=LW,
            marker="o", ms=MS, mfc=color, mec=color, mew=0, zorder=3)


def steady_state(d, con):
    s = d[(d.construct == con) & (d.timepoint == "t0") &
          d.condition.isin([DEG, JOINT])]["JF646_over_GFP"].dropna()
    return s.mean(), s.sem()


def pooled_beta(d, con):
    g = d[(d.construct == con) & (d.condition == JOINT) & d.timepoint.isin(FIT_TPS)].dropna(subset=[LNR])
    t = g.groupby("timepoint").agg(h=("hours", "mean"), m=(LNR, "mean")).sort_values("h")
    lr = stats.linregress(t.h.to_numpy(), t.m.to_numpy())
    return lr.slope, lr.stderr


def bars(ax, vals, errs, ylabel, title):
    x = np.arange(len(CONSTRUCTS))
    ax.bar(x, vals, 0.6, yerr=errs, capsize=CAP, color=[CON_COLOR[c] for c in CONSTRUCTS],
           edgecolor="none", lw=0, error_kw=dict(lw=ERR_LW, capthick=ERR_LW, ecolor="0.25"))
    ax.set_xticks(x)
    ax.set_xticklabels([ROW_NAME[c] for c in CONSTRUCTS])
    ax.set_xlim(-0.6, len(CONSTRUCTS) - 0.4)
    ax.set_ylim(0, max(v + e for v, e in zip(vals, errs)) * 1.18)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def main():
    set_style()
    d = pd.read_csv(CELLS).rename(columns={"hours_since_chase_well_mean": "hours"})
    d_fit = d[d.timepoint.isin(FIT_TPS)]
    fig, axes = plt.subplots(3, 5, figsize=(24.0, 4.6 * 3 + 1.0), squeeze=False)

    # one y scale for the nine curve panels
    ymax = max(float(summary(d[(d.construct == con) & (d.condition == c) & (d.replicate == rep)],
                             f"{dye}_over_GFP").upper.max())
               for con in CONSTRUCTS for c, _ in COND for dye in DYE_COLOR for rep in (1, 2))
    xmax_curve = d.hours.max() * 1.05
    xmax_fit = d_fit.hours.max() * 1.08

    for j, con in enumerate(CONSTRUCTS):
        # columns 1-3: pulse-chase curves
        for i, (cond, title) in enumerate(COND):
            ax = axes[j][i]
            for dye in ("JF646", "JF549"):
                for rep in (1, 2):
                    g = d[(d.construct == con) & (d.condition == cond) & (d.replicate == rep)]
                    draw(ax, summary(g, f"{dye}_over_GFP"), DYE_COLOR[dye], rep)
            ax.set_xlim(-0.5, xmax_curve)
            ax.set_ylim(0, ymax * 1.08)
            if j == 0:
                ax.set_title(title)
            if i == 0:
                ax.set_ylabel("HaloTag ligand / eGFP per cell")
            ax.set_xlabel(XLAB)

        # column 4: per-replicate degradation rate fit
        ax = axes[j][3]
        txt, ytop = [], 0.0
        for rep in (1, 2):
            g = d_fit[(d_fit.construct == con) & (d_fit.condition == JOINT) & (d_fit.replicate == rep)]
            p = summary(g, LNR)
            draw(ax, p, "k", rep, connect=False)
            lr = stats.linregress(p.hours.to_numpy(), p.center.to_numpy())
            xs = np.linspace(0, p.hours.max(), 50)
            ax.plot(xs, lr.intercept + lr.slope * xs, REP_LS[rep], color=BLUE, lw=LW, zorder=4)
            ytop = max(ytop, float(p.upper.max()), float(lr.intercept + lr.slope * xs[-1]))
            txt.append(f"Rep {rep}: β={lr.slope:.2f} 1/h, t½={np.log(2) / lr.slope:.1f} h")
        ax.text(0.03, 0.97, "\n".join(txt), transform=ax.transAxes, va="top", ha="left",
                linespacing=1.4)
        ax.set_xlim(-0.3, xmax_fit)
        ax.set_ylim(0, ytop * 1.45)
        if j == 0:
            ax.set_title("Degradation rate fit\nln(JF549 / JF646 + 1)")
        ax.set_ylabel("ln(JF549 / JF646 + 1)")
        ax.set_xlabel(XLAB)

        axes[j][0].annotate(ROW_NAME[con], xy=(-0.30, 0.5), xycoords="axes fraction", ha="right",
                            va="center", multialignment="center")

    # column 5: steady state, half-life, legend
    ss = {c: steady_state(d, c) for c in CONSTRUCTS}
    beta = {c: pooled_beta(d, c) for c in CONSTRUCTS}
    bars(axes[0][4], [ss[c][0] for c in CONSTRUCTS], [ss[c][1] for c in CONSTRUCTS],
         "Steady-state JF646/eGFP", "Steady state")
    bars(axes[1][4], [np.log(2) / beta[c][0] for c in CONSTRUCTS],
         [np.log(2) * beta[c][1] / beta[c][0] ** 2 for c in CONSTRUCTS],
         "Protein half-life t½ (h)", "Protein half-life")

    for ax in axes.ravel():
        ax.set_box_aspect(1)
        ax.tick_params(labelleft=True, labelbottom=True)

    handles = ([Line2D([], [], color=DYE_COLOR[k], lw=LW, marker="o", ms=MS, mew=0, label=k)
                for k in ("JF646", "JF549")]
               + [Line2D([], [], color=BLUE, lw=LW, label="Linear fit")]
               + [Line2D([], [], color="k", lw=LW, ls=REP_LS[r], label=f"Replicate {r}") for r in (1, 2)])
    lax = axes[2][4]
    lax.axis("off")
    lax.legend(handles=handles, loc="center", frameon=False, handlelength=2.6, labelspacing=0.9)
    fig.tight_layout(rect=[0.02, 0, 1, 1], w_pad=1.4, h_pad=1.2)

    savefig_illustrator(fig, OUT_DIR / "figS01_live-cell_HaloTag-degrons_benchmark", formats=("pdf",))
    plt.close(fig)
    for c in CONSTRUCTS:
        b, se = beta[c]
        print(f"{c}: steady state {ss[c][0]:.3f} ± {ss[c][1]:.3f}; beta {b:.4f} ± {se:.4f} 1/h; "
              f"t1/2 {np.log(2) / b:.2f} h")


if __name__ == "__main__":
    main()
