#!/usr/bin/env python3
"""
Figure S5 -- TF co-localization with DAPI, Fibrillarin and TOMM20, and N/C by DBD family.

Generates the Figure S5 panels, in this order, as Illustrator-editable PDFs:

  1. figS05_dapi_coloc_rankplot_top25.pdf
  2. figS05_fibrillarin_coloc_rankplot_top25.pdf
  3. figS05_tomm20_coloc_rankplot_top25.pdf
  4. figS05_nuccyto_boxplot_by_dbd_family.pdf

Each is a rank plot of the 1,793 steady-state ORFs by one co-localization
metric: per cell, the Pearson correlation between the TF (mNeonGreen) and a
marker channel within the given compartment; per ORF, the median over its cells.

  DAPI         nucleus_correlation_PacBlue_mNeonGreen   (nucleus)
  Fibrillarin  nucleus_correlation_AF647_mNeonGreen     (nucleus)
  TOMM20       cell_correlation_AF555_mNeonGreen        (whole cell)

The top 25 ORFs are drawn in red and labeled with their isoform name; ORFs
TFORF1960-1964 (annotated to CUX1) encode the CASP golgin and are labeled
"CASP (CUX1-n)".

Panel 4 is a box plot of log2(N/C) (nuclear / cytoplasmic mNeonGreen mean) for the
1,793 steady-state ORFs by DNA-binding-domain (DBD) family: one box per family with
>= 10 ORFs (ordered by median, most nuclear first), then "Other" (smaller families
and ORFs without a DBD annotation) and "Unknown". Dashed line: median of all ORFs.
Test (same as Figure 3 B): each named family vs the ORFs of the other named families
pooled, two-sided Mann-Whitney U at the ORF level, Benjamini-Hochberg FDR across the
named families; "Other" and "Unknown" are not tested and are left out of the
comparison group. Black outline and stars = q < 0.05 (* < 0.05, ** < 0.01, *** < 0.001).

Inputs  (../../data/):
  OPS_TF_isoforms/ops_steady_state_orf_profiles.tsv   per-ORF features
  TF_isoform_master_table.csv                         TFORF_ID -> isoform_name, DBD
Output  (../../figures_output/Figure_S05/)

Run from anywhere:
  python figS05.py
Requires: numpy, pandas, scipy, statsmodels, matplotlib.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42          # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure2_.../
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
DATA = ROOT / "data"
OUT_DIR = ROOT / "figures_output" / "Figure_S05"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROFILES = DATA / "OPS_TF_isoforms" / "ops_steady_state_orf_profiles.tsv"
MASTER = DATA / "TF_isoform_master_table.csv"

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"

N_TOP = 25
# figure name: (metric column, y-axis label)
SETS = {"dapi": ("nucleus_correlation_PacBlue_mNeonGreen", "Median per-cell Pearson r\n(TF vs DAPI, nuclear)"),
        "fibrillarin": ("nucleus_correlation_AF647_mNeonGreen",
                        "Median per-cell Pearson r\n(TF vs Fibrillarin, nuclear)"),
        "tomm20": ("cell_correlation_AF555_mNeonGreen", "Median per-cell Pearson r\n(TF vs TOMM20, whole cell)")}

# Layout, in inches: square axes with a column of 25 labels on the right.
FIG_W, FIG_H = 6.0, 5.0
AX_X0, AX_Y0, AX_SIZE = 0.66, 0.78, 2.629
LABEL_GAP = 0.12                 # axes edge -> label column
FONT_SIZE = 9
LINE_GAP = 1.15                  # label pitch, in text heights
GRAY, GRAY_ALPHA = "#999999", 0.25
RED, RED_ALPHA = "#d8443c", 0.5

# DBD-family box plot
MIN_ORFS = 10                    # families with fewer ORFs go into "Other"
BOX_COLOR = "#1f6e9c"            # named DBD families
CATCH_COLOR = "#aaaaaa"          # the "Other" / "Unknown" boxes
CATCH_ALL = ["Other", "Unknown"]


def load_orfs():
    """Steady-state ORFs with their isoform label and the three metrics."""
    cols = ["gene_id"] + [c for c, _ in SETS.values()]
    df = pd.read_csv(PROFILES, sep="\t", usecols=cols)
    names = pd.read_csv(MASTER, usecols=["TFORF_ID", "isoform_name"])
    df = df.merge(names.rename(columns={"TFORF_ID": "gene_id"}), on="gene_id",
                  how="left", validate="1:1")
    casp = df["gene_id"].isin({f"TFORF{n}" for n in range(1960, 1965)})
    df["label"] = df["isoform_name"].where(~casp, "CASP (" + df["isoform_name"] + ")")
    assert df["label"].notna().all()
    return df


def place_labels(fig, ax, top, col):
    """Stack the top-ORF labels right of the axes, joined to their dots by leader lines."""
    probe = fig.text(0, 0, "Ag", fontsize=FONT_SIZE)
    fig.canvas.draw()
    pitch = probe.get_window_extent().height / fig.dpi * LINE_GAP
    probe.remove()
    ys = AX_Y0 + AX_SIZE / 2 + (np.arange(len(top))[::-1] - (len(top) - 1) / 2) * pitch
    x_in = AX_X0 + AX_SIZE + LABEL_GAP

    def to_axes(x, y):                             # inches -> axes fraction
        return (x - AX_X0) / AX_SIZE, (y - AX_Y0) / AX_SIZE

    for y, (_, r) in zip(ys, top.iterrows()):
        ax.text(*to_axes(x_in, y), r["label"], transform=ax.transAxes, ha="left",
                va="center", fontsize=FONT_SIZE, color="0.1", zorder=6, clip_on=False)
        ax.annotate("", xy=(r["rank"], r[col]), xycoords="data",
                    xytext=to_axes(x_in - 0.02, y), textcoords="axes fraction",
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color="0.45", lw=0.4, shrinkA=0, shrinkB=3))


def panel_coloc_rankplot(orfs, key):
    """ORFs ranked by one co-localization metric (high -> low); top 25 in red
    and labeled. Dashed line at r = 0 when the axis goes below 0."""
    col, ylabel = SETS[key]
    d = orfs.dropna(subset=[col]).sort_values(col, ascending=False).reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)
    top, rest = d.head(N_TOP), d.iloc[N_TOP:]

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([AX_X0 / FIG_W, AX_Y0 / FIG_H, AX_SIZE / FIG_W, AX_SIZE / FIG_H])
    ax.scatter(rest["rank"], rest[col], s=20, c=GRAY, alpha=GRAY_ALPHA, edgecolors="none",
               zorder=2)
    ax.scatter(top["rank"], top[col], s=36, c=RED, alpha=RED_ALPHA, edgecolors="none", zorder=4)
    lo = d[col].min()
    y_lo = lo - 0.05 * (1.0 - lo)
    ax.set_ylim(y_lo, 1.0)
    if y_lo < 0:
        ax.axhline(0, color="0.6", ls="--", lw=1, zorder=1)
    ax.set_xlim(-0.02 * len(d), 1.02 * len(d))
    ax.set_xlabel("Rank", fontsize=FONT_SIZE, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=FONT_SIZE, labelpad=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", length=3, direction="out")
    place_labels(fig, ax, top, col)
    savefig_illustrator(fig, OUT_DIR / f"figS05_{key}_coloc_rankplot_top25", formats=("pdf",))
    plt.close(fig)


def panel_nuccyto_boxplot_by_dbd_family():
    """log2(N/C) per DBD family with >= MIN_ORFS ORFs, ordered by median (most
    nuclear first); Other and Unknown last, after a dotted separator."""
    df = pd.read_csv(PROFILES, sep="\t",
                     usecols=["gene_id", "nucleus_mNeonGreen_mean", "cytoplasm_mNeonGreen_mean"])
    dbd = pd.read_csv(MASTER, usecols=["TFORF_ID", "DBD"])
    df = df.merge(dbd.rename(columns={"TFORF_ID": "gene_id"}), on="gene_id", how="left",
                  validate="1:1")
    df["log2_nc"] = np.log2(df["nucleus_mNeonGreen_mean"] / df["cytoplasm_mNeonGreen_mean"])
    median_all = df["log2_nc"].median()

    counts = df.loc[df["DBD"].notna() & (df["DBD"] != "Unknown"), "DBD"].value_counts()
    keep = counts[counts >= MIN_ORFS].index
    df["family"] = df["DBD"].apply(lambda x: x if x in keep else ("Unknown" if x == "Unknown" else "Other"))
    medians = df[df["family"].isin(keep)].groupby("family")["log2_nc"].median()
    order = list(medians.sort_values(ascending=False).index) + CATCH_ALL
    n_named = len(order) - len(CATCH_ALL)
    groups = [df.loc[df["family"] == f, "log2_nc"].to_numpy() for f in order]

    # ORF-level Mann-Whitney of each named family vs the ORFs of the other named families,
    # BH-corrected across the named families -- the same test as Figure 3 B. Other and
    # Unknown are not tested and are left out of the comparison group.
    named = df[df["family"].isin(keep)]
    p_raw = [stats.mannwhitneyu(named.loc[named["family"] == f, "log2_nc"],
                                named.loc[named["family"] != f, "log2_nc"],
                                alternative="two-sided").pvalue for f in keep]
    q = dict(zip(keep, multipletests(p_raw, method="fdr_bh")[1]))
    print("S5 DBD families: ORF-level Mann-Whitney vs the other named families, BH-FDR over "
          f"{len(keep)} families ({len(named):,} ORFs); q < 0.05: "
          + ", ".join(f"{f} ({q[f]:.2g})" for f in order if q.get(f, 1) < 0.05))
    stars = ["" if q.get(f, 1) >= 0.05 else "***" if q[f] < 1e-3 else "**" if q[f] < 1e-2 else "*"
             for f in order]

    x_lo, x_hi = -0.6, len(order) - 0.4
    fig, ax = plt.subplots(figsize=(9.0, 4.6), constrained_layout=True)
    ax.hlines(median_all, x_lo, x_hi, color="#808080", lw=1.2, ls="--", zorder=1)
    ax.text(len(order) - 0.2, median_all, f" TF-wide median = {median_all:.2f}",
            ha="left", va="center", fontsize=7, color="#808080")
    bp = ax.boxplot(groups, positions=range(len(order)), widths=0.62, patch_artist=True,
                    showfliers=False, zorder=3, medianprops=dict(color="white", lw=1.6))
    for i, color in enumerate([BOX_COLOR] * n_named + [CATCH_COLOR] * len(CATCH_ALL)):
        edge, lw = ("black", 1.6) if stars[i] else (color, 0.8)    # black outline = q < 0.05
        bp["boxes"][i].set(facecolor=color, edgecolor=edge, linewidth=lw)
        for part in bp["whiskers"][2 * i:2 * i + 2] + bp["caps"][2 * i:2 * i + 2]:
            part.set(color=edge, linewidth=lw * 0.85 if stars[i] else 1.0)
    ax.axvline(n_named - 0.5, color="#cccccc", lw=0.8, ls=":", zorder=1)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{f} (n={len(g):,})" for f, g in zip(order, groups)],
                       rotation=40, ha="right", fontsize=7.5)
    ax.set_ylabel("Steady-state log2(N/C)", fontsize=10, labelpad=6)
    ax.set_xlim(x_lo, len(order) + 2.6)            # right margin holds the median label
    ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["bottom"].set_bounds(x_lo, x_hi)
    ax.tick_params(axis="y", labelsize=9)
    ax.tick_params(axis="x", length=4, width=1.0, direction="out")

    # Stars above the upper whisker of each significant family (outliers are not drawn)
    tops = [bp["caps"][2 * i + 1].get_ydata()[0] for i in range(len(order))]
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, max(y1, max(tops) + 0.08 * (y1 - y0)))
    y_span = ax.get_ylim()[1] - ax.get_ylim()[0]
    for i, st in enumerate(stars):
        if st:
            ax.text(i, tops[i] + 0.025 * y_span, st, ha="center", va="bottom", fontsize=9)
    savefig_illustrator(fig, OUT_DIR / "figS05_nuccyto_boxplot_by_dbd_family", formats=("pdf",))
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    apply_illustrator_rc(font=FONT)
    orf_table = load_orfs()
    for name in SETS:                              # dapi, fibrillarin, tomm20
        panel_coloc_rankplot(orf_table, name)
    panel_nuccyto_boxplot_by_dbd_family()
