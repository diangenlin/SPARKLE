#!/usr/bin/env python3
"""
Figure S4 -- OPS coverage of the TF isoform library in each condition.

Generates the Figure S4 panels, in this order, as Illustrator-editable PDFs:

  1. figS04_ops_qc_cells_per_orf_all_conditions.pdf
       Distribution of the number of cells mapped per ORF.
  2. figS04_ops_qc_isoform_histogram_min5cells_all_conditions.pdf
       Number of genes by the number of their isoforms (ORFs) detected.

Each figure has one panel per condition, left to right: steady state, 30, 60 and
120 min. Only library ORFs with >= 5 mapped cells in a condition are counted for
that condition. Panels within a figure share their axes.

Inputs  (../../data/OPS_TF_isoforms/):
  ops_all_conditions_orf_features.tsv  one row per library ORF detected in a condition
                                       (condition, TFORF_ID, cell_count, ...)
  TF_isoform_barcode.csv            TFORF_ID -> gene
Output  (../../figures_output/Figure_S04/)

Run from anywhere:
  python figS04.py
Requires: numpy, pandas, matplotlib.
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
from matplotlib.transforms import blended_transform_factory

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure2_.../
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
OPS = ROOT / "data" / "OPS_TF_isoforms"
OUT_DIR = ROOT / "figures_output" / "Figure_S04"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_CONDITIONS = OPS / "ops_all_conditions_orf_features.tsv"
BARCODES = OPS / "TF_isoform_barcode.csv"

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"

MIN_CELLS = 5
BAR_COLOR = "#1f6e9c"
CONDITIONS = {"steady_state": "Steady state", "30min": "30 min",   # panel order
              "60min": "60 min", "120min": "120 min"}


def save_pdf(fig, name):
    """Save `fig` as OUT_DIR/figS04_<name>.pdf and check the PDF text is editable."""
    savefig_illustrator(fig, OUT_DIR / f"figS04_{name}", formats=("pdf",))
    plt.close(fig)


def load_conditions():
    """{condition: ORFs with >= MIN_CELLS cells (TFORF_ID, gene, cell_count)}."""
    gene = pd.read_csv(BARCODES, usecols=["TFORF_ID", "gene"]).set_index("TFORF_ID")["gene"]
    df = pd.read_csv(ALL_CONDITIONS, sep="\t", usecols=["condition", "TFORF_ID", "cell_count"])
    df["gene"] = df["TFORF_ID"].map(gene)
    assert df["gene"].notna().all()
    df = df[df["cell_count"] >= MIN_CELLS]
    return {p: df[df["condition"] == p] for p in CONDITIONS}


def style_axes(ax, title):
    """Condition title, open axes with thick lines and ticks."""
    ax.set_title(title, fontsize=10, pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ax.spines.values():
        sp.set_linewidth(1.6)
    ax.tick_params(axis="both", length=6, width=1.6, direction="out", labelsize=9)


def summary_text(d):
    """Gene / ORF / cell totals shown in each panel."""
    return (f"{d['gene'].nunique():,} genes\n{len(d):,} ORFs\n"
            f"{int(d['cell_count'].sum()):,} cells\n(ORFs ≥{MIN_CELLS} cells)")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 1 -- cells per ORF
# ══════════════════════════════════════════════════════════════════════════════
def panel_1_cells_per_orf(conditions):
    """Histogram of cells per ORF (35 log-spaced bins shared by all conditions),
    with the median (dashed) and mean (dotted) marked."""
    xmax = max(d["cell_count"].max() for d in conditions.values()) * 1.05
    bins = np.logspace(np.log10(MIN_CELLS), np.log10(xmax), 36)
    ymax = max(np.histogram(d["cell_count"], bins=bins)[0].max()
               for d in conditions.values()) * 1.35            # headroom for labels
    major = [10 ** e for e in range(1, 6) if 10 ** e <= xmax]

    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(4 * len(CONDITIONS), 4), sharey=True,
                             constrained_layout=True)
    for i, (ax, (condition, title)) in enumerate(zip(axes, CONDITIONS.items())):
        d = conditions[condition]
        counts = d["cell_count"].to_numpy()
        med, mean = float(np.median(counts)), float(np.mean(counts))
        ax.hist(counts, bins=bins, color=BAR_COLOR, edgecolor="none", zorder=2)
        ax.set_ylim(0, ymax)

        tr = blended_transform_factory(ax.transData, ax.transAxes)
        ax.axvline(med, color="black", ls="--", lw=2.6, zorder=3)
        ax.text(med / 1.15, 0.97, f"median = {med:.0f}", transform=tr, ha="right", va="top",
                fontsize=8)
        ax.axvline(mean, color="black", ls=":", lw=2.6, zorder=3)
        ax.text(mean * 1.15, 0.97, f"mean = {mean:.0f}", transform=tr, ha="left", va="top",
                fontsize=8)
        ax.text(0.99, 0.86, summary_text(d), transform=ax.transAxes, ha="right", va="top",
                fontsize=8)

        ax.set_xscale("log")
        ax.set_xlim(bins[0] / 1.25, xmax)
        # plain-text tick labels (the default 10^n labels are mathtext)
        ax.xaxis.set_major_locator(ticker.FixedLocator(major))
        ax.xaxis.set_major_formatter(ticker.FixedFormatter([str(t) for t in major]))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlabel("Number of cells mapped per ORF", fontsize=10, labelpad=6)
        if i == 0:
            ax.set_ylabel("Number of ORFs", fontsize=10, labelpad=6)
        ax.tick_params(axis="y", labelleft=True)
        style_axes(ax, title)
        ax.tick_params(axis="x", which="minor", length=3, width=1.0, direction="out")
    save_pdf(fig, "ops_qc_cells_per_orf_all_conditions")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 2 -- isoforms detected per gene
# ══════════════════════════════════════════════════════════════════════════════
def panel_2_isoforms_per_gene(conditions):
    """Genes per number of detected ORFs (1-9 individually, >= 10 pooled)."""
    labels = [str(k) for k in range(1, 10)] + ["≥10"]
    bar_w, spacing = 0.55, 0.72
    x = [i * spacing for i in range(len(labels))]
    y_max = 750

    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(4 * len(CONDITIONS), 4), sharey=True,
                             constrained_layout=True)
    for i, (ax, (condition, title)) in enumerate(zip(axes, CONDITIONS.items())):
        d = conditions[condition]
        per_gene = d.groupby("gene").size()
        counts = [int((per_gene == k).sum()) for k in range(1, 10)] + [int((per_gene >= 10).sum())]
        ax.bar(x, counts, color=BAR_COLOR, width=bar_w, edgecolor="none", zorder=2)
        for xi, c in zip(x, counts):
            if c > 0:
                ax.text(xi, c + y_max * 0.012, str(c), ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_xlabel("Number of isoforms per gene", fontsize=10, labelpad=6)
        if i == 0:
            ax.set_ylabel("Number of genes", fontsize=10, labelpad=6)
        ax.tick_params(axis="y", labelleft=True)
        ax.set_xlim(-bar_w, x[-1] + bar_w)
        ax.set_ylim(0, y_max)
        ax.set_yticks([0, 200, 400, 600])
        ax.text(0.97, 0.95, summary_text(d), transform=ax.transAxes, ha="right", va="top",
                fontsize=8)
        style_axes(ax, title)
    save_pdf(fig, "ops_qc_isoform_histogram_min5cells_all_conditions")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    apply_illustrator_rc(font=FONT)
    per_condition = load_conditions()
    panel_1_cells_per_orf(per_condition)
    panel_2_isoforms_per_gene(per_condition)
