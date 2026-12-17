#!/usr/bin/env python3
"""
Figure S3 -- TF isoform library: isoforms per gene and their expression in GTEx.

Generates the Figure S3 panels, in this order, as Illustrator-editable PDFs:

  1. figS03_TF_library_isoform_histogram.pdf
       Number of library ORFs (isoforms) per gene.
  2. figS03_gtex_isoform_expression.pdf
       Left:  peak GTEx expression of each alternative isoform vs its gene's
              reference isoform.
       Right: genes whose most-expressed library isoform is the reference in every
              tissue, an alternative in every tissue, or differs between tissues.
  3. figS03_gtex_isoform_heatmap.pdf
       Expression of every library isoform of 8 genes across 54 GTEx tissues.

GTEx values: per ORF and tissue, the median across samples of the summed TPM of
all GENCODE v26 transcripts encoding a protein identical to the ORF (GTEx v8;
RNA level). ORFs without a matching transcript are left out, not set to 0.

Inputs  (../../data/):
  TF_isoform_master_table.csv
  OPS_TF_isoforms/TF_isoform_gtex_expression.csv
Output  (../../figures_output/Figure_S03/)

Run from anywhere:
  python figS03.py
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
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure2_.../
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
DATA = ROOT / "data"
OUT_DIR = ROOT / "figures_output" / "Figure_S03"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MASTER = DATA / "TF_isoform_master_table.csv"
GTEX = DATA / "OPS_TF_isoforms" / "TF_isoform_gtex_expression.csv"

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"


def save_pdf(fig, name, bbox_inches="tight"):
    """Save `fig` as OUT_DIR/figS03_<name>.pdf and check the PDF text is editable."""
    savefig_illustrator(fig, OUT_DIR / f"figS03_{name}", formats=("pdf",),
                        bbox_inches=bbox_inches)
    plt.close(fig)


def load_gtex():
    """GTEx table restricted to ORFs with a matching transcript.

    Returns (table indexed by Ref_ID, list of the 54 tissue columns).
    """
    sup = pd.read_csv(GTEX, index_col="Ref_ID")
    sup = sup[sup["gtex_match_status"] == "mapped"]
    meta = ["TFORF_ID", "isoform_name", "gene", "category", "gtex_match_status",
            "matched_gene", "n_tx", "ensts", "cross_gene"]
    tissues = [c for c in sup.columns if c not in meta]
    assert len(tissues) == 54 and sup[tissues].notna().all().all()
    return sup, tissues


# ══════════════════════════════════════════════════════════════════════════════
# Panel 1 -- ORFs per gene
# ══════════════════════════════════════════════════════════════════════════════
def panel_1_isoform_histogram():
    """Genes per number of library ORFs (1-9 individually, >= 10 pooled)."""
    df = pd.read_csv(MASTER, usecols=["Ref_ID", "gene"])
    per_gene = df.groupby("gene").size()

    counts = [int((per_gene == k).sum()) for k in range(1, 10)] + [int((per_gene >= 10).sum())]
    labels = [str(k) for k in range(1, 10)] + ["≥10"]
    bar_w, spacing = 0.55, 0.72
    x = [i * spacing for i in range(len(counts))]

    fig, ax = plt.subplots(figsize=(4, 4), constrained_layout=True)
    ax.bar(x, counts, color="#1f6e9c", width=bar_w, edgecolor="none", zorder=2)
    for xi, c in zip(x, counts):
        if c > 0:
            ax.text(xi, c + 6, str(c), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlabel("Number of ORFs (isoforms) per gene", fontsize=10, labelpad=6)
    ax.set_ylabel("Number of genes", fontsize=10, labelpad=6)
    ax.set_xlim(-bar_w, x[-1] + bar_w)
    ax.set_ylim(0, max(counts) * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ax.spines.values():
        sp.set_linewidth(1.6)
    ax.tick_params(axis="both", length=6, width=1.6, direction="out", labelsize=9)
    save_pdf(fig, "TF_library_isoform_histogram", bbox_inches=None)  # canvas set by layout


# ══════════════════════════════════════════════════════════════════════════════
# Panel 2 -- reference vs alternative expression
# ══════════════════════════════════════════════════════════════════════════════
def panel_2_gtex_isoform_expression():
    """Two plots from the same GTEx values.

    Scatter: for each alternative isoform, its peak TPM over the 54 tissues vs
    the peak TPM of its gene's reference isoform (genes with a reference isoform;
    pairs where both peaks are 0 are dropped). Red = above the diagonal. Values
    below 0.05 TPM are drawn on the axis.

    Bar: genes with both a reference and an alternative library isoform. In each
    tissue where the gene's library isoforms sum to > 1 TPM, the most-expressed
    isoform is taken; a gene is "reference in every tissue", "alternative in
    every tissue", or "class differs across tissues".
    """
    above_c, below_c = "#d8443c", "#8a8a8a"
    ref_c, mix_c, alt_c = "#1f6e9c", "#2b9b81", "#92c051"
    ink, tpm_min, clip = "#2b2b2b", 1.0, 0.05

    sup, tissues = load_gtex()
    long = sup[tissues].reset_index().melt(id_vars="Ref_ID", var_name="tissue", value_name="tpm")
    long["gene"] = long["Ref_ID"].map(sup["gene"])
    long["category"] = long["Ref_ID"].map(sup["category"])

    # Scatter: peak TPM per isoform, alternative vs reference of the same gene.
    peak = long.groupby(["gene", "Ref_ID", "category"])["tpm"].max().reset_index(name="peak")
    ref_peak = peak[peak["category"] == "reference"].groupby("gene")["peak"].max()
    pairs = peak[peak["category"] == "alternative"].copy()
    pairs["ref_peak"] = pairs["gene"].map(ref_peak)
    pairs = pairs.dropna(subset=["ref_peak"])
    pairs = pairs[(pairs["peak"] > 0) | (pairs["ref_peak"] > 0)]
    above = (pairs["peak"] > pairs["ref_peak"]).to_numpy()
    n_above, n_pairs = int(above.sum()), len(pairs)

    # Bar: most-expressed isoform class per gene and tissue.
    both = (set(peak.loc[peak["category"] == "reference", "gene"])
            & set(peak.loc[peak["category"] == "alternative", "gene"]))
    gb = long[long["gene"].isin(both)].copy()
    gb["gene_tpm"] = gb.groupby(["tissue", "gene"])["tpm"].transform("sum")
    gb = gb[gb["gene_tpm"] > tpm_min]
    dom = gb.loc[gb.groupby(["tissue", "gene"])["tpm"].idxmax()]

    def pattern(s):
        s = set(s)
        if s == {"reference", "alternative"}:
            return "mixed"
        return "reference" if s == {"reference"} else "alternative"
    patt = dom.groupby("gene")["category"].agg(pattern)
    n_tot = len(patt)
    n_ref, n_mix, n_alt = (int((patt == k).sum()) for k in ("reference", "mixed", "alternative"))

    style = {"axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
             "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelsize": 8.5}
    with plt.rc_context(style):
        fig, (ax_s, ax_b) = plt.subplots(1, 2, figsize=(8.6, 3.8), gridspec_kw=dict(wspace=0.35))

        # Scatter (log axes; plain-text tick labels)
        xv = np.clip(pairs["ref_peak"].to_numpy(), clip, None)
        yv = np.clip(pairs["peak"].to_numpy(), clip, None)
        lo, hi = clip, max(xv.max(), yv.max()) * 1.7
        ax_s.scatter(xv[~above], yv[~above], s=9, c=below_c, alpha=0.45, linewidths=0, zorder=2)
        ax_s.scatter(xv[above], yv[above], s=10, c=above_c, alpha=0.75, linewidths=0, zorder=3)
        ax_s.plot([lo, hi], [lo, hi], "--", c=ink, lw=0.9, zorder=5)
        ax_s.set_xscale("log")
        ax_s.set_yscale("log")
        ax_s.set_xlim(lo, hi)
        ax_s.set_ylim(lo, hi)
        ax_s.set_aspect("equal")
        for axis in (ax_s.xaxis, ax_s.yaxis):
            axis.set_major_locator(ticker.FixedLocator([0.1, 1, 10, 100, 1000]))
            axis.set_major_formatter(ticker.FixedFormatter(["0.1", "1", "10", "100", "1000"]))
        ax_s.set_xlabel("Reference isoform peak expression (TPM)")
        ax_s.set_ylabel("Alternative isoform peak expression (TPM)")
        ax_s.text(0.04, 0.97,
                  f"Above diagonal: {n_above:,} / {n_pairs:,} ({n_above / n_pairs * 100:.0f}%)",
                  transform=ax_s.transAxes, ha="left", va="top", fontsize=7.5)
        for s in ("top", "right"):
            ax_s.spines[s].set_visible(False)

        # 100 % stacked bar with legend
        segs = [(n_alt, alt_c, "Alternative in every tissue"),
                (n_mix, mix_c, "Class differs across tissues"),
                (n_ref, ref_c, "Reference in every tissue")]
        ax_b.axis("off")
        bar = ax_b.inset_axes([0.06, 0.06, 0.20, 0.88])
        bar.set_xlim(0, 1)
        bar.set_ylim(0, n_tot)
        bar.axis("off")
        bottom = 0
        for val, col, _ in segs:
            bar.bar(0.5, val, bottom=bottom, width=1.0, color=col, edgecolor="white", lw=1.2)
            bar.text(0.5, bottom + val / 2, f"{val}\n{val / n_tot * 100:.0f}%",
                     ha="center", va="center", fontsize=8)
            bottom += val
        ax_b.legend(handles=[Patch(fc=c, label=lbl) for _, c, lbl in segs[::-1]],
                    loc="center left", bbox_to_anchor=(0.32, 0.62), frameon=False, fontsize=7.5,
                    handlelength=1.1, handleheight=1.1, labelspacing=0.8, borderaxespad=0,
                    title="Most-expressed isoform", title_fontsize=7.5, alignment="left")
        save_pdf(fig, "gtex_isoform_expression")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 3 -- isoform x tissue heatmap for 8 genes
# ══════════════════════════════════════════════════════════════════════════════
GENES = ["EHF", "CREBZF", "EWSR1", "MEIS2", "NFYC", "SP110", "PDCD2", "TP53"]
TP53_NAMES = {"TP53-1": "Δ40p53β", "TP53-2": "Δ40p53α", "TP53-3": "Δ160p53α",
              "TP53-4": "Δ133p53γ", "TP53-5": "p53γ", "TP53-6": "p53α", "TP53-7": "Δ40p53γ",
              "TP53-8": "Δ133p53α", "TP53-9": "p53β", "TP53-10": "Δ133p53β",
              "TP53-11": "Δ160p53β", "TP53-12": "Δ160p53γ"}
ORGANS = ["Brain", "Peripheral nerve", "Endocrine", "Cardiovascular", "Blood/Immune",
          "Respiratory", "Digestive", "Urinary", "Reproductive", "Adipose/Breast",
          "Muscle/Skin", "Other"]
ORGAN_COLORS = dict(zip(ORGANS, ["#d8443c", "#aa7aa1", "#1f6e9c", "#2b9b81", "#fe9b00",
                                 "#633372", "#92c051", "#9f5691", "#f4c40f", "#e6a2a6",
                                 "#9b3441", "#bbbbbb"]))


def organ_of(t):
    """Organ system of a GTEx tissue name."""
    if t.startswith("Brain"):
        return "Brain"
    if t.startswith("Nerve"):
        return "Peripheral nerve"
    if t == "Pituitary" or t in ("Adrenal_Gland", "Thyroid"):
        return "Endocrine"
    if t.startswith("Heart") or t.startswith("Artery"):
        return "Cardiovascular"
    if t in ("Whole_Blood", "Spleen") or "lymphocyte" in t:
        return "Blood/Immune"
    if t == "Lung":
        return "Respiratory"
    if (t.startswith(("Esophagus", "Colon", "Stomach", "Small_Intestine"))
            or t in ("Liver", "Pancreas", "Minor_Salivary_Gland")):
        return "Digestive"
    if t.startswith(("Kidney", "Bladder")):
        return "Urinary"
    if (t in ("Testis", "Prostate", "Ovary", "Uterus", "Vagina", "Fallopian_Tube")
            or t.startswith("Cervix")):
        return "Reproductive"
    if t.startswith(("Breast", "Adipose")):
        return "Adipose/Breast"
    if t.startswith(("Muscle", "Skin")) or "fibroblast" in t:
        return "Muscle/Skin"
    return "Other"


def panel_3_gtex_isoform_heatmap():
    """log10(TPM + 1) for every library isoform of the genes in GENES.

    Rows: isoforms grouped by gene (GENES order), within a gene ordered by total
    TPM over all tissues; the reference isoform is marked "(ref)". TP53 isoforms
    use their standard names. Columns: tissues grouped by organ system (band
    below). Color scale: Blues, 0 to the 99th percentile of non-zero cells.
    """
    sup, tissues = load_gtex()
    torder = [t for o in ORGANS for t in sorted(tissues) if organ_of(t) == o]

    mats, ylab, gene_start = [], [], []
    for gene in GENES:
        sub = sup[sup["gene"].str.upper() == gene]
        rows = sorted(((r["isoform_name"], r["category"], sup.loc[rid, torder].to_numpy(float))
                       for rid, r in sub.iterrows()), key=lambda x: -np.nansum(x[2]))
        gene_start.append(len(mats))
        for iso, cat, v in rows:
            mats.append(v)
            ylab.append(TP53_NAMES.get(iso, iso) + (" (ref)" if cat == "reference" else ""))
    n, n_t = len(mats), len(torder)
    logmat = np.log10(np.vstack(mats) + 1)
    vmax = np.nanpercentile(logmat[logmat > 0], 99)
    gene_end = gene_start[1:] + [n]

    gap, band_h = 0.8, 1.2                     # gap above organ band, band height (cells)
    yb0 = n - 0.5 + gap
    style = {"font.weight": "normal", "font.style": "normal",
             "axes.labelweight": "normal", "axes.titleweight": "normal"}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(9.5, 9.6))
        im = ax.pcolormesh(np.arange(n_t + 1) - 0.5, np.arange(n + 1) - 0.5, logmat,
                           cmap="Blues", vmin=0, vmax=vmax, linewidth=0, antialiased=False)
        ax.set_aspect("equal")
        ax.set_yticks(range(n))
        ax.set_yticklabels(ylab, fontsize=6.5)
        ax.set_xticks(range(n_t))
        ax.set_xticklabels([t.replace("_", " ") for t in torder], rotation=90, fontsize=6)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.tick_params(axis="y", length=0, pad=2)

        # Gene names in a column left of the isoform labels.
        tr = blended_transform_factory(ax.transAxes, ax.transData)
        gene_txt = [ax.text(0, (a + b - 1) / 2, g, transform=tr, ha="right", va="center",
                            fontsize=6.5)
                    for g, a, b in zip(GENES, gene_start, gene_end)]
        fig.canvas.draw()
        inv = ax.transAxes.inverted()
        iso_left = min(inv.transform(t.get_window_extent())[0, 0] for t in ax.get_yticklabels())
        gene_w = max(np.ptp(inv.transform(t.get_window_extent())[:, 0]) for t in gene_txt)
        for t in gene_txt:
            t.set_ha("left")
            t.set_x(iso_left - 0.012 - gene_w)
        fig.canvas.draw()

        # Table lines between genes and an outline around labels + heatmap.
        x_left = min(inv.transform(t.get_window_extent())[0, 0] for t in gene_txt) - 0.01
        for k in gene_start[1:]:
            ax.plot([x_left, 1.0], [k - 0.5, k - 0.5], transform=tr, color="black", lw=1.0,
                    clip_on=False, zorder=5, solid_capstyle="butt")
        ax.add_patch(Rectangle((x_left, -0.5), 1.0 - x_left, n, transform=tr, facecolor="none",
                               edgecolor="black", lw=1.0, clip_on=False, zorder=6,
                               joinstyle="miter"))

        # Organ-system band below the heatmap.
        organs = [organ_of(t) for t in torder]
        i = 0
        while i < n_t:
            j = i
            while j < n_t and organs[j] == organs[i]:
                j += 1
            ax.add_patch(Rectangle((i - 0.5, yb0), j - i, band_h,
                                   facecolor=ORGAN_COLORS[organs[i]], edgecolor="white",
                                   lw=0.6, clip_on=False, zorder=4))
            i = j

        # Organ-system legend above the heatmap, filled row by row (5 per row).
        ncol = 5
        handles = [Patch(facecolor=ORGAN_COLORS[o], edgecolor="none", label=o)
                   for o in ORGANS if o in organs]
        nrow = -(-len(handles) // ncol)
        handles = [handles[r * ncol + c] for c in range(ncol) for r in range(nrow)
                   if r * ncol + c < len(handles)]
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=ncol,
                  frameon=False, fontsize=6.5, handlelength=1.2, handleheight=1.0,
                  columnspacing=1.2, handletextpad=0.4, borderaxespad=0)

        ax.set_xlim(-0.5, n_t - 0.5)
        ax.set_ylim(yb0 + band_h + 0.3, -0.5)
        for sp in ax.spines.values():
            sp.set_visible(False)

        cax = ax.inset_axes([0.0, 1.035, 0.20, 0.012])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.outline.set_visible(False)
        cb.ax.xaxis.set_label_position("top")
        cb.set_label("log10(TPM + 1)", fontsize=7)
        cb.ax.tick_params(labelsize=6, length=2)
        save_pdf(fig, "gtex_isoform_heatmap")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    apply_illustrator_rc(font=FONT)
    panel_1_isoform_histogram()
    panel_2_gtex_isoform_expression()
    panel_3_gtex_isoform_heatmap()
