#!/usr/bin/env python3
"""
Figure S13 -- TP53-isoform HIGH-vs-LOW reporter CRISPR screens: library and per-line results.

Generates three Illustrator-editable PDFs:

  figS13_library_GO_biological_process.pdf
                                   (A) GO Biological Process enrichment of the 2,205 library genes:
                                       the terms with the lowest FDR (all FDR = 0 in double
                                       precision); x = fold enrichment, dot size = library genes in
                                       the term
  figS13_regulators_and_recurrent_candidates.pdf
                                   (B) gene LFC in the 9 screened lines for canonical p53-stability
                                       regulators (E3 ligases, deubiquitinases; left) and recurrent
                                       candidates (right): LFC >= 0 with pos|fdr < 0.25 in >= 2 lines,
                                       proteasome subunits, controls and TP53 left out, ordered by
                                       average-linkage clustering of their LFC profiles; dots = per-line
                                       FDR on the side of the LFC
  figS13_per_isoform_volcano.pdf   (C) one volcano per screened line: gene LFC vs -log10 p (p on the
                                       side of the LFC); coloured = p < 0.01 and |LFC| >= 0.5 (red
                                       LFC > 0, blue LFC < 0), the 10 best-ranked coloured genes per
                                       side labelled; controls and TP53 left out; steady-state PSI of
                                       the line's isoform at the top right

CRISPR screens: one MAGeCK RRA test per reporter line, HIGH vs LOW sort bin (treatment = HIGH), so
LFC > 0 = knockout raises the isoform's reporter level. GO enrichment: one-sided Fisher's exact test,
counts propagated through the GO DAG, Benjamini-Hochberg FDR (made by
data_processing_scripts/CRISPR_TP53_isoforms/library_GO_enrichment.py).

Input   (../../data/):
  CRISPR_TP53_isoforms/library_GO_enrichment.csv
  CRISPR_TP53_isoforms/mageck_gene_summary/<line>_HvL.gene_summary.txt
  FACS_TF_isoforms/TF_isoform_PSI_kinetics.csv           steady-state PSI (C)
Output  (../../figures_output/Figure_S13/)

Run from anywhere:
  python figS13.py
Requires: numpy, pandas, scipy, matplotlib, adjustText.
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42          # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from scipy.cluster.hierarchy import leaves_list, linkage

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure5_TP53_isoforms/
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
DATA = ROOT / "data"
CRISPR = DATA / "CRISPR_TP53_isoforms"
GO_TABLE = CRISPR / "library_GO_enrichment.csv"
MAGECK = CRISPR / "mageck_gene_summary"
PSI_TABLE = DATA / "FACS_TF_isoforms" / "TF_isoform_PSI_kinetics.csv"
OUT_DIR = ROOT / "figures_output" / "Figure_S13"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"

CTERM_COL = {"α": "#85CCF1", "β": "#009999", "γ": "#F47E67"}
SCREENED = ["1253", "1259", "1254", "1252", "1261", "1262", "1256", "1258", "1263"]   # alpha | beta | gamma


# ── Shared helpers ────────────────────────────────────────────────────────────
class panel_style:
    """Matplotlib defaults + Illustrator settings + the panel's own rcParams, for one panel."""

    def __init__(self, rc=None):
        self.rc = rc or {}

    def __enter__(self):
        self._ctx = matplotlib.rc_context()
        self._ctx.__enter__()
        matplotlib.rcdefaults()
        apply_illustrator_rc(font=FONT)
        matplotlib.rcParams.update(self.rc)
        return self

    def __exit__(self, *exc):
        plt.close("all")
        return self._ctx.__exit__(*exc)


def save(fig, stem, dpi):
    # dpi only sets the resolution of embedded rasters (colorbar gradients, heatmap, volcano dots).
    savefig_illustrator(fig, OUT_DIR / stem, dpi=dpi, formats=("pdf",))


def gene_summary(line):
    return pd.read_csv(MAGECK / f"{line}_HvL.gene_summary.txt", sep="\t")


# =============================================================================
# Panel A -- GO Biological Process enrichment of the library genes
# =============================================================================
def panel_A():
    go = pd.read_csv(GO_TABLE)
    bp = go[go.namespace == "BP"]
    d = bp[bp.FDR_BH == 0].sort_values("Fold_enrichment").reset_index(drop=True)
    y = np.arange(len(d))
    blue = "#1F6E9C"
    with panel_style({"font.size": 8, "axes.linewidth": 0.8}):
        fig, ax = plt.subplots(figsize=(7.6, 4.8), constrained_layout=True)
        ax.hlines(y, 0, d.Fold_enrichment, color=blue, alpha=0.35, lw=1.1, zorder=1)
        ax.scatter(d.Fold_enrichment, y, s=30 + 230 * (d.Study_genes / d.Study_genes.max()), color=blue,
                   edgecolor="white", linewidth=0.5, zorder=2)
        for yi, (fe, n) in enumerate(zip(d.Fold_enrichment, d.Study_genes)):
            ax.annotate(f"{fe:.1f}× (n={n})", (fe, yi), textcoords="offset points", xytext=(11, 0),
                        va="center", ha="left", fontsize=6.3)
        ax.set_yticks(y)
        ax.set_yticklabels(d.Term, fontsize=7.5)
        ax.set_xlim(0, d.Fold_enrichment.max() * 1.32)
        ax.set_ylim(-1, len(d))
        ax.set_xlabel("Fold enrichment")
        ax.grid(axis="x", color="#e8e8e8", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title("GO Biological Process enrichment of the CRISPR sgRNA-library genes",
                     fontsize=9.5, loc="left", fontweight="bold", pad=8)
        save(fig, "figS13_library_GO_biological_process", dpi=300)
    print(f"A  {len(d)} terms shown (FDR = 0) of {len(bp):,} BP terms with FDR < 0.05")


# =============================================================================
# Panel B -- canonical regulators and recurrent candidates x 9 screened lines
# =============================================================================
def panel_B():
    lines = [("1253", "Δ40p53α", "α"), ("1259", "Δ133p53α", "α"), ("1254", "Δ160p53α", "α"),
             ("1252", "Δ40p53β", "β"), ("1261", "Δ133p53β", "β"), ("1262", "Δ160p53β", "β"),
             ("1256", "p53γ", "γ"), ("1258", "Δ40p53γ", "γ"), ("1263", "Δ160p53γ", "γ")]
    reg_groups = [("E3 ligases", ["MDM2", "MDM4", "COP1", "RCHY1", "TRIM24", "TRIM28", "HUWE1", "UBE4B"]),
                  ("DUBs", ["USP7", "USP10", "USP2", "USP5"])]
    fdr_hit, min_lines, vmax, gap = 0.25, 2, 1.0, 1
    proteasome = re.compile(r"^(PSM[A-G]|ADRM1$|SEM1$|POMP$)")

    lfc, fdr, pos = {}, {}, {}
    for ln, _, _ in lines:
        g = gene_summary(ln).set_index("id")
        lfc[ln] = g["pos|lfc"]
        fdr[ln] = pd.Series(np.where(g["pos|lfc"] >= 0, g["pos|fdr"], g["neg|fdr"]), index=g.index)
        pos[ln] = (g["pos|lfc"] >= 0) & (g["pos|fdr"] < fdr_hit)
    LFC, FDR, POS = pd.DataFrame(lfc), pd.DataFrame(fdr), pd.DataFrame(pos)
    cols = [ln for ln, _, _ in lines]

    canon, role_blocks = [], []
    for lab, grp in reg_groups:
        present = sorted([g for g in grp if g in LFC.index], key=lambda g: LFC.loc[g, cols].mean(), reverse=True)
        i0 = len(canon)
        canon += present
        role_blocks.append((lab, i0, len(canon)))
    n = POS.sum(axis=1)
    cand = [g for g in n.index if n[g] >= min_lines and not proteasome.match(g)
            and "CONTROL" not in g and g != "TP53"]
    cand = [cand[i] for i in leaves_list(linkage(LFC.loc[cand, cols].to_numpy(float), method="average"))]

    nc_c, nc_r = len(canon), len(cand)
    ncol, r0, nrow = nc_c + gap + nc_r, nc_c + gap, len(lines)
    A = np.full((nrow, ncol), np.nan)
    Fm = np.full((nrow, ncol), np.nan)
    A[:, :nc_c] = LFC.loc[canon, cols].T.to_numpy(float)
    A[:, r0:] = LFC.loc[cand, cols].T.to_numpy(float)
    Fm[:, :nc_c] = FDR.loc[canon, cols].T.to_numpy(float)
    Fm[:, r0:] = FDR.loc[cand, cols].T.to_numpy(float)
    xlabels = canon + [""] * gap + cand
    cmap = matplotlib.colormaps["RdBu_r"].copy()
    cmap.set_bad("white")

    with panel_style({"font.size": 9, "axes.linewidth": 0.5}):
        fig, ax = plt.subplots(figsize=(0.34 * ncol + 3.0, 0.34 * nrow + 1.6))
        im = ax.imshow(A, aspect="equal", cmap=cmap, norm=Normalize(-vmax, vmax))
        ax.set_xticks(np.arange(-0.5, ncol, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, nrow, 1), minor=True)
        ax.grid(which="minor", color="white", lw=0.8)
        ax.tick_params(which="minor", length=0)
        for i in range(nrow):
            for j in range(ncol):
                f = Fm[i, j]
                if f < 0.10:
                    ax.plot(j, i, "o", ms=3.2, mfc="k", mec="k", mew=0)
                elif f < 0.25:
                    ax.plot(j, i, "o", ms=3.2, mfc="none", mec="k", mew=0.6)
        ax.set_xticks([j for j in range(ncol) if xlabels[j]])
        ax.set_xticklabels([x for x in xlabels if x], rotation=45, ha="right", fontsize=7.2)
        for lab, a, b in role_blocks:
            ax.plot([a - 0.4, b - 0.6], [-0.55, -0.55], color="0.45", lw=1.0, clip_on=False)
            ax.text((a + b - 1) / 2, -0.78, lab, ha="center", va="bottom", fontsize=6.8, color="0.35", clip_on=False)
        for a, b, lab in [(0, nc_c, "canonical stability regulators"), (r0, ncol, "recurrent candidates")]:
            ax.plot([a - 0.4, b - 0.6], [-1.75, -1.75], color="0.15", lw=1.6, clip_on=False)
            ax.text((a + b - 1) / 2, -2.02, lab, ha="center", va="bottom", fontsize=8.8, fontweight="bold",
                    clip_on=False)
        ax.set_yticks([])
        w = 0.5
        x0 = -0.5 - w
        for i, (_, nm, ct) in enumerate(lines):
            ax.add_patch(Rectangle((x0, i - 0.5), w, 1, color=CTERM_COL[ct], clip_on=False, ec="white", lw=0.8))
            ax.text(x0 - 0.2, i, nm, ha="right", va="center", fontsize=8.5, color="#111", clip_on=False)
        for yb in (2.5, 5.5):
            ax.axhline(yb, color="0.15", lw=1.4)
        ax.set_ylim(nrow - 0.5, -0.5)
        ax.set_xlim(x0, ncol - 0.5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.02, aspect=9)
        cbar.set_label("HvL log2FC", fontsize=7.6)
        cbar.ax.tick_params(labelsize=7)
        cbar.outline.set_linewidth(0.5)
        leg = [Line2D([0], [0], marker="o", ls="", mfc="k", mec="k", ms=6, label="FDR < 0.10"),
               Line2D([0], [0], marker="o", ls="", mfc="none", mec="k", mew=0.9, ms=6, label="0.10–0.25")]
        fig.legend(handles=leg, loc="upper right", bbox_to_anchor=(1.0, 0.33), frameon=False,
                   fontsize=7.4, handletextpad=0.3, labelspacing=0.5, ncol=1,
                   title="per-line FDR", title_fontsize=7.6)
        fig.tight_layout()
        save(fig, "figS13_regulators_and_recurrent_candidates", dpi=300)
    print(f"B  canonical regulators n = {nc_c}; recurrent candidates n = {nc_r}: {', '.join(cand)}")


# =============================================================================
# Panel C -- per-isoform volcano plots
# =============================================================================
def panel_C():
    grid = [[("1253", "Δ40p53α"), ("1259", "Δ133p53α"), ("1254", "Δ160p53α")],
            [("1252", "Δ40p53β"), ("1261", "Δ133p53β"), ("1262", "Δ160p53β")],
            [("1256", "p53γ"), ("1258", "Δ40p53γ"), ("1263", "Δ160p53γ")]]
    p_hit, lfc_cut, xlim = 0.01, 0.5, (-2.5, 1.6)
    n_label = 10                                   # labelled genes per side, by MAGeCK rank
    min_gap = 7.0                                  # least label-to-dot distance (pt), so every leader shows
    dash = dict(color="0.6", lw=0.7, ls=(0, (4, 3)), zorder=1)
    red, blue, grey = "#C0392B", "#2C6FB0", "#cccccc"
    k = pd.read_csv(PSI_TABLE)
    psi = dict(zip(k.Ref_ID.str.split("_").str[-1], (k.t0_R1 + k.t0_R2) / 2))

    def load(cl):
        g = gene_summary(cl)
        g = g[~g.id.str.contains("CONTROL") & (g.id != "TP53")].copy()
        g["lfc"] = g["pos|lfc"]
        up = g.lfc >= 0
        g["p"] = np.where(up, g["pos|p-value"], g["neg|p-value"])
        g["rank"] = np.where(up, g["pos|rank"], g["neg|rank"])
        g["y"] = -np.log10(g.p.clip(lower=g.p[g.p > 0].min()))
        return g

    with panel_style({"font.size": 8.5, "axes.linewidth": 0.8,
                      "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(3, 3, figsize=(11, 10))
        leaders = []                               # (axes, label texts, their dots), drawn after the layout
        for r in range(3):
            for c in range(3):
                cl, nm = grid[r][c]
                ax = axes[r][c]
                g = load(cl)
                hit = (g.p < p_hit) & (g.lfc.abs() >= lfc_cut)
                up, dn = hit & (g.lfc > 0), hit & (g.lfc < 0)
                ax.scatter(g.lfc[~hit], g.y[~hit], s=16, c=grey, lw=0, alpha=0.35, rasterized=True)
                ax.scatter(g.lfc[up], g.y[up], s=26, c=red, lw=0, alpha=0.6, zorder=3)
                ax.scatter(g.lfc[dn], g.y[dn], s=26, c=blue, lw=0, alpha=0.6, zorder=3)
                ax.set_xlim(*xlim)
                ax.set_ylim(-0.3, g.y.max() + 1.4)
                for xcut in (-lfc_cut, lfc_cut):
                    ax.axvline(xcut, **dash)
                ax.axhline(-np.log10(p_hit), **dash)
                labelled = [(rr, col) for sub, col in ((g[up], red), (g[dn], blue))
                            for _, rr in sub.nsmallest(n_label, "rank").iterrows()]
                texts = [ax.text(rr.lfc, rr.y, rr.id, fontsize=5.4, color=col) for rr, col in labelled]
                adjust_text(texts, ax=ax, expand=(1.4, 2.0), force_text=(0.6, 1.1),
                            force_static=(0.3, 0.5), max_move=40, iter_lim=400)
                leaders.append((ax, texts, [(rr.lfc, rr.y) for rr, _ in labelled]))
                ax.set_title(nm, fontweight="bold", fontsize=10, loc="left")
                ax.set_title(f"PSI {psi[f'TFORF{cl}']:.1f}", fontsize=8, loc="right", color="0.45")
                if r == 2:
                    ax.set_xlabel("High-vs-Low LFC")
                if c == 0:
                    ax.set_ylabel("−log10 p")
                ax.tick_params(labelsize=7.5)
        fig.legend(handles=[
            Line2D([0], [0], marker="o", ls="", mfc=red, mec="none", ms=7,
                   label="KO increases isoform abundance — negative regulator of stability (LFC > 0)"),
            Line2D([0], [0], marker="o", ls="", mfc=blue, mec="none", ms=7,
                   label="KO decreases isoform abundance — positive regulator of stability (LFC < 0)"),
            Line2D([0], [0], marker="o", ls="", mfc=grey, mec="none", ms=7,
                   label="not highlighted (−log10 p < 2 or |LFC| < 0.5)")],
            loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=[0, 0.03, 1, 1.0])
        # A leader line from every label to its dot. A label that ended up closer than min_gap to
        # its dot is first moved straight away from it, so the line is always visible.
        fig.canvas.draw()
        gap_px = min_gap * fig.dpi / 72
        for ax, texts, dots in leaders:
            to_px, to_data = ax.transData.transform, ax.transData.inverted().transform
            for t, dot in zip(texts, dots):
                bb = t.get_window_extent()
                px, py = to_px(dot)
                dx = max(bb.x0 - px, 0, px - bb.x1); dy = max(bb.y0 - py, 0, py - bb.y1)
                gap = np.hypot(dx, dy)
                if gap < gap_px:
                    cx, cy = (bb.x0 + bb.x1) / 2 - px, (bb.y0 + bb.y1) / 2 - py
                    if np.hypot(cx, cy) < 1e-6:
                        cx, cy = 0.0, 1.0
                    step = (gap_px - gap) / np.hypot(cx, cy)
                    t.set_position(to_data((px + cx * (1 + step) + 0, py + cy * (1 + step) + 0)))
                    if dx == 0 and dy == 0:        # dot was inside the label box: clear the box too
                        half = max(bb.width, bb.height) / 2
                        u = np.array([cx, cy]) / np.hypot(cx, cy)
                        t.set_position(to_data((px + u[0] * (half + gap_px), py + u[1] * (half + gap_px))))
                ax.add_patch(FancyArrowPatch(posA=t.get_position(), posB=dot, patchA=t, shrinkA=0.5,
                                             shrinkB=1.5, arrowstyle="-", color="0.35", lw=0.35, zorder=4))
        save(fig, "figS13_per_isoform_volcano", dpi=350)
    print("C  9 volcano plots")


def main():
    panel_A()
    panel_B()
    panel_C()


if __name__ == "__main__":
    main()
