#!/usr/bin/env python3
"""
Figure 5 -- TP53 isoforms: stability, localization and the HIGH-vs-LOW reporter CRISPR screens
(panels A, B, D - F, I, J; C and G are microscopy images and H is a schematic of the CRISPR screen,
drawn outside this code).

Generates seven Illustrator-editable PDFs:

  fig05_stability_heterogeneity_vs_localization_divergence.pdf
                                   (A) one dot per multi-isoform gene (>= 3 isoforms with PSI and
                                       >= 20 OPS cells): SD of steady-state PSI vs SD of OPS
                                       log2(N/C) across its isoforms; size = number of isoforms,
                                       colour = within-gene Spearman rho(PSI, log2(N/C)); TP53 ringed
  fig05_tp53_isoform_domains.pdf   (B) domain architecture of the 12 TP53 isoforms (UniProt P04637)
  fig05_localization_by_cterminus.pdf
                                   (D) OPS log2(N/C) by C-terminal domain (isoforms with >= 20 OPS
                                       cells)
  fig05_stability_by_cterminus.pdf (E) steady-state PSI by C-terminal domain (all 12 isoforms)
  fig05_localization_vs_stability.pdf
                                   (F) OPS log2(N/C) vs steady-state PSI (>= 20 OPS cells), with the
                                       legend for D - F
  fig05_proteasome_subunit_lfc.pdf (I) HIGH-vs-LOW gene LFC of the 26S proteasome subunits in the 9
                                       screened lines; dots = per-line FDR on the side of the LFC
  fig05_gene_set_differential_lfc.pdf
                                   (J) per-gene differential LFC (mean of the 3 gamma lines - mean of
                                       the 6 alpha / beta lines), mean +/- SEM per gene set

PSI (protein stability index) = abundance-weighted mean sort bin, 1 (least stable) - 4 (most stable).
Steady-state PSI = mean(t0_R1, t0_R2), both replicates required. OPS N/C = nucleus_mNeonGreen_mean /
cytoplasm_mNeonGreen_mean of the steady-state OPS profile.

Statistics. D, E: one-way ANOVA and Tukey HSD across the C-terminal domains, isoform = unit (bar =
mean); n.s. (p >= 0.05), * (< 0.05), ** (< 0.01), *** (< 0.001). F: Spearman rho; dashed line = OLS fit,
for display only. J: two-sided Mann-Whitney U of each gene set vs all other genes, Benjamini-Hochberg
FDR across the six sets (q). Gene sets are defined by gene-symbol prefix (in panel_J()).

CRISPR screens: one MAGeCK RRA test per reporter line, HIGH vs LOW sort bin (treatment = HIGH), so
LFC > 0 = knockout raises the isoform's reporter level. The screens cover 9 of the 12 isoforms: the reporter
cell lines for p53alpha (1257) and p53beta (1260) could not be made, and the screen of Delta133p53gamma
(1255) failed.

Input   (../../data/):
  FACS_TF_isoforms/TF_isoform_PSI_kinetics.csv           PSI per ORF (t0_R1, t0_R2)
  OPS_TF_isoforms/ops_steady_state_orf_profiles.tsv      OPS N/C and cell_count per ORF
  CRISPR_TP53_isoforms/mageck_gene_summary/<line>_HvL.gene_summary.txt
Output  (../../figures_output/Figure_5/)

Run from anywhere:
  python fig05.py
Requires: numpy, pandas, scipy (>= 1.8, for tukey_hsd), matplotlib.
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
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy import stats

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure5_TP53_isoforms/
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
DATA = ROOT / "data"
PSI_TABLE = DATA / "FACS_TF_isoforms" / "TF_isoform_PSI_kinetics.csv"
OPS_PROFILES = DATA / "OPS_TF_isoforms" / "ops_steady_state_orf_profiles.tsv"
MAGECK = DATA / "CRISPR_TP53_isoforms" / "mageck_gene_summary"
OUT_DIR = ROOT / "figures_output" / "Figure_5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"

CTERM_COL = {"α": "#85CCF1", "β": "#009999", "γ": "#F47E67"}
# TP53 ORF (TFORF<cell line>) -> (N-terminus, C-terminal domain)
TP53_ISOFORMS = {"1257": ("FL", "α"), "1253": ("Δ40", "α"), "1259": ("Δ133", "α"), "1254": ("Δ160", "α"),
                 "1260": ("FL", "β"), "1252": ("Δ40", "β"), "1261": ("Δ133", "β"), "1262": ("Δ160", "β"),
                 "1256": ("FL", "γ"), "1258": ("Δ40", "γ"), "1255": ("Δ133", "γ"), "1263": ("Δ160", "γ")}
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
    # dpi only sets the resolution of embedded rasters (colorbar gradients, heatmaps).
    savefig_illustrator(fig, OUT_DIR / stem, dpi=dpi, formats=("pdf",))


def save_subset(fig, stem, keep, dpi):
    """Save one panel of a multi-panel figure: every other axes is made invisible, so the panel
    keeps exactly its size and position in the combined layout."""
    state = {a: a.get_visible() for a in fig.axes}
    for a in fig.axes:
        a.set_visible(a in keep)
    save(fig, stem, dpi)
    for a, v in state.items():
        a.set_visible(v)


def steady_state_psi():
    """mean(t0_R1, t0_R2); PSI has 2 decimals, so the mean is rounded to 3 to make equal values tie."""
    k = pd.read_csv(PSI_TABLE)
    k = k.dropna(subset=["t0_R1", "t0_R2"])
    return pd.DataFrame({"TFORF_ID": k.Ref_ID.str.split("_").str[-1], "gene": k.gene,
                         "psi": ((k.t0_R1 + k.t0_R2) / 2).round(3)})


def ops_nc():
    o = pd.read_csv(OPS_PROFILES, sep="\t",
                    usecols=["gene_id", "cell_count", "nucleus_mNeonGreen_mean", "cytoplasm_mNeonGreen_mean"])
    return pd.DataFrame({"TFORF_ID": o.gene_id, "cell_count": o.cell_count,
                         "log2_nc": np.log2(o.nucleus_mNeonGreen_mean / o.cytoplasm_mNeonGreen_mean)})


def psi_ops():
    """ORFs with both a steady-state PSI and an OPS profile."""
    return steady_state_psi().merge(ops_nc(), on="TFORF_ID", how="inner", validate="1:1")


def gene_summaries():
    """Gene LFC and per-line FDR on the side of the LFC (pos|fdr if LFC >= 0, else neg|fdr)."""
    lfc, fdr = {}, {}
    for ln in SCREENED:
        g = pd.read_csv(MAGECK / f"{ln}_HvL.gene_summary.txt", sep="\t").set_index("id")
        lfc[ln] = g["pos|lfc"]
        fdr[ln] = pd.Series(np.where(g["pos|lfc"] >= 0, g["pos|fdr"], g["neg|fdr"]), index=g.index)
    return pd.DataFrame(lfc), pd.DataFrame(fdr)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


# =============================================================================
# Panel A -- within-gene stability heterogeneity vs localization divergence
# =============================================================================
def panel_A():
    b = psi_ops()
    b = b[b.cell_count >= 20]
    rows = []
    for g, s in b.groupby("gene"):
        if len(s) < 3:
            continue
        rows.append(dict(gene=g, n_iso=len(s), stab_het=s.psi.std(), loc_div=s.log2_nc.std(),
                         concordance=stats.spearmanr(s.psi, s.log2_nc)[0]))
    G = pd.DataFrame(rows)
    G["stab_rank"] = G.stab_het.rank(ascending=False)
    G["loc_rank"] = G.loc_div.rank(ascending=False)
    tp = G[G.gene == "TP53"].iloc[0]
    cmap = plt.get_cmap("RdBu_r")

    with panel_style({"font.size": 7, "axes.linewidth": 0.6, "axes.labelsize": 7.5,
                      "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "xtick.major.width": 0.6,
                      "ytick.major.width": 0.6, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
                      "legend.fontsize": 6.3, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(3.9, 3.35))
        fig.subplots_adjust(left=0.16, right=0.88, top=0.88, bottom=0.14)
        other = G[G.gene != "TP53"]
        sc = ax.scatter(other.stab_het, other.loc_div, s=5 + other.n_iso * 3, c=other.concordance,
                        cmap=cmap, vmin=-1, vmax=1, alpha=0.9, edgecolor="white", linewidths=0.3, zorder=2)
        ax.scatter(tp.stab_het, tp.loc_div, s=5 + tp.n_iso * 3, c=[tp.concordance], cmap=cmap,
                   vmin=-1, vmax=1, edgecolor="k", linewidths=1.3, zorder=5)
        ax.annotate("TP53", (tp.stab_het, tp.loc_div), xytext=(5, 3), textcoords="offset points",
                    fontsize=7.5, fontweight="bold")
        ax.set_xlabel("within-gene stability heterogeneity\n(SD of steady-state PSI)")
        ax.set_ylabel("localization divergence\n(SD log2 nuc:cyto)")
        ax.margins(0.06)
        cb = fig.colorbar(sc, ax=ax, fraction=0.028, pad=0.02, ticks=[-1, 0, 1], aspect=26, shrink=0.6)
        cb.set_label("stability–localization\nconcordance ρ", fontsize=6.2)
        cb.ax.tick_params(labelsize=6, width=0.5, length=2)
        cb.outline.set_visible(False)
        for n in (3, 8, 15):
            ax.scatter([], [], s=5 + n * 3, facecolor="0.75", edgecolor="white", linewidths=0.3, label=f"{n}")
        ax.legend(title="# isoforms", loc="lower right", frameon=False, labelspacing=0.8,
                  handletextpad=0.3, borderpad=0.2)
        ax.set_title(f"{len(G)} multi-isoform genes · TP53 #{int(tp.stab_rank)} stability, "
                     f"#{int(tp.loc_rank)} loc-div", fontsize=6.0, loc="left", color="0.4",
                     style="italic", pad=8)
        save(fig, "fig05_stability_heterogeneity_vs_localization_divergence", dpi=300)
    print(f"A  {len(G)} genes; TP53 stability heterogeneity #{int(tp.stab_rank)}, localization divergence "
          f"#{int(tp.loc_rank)}, concordance rho = {tp.concordance:.2f}")


# =============================================================================
# Panel B -- domain architecture of the 12 TP53 isoforms
# =============================================================================
def panel_B():
    # top -> bottom, grouped by C-terminal domain
    iso = [("γ", "FL"), ("γ", "Δ40"), ("γ", "Δ133"), ("γ", "Δ160"),
           ("α", "FL"), ("α", "Δ40"), ("α", "Δ133"), ("α", "Δ160"),
           ("β", "FL"), ("β", "Δ40"), ("β", "Δ133"), ("β", "Δ160")]
    n_start = {"FL": 1, "Δ40": 40, "Δ133": 133, "Δ160": 160}
    c_end = {"α": 393, "β": 331, "γ": 331}
    tails = {"α": "", "β": "DQTSFQKENC", "γ": "MLLDLRWCYFLINSS"}
    deep, link = "#1F4E79", "0.78"
    # UniProt P04637: transactivation motifs, proline-rich region, DNA_BIND, NLS motif,
    # oligomerization region, basic C-terminal region
    domains = [("TAD1", 17, 25), ("TAD2", 48, 56), ("PRD", 69, 90), ("DBD", 102, 292),
               ("NLS", 305, 321), ("OD", 325, 356), ("CTD", 368, 387)]
    alpha_cterm = (331, 393)

    def label(nt, ct):
        return f"p53{ct}" if nt == "FL" else f"{nt}p53{ct}"

    def box(ax, x0, x1, y, color, h=0.20, z=3):
        ax.add_patch(Rectangle((x0, y - h), x1 - x0, 2 * h, facecolor=color, edgecolor="none", lw=0, zorder=z))

    ys, gap = [], 0.0
    for i in range(len(iso)):
        if i in (4, 8):
            gap += 0.6
        ys.append(i + gap)

    with panel_style({"font.size": 8.5, "axes.linewidth": 0.7}):
        fig, ax = plt.subplots(figsize=(10.0, 5.6))
        y_ref, xmax = -2.4, 393 + 24
        ax.add_patch(Rectangle((-58, y_ref - 1.05), xmax + 58, 1.9, facecolor="#eef2f7",
                               edgecolor="none", zorder=0, clip_on=False))
        ax.plot([1, 393], [y_ref, y_ref], color=link, lw=2.6, solid_capstyle="round", zorder=1)
        for nm, d0, d1 in domains:
            box(ax, d0, d1, y_ref, deep)
            ax.text((d0 + d1) / 2, y_ref - 0.52, nm, ha="center", va="bottom", fontsize=6.8)
        ax.text(-6, y_ref, "p53 (reference)", ha="right", va="center", fontsize=8.5, style="italic")

        for (ct, nt), y in zip(iso, ys):
            st, en = n_start[nt], c_end[ct]
            ax.plot([st, en + len(tails[ct])], [y, y], color=link, lw=2.6, solid_capstyle="round", zorder=1)
            for nm, d0, d1 in domains:
                if nm == "CTD":
                    continue
                a, b = max(st, d0), min(en, d1)
                if b > a:
                    box(ax, a, b, y, deep)
            if ct == "α":
                box(ax, max(st, alpha_cterm[0]), alpha_cterm[1], y, CTERM_COL["α"], z=4)
            else:
                box(ax, 331, 331 + len(tails[ct]), y, CTERM_COL[ct], z=4)
            ax.text(-6, y, label(nt, ct), ha="right", va="center", fontsize=8.5)

        for k, ct in enumerate("γαβ"):
            y0, y1 = ys[4 * k] - 0.5, ys[4 * k + 3] + 0.5
            ax.add_patch(Rectangle((-58, y0), 10, y1 - y0, facecolor=CTERM_COL[ct], clip_on=False, ec="white"))
            ax.text(-53, (y0 + y1) / 2, f"p53{ct}", rotation=90, va="center", ha="center",
                    fontsize=10, clip_on=False)

        ax.set_xlim(-58, xmax)
        ax.set_ylim(max(ys) + 0.9, y_ref - 1.15)
        ax.set_xticks([1, 40, 133, 160, 331, 393])
        ax.set_xlabel("residue position (reference P04637 numbering)")
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title("Domain architecture of the 12 TP53 isoforms (UniProt P04637)", fontsize=11,
                     loc="left", pad=8)
        leg = [Patch(fc=deep, label="conserved domains"), Patch(fc=link, label="linker"),
               Patch(fc=CTERM_COL["α"], label="α C-terminal region"),
               Patch(fc=CTERM_COL["β"], label="β C-terminal tail"),
               Patch(fc=CTERM_COL["γ"], label="γ C-terminal tail")]
        ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5,
                  frameon=False, fontsize=7.6, handlelength=1.3, columnspacing=1.3)
        save(fig, "fig05_tp53_isoform_domains", dpi=200)
    print("B  12 TP53 isoforms")


# =============================================================================
# Panels D - F -- TP53 isoform localization and stability by C-terminal domain
# =============================================================================
def panel_DEF():
    tails = ["α", "β", "γ"]
    marker = {"FL": "o", "Δ40": "s", "Δ133": "^", "Δ160": "D"}
    m = psi_ops().set_index("TFORF_ID")
    c = pd.DataFrame([dict(cell_line=cl, nterm=nt, ctail=ct, loc=m.loc[f"TFORF{cl}", "log2_nc"],
                           psi=m.loc[f"TFORF{cl}", "psi"], ops_ok=m.loc[f"TFORF{cl}", "cell_count"] >= 20)
                      for cl, (nt, ct) in TP53_ISOFORMS.items()])

    def markers(ax, d, x, y):
        for xi, yi, nt, ct in zip(x, y, d.nterm, d.ctail):
            ax.scatter(xi, yi, s=190, marker=marker[nt], color=CTERM_COL[ct], edgecolor="k", lw=0.5, zorder=4)

    def centred_x(d, y, thr, step=0.17):
        """Each C-terminal group is centred on its mean line; only points closer than thr in y are spread."""
        order = list(marker)
        x = np.zeros(len(d))
        for t in tails:
            idx = sorted(np.flatnonzero(d.ctail.to_numpy() == t), key=lambda i: y[i])
            clusters = [[idx[0]]]
            for i in idx[1:]:
                if y[i] - y[clusters[-1][-1]] < thr:
                    clusters[-1].append(i)
                else:
                    clusters.append([i])
            for cl in clusters:
                cl = sorted(cl, key=lambda i: order.index(d.nterm.iloc[i]))
                for k, i in enumerate(cl):
                    x[i] = tails.index(t) + (k - (len(cl) - 1) / 2) * step
        return x

    def grouped(ax, d, col, ylabel, title, drange, yticks):
        vals = {t: d.loc[d.ctail == t, col].to_numpy(float) for t in tails}
        for i, t in enumerate(tails):
            ax.hlines(vals[t].mean(), i - 0.36, i + 0.36, color="k", lw=0.5, zorder=3)
        bottom, top = drange
        span = top - bottom
        y = d[col].to_numpy(float)
        markers(ax, d, centred_x(d, y, 0.14 * span), y)
        p_anova = stats.f_oneway(*vals.values()).pvalue
        pw = stats.tukey_hsd(*vals.values()).pvalue
        lvl = top + 0.03 * span
        for i, j in [(0, 1), (1, 2), (0, 2)]:
            ax.plot([i, i, j, j], [lvl, lvl + 0.025 * span, lvl + 0.025 * span, lvl], color="k", lw=0.5)
            ns = pw[i, j] >= 0.05
            ax.text((i + j) / 2, lvl + (0.035 if ns else 0.0) * span, stars(pw[i, j]), ha="center",
                    va="bottom", fontsize=13 if ns else 18)
            lvl += 0.13 * span
        ax.set_ylim(bottom, max(lvl + 0.02 * span, yticks[-1]))
        ax.set_yticks(yticks)
        ax.set_yticklabels([str(t) for t in yticks])
        ax.set_xticks(range(3))
        ax.set_xticklabels(tails, fontsize=17)
        ax.set_xlabel("C-terminal domain")
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="center", pad=10)
        ax.set_box_aspect(1)
        return p_anova, pw

    with panel_style({"font.size": 15, "axes.labelsize": 16, "axes.titlesize": 16,
                      "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.linewidth": 0.5,
                      "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                      "xtick.major.size": 6, "ytick.major.size": 6,
                      "axes.spines.top": False, "axes.spines.right": False}):
        fig = plt.figure(figsize=(14.7, 4.5))
        gs = fig.add_gridspec(1, 4, wspace=0.42, left=0.05, right=0.99, bottom=0.17, top=0.88)
        axD, axE, axF, axL = (fig.add_subplot(gs[0, i]) for i in range(4))

        resD = grouped(axD, c[c.ops_ok], "loc", "OPS log2(N/C)", "Localization by C-terminus",
                       (0, 4.8), [0, 1, 2, 3, 4, 5])
        resE = grouped(axE, c, "psi", "FACS stability (PSI)", "Stability by C-terminus",
                       (1.2, 3.95), [1, 2, 3, 4])

        s = c[c.ops_ok]
        markers(axF, s, s["loc"], s["psi"])
        a, b0 = np.polyfit(s["loc"], s["psi"], 1)
        xr = np.linspace(s["loc"].min(), s["loc"].max(), 50)
        axF.plot(xr, a * xr + b0, ls="--", color="0.45", lw=0.5, zorder=2)
        rho, p = stats.spearmanr(s["loc"], s["psi"])
        ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"
        axF.text(0.04, 0.97, f"ρ = {rho:+.2f}\n{ptxt}\nn = {len(s)}", transform=axF.transAxes,
                 va="top", ha="left", fontsize=13)
        axF.set_xlim(-0.3, 5.0)
        axF.set_ylim(1.1, 3.9)
        axF.set_xticks([0, 1, 2, 3, 4, 5])
        axF.set_xlabel("OPS log2(N/C)")
        axF.set_ylabel("FACS stability (PSI)")
        axF.set_title("OPS localization vs FACS stability", loc="center", pad=10)
        axF.set_box_aspect(1)

        axL.axis("off")
        h1 = [Patch(facecolor=CTERM_COL[t], edgecolor="k", linewidth=0.5, label=t) for t in tails]
        h2 = [Line2D([0], [0], marker=mk, ls="", mfc="white", mec="k", mew=0.5, ms=14,
                     label="full length" if n == "FL" else n) for n, mk in marker.items()]
        l1 = axL.legend(handles=h1, title="C-terminal domain", loc="upper left", frameon=False,
                        fontsize=15, title_fontsize=15, bbox_to_anchor=(0.0, 1.0))
        l1._legend_box.align = "left"
        axL.add_artist(l1)
        l2 = axL.legend(handles=h2, title="N-terminus", loc="upper left", frameon=False,
                        fontsize=15, title_fontsize=15, bbox_to_anchor=(0.0, 0.52))
        l2._legend_box.align = "left"

        save_subset(fig, "fig05_localization_by_cterminus", keep=[axD], dpi=300)
        save_subset(fig, "fig05_stability_by_cterminus", keep=[axE], dpi=300)
        save_subset(fig, "fig05_localization_vs_stability", keep=[axF, axL], dpi=300)

    for k, (pa, tk) in (("D", resD), ("E", resE)):
        print(f"{k}  ANOVA p = {pa:.4f}; Tukey α-β {tk[0, 1]:.4f}, β-γ {tk[1, 2]:.4f}, α-γ {tk[0, 2]:.4f}")
    print(f"F  Spearman rho = {rho:+.3f}, p = {p:.2g}, n = {len(s)}")


# =============================================================================
# Panel I -- proteasome subunits x 9 screened lines
# =============================================================================
def panel_I():
    rows = [("1253", "Δ40p53α", "α"), ("1259", "Δ133p53α", "α"), ("1254", "Δ160p53α", "α"),
            ("1252", "Δ40p53β", "β"), ("1261", "Δ133p53β", "β"), ("1262", "Δ160p53β", "β"),
            ("1256", "p53γ", "γ"), ("1258", "Δ40p53γ", "γ"), ("1263", "Δ160p53γ", "γ")]
    modules = [("19S lid", ["PSMD3", "PSMD6", "PSMD7", "PSMD8", "PSMD11", "PSMD12", "PSMD13", "PSMD14", "SEM1"]),
               ("19S base", ["PSMD1", "PSMD2", "PSMD4", "ADRM1"]),
               ("19S ATPase", ["PSMC1", "PSMC2", "PSMC3", "PSMC4", "PSMC5", "PSMC6"]),
               ("20S α", [f"PSMA{i}" for i in range(1, 8)]),
               ("20S β", [f"PSMB{i}" for i in range(1, 8)])]
    L, F = gene_summaries()
    genes, bounds = [], []
    for name, gs in modules:
        present = [g for g in gs if g in L.index]
        bounds.append((len(genes), len(genes) + len(present), name))
        genes += present
    ids = [r[0] for r in rows]
    A = L.loc[genes, ids].T.to_numpy(float)
    Afdr = F.loc[genes, ids].T.to_numpy(float)
    vmax = np.nanpercentile(np.abs(A), 99)
    nrow, ncol = A.shape

    with panel_style({"font.size": 8, "axes.linewidth": 0.7}):
        fig, ax = plt.subplots(figsize=(0.32 * ncol + 2.6, 0.32 * nrow + 2.2))
        im = ax.imshow(A, aspect="equal", cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax))
        ax.set_xticks(np.arange(-0.5, ncol, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, nrow, 1), minor=True)
        ax.grid(which="minor", color="white", lw=0.8)
        ax.tick_params(which="minor", length=0)
        for i in range(nrow):
            for j in range(ncol):
                f = Afdr[i, j]
                if f < 0.10:
                    ax.plot(j, i, "o", ms=3.2, mfc="k", mec="k", mew=0, zorder=5)
                elif f < 0.25:
                    ax.plot(j, i, "o", ms=3.2, mfc="none", mec="k", mew=0.6, zorder=5)
        ax.set_xticks(range(ncol))
        ax.set_xticklabels(genes, rotation=45, ha="right", fontsize=6.8)
        for a, b, nm in bounds:
            if a > 0:
                ax.axvline(a - 0.5, color="0.15", lw=1.4)
            ax.text((a + b - 1) / 2, -0.95, nm, ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                    clip_on=False)
            ax.plot([a - 0.4, b - 0.6], [-0.62, -0.62], color="0.3", lw=1.4, clip_on=False)
        ax.set_yticks([])
        w = 0.5
        x0 = -0.5 - w
        for i, (_, nm, ct) in enumerate(rows):
            ax.add_patch(Rectangle((x0, i - 0.5), w, 1, color=CTERM_COL[ct], clip_on=False, ec="white", lw=0.8))
            ax.text(x0 - 0.25, i, nm, ha="right", va="center", fontsize=8.5, fontweight="bold",
                    color="#111", rotation=45, rotation_mode="anchor", clip_on=False)
        for yb in (2.5, 5.5):
            ax.axhline(yb, color="0.15", lw=1.4)
        ax.set_ylim(nrow - 0.5, -0.5)
        ax.set_xlim(x0, ncol - 0.5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        cbar = fig.colorbar(im, ax=ax, fraction=0.016, pad=0.10, aspect=18, shrink=0.6)
        cbar.set_label("High-vs-Low LFC", fontsize=8)
        cbar.ax.tick_params(labelsize=7)
        cbar.outline.set_visible(False)
        hleg = [Line2D([0], [0], marker="o", ls="", mfc="k", mec="k", ms=6, label="FDR < 0.10"),
                Line2D([0], [0], marker="o", ls="", mfc="none", mec="k", mew=0.9, ms=6, label="0.10–0.25")]
        ax.legend(handles=hleg, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2, frameon=False,
                  fontsize=7, handletextpad=0.3, columnspacing=1.1, title="per-line FDR", title_fontsize=7.6)
        ax.set_title("Proteasome subunits × 9 TP53-isoform lines", fontsize=10, fontweight="bold",
                     pad=24, loc="left")
        fig.tight_layout()
        save(fig, "fig05_proteasome_subunit_lfc", dpi=200)
    print(f"I  {nrow} lines x {ncol} subunits; colour range ±{vmax:.2f} (99th percentile of |LFC|)")


# =============================================================================
# Panel J -- differential LFC (gamma - alpha/beta) by gene set
# =============================================================================
def panel_J():
    gamma = ["1256", "1258", "1263"]
    ab = ["1253", "1259", "1254", "1252", "1261", "1262"]
    L, _ = gene_summaries()
    df = pd.DataFrame({"delta": L[gamma].mean(1) - L[ab].mean(1)})

    S = set(L.index)

    def pre(*p):
        return sorted(g for g in S if g.startswith(p))

    sets = {
        "proteasome 20S (PSMA/PSMB)": pre("PSMA", "PSMB"),
        "proteasome 19S (PSMC/PSMD)": pre("PSMC", "PSMD") + [g for g in ["ADRM1", "SEM1"] if g in S],
        "ribosome (RPL/RPS)": [g for g in pre("RPL", "RPS") if "RPS6K" not in g and not g.startswith("RPSA")]
                              + [g for g in ["RPSA"] if g in S],
        "chaperone (HSP/DNAJ/CCT)": pre("HSP", "DNAJ", "CCT") + [g for g in ["TCP1"] if g in S],
        "transl. init. (EIF)": pre("EIF"),
        "splicing (SF3/SNRNP/PRPF)": pre("SF3", "SNRNP", "PRPF"),
    }
    cat_of = {g: name for name, gs in sets.items() for g in gs}
    df["category"] = [cat_of.get(g, "") for g in df.index]
    rows = []
    for cat in sets:
        inset = df.category == cat
        d = df.loc[inset, "delta"].dropna()
        rest = df.loc[~inset, "delta"].dropna()
        rows.append([cat, len(d), d.mean(), d.sem(), stats.mannwhitneyu(d, rest, alternative="two-sided").pvalue])
    q = stats.false_discovery_control([r[4] for r in rows], method="bh")
    for r, qv in zip(rows, q):
        r.append(qv)
    alld = df.delta.dropna()
    rows.append(["all genes (background)", len(alld), alld.mean(), alld.sem(), np.nan, np.nan])
    tab = pd.DataFrame(rows, columns=["category", "n", "mean_delta", "sem_delta", "p", "q"]).sort_values("mean_delta")
    y = np.arange(len(tab))
    colors = ["#888888" if "background" in c else "#C0392B" if "proteasome" in c else
              "#2C6FB0" if "ribosome" in c else "#5B5B5B" for c in tab.category]

    with panel_style({"axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8}):
        fig, ax = plt.subplots(figsize=(6.9, 3.4))
        ax.barh(y, tab.mean_delta, xerr=tab.sem_delta, color=colors, height=0.7, edgecolor="k",
                linewidth=0.4, error_kw=dict(lw=0.7, ecolor="0.25"))
        ax.axvline(0, lw=0.8, color="k")
        for yi, (mu, se, qv, cat) in enumerate(zip(tab.mean_delta, tab.sem_delta, tab.q, tab.category)):
            if "background" in cat:
                continue
            txt = stars(qv)
            ax.text(max(mu + se, 0.0) + 0.03, yi, txt, va="center", ha="left", fontsize=7.5,
                    fontweight="bold" if txt != "n.s." else "normal", color="0.1")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{c}  (n={n})" for c, n in zip(tab.category, tab.n)], fontsize=7)
        ax.set_xlabel("mean ΔLFC  (γ − α/β)")
        ax.set_title("Differential dependence by gene set   ·   mean ± SEM\n"
                     "Mann–Whitney U vs background, BH-FDR:  *** q<0.001  ** q<0.01  * q<0.05",
                     fontsize=8, loc="left", fontweight="bold")
        ax.margins(x=0.14)
        fig.tight_layout()
        save(fig, "fig05_gene_set_differential_lfc", dpi=200)
    print("J  " + tab.round(4).to_string(index=False).replace("\n", "\n   "))


def main():
    panel_A()
    panel_B()
    panel_DEF()
    panel_I()
    panel_J()


if __name__ == "__main__":
    main()
