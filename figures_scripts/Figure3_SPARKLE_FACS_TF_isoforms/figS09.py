#!/usr/bin/env python3
"""
Figure S9 -- SPARKLE-FACS sequencing and library QC of the TF-isoform screen
(single-colour degradation pulse-chase, chase times t0-t12 h, replicates R1/R2).

Generates seven Illustrator-editable PDFs (one per panel; each panel keeps the size it has in the
assembled figure):

  figS09_unsorted_library_representation.pdf   (A) per-ORF library representation in the unsorted
                                                   pre-sort input: mean CPM over the 4 input samples
                                                   (each normalised to counts per million)
  figS09_sequencing_depth_per_sample.pdf       (B) reads mapped to the library per sample (sum of the
                                                   4 sort bins)
  figS09_sort_bin_composition_per_sample.pdf   (C) per-sample read fraction in each sort bin
  figS09_quantifiable_orfs_per_sample.pdf      (D) ORFs with a quantifiable PSI (>= 20 reads over the
                                                   4 bins) per sample
  figS09_replicate_psi_reproducibility.pdf     (E) PSI R1 vs R2 at each chase time (hexbin, Pearson r)
  figS09_psi_vs_read_depth.pdf                 (F) steady-state PSI vs t0 read depth (Spearman rho)
  figS09_gps_comparison.pdf                    (G) GPS stability (Yen et al. 2008) of genes binned by
                                                   quartile of our reference-isoform steady-state PSI

PSI (protein stability index) = weighted sort-bin position in [1, 4] (bin 1 least stable ... bin 4
most stable). Steady-state PSI = mean(t0_R1, t0_R2), both replicates required. Reference = UniProt
reviewed canonical isoform (master-table `category` == "reference"); per gene, PSI averaged over its
reference clones.

Input   (../../data/):
  FACS_TF_isoforms/TF_isoform_FACS_bin_counts.csv   sorted bin counts t0-t12 and the unsorted
                                                    pre-sort input columns unsorted_t{0,12}_R{1,2}
  FACS_TF_isoforms/TF_isoform_PSI_kinetics.csv      PSI per chase time and replicate
  TF_isoform_master_table.csv                       gene, category (reference clones, panel G)
  FACS_TF_isoforms/external/gps2008_psi.csv         GPS screen, Yen et al. Science 2008 (SOM Table S2)
Output  (../../figures_output/Figure_S09/)

Run from anywhere:
  python figS09.py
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
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter
from scipy import stats

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure3_SPARKLE_FACS_TF_isoforms/
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
DATA = ROOT / "data"
FACS = DATA / "FACS_TF_isoforms"
OUT_DIR = ROOT / "figures_output" / "Figure_S09"

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"

# ── Constants ─────────────────────────────────────────────────────────────────
TPS = [0, 2, 4, 6, 8, 12]
REPS = [1, 2]
SAMPLES = [(t, r) for t in TPS for r in REPS]
MIN_READS = 20                                     # reads over the 4 bins for a quantifiable PSI
BLUE = "#1F6E9C"
TCMAP = LinearSegmentedColormap.from_list("blue_time", ["#cfe0ee", "#7fb0d8", "#1f6e9c", "#123f57"])
TCOL = {t: TCMAP(i / (len(TPS) - 1)) for i, t in enumerate(TPS)}
GRAMP = LinearSegmentedColormap.from_list("stab", ["#1f6e9c", "#cfd6d8", "#d8443c"])
GCOL = [GRAMP(i / 3) for i in range(4)]
NB = 4                                             # PSI quartiles in panel G
FIGSIZE = (16.5, 11.6)                             # size of the assembled figure; panels keep their size in it


def set_style():
    apply_illustrator_rc(font=FONT)
    matplotlib.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                                "axes.linewidth": 0.8})


def bcol(t, r, b):
    return f"t{t}_R{r}_bin{b}"


def load():
    bc = pd.read_csv(FACS / "TF_isoform_FACS_bin_counts.csv"); bc["Ref_ID"] = bc.Ref_ID.astype(str).str.strip()
    psi = pd.read_csv(FACS / "TF_isoform_PSI_kinetics.csv"); psi["Ref_ID"] = psi.Ref_ID.astype(str).str.strip()
    mt = pd.read_csv(DATA / "TF_isoform_master_table.csv", usecols=["Ref_ID", "gene", "category"])
    mt["Ref_ID"] = mt.Ref_ID.astype(str).str.strip()
    gps = pd.read_csv(FACS / "external" / "gps2008_psi.csv"); gps["gene_name"] = gps.gene_name.astype(str).str.strip()
    return bc, psi, mt, gps


def compute(bc, psi, mt, gps):
    d = {}
    # A: depth-normalised reads (mean CPM) per ORF in the unsorted pre-sort input; each of the 4 input
    # samples is normalised to counts per million, then averaged (equal weight per sample)
    U = bc[["unsorted_t0_R1", "unsorted_t0_R2", "unsorted_t12_R1", "unsorted_t12_R2"]].to_numpy(float)
    uns = pd.Series((U / U.sum(0) * 1e6).mean(1))
    d["uns"] = uns[uns > 0]
    # B-D: per-sample aggregates of the sorted bins
    d["sample_tot"] = np.array([bc[[bcol(t, r, b) for b in (1, 2, 3, 4)]].to_numpy().sum() for (t, r) in SAMPLES])
    d["sample_binsum"] = np.array([[bc[bcol(t, r, b)].sum() for b in (1, 2, 3, 4)] for (t, r) in SAMPLES])
    d["sample_nquant"] = np.array([int((bc[[bcol(t, r, b) for b in (1, 2, 3, 4)]].sum(axis=1) >= MIN_READS).sum())
                                   for (t, r) in SAMPLES])
    # F: t0 read depth = sum of the t0 sorted bins
    bc = bc.copy()
    bc["t0_depth"] = bc[[f"t0_R{r}_bin{b}" for r in (1, 2) for b in (1, 2, 3, 4)]].sum(axis=1)
    pm = psi.copy(); pm["PSI"] = (pm.t0_R1 + pm.t0_R2) / 2; pm = pm[pm.t0_R1.notna() & pm.t0_R2.notna()]
    dd = pm[["Ref_ID", "PSI"]].merge(bc[["Ref_ID", "t0_depth"]], on="Ref_ID")
    d["Ddepth"] = dd[dd.t0_depth > 0]
    # G: per-gene reference steady-state PSI vs the GPS screen
    cg = mt.merge(psi[["Ref_ID", "t0_R1", "t0_R2"]], on="Ref_ID"); cg["t0_PSI"] = (cg.t0_R1 + cg.t0_R2) / 2
    cg = cg[cg.category == "reference"].dropna(subset=["t0_PSI"])
    ours = cg.groupby("gene", as_index=False).t0_PSI.mean().rename(columns={"gene": "gene_name",
                                                                           "t0_PSI": "reference_t0_PSI"})
    ours["gene_name"] = ours.gene_name.astype(str).str.strip()
    G = ours.merge(gps, on="gene_name")
    G["bin"] = pd.qcut(G.reference_t0_PSI, NB, labels=False)
    d["G"] = G
    d["groups"] = [G[G.bin == i].gps_psi.values for i in range(NB)]
    return d


# ── Layout: the grid of the assembled figure, so every panel keeps its size ──
def panel_figure():
    fig = plt.figure(figsize=FIGSIZE)
    outer = fig.add_gridspec(3, 1, height_ratios=[0.92, 1.05, 1.12], hspace=0.30)
    gs1 = outer[0].subgridspec(1, 4, wspace=0.42)
    gs2 = outer[1].subgridspec(1, 7, width_ratios=[1, 1, 1, 1, 1, 1, 0.09], wspace=0.28)
    gs3 = outer[2].subgridspec(1, 3, width_ratios=[1, 1, 0.9], wspace=0.42)
    return fig, gs1, gs2, gs3


def plain_log_ticks(cb):
    """Label a log-scale colorbar 1, 10, 100 as plain text (default 10^n labels are mathtext,
    which Illustrator splits into one text object per glyph)."""
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    cb.ax.yaxis.set_minor_formatter(NullFormatter())


def save(fig, stem):
    savefig_illustrator(fig, OUT_DIR / f"figS09_{stem}", formats=("pdf",))
    plt.close(fig)


x = np.arange(len(SAMPLES))
LABS = [f"t{t} R{r}" for (t, r) in SAMPLES]
TCOLS = [TCOL[t] for (t, r) in SAMPLES]


def time_legend(ax):
    """Chase-time colour key (B, D)."""
    ax.legend(handles=[Patch(fc=TCOL[t], ec="none", label=f"t{t} h") for t in TPS], ncol=3, fontsize=7.6,
              frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.07), handlelength=1.1,
              columnspacing=1.0, title="chase time", title_fontsize=7.8)


def panel_A(d):
    fig, gs1, _, _ = panel_figure()
    uns = d["uns"]
    ax = fig.add_subplot(gs1[0])
    ax.hist(np.log10(uns), bins=50, color=BLUE, alpha=0.80, edgecolor="none")
    ax.axvline(np.log10(uns.median()), color="black", ls="--", lw=1.3)
    ax.text(np.log10(uns.median()) + 0.05, ax.get_ylim()[1] * 0.9, f"median {uns.median():,.0f}", fontsize=8)
    ax.set_xlabel("log10 mean CPM per ORF (unsorted input)", fontsize=9); ax.set_ylabel("number of ORFs", fontsize=9)
    ax.text(0.03, 0.94, f"n = {len(uns):,} ORFs", transform=ax.transAxes, ha="left", va="top", fontsize=8)
    save(fig, "unsorted_library_representation")


def panel_B(d):
    fig, gs1, _, _ = panel_figure()
    ax = fig.add_subplot(gs1[1])
    ax.bar(x, d["sample_tot"] / 1e6, color=TCOLS, edgecolor="none")
    ax.set_xticks(x); ax.set_xticklabels(LABS, fontsize=7, rotation=90); ax.set_ylabel("mapped reads (millions)", fontsize=9)
    time_legend(ax)
    save(fig, "sequencing_depth_per_sample")


def panel_C(d):
    fig, gs1, _, _ = panel_figure()
    ax = fig.add_subplot(gs1[2])
    sb = d["sample_binsum"]
    frac = sb / sb.sum(axis=1, keepdims=True) * 100; bottom = np.zeros(len(SAMPLES))
    for gi in range(4):
        ax.bar(x, frac[:, gi], bottom=bottom, width=0.82, color=GCOL[gi], edgecolor="none"); bottom += frac[:, gi]
    ax.axhline(25, color="0.25", ls=":", lw=0.9)
    ax.set_ylim(0, 100); ax.set_xlim(-0.6, len(SAMPLES) - 0.4); ax.set_xticks(x); ax.set_xticklabels(LABS, fontsize=7, rotation=90)
    ax.set_ylabel("% of sample reads per bin", fontsize=9)
    ax.legend(handles=[Patch(fc=GCOL[gi], ec="none", label=f"bin {gi + 1}") for gi in range(4)], ncol=4,
              fontsize=7.6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.07), handlelength=1.0,
              columnspacing=0.9, title="sort bin (low→high PSI)", title_fontsize=7.8)
    save(fig, "sort_bin_composition_per_sample")


def panel_D(d):
    fig, gs1, _, _ = panel_figure()
    ax = fig.add_subplot(gs1[3])
    nq = d["sample_nquant"]
    ax.bar(x, nq, color=TCOLS, edgecolor="none")
    ax.set_xticks(x); ax.set_xticklabels(LABS, fontsize=7, rotation=90)
    ax.set_ylabel("ORFs with quantifiable PSI", fontsize=9); ax.set_ylim(0, nq.max() * 1.12)
    time_legend(ax)
    save(fig, "quantifiable_orfs_per_sample")


def panel_E(psi):
    fig, _, gs2, _ = panel_figure()
    vmax = 0                                       # one density scale for the six hexbins
    for t in TPS:
        a, b = psi[f"t{t}_R1"], psi[f"t{t}_R2"]; m = a.notna() & b.notna()
        f0, a0 = plt.subplots()
        h0 = a0.hexbin(a[m], b[m], gridsize=38, extent=(1, 4, 1, 4), mincnt=1)
        vmax = max(vmax, h0.get_array().max()); plt.close(f0)
    hb, rs = None, {}
    for i, t in enumerate(TPS):
        ax = fig.add_subplot(gs2[i]); a, b = psi[f"t{t}_R1"], psi[f"t{t}_R2"]; m = a.notna() & b.notna(); a, b = a[m], b[m]
        rp = stats.pearsonr(a, b)[0]; rs[f"t{t}"] = (rp, int(m.sum()))
        hb = ax.hexbin(a, b, gridsize=38, extent=(1, 4, 1, 4), cmap="Blues", mincnt=1,
                       norm=LogNorm(vmin=1, vmax=vmax), linewidths=0); hb.set_rasterized(True)
        ax.plot([1, 4], [1, 4], color="#999", lw=0.7, ls="--"); ax.set_xlim(1, 4); ax.set_ylim(1, 4); ax.set_aspect("equal", "box")
        ax.text(0.05, 0.96, f"t{t} h\nr = {rp:.2f}\nn = {m.sum():,}", transform=ax.transAxes, ha="left", va="top", fontsize=7.6)
        ax.set_xlabel("PSI R1", fontsize=8)
        if i == 0:
            ax.set_ylabel("PSI R2", fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    cax = fig.add_subplot(gs2[6]); cb = fig.colorbar(hb, cax=cax); plain_log_ticks(cb)
    cb.set_label("point density", fontsize=7.5); cb.ax.tick_params(labelsize=6.5); cb.outline.set_visible(False)
    p = cax.get_position(); cax.set_position([p.x0, p.y0 + p.height * 0.24, p.width * 0.5, p.height * 0.52])
    save(fig, "replicate_psi_reproducibility")
    return rs


def panel_F(d):
    fig, _, _, gs3 = panel_figure()
    Dd = d["Ddepth"]
    ax = fig.add_subplot(gs3[0])
    rd = stats.spearmanr(Dd.t0_depth, Dd.PSI)
    hb = ax.hexbin(np.log10(Dd.t0_depth), Dd.PSI, gridsize=42, cmap="Blues", mincnt=1, linewidths=0); hb.set_rasterized(True)
    cb = fig.colorbar(hb, ax=ax, fraction=0.035, pad=0.02, shrink=0.72, aspect=28)
    cb.set_label("point density", fontsize=7.5); cb.ax.tick_params(labelsize=6.5); cb.outline.set_visible(False)
    ax.set_xlabel("t0 read depth (log10 mapped reads)", fontsize=9.5); ax.set_ylabel("PSI (t0)", fontsize=9.5); ax.set_ylim(1, 4)
    ax.text(0.04, 0.96, f"Spearman ρ = {rd.correlation:+.2f}\n(p = {rd.pvalue:.0e}, n = {len(Dd):,})",
            transform=ax.transAxes, ha="left", va="top", fontsize=9)
    ax.set_box_aspect(1)
    save(fig, "psi_vs_read_depth")
    return rd


def panel_G(d):
    fig, _, _, gs3 = panel_figure()
    G, groups = d["G"], d["groups"]
    rG = stats.spearmanr(G.reference_t0_PSI, G.gps_psi)
    ax = fig.add_subplot(gs3[1])
    lab = [f"Q{i + 1}" for i in range(NB)]; lab[0] = "Q1\n(least\nstable)"; lab[-1] = f"Q{NB}\n(most\nstable)"
    cols = [GRAMP(i / (NB - 1)) for i in range(NB)]
    parts = ax.violinplot(groups, positions=range(NB), widths=0.85, showextrema=False)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(cols[i]); pc.set_alpha(0.80); pc.set_edgecolor("#555"); pc.set_linewidth(0.6)
    for i, g in enumerate(groups):
        q1, med, q3 = np.percentile(g, [25, 50, 75])
        ax.plot([i, i], [q1, q3], color="#333", lw=4.5, alpha=0.55, solid_capstyle="round", zorder=4)
    meds = [np.median(g) for g in groups]
    ax.plot(range(NB), meds, "-", color="#222", lw=1.6, zorder=5)
    ax.plot(range(NB), meds, "o", mfc="white", mec="#222", mew=1.4, ms=6, zorder=6)
    ax.set_xticks(range(NB)); ax.set_xticklabels(lab, fontsize=8.5)
    ax.set_xlabel("our PSI quartile  (K562 HaloTag, 1–4)", fontsize=9.5); ax.set_ylabel("GPS PSI  (Yen 2008, 1–7)", fontsize=9.5)
    ax.text(0.04, 0.96, f"Spearman ρ = {rG.correlation:+.2f}\n(p = {rG.pvalue:.0e}, n = {len(G)} genes)",
            transform=ax.transAxes, ha="left", va="top", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_box_aspect(1)
    save(fig, "gps_comparison")
    return rG


def main():
    set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bc, psi, mt, gps = load()
    d = compute(bc, psi, mt, gps)
    panel_A(d); panel_B(d); panel_C(d); panel_D(d)
    rs = panel_E(psi)
    rd = panel_F(d)
    rG = panel_G(d)
    print(f"A unsorted input: n = {len(d['uns']):,} ORFs, median CPM = {d['uns'].median():,.1f}")
    print(f"B mapped reads per sample (M): {np.round(d['sample_tot'] / 1e6, 2).tolist()}")
    print(f"D quantifiable ORFs per sample: {d['sample_nquant'].tolist()}")
    print("E replicate Pearson r (n): " + ", ".join(f"{k} {v[0]:.3f} ({v[1]})" for k, v in rs.items()))
    print(f"F PSI vs t0 depth: n = {len(d['Ddepth']):,}, Spearman rho = {rd.correlation:+.3f}, p = {rd.pvalue:.1e}")
    print(f"G GPS comparison: n = {len(d['G'])} genes, Spearman rho = {rG.correlation:+.3f}, p = {rG.pvalue:.1e}")


if __name__ == "__main__":
    main()
