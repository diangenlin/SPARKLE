#!/usr/bin/env python3
"""
Figure S6 -- localization features and steady-state localization clusters.

Generates the Figure S6 panels, in this order, as Illustrator-editable PDFs:

  1. figS06_feature_composition.pdf
       Number of features of each sub-type at each feature selection step:
       all candidate features -> IQR >= 1 (z-scored) -> Spearman |r| <= 0.8.
  2. figS06_cluster_feature_heatmap.pdf
       ORFs (rows, grouped by cluster) x the 59 selected features (columns,
       Ward-clustered), z-scored.
  3. figS06_coassignment_heatmap.pdf
       Fraction of bootstrap re-clusterings in which two ORFs share a cluster.
  4. figS06_cluster_cosine_similarity.pdf
       Cosine similarity of ORF feature profiles: all pairs, pairs within each
       cluster, and pairs between that cluster and the rest.
  5. figS06_cluster_name_table.pdf
       Cluster colors, labels and names.
  6. figS06_phate_cluster_marker_zscore.pdf
       PHATE maps colored by the cluster-level z-score of 5 marker features.

All panels use the 1,793 steady-state ORFs and their 9 clusters (CL-1 .. CL-9).

Inputs  (../../data/OPS_TF_isoforms/):
  ops_steady_state_orf_profiles.tsv          per-ORF features, cluster, PHATE
  ops_steady_state_clusters.tsv              cluster label, name, color
  ops_selected_59_features.tsv               the 59 selected features
  ops_steady_state_coassignment_fraction.tsv ORF x ORF co-assignment fraction
Output  (../../figures_output/Figure_S06/)

Run from anywhere:
  python figS06.py
Requires: numpy, pandas, scipy, scikit-learn, statsmodels, matplotlib.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42          # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.stats import mannwhitneyu
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure2_.../
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
OPS = ROOT / "data" / "OPS_TF_isoforms"
OUT_DIR = ROOT / "figures_output" / "Figure_S06"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROFILES = OPS / "ops_steady_state_orf_profiles.tsv"
CLUSTERS = OPS / "ops_steady_state_clusters.tsv"
FEATURES_59 = OPS / "ops_selected_59_features.tsv"
COASSIGN = OPS / "ops_steady_state_coassignment_fraction.tsv"

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"

# ── Feature sub-types (panels 1 and 2) ────────────────────────────────────────
# Order = legend order (top to bottom) = stacking order in panel 1.
SUBTYPE_ORDER = ["intensity", "pftas", "haralick", "radial/spatial",
                 "hu_moment", "foci", "colocalization"]
SUBTYPE_LABELS = {"intensity": "Intensity", "pftas": "PFTAS (texture)",
                  "haralick": "Haralick (texture)", "radial/spatial": "Radial (distribution)",
                  "hu_moment": "Hu moment (distribution)", "foci": "Foci",
                  "colocalization": "Colocalization"}
SUBTYPE_COLORS = {"intensity": "#574571", "pftas": "#90719f", "haralick": "#b695bc",
                  "radial/spatial": "#dec5da", "hu_moment": "#c1d1aa", "foci": "#7fa074",
                  "colocalization": "#466c4b"}         # MetBrewer Cassatt2


def subtype_of(col):
    """Sub-type of a feature, from its column name."""
    if any(ch in col for ch in ("AF647", "AF555", "PacBlue")):
        return "colocalization"
    for key in ("haralick", "pftas", "hu_moment", "foci"):
        if key in col:
            return key
    if any(k in col for k in ("radial_cv", "mean_frac", "frac_at_d", "mass_displacement",
                              "mean_edge", "center_mass", "max_location")):
        return "radial/spatial"
    return "intensity"


# ── Shared helpers ────────────────────────────────────────────────────────────
def save_pdf(fig, name):
    """Save `fig` as OUT_DIR/figS06_<name>.pdf and check the PDF text is editable."""
    savefig_illustrator(fig, OUT_DIR / f"figS06_{name}", formats=("pdf",))
    plt.close(fig)


def cluster_table():
    """Cluster table indexed by cluster number (1-9): cluster_label, name, color."""
    return pd.read_csv(CLUSTERS, sep="\t", index_col="cluster")


def selected_features():
    """The 59 selected features, in rank order."""
    return pd.read_csv(FEATURES_59, sep="\t").sort_values("rank")["feature"].tolist()


def zscore_features(df, cols):
    """Median-impute missing values per column, then z-score across ORFs."""
    X = df[cols].to_numpy(float)
    for j in range(X.shape[1]):
        bad = ~np.isfinite(X[:, j])
        if bad.any():
            X[bad, j] = np.nanmedian(X[:, j])
    return StandardScaler().fit_transform(X)


def style_axes(ax):
    """Open axes (no top/right spines) with thick lines and ticks."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ax.spines.values():
        sp.set_linewidth(1.6)
    ax.tick_params(axis="both", length=6, width=1.6, direction="out", labelsize=9)


# ══════════════════════════════════════════════════════════════════════════════
# Panel 1 -- feature composition per selection step
# ══════════════════════════════════════════════════════════════════════════════
def panel_1_feature_composition(prof):
    """Stacked bars of feature sub-types at each selection step.

    Candidates: every TF-channel (mNeonGreen) feature, including its correlation
    with DAPI, TOMM20 and Fibrillarin. IQR step: features whose z-scored values
    (across ORFs) have IQR >= 1. Last step: the 59 selected features.
    """
    cand = [c for c in prof.columns if "mNeonGreen" in c and "AF750" not in c]
    Xz = zscore_features(prof, cand)
    iqr = np.percentile(Xz, 75, axis=0) - np.percentile(Xz, 25, axis=0)
    iqr_pass = [c for c, v in zip(cand, iqr) if v >= 1.0]
    final = selected_features()
    steps = [(f"All\n({len(cand)})", cand),
             (f"IQR >= 1.0\n({len(iqr_pass)})", iqr_pass),
             (f"Spearman\ncorrelation <= 0.8\n({len(final)})", final)]

    fig, ax = plt.subplots(figsize=(4, 4 * 4 / 3), constrained_layout=True)
    for i, (_, cols) in enumerate(steps):
        sub = pd.Series([subtype_of(c) for c in cols])
        bottom = 0
        for st in reversed(SUBTYPE_ORDER):         # bottom-up, so the first sub-type is on top
            n = int((sub == st).sum())
            if n == 0:
                continue
            ax.bar(i, n, bottom=bottom, color=SUBTYPE_COLORS[st], edgecolor="none", linewidth=0)
            if n >= 2:
                ax.text(i, bottom + n / 2, str(n), ha="center", va="center", fontsize=8,
                        color="white")
            bottom += n
        ax.text(i, bottom + 1, str(len(cols)), ha="center", va="bottom", fontsize=9)

    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([s for s, _ in steps], fontsize=9)
    ax.set_xlabel("Composition of localization features\nat each feature selection step",
                  fontsize=10, labelpad=6)
    ax.set_ylabel("Number of features", fontsize=10)
    present = {subtype_of(c) for c in cand}
    ax.legend(handles=[mpatches.Patch(color=SUBTYPE_COLORS[st], label=SUBTYPE_LABELS[st])
                       for st in SUBTYPE_ORDER if st in present],
              fontsize=8, frameon=False, loc="upper right")
    style_axes(ax)
    save_pdf(fig, "feature_composition")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 2 -- ORF x feature heatmap
# ══════════════════════════════════════════════════════════════════════════════
# Column sections: (first, last) position in the Ward column order, label, color.
SECTIONS = [(0, 23, "Multi-scale spatial texture", "#a6c8e8"),
            (24, 37, "Cytoplasmic distribution\n& organelle co-loc", "#5a97c1"),
            (38, 47, "Nuclear distribution,\npunctateness\n& co-loc", "#74c8c3"),
            (48, 58, "Peak position &\nperipheral texture", "#95c36e")]


def short_feature_name(col):
    """Compact feature name for the heatmap column labels."""
    for a, b in [("cytoplasm_", "cyto."), ("nucleus_", "nuc."), ("cell_", "cell."),
                 ("_mNeonGreen", ""), ("mNeonGreen_", "mNG."), ("correlation", "corr"),
                 ("lstsq_slope", "lstsq"), ("manders", "mand"), ("overlap", "ovlp")]:
        col = col.replace(a, b)
    return col


def panel_2_cluster_feature_heatmap(prof, cl):
    """z-scored 59 features (clipped to +-3).

    Columns: Ward clustering (dendrogram on top), sub-type strip, 4 sections.
    Rows: grouped by cluster (CL-1 at top), Ward-ordered within each cluster.
    """
    feats = selected_features()
    Xz = zscore_features(prof, feats)
    labs = prof["cluster_v8_r07"].astype(int).to_numpy()
    n_feat, n_cl = len(feats), len(cl)

    z_col = linkage(Xz.T, method="ward")
    col_order = leaves_list(z_col)
    feat_ord = [feats[i] for i in col_order]
    sub_ord = [subtype_of(c) for c in feat_ord]
    X_ord = Xz[:, col_order]
    rows = []
    for k in range(1, n_cl + 1):
        m = np.where(labs == k)[0]
        rows.extend(m[leaves_list(linkage(X_ord[m], method="ward"))].tolist() if len(m) > 1
                    else m.tolist())
    X_plot = np.clip(X_ord[rows], -3, 3)
    cl_plot = labs[rows]
    n_orf = len(rows)

    # Layout (figure fractions)
    gl, gr, gt, gb = 0.10, 0.80, 0.97, 0.18
    strip_w, gap = 0.015, 0.005
    h_tot = gt - gb
    h_dend, h_sect, h_sub = h_tot * 0.07, h_tot * 0.06, h_tot * 0.015
    h_heat = h_tot - h_dend - h_sect - h_sub
    b_dend = gt - h_dend
    b_sect = b_dend - h_sect
    b_sub = b_sect - h_sub
    x_l = gl + strip_w + gap

    fig = plt.figure(figsize=(8.0, 8.0))
    ax_dend = fig.add_axes([x_l, b_dend, gr - x_l, h_dend])
    ax_sect = fig.add_axes([x_l, b_sect, gr - x_l, h_sect])
    ax_sub = fig.add_axes([x_l, b_sub, gr - x_l, h_sub])
    ax_cl = fig.add_axes([gl, gb, strip_w, h_heat])
    ax_ht = fig.add_axes([x_l, gb, gr - x_l, h_heat])

    # Column dendrogram
    dend = dendrogram(z_col, no_plot=True, count_sort=False)
    for xs, ys in zip(dend["icoord"], dend["dcoord"]):
        ax_dend.plot([x / 10 - 0.5 for x in xs], ys, color="#333333", lw=0.6)
    ax_dend.set_xlim(-0.5, n_feat - 0.5)
    ax_dend.set_ylim(bottom=0)
    ax_dend.axis("off")

    # Column sections
    ax_sect.set_xlim(-0.5, n_feat - 0.5)
    ax_sect.set_ylim(0, 1)
    ax_sect.axis("off")
    for c0, c1, label, color in SECTIONS:
        ax_sect.add_patch(mpatches.Rectangle((c0 - 0.45, 0.04), c1 - c0 + 0.9, 0.92,
                                             facecolor=color, edgecolor="none"))
        if c1 < n_feat - 1:
            ax_ht.axvline(c1 + 0.5, color="white", lw=1.2, zorder=3)
        ax_sect.text((c0 + c1) / 2, 0.5, label, ha="center", va="center", fontsize=6.5,
                     linespacing=1.1)

    # Sub-type strip
    for j, st in enumerate(sub_ord):
        ax_sub.add_patch(plt.Rectangle((j - 0.5, 0), 1, 1, color=SUBTYPE_COLORS[st], linewidth=0))
    ax_sub.set_xlim(-0.5, n_feat - 0.5)
    ax_sub.set_ylim(0, 1)
    ax_sub.axis("off")

    # Cluster strip (left) with CL-k labels and white separators
    ax_cl.set_xlim(0, 1)
    ax_cl.set_ylim(n_orf - 0.5, -0.5)
    ax_cl.axis("off")
    pos = 0
    for k in range(1, n_cl + 1):
        n = int((cl_plot == k).sum())
        color = cl.loc[k, "color"]
        ax_cl.add_patch(plt.Rectangle((0, pos - 0.5), 1, n, color=color, linewidth=0))
        ax_cl.text(-0.6, pos + (n - 1) / 2, f"CL-{k}", ha="right", va="center", fontsize=7,
                   color=color)
        if k < n_cl:
            ax_ht.axhline(pos + n - 0.5, color="white", lw=0.8, zorder=3)
            ax_cl.axhline(pos + n - 0.5, color="white", lw=0.8, zorder=3)
        pos += n

    # Heatmap
    im = ax_ht.imshow(X_plot, aspect="auto", interpolation="nearest", cmap="RdBu_r",
                      vmin=-3, vmax=3, origin="upper", rasterized=True)
    ax_ht.set_xlim(-0.5, n_feat - 0.5)
    ax_ht.set_ylim(n_orf - 0.5, -0.5)
    ax_ht.set_yticks([])
    ax_ht.set_xticks(range(n_feat))
    ax_ht.set_xticklabels([short_feature_name(c) for c in feat_ord], rotation=90, fontsize=5)
    ax_ht.tick_params(axis="x", length=2, pad=2)
    for sp in ax_ht.spines.values():
        sp.set_linewidth(1.6)

    # Colorbar and legends on the right
    cb_left = gr + 0.025
    cbar = fig.colorbar(im, cax=fig.add_axes([cb_left, gb, 0.018, h_heat * 0.5]))
    cbar.outline.set_visible(False)
    cbar.set_label("z-scored feature value", fontsize=9)
    cbar.set_ticks([-3, -2, -1, 0, 1, 2, 3])
    cbar.ax.tick_params(labelsize=8)
    fig.legend(handles=[mpatches.Patch(color=cl.loc[k, "color"], label=f"CL-{k}")
                        for k in range(1, n_cl + 1)],
               title="Cluster", title_fontsize=8, fontsize=7, frameon=False, loc="upper left",
               bbox_to_anchor=(cb_left, gt), bbox_transform=fig.transFigure)
    fig.legend(handles=[mpatches.Patch(color=SUBTYPE_COLORS[st], label=SUBTYPE_LABELS[st])
                        for st in SUBTYPE_ORDER if st in sub_ord],
               title="Feature sub-type", title_fontsize=8, fontsize=7, frameon=False,
               loc="upper left", bbox_to_anchor=(cb_left, gt - 0.32),
               bbox_transform=fig.transFigure)

    fig.text((x_l + gr) / 2, 0.01, "59 final selected localization features",
             ha="center", va="bottom", fontsize=10)
    fig.text(0.01, gb + h_heat / 2, "ORFs grouped by steady-state localization cluster",
             ha="left", va="center", fontsize=10, rotation=90)
    save_pdf(fig, "cluster_feature_heatmap")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 3 -- bootstrap co-assignment heatmap
# ══════════════════════════════════════════════════════════════════════════════
def panel_3_coassignment_heatmap(prof, cl):
    """Co-assignment fraction over 100 re-clusterings of 90% subsamples.

    ORFs sorted by cluster, then within a cluster by their mean co-assignment
    with the other ORFs of that cluster (high first).
    """
    sm = pd.read_csv(COASSIGN, sep="\t", index_col="cell_barcode_0")
    assert (sm.index == prof["cell_barcode_0"]).all()
    sm = sm.to_numpy(float)
    labs = prof["cluster_v8_r07"].astype(int).to_numpy()
    n = len(labs)

    order, bounds, pos = [], [], 0
    for k in range(1, len(cl) + 1):
        idx = np.where(labs == k)[0]
        order.extend(idx[np.argsort(-np.nanmean(sm[np.ix_(idx, idx)], axis=1))].tolist())
        bounds.append((pos, pos + len(idx), k))
        pos += len(idx)
    sm = sm[np.ix_(order, order)]

    fig, ax = plt.subplots(figsize=(4.3, 4), constrained_layout=True)
    im = ax.imshow(sm, vmin=0, vmax=1, cmap="viridis", aspect="equal",
                   interpolation="nearest", rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("ORFs sorted by steady-state localization cluster", fontsize=10, labelpad=6)
    for sp in ax.spines.values():
        sp.set_linewidth(1.6)

    # Cluster color strip on the left, CL-k labels in cluster colors
    strip = make_axes_locatable(ax).append_axes("left", size="4%", pad=0.03)
    strip.set_xlim(0, 1)
    strip.set_ylim(n - 0.5, -0.5)
    for s, e, k in bounds:
        strip.add_patch(plt.Rectangle((0, s - 0.5), 1, e - s, color=cl.loc[k, "color"],
                                      linewidth=0))
    strip.set_yticks([(s + e - 1) / 2 for s, e, _ in bounds])
    strip.set_yticklabels([f"CL-{k}" for _, _, k in bounds], fontsize=6.5)
    strip.tick_params(axis="y", length=0, pad=2)
    for lbl, (_, _, k) in zip(strip.get_yticklabels(), bounds):
        lbl.set_color(cl.loc[k, "color"])
    strip.set_xticks([])
    for sp in strip.spines.values():
        sp.set_visible(False)
    strip.set_ylabel("ORFs sorted by steady-state localization cluster", fontsize=10, labelpad=4)

    cbar = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.set_label("Co-assignment fraction", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    save_pdf(fig, "coassignment_heatmap")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 4 -- cosine similarity within vs between clusters
# ══════════════════════════════════════════════════════════════════════════════
def panel_4_cluster_cosine_similarity(prof, cl):
    """Boxplots (no outliers) of pairwise cosine similarity of ORF profiles.

    Profile = the 59 selected features, z-scored across ORFs. Gray = all ORF
    pairs; per cluster k: green = both ORFs in k, blue = one ORF in k and one
    outside. Two-sided Mann-Whitney U, within vs between, Benjamini-Hochberg
    across the 9 clusters: *** q < 0.001, ** q < 0.01, * q < 0.05.
    """
    all_c, within_c, between_c = "#bdbdbd", "#5aae61", "#4393c3"
    Z = zscore_features(prof, selected_features())
    labs = prof["cluster_v8_r07"].astype(int).to_numpy()
    U = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    iu, ju = np.triu_indices(len(U), k=1)
    sim = (U @ U.T)[iu, ju]
    li, lj = labs[iu], labs[ju]
    ks = list(cl.index)
    within = {k: sim[(li == k) & (lj == k)] for k in ks}
    between = {k: sim[(li == k) ^ (lj == k)] for k in ks}
    p = [mannwhitneyu(within[k], between[k], alternative="two-sided").pvalue for k in ks]
    q = dict(zip(ks, multipletests(p, method="fdr_bh")[1]))

    def stars(v):
        return "***" if v < 1e-3 else "**" if v < 1e-2 else "*" if v < 0.05 else "ns"

    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    bw = 0.34
    box_kw = dict(widths=bw, patch_artist=True, showfliers=False,
                  medianprops=dict(color="black", linewidth=0.8),
                  whiskerprops=dict(linewidth=0.6), capprops=dict(linewidth=0.6),
                  boxprops=dict(linewidth=0.6))

    def box(data, x, color):
        for patch in ax.boxplot([data], positions=[x], **box_kw)["boxes"]:
            patch.set_facecolor(color)
            patch.set_edgecolor("black")

    box(sim, 0, all_c)
    for x, k in enumerate(ks, start=1):
        box(within[k], x - bw / 2 - 0.02, within_c)
        box(between[k], x + bw / 2 + 0.02, between_c)
        ax.axvline(x - 0.5, color="#e0e0e0", linewidth=0.5, zorder=0)
    ax.set_ylim(-1.05, 1.32)
    for x, k in enumerate(ks, start=1):
        ax.text(x, 1.04, stars(q[k]), ha="center", va="bottom", fontsize=7)
        ax.add_patch(mpatches.Rectangle((x - 0.45, 1.20), 0.9, 0.09, color=cl.loc[k, "color"],
                                        clip_on=False, linewidth=0))
    ax.axhline(0, color="#9e9e9e", linewidth=0.5, linestyle="--", zorder=0)
    ax.set_xticks(range(len(ks) + 1))
    ax.set_xticklabels(["All\nORFs"] + [f"CL-{k}" for k in ks], fontsize=6.5)
    ax.set_xlim(-0.6, len(ks) + 0.6)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_ylabel("Cosine similarity between ORF localization profiles", fontsize=8)
    ax.set_xlabel("Steady-state localization cluster", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[mpatches.Patch(facecolor=c, edgecolor="black", linewidth=0.5, label=l)
                       for c, l in [(all_c, "Global"), (within_c, "Within"),
                                    (between_c, "Between")]],
              fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0),
              handlelength=1.2)
    fig.tight_layout()
    save_pdf(fig, "cluster_cosine_similarity")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 5 -- cluster name table
# ══════════════════════════════════════════════════════════════════════════════
def panel_5_cluster_name_table(cl):
    """One row per cluster: color bar, CL-k, localization name."""
    n = len(cl)
    fig = plt.figure(figsize=(3.0, 0.26 * (n + 1)))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 3.0)
    ax.set_ylim(n + 0.9, -0.1)                     # row 0 = header at top
    ax.axis("off")
    x_bar, bar_w, x_cl, x_name = 0.08, 0.16, 0.34, 0.86
    ax.text(x_cl, 0.4, "Cluster", fontsize=8, va="center")
    ax.text(x_name, 0.4, "Localization", fontsize=8, va="center")
    ax.plot([0.05, 2.95], [0.85, 0.85], color="#000000", lw=0.8, solid_capstyle="butt")
    for i, (k, r) in enumerate(cl.iterrows(), start=1):
        y = i + 0.4
        ax.add_patch(mpatches.Rectangle((x_bar, y - 0.42), bar_w, 0.84,
                                        facecolor=r["color"], edgecolor="none"))
        ax.text(x_cl, y, r["cluster_label"], fontsize=8, va="center")
        ax.text(x_name, y, r["name"], fontsize=8, va="center")
    save_pdf(fig, "cluster_name_table")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 6 -- PHATE maps colored by cluster-level marker z-scores
# ══════════════════════════════════════════════════════════════════════════════
MARKERS = [("log2_nc", "log2(N/C)"),
           ("nucleus_correlation_PacBlue_mNeonGreen", "Nuclear TF-DAPI"),
           ("nucleus_correlation_AF647_mNeonGreen", "Nuclear TF-Fibrillarin"),
           ("cell_correlation_AF555_mNeonGreen", "Cell TF-TOMM20"),
           ("cell_correlation_mNeonGreen_AF750", "Cell TF-Phalloidin")]


def panel_6_phate_cluster_marker_zscore(prof):
    """One PHATE map per marker. Each ORF is colored by its cluster's z-score:
    the marker's cluster means, z-scored across the 9 clusters.
    log2(N/C) = log2(nuclear mean / cytoplasmic mean TF intensity).
    """
    df = prof.copy()
    df["log2_nc"] = np.log2(df["nucleus_mNeonGreen_mean"] / df["cytoplasm_mNeonGreen_mean"])
    x, y = df["phate_0"].to_numpy(), df["phate_1"].to_numpy()
    labs = df["cluster_v8_r07"].astype(int).to_numpy()
    ks = sorted(np.unique(labs))
    zs = []
    for col, _ in MARKERS:
        means = np.array([df[col].to_numpy()[labs == k].mean() for k in ks])
        zmap = dict(zip(ks, (means - means.mean()) / (means.std(ddof=0) or 1.0)))
        zs.append(np.array([zmap[k] for k in labs]))
    vmax = np.ceil(max(np.abs(z).max() for z in zs) * 10) / 10

    xc, yc = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    half = max(np.ptp(x), np.ptp(y)) / 2 * 1.05     # same square limits for all maps

    fig, axes = plt.subplots(1, len(MARKERS), figsize=(20, 4), constrained_layout=True)
    fig.get_layout_engine().set(wspace=0.02, hspace=0.0)
    for ax, z, (_, label) in zip(axes, zs, MARKERS):
        sc = ax.scatter(x, y, c=z, cmap="RdBu_r", norm=Normalize(-vmax, vmax),
                        s=12, alpha=0.7, linewidths=0, rasterized=True)
        ax.set_xlim(xc - half, xc + half)
        ax.set_ylim(yc - half, yc + half)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(1.6)
        ax.set_xlabel(label, fontsize=10, labelpad=6)
    cb = fig.colorbar(sc, ax=axes[-1], orientation="vertical",
                      fraction=0.060, pad=0.02, aspect=12, shrink=0.5)
    cb.outline.set_visible(False)
    cb.set_label("z-score (across clusters)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    save_pdf(fig, "phate_cluster_marker_zscore")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    apply_illustrator_rc(font=FONT)
    profiles = pd.read_csv(PROFILES, sep="\t", low_memory=False)
    clusters = cluster_table()
    panel_1_feature_composition(profiles)
    panel_2_cluster_feature_heatmap(profiles, clusters)
    panel_3_coassignment_heatmap(profiles, clusters)
    panel_4_cluster_cosine_similarity(profiles, clusters)
    panel_5_cluster_name_table(clusters)
    panel_6_phate_cluster_marker_zscore(profiles)
