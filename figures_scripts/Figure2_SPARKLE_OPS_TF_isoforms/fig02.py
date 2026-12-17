#!/usr/bin/env python3
"""
Figure 2 -- TF isoform library and OPS localization clusters.

Generates the five Figure 2 panels, in this order, as Illustrator-editable PDFs:

  1. fig02_TF_library_donut_lambert_dbd_family.pdf
       TF library composition: genes per Lambert DNA-binding-domain (DBD) family.
  2. fig02_phate_clusters.pdf
       PHATE map of the steady-state ORF profiles, colored by localization cluster.
  3. fig02_cluster_marker_heatmap.pdf
       Per-cluster mean of 5 marker features, z-scored across clusters.
  4. fig02_isoform_cluster_span.pdf
       For genes with >= 2 ORFs: the range of clusters their ORFs fall into.
  5. fig02_shared_phate_tc3.pdf
       Shared PHATE embedding of the 30 / 60 / 120 min profiles, colored by
       synthesis time, steady-state cluster, and log2(N/C).

Inputs  (../../data/):
  TF_isoform_master_table.csv                         ORF library + Lambert DBD family
  OPS_TF_isoforms/ops_steady_state_orf_profiles.tsv   steady-state per-ORF features,
                                                      cluster and PHATE coordinates
  OPS_TF_isoforms/ops_steady_state_clusters.tsv       cluster colors
  OPS_TF_isoforms/ops_selected_59_features.tsv        the 59 clustering features
  OPS_TF_isoforms/ops_all_conditions_orf_features.tsv per-ORF features in every condition
Output  (../../figures_output/Figure_2/)

Run from anywhere:
  python fig02.py
Requires: numpy, pandas, matplotlib, scikit-learn, phate.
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
import phate
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure2_.../
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
DATA = ROOT / "data"
OPS = DATA / "OPS_TF_isoforms"
OUT_DIR = ROOT / "figures_output" / "Figure_2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MASTER = DATA / "TF_isoform_master_table.csv"
SS_PROFILES = OPS / "ops_steady_state_orf_profiles.tsv"
CLUSTERS = OPS / "ops_steady_state_clusters.tsv"
FEATURES_59 = OPS / "ops_selected_59_features.tsv"
ALL_CONDITIONS = OPS / "ops_all_conditions_orf_features.tsv"

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"

# HaloTag channel used for N/C (standard laser power)
NUC, CYTO = "nucleus_mNeonGreen_mean", "cytoplasm_mNeonGreen_mean"


def save_pdf(fig, name):
    """Save `fig` as OUT_DIR/fig02_<name>.pdf and check the PDF text is editable."""
    savefig_illustrator(fig, OUT_DIR / f"fig02_{name}", formats=("pdf",))
    plt.close(fig)


def cluster_colors():
    """{cluster number: hex color} for the steady-state localization clusters."""
    c = pd.read_csv(CLUSTERS, sep="\t")
    return dict(zip(c["cluster"].astype(int), c["color"]))


# ══════════════════════════════════════════════════════════════════════════════
# Panel 1 -- TF library donut by Lambert DBD family
# ══════════════════════════════════════════════════════════════════════════════
def panel_1_library_donut():
    """Donut of library genes per DBD family.

    Families with >= 20 genes are shown individually; smaller families are
    pooled as "Other"; genes without a Lambert DBD are pooled with "Unknown".
    Each gene has a single DBD across its ORFs, so slices count genes.
    """
    palette = ["#d8443c", "#633372", "#fe9b00", "#92c051", "#f4c40f",
               "#2b9b81", "#e6a2a6", "#9f5691", "#1f6e9c", "#aa7aa1"]
    min_genes = 20
    unknown_lbl = "Unknown / unannotated"

    df = pd.read_csv(MASTER, usecols=["Ref_ID", "gene", "DBD"])
    df["DBD"] = df["DBD"].fillna("Unknown")
    assert (df.groupby("gene")["DBD"].nunique() == 1).all(), "gene with >1 DBD"
    n_orfs, n_genes = len(df), df["gene"].nunique()

    fam = df.groupby("DBD")["gene"].nunique().rename("n").reset_index()
    named = (fam[(fam["DBD"] != "Unknown") & (fam["n"] >= min_genes)]
             .sort_values("n", ascending=False))
    unknown_n = int(fam.loc[fam["DBD"] == "Unknown", "n"].sum())
    other_n = int(fam.loc[(fam["DBD"] != "Unknown") & (fam["n"] < min_genes), "n"].sum())

    families = list(named["DBD"]) + [unknown_lbl, "Other"]
    sizes = list(named["n"]) + [unknown_n, other_n]
    colors = palette[:len(named)] + ["#aaaaaa", "#d8d8d8"]
    assert sum(sizes) == n_genes

    fig, ax = plt.subplots(figsize=(6, 6))
    wedges, _ = ax.pie(sizes, colors=colors, startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.50, edgecolor="white", linewidth=1.5))

    # Percentages: inside the ring if >= 6 %, otherwise outside with an arrow.
    inside_min, r_mid, r_tip, r_label, min_sep = 6.0, 0.75, 0.97, 1.42, 0.13
    outside = []
    for w, s in zip(wedges, sizes):
        pct = s / n_genes * 100
        a = np.deg2rad((w.theta1 + w.theta2) / 2)
        if pct >= inside_min:
            ax.text(r_mid * np.cos(a), r_mid * np.sin(a), f"{pct:.1f}%",
                    ha="center", va="center", fontsize=8, fontweight="bold")
        else:
            outside.append((a, pct))
    placed = []                                    # stagger labels that would overlap
    for a, pct in sorted(outside):
        lx, ly = r_label * np.cos(a), r_label * np.sin(a)
        for px, py in placed:
            if abs(lx - px) < 0.35 and abs(ly - py) < min_sep:
                ly = py + (1 if ly >= py else -1) * min_sep
        placed.append((lx, ly))
        ax.annotate(f"{pct:.1f}%", xy=(r_tip * np.cos(a), r_tip * np.sin(a)),
                    xytext=(lx, ly), ha="center", va="center", fontsize=7.5,
                    arrowprops=dict(arrowstyle="->", color="#888888", lw=0.7))

    ax.text(0, 0.13, f"{n_genes:,}", ha="center", va="center",
            fontsize=22, fontweight="bold", color="#333333")
    ax.text(0, -0.10, "genes", ha="center", va="center", fontsize=10, color="#666666")
    ax.text(0, -0.32, f"{n_orfs:,} ORFs", ha="center", va="center", fontsize=9, color="#888888")

    ax.legend(handles=[mpatches.Patch(facecolor=c, edgecolor="none", label=f"{f}  ({s:,})")
                       for f, s, c in zip(families, sizes, colors)],
              loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9,
              handlelength=1.2, handleheight=1.2,
              title="TF DBD family (Lambert 2018)", title_fontsize=9.5)
    fig.tight_layout()
    save_pdf(fig, "TF_library_donut_lambert_dbd_family")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 2 -- PHATE map of steady-state ORFs, colored by cluster
# ══════════════════════════════════════════════════════════════════════════════
def panel_2_phate_clusters():
    """Steady-state PHATE map; cluster number drawn at each cluster centroid.

    The x axis is flipped (display only) so cluster 1, the most nuclear, is on the left.
    """
    colors = cluster_colors()
    df = pd.read_csv(SS_PROFILES, sep="\t", usecols=["phate_0", "phate_1", "cluster_v8_r07"])
    labs = df["cluster_v8_r07"].to_numpy().astype(int)
    n_cl = int(labs.max())

    x = df["phate_0"].to_numpy()
    x = x * (-1 if x[labs == 1].mean() > 0 else 1)
    y = df["phate_1"].to_numpy()

    fig, ax = plt.subplots(figsize=(6, 6))
    for cl in range(1, n_cl + 1):
        m = labs == cl
        ax.scatter(x[m], y[m], c=colors[cl], s=30, alpha=0.7,
                   edgecolors="none", linewidths=0, rasterized=True)
        ax.scatter([], [], c=colors[cl], s=40, edgecolors="none",      # legend entry
                   linewidths=0, label=f"CL-{cl}")

    radius = (x.max() - x.min()) * 0.03
    for cl in range(1, n_cl + 1):
        m = labs == cl
        cx, cy = x[m].mean(), y[m].mean()
        ax.add_patch(mpatches.Circle((cx, cy), radius=radius, facecolor="white",
                                     edgecolor="none", alpha=0.8, zorder=4))
        ax.text(cx, cy, str(cl), ha="center", va="center", fontsize=11, zorder=5)

    ax.legend(fontsize=9, frameon=False, markerscale=1.8, loc="upper left",
              handletextpad=0.3, scatterpoints=1)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    save_pdf(fig, "phate_clusters")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 3 -- Cluster x marker heatmap
# ══════════════════════════════════════════════════════════════════════════════
def panel_3_cluster_marker_heatmap():
    """Mean of each marker feature per cluster, z-scored across the cluster means.

    Rows: log2(N/C) and the TF correlation with each counterstain.
    The color scale is symmetric at +/- (max |z| rounded up to 0.1).
    """
    features = [
        ("log2_nc", "log2(N/C)"),
        ("nucleus_correlation_PacBlue_mNeonGreen", "nuclear TF-DAPI"),
        ("nucleus_correlation_AF647_mNeonGreen", "nuclear TF-Fibrillarin"),
        ("cell_correlation_AF555_mNeonGreen", "cell TF-TOMM20"),
        ("cell_correlation_mNeonGreen_AF750", "cell TF-Phalloidin"),
    ]
    cols = [c for c, _ in features]
    df = pd.read_csv(SS_PROFILES, sep="\t",
                     usecols=["cluster_v8_r07", NUC, CYTO] + cols[1:])
    df["log2_nc"] = np.log2(df[NUC] / df[CYTO])

    clusters = sorted(df["cluster_v8_r07"].unique().astype(int))
    mat = df.groupby("cluster_v8_r07")[cols].mean().loc[clusters].to_numpy()
    sd = mat.std(axis=0, ddof=0)
    sd[sd == 0] = 1
    z = ((mat - mat.mean(axis=0)) / sd).T          # features x clusters
    n_feat, n_cl = z.shape
    n_orf = df["cluster_v8_r07"].value_counts()

    cell = 0.55
    fig, ax = plt.subplots(figsize=(n_cl * cell + 2.2, n_feat * cell + 1.0))
    vmax = np.ceil(np.abs(z).max() * 10) / 10
    im = ax.imshow(z, aspect="equal", cmap="RdBu_r", norm=Normalize(-vmax, vmax),
                   interpolation="nearest")
    for i in range(1, n_feat):
        ax.axhline(i - 0.5, color="white", lw=1)
    for j in range(1, n_cl):
        ax.axvline(j - 0.5, color="white", lw=1)

    ax.set_xticks(range(n_cl))
    ax.set_xticklabels([f"{c}\n(n={n_orf[c]})" for c in clusters], fontsize=9,
                       ha="center", multialignment="center")
    ax.set_xlabel("Localization cluster", fontsize=9, labelpad=4)
    ax.set_yticks(range(n_feat))
    ax.set_yticklabels([lbl for _, lbl in features], fontsize=8)
    ax.tick_params(axis="both", length=0)
    for sp in ax.spines.values():
        sp.set_linewidth(2.0)

    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.04)
    cb.outline.set_visible(False)
    cb.set_label("z-score (across clusters)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    save_pdf(fig, "cluster_marker_heatmap")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 4 -- Cluster span of each multi-isoform gene
# ══════════════════════════════════════════════════════════════════════════════
def panel_4_isoform_cluster_span():
    """Histogram of cluster span for genes with >= 2 clustered ORFs.

    span = highest - lowest cluster number among a gene's ORFs (0 = all ORFs in
    one cluster). Bars are stacked by the number of distinct clusters the gene's
    ORFs occupy. Cluster numbers are ranks (ordered by N/C), so span is a rank
    distance.
    """
    n_distinct_colors = {1: "#1f6e9c", 2: "#2b9b81", 3: "#92c051", 4: "#f4c40f", 5: "#d8443c"}

    df = pd.read_csv(SS_PROFILES, sep="\t", usecols=["gene_symbol_0", "cluster_v8_r07"])
    counts = df["gene_symbol_0"].value_counts()
    g = df[df["gene_symbol_0"].isin(counts[counts >= 2].index)].groupby("gene_symbol_0")
    genes = pd.DataFrame({"span": g["cluster_v8_r07"].max() - g["cluster_v8_r07"].min(),
                          "n_distinct": g["cluster_v8_r07"].nunique()})
    tab = pd.crosstab(genes["span"], genes["n_distinct"]).reindex(range(9), fill_value=0)

    fig, ax = plt.subplots(figsize=(4.8, 4.0), constrained_layout=True)
    bottom = np.zeros(9)
    for k in tab.columns:
        h = tab[k].to_numpy()
        ax.bar(range(9), h, bottom=bottom, width=0.7, color=n_distinct_colors[k],
               edgecolor="none", label=str(k), zorder=2)
        bottom += h
    for x, total in enumerate(bottom):
        ax.text(x, total + 2, str(int(total)), ha="center", va="bottom", fontsize=8)

    ax.set_xticks(range(9))
    ax.set_xlabel("Cluster range of a TF's isoforms", fontsize=10, labelpad=6)
    ax.set_ylabel("Number of genes", fontsize=10, labelpad=6)
    ax.set_ylim(0, bottom.max() * 1.15)
    ax.set_xlim(-0.6, 8.6)
    ax.legend(title="Distinct clusters", fontsize=8, title_fontsize=8, frameon=False,
              loc="upper right", bbox_to_anchor=(1.0, 0.93))
    ax.text(0.97, 0.99, f"n={len(genes)} multi-isoform genes", transform=ax.transAxes,
            ha="right", va="top", fontsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ax.spines.values():
        sp.set_linewidth(1.6)
    ax.tick_params(axis="both", length=6, width=1.6, direction="out", labelsize=9)
    save_pdf(fig, "isoform_cluster_span")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 5 -- Shared PHATE embedding of the 30 / 60 / 120 min profiles
# ══════════════════════════════════════════════════════════════════════════════
def _impute_median(X):
    """Replace non-finite values in each column with that column's median."""
    X = np.asarray(X, dtype=np.float64).copy()
    for j in range(X.shape[1]):
        bad = ~np.isfinite(X[:, j])
        if bad.any():
            X[bad, j] = np.nanmedian(X[:, j])
    return X


TC_TIMEPOINTS = [30, 60, 120]
TC_COLORS = {30: "#85CCF1", 60: "#009999", 120: "#F47E67"}


def shared_phate_tc3_embedding():
    """One PHATE embedding of all ORF x timepoint profiles (30, 60, 120 min).

    ORFs: >= 5 cells on each of the 30, 60 and 120 min conditions, and present in the
    steady-state clustering. Pipeline: 59 clustering features -> joint z-score
    over all rows -> PCA (95 % variance) -> PHATE (knn=10, random_state=42);
    x flipped so cluster 1 is on the left.

    Returns one row per ORF and timepoint (timepoint-major; within a timepoint
    ORFs sorted by cluster, then barcode): barcode_12, timepoint, cluster,
    log2_nc (at that timepoint), PHATE_0, PHATE_1. Also used by figS08.py.
    """
    min_cells, pca_var, knn, seed = 5, 0.95, 10, 42
    feat = pd.read_csv(FEATURES_59, sep="\t")["feature"].tolist()

    # Steady-state cluster per ORF, keyed by the first 12 nt of its barcode
    # (the 30 / 60 min conditions were sequenced for 12 cycles).
    ss = pd.read_csv(SS_PROFILES, sep="\t", usecols=["cell_barcode_0", "cluster_v8_r07"])
    bc_to_cl = dict(zip(ss["cell_barcode_0"].str[:12], ss["cluster_v8_r07"].astype(int)))
    n_cl = max(bc_to_cl.values())

    allp = pd.read_csv(ALL_CONDITIONS, sep="\t")
    tc = {}
    for tp in TC_TIMEPOINTS:
        d = allp[allp["condition"] == f"{tp}min"].copy()
        d["barcode_12"] = d["cell_barcode_0"].str[:12]
        d = d[d["cell_count"] >= min_cells]
        tc[tp] = (d.sort_values("cell_count", ascending=False)
                   .drop_duplicates("barcode_12").set_index("barcode_12"))

    common = set(bc_to_cl)
    for d in tc.values():
        common &= set(d.index)
    common = sorted(common, key=lambda b: (bc_to_cl[b], b))   # fixed row order
    n = len(common)

    X = np.vstack([tc[tp].loc[common, feat].to_numpy(np.float64) for tp in TC_TIMEPOINTS])
    cl_lab = np.array([bc_to_cl[b] for b in np.tile(common, len(TC_TIMEPOINTS))])
    nc = np.concatenate([np.log2(tc[tp].loc[common, NUC].to_numpy(float)
                                 / tc[tp].loc[common, CYTO].to_numpy(float))
                         for tp in TC_TIMEPOINTS])

    Z = _impute_median(StandardScaler().fit_transform(_impute_median(X)))
    P = PCA(n_components=pca_var, random_state=seed).fit_transform(Z)
    Y = phate.PHATE(knn=knn, random_state=seed, n_jobs=-1, verbose=False).fit_transform(P)
    if Y[cl_lab == 1, 0].mean() > Y[cl_lab == n_cl, 0].mean():
        Y[:, 0] *= -1
    print(f"  shared PHATE: {n:,} ORFs x {len(TC_TIMEPOINTS)} timepoints, {P.shape[1]} PCs")
    return pd.DataFrame({"barcode_12": np.tile(common, len(TC_TIMEPOINTS)),
                         "timepoint": np.repeat(TC_TIMEPOINTS, n), "cluster": cl_lab,
                         "log2_nc": nc, "PHATE_0": Y[:, 0], "PHATE_1": Y[:, 1]})


def panel_5_shared_phate_tc3():
    """The shared 30 / 60 / 120 min PHATE embedding (shared_phate_tc3_embedding),
    shown three ways: synthesis time | steady-state cluster | log2(N/C) at that
    timepoint.
    """
    timepoints, tp_colors, seed = TC_TIMEPOINTS, TC_COLORS, 42
    cl_color = cluster_colors()
    n_cl = max(cl_color)
    emb = shared_phate_tc3_embedding()
    Y = emb[["PHATE_0", "PHATE_1"]].to_numpy()
    tp_lab, cl_lab, nc = (emb[c].to_numpy() for c in ("timepoint", "cluster", "log2_nc"))

    # Draw in random order so no group systematically covers another.
    order = np.random.default_rng(seed).permutation(len(Y))
    px, py = Y[order, 0], Y[order, 1]
    xmid, ymid = (px.min() + px.max()) / 2, (py.min() + py.max()) / 2
    half = max(np.ptp(px), np.ptp(py)) / 2 * 1.05
    size, alpha, panel = 6, 0.6, 4.5

    fig = plt.figure(figsize=(panel * 3 + 1.0, panel + 0.6))
    gs = GridSpec(1, 4, figure=fig, width_ratios=[1, 1, 1, 0.05], wspace=0.08,
                  left=0.03, right=0.95, top=0.92, bottom=0.06)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    cax = fig.add_subplot(gs[0, 3])

    def style(ax, title):
        ax.set_xlim(xmid - half, xmid + half)
        ax.set_ylim(ymid - half, ymid + half)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("PHATE 1", fontsize=11)
        ax.set_ylabel("PHATE 2", fontsize=11)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=11, pad=6)

    # 5a: synthesis time
    ax = axes[0]
    ax.scatter(px, py, c=[tp_colors[t] for t in tp_lab[order]], s=size, alpha=alpha,
               linewidths=0, rasterized=True)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, color=tp_colors[t],
                              label=f"{t} min") for t in timepoints],
              fontsize=9, frameon=False, loc="upper right",
              title="Synthesis time", title_fontsize=9)
    style(ax, "Synthesis time")

    # 5b: steady-state cluster
    ax = axes[1]
    ax.scatter(px, py, c=[cl_color[c] for c in cl_lab[order]], s=size, alpha=alpha,
               linewidths=0, rasterized=True)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, color=cl_color[c],
                              label=f"CL-{c}") for c in range(1, n_cl + 1)],
              fontsize=8, frameon=False, loc="upper right", ncol=2, columnspacing=0.8,
              handletextpad=0.2, title="SS cluster", title_fontsize=8.5)
    style(ax, "Steady-state cluster")

    # 5c: log2(N/C); color range = 2nd-98th percentile
    ax = axes[2]
    norm = Normalize(vmin=np.nanpercentile(nc, 2), vmax=np.nanpercentile(nc, 98))
    ax.scatter(px, py, c=nc[order], cmap="RdBu_r", norm=norm, s=size, alpha=alpha,
               linewidths=0, rasterized=True)
    style(ax, "log2(N/C) at each timepoint")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="RdBu_r"), cax=cax)
    cb.set_label("log2(N/C)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)
    save_pdf(fig, "shared_phate_tc3")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    apply_illustrator_rc(font=FONT)
    for panel in (panel_1_library_donut,
                  panel_2_phate_clusters,
                  panel_3_cluster_marker_heatmap,
                  panel_4_isoform_cluster_span,
                  panel_5_shared_phate_tc3):
        print(panel.__name__)
        panel()
