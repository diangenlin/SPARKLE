#!/usr/bin/env python3
"""
Figure 4 -- TF localization (OPS) versus protein stability (FACS PSI).

Generates the Figure 4 panels, in this order, as Illustrator-editable PDFs:

  1. fig04_nuccyto_vs_psi_orf_level.pdf
       log2(N/C) vs PSI, one dot per ORF.
  2. fig04_nuccyto_boxplot_by_dbd_family_psi.pdf
       log2(N/C) per DNA-binding-domain (DBD) family; boxes filled by family median PSI.
  3. fig04_density_scatter_SP110_PDCD2.pdf
       Delta log2(N/C) vs delta PSI for every alternative / reference isoform pair;
       SP110 and PDCD2 pairs highlighted.
  4. fig04_nuccyto_vs_psi_SP110.pdf
  5. fig04_nuccyto_vs_psi_PDCD2.pdf
       log2(N/C) vs PSI for the isoforms of one gene.
  6. fig04_nuc_vs_cyto_score_psi.pdf
       Nuclear vs cytoplasmic puncta score, colored by PSI.
  7. fig04_nuclear_puncta_rankplot_top25_square.pdf
  8. fig04_cytoplasmic_puncta_rankplot_top25_square.pdf
       ORFs ranked by nuclear / cytoplasmic puncta score; top 25 labeled.

Every panel uses the ORFs measured in both assays: a steady-state OPS profile
(>= 5 cells) and a PSI from both FACS replicates.

N/C = nucleus_mNeonGreen_mean / cytoplasm_mNeonGreen_mean (HaloTag channel, standard laser).
PSI = PSI_t0_mean, the mean of the two steady-state FACS replicates.

Inputs  (../../data/):
  TF_isoform_master_table.csv                         isoform names, categories, DBD family
  FACS_TF_isoforms/TF_isoform_PSI_ops_facs.csv        PSI
  OPS_TF_isoforms/ops_steady_state_orf_profiles.tsv   steady-state per-ORF features
Output  (../../figures_output/Figure_4/)

Run from anywhere:
  python fig04.py
Requires: numpy, pandas, scipy, statsmodels, matplotlib, scikit-learn.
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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure4_.../
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
DATA = ROOT / "data"
OUT_DIR = ROOT / "figures_output" / "Figure_4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MASTER = DATA / "TF_isoform_master_table.csv"
PSI_CSV = DATA / "FACS_TF_isoforms" / "TF_isoform_PSI_ops_facs.csv"
SS_PROFILES = DATA / "OPS_TF_isoforms" / "ops_steady_state_orf_profiles.tsv"

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"

NUC, CYTO = "nucleus_mNeonGreen_mean", "cytoplasm_mNeonGreen_mean"
BLUE = "#1f6e9c"                                   # data dots
RED = "#b2182b"                                    # highlighted dots
PSI_CMAP, PSI_VMIN, PSI_VMAX = "RdBu_r", 1, 4      # PSI color scale (panels 6, 7)

# Features combined into each puncta score (panels 6, 7).
NUC_PUNCTA = ["nucleus_mNeonGreen_mad", "nucleus_mNeonGreen_frac_at_d_0",
              "nucleus_mNeonGreen_radial_cv_0", "nucleus_mNeonGreen_haralick_5_7",
              "nucleus_mNeonGreen_haralick_5_2"]
CYTO_PUNCTA = ["cytoplasm_mNeonGreen_mad", "cytoplasm_mNeonGreen_frac_at_d_0",
               "cytoplasm_mNeonGreen_haralick_5_7", "cytoplasm_mNeonGreen_haralick_5_2"]


def save_pdf(fig, name):
    """Save `fig` as OUT_DIR/fig04_<name>.pdf and check the PDF text is editable."""
    savefig_illustrator(fig, OUT_DIR / f"fig04_{name}", formats=("pdf",))
    plt.close(fig)


def style_axes(ax):
    """Open axes (no top/right spines) with heavy spines and outward ticks."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", length=6, width=1.6, direction="out", labelsize=9)
    for sp in ax.spines.values():
        sp.set_linewidth(1.6)


# ══════════════════════════════════════════════════════════════════════════════
# Data
# ══════════════════════════════════════════════════════════════════════════════
def _puncta_score(frame, feats, anchor):
    """PC1 of the z-scored features, oriented so `anchor` loads positively.

    Non-finite values are replaced by the column median before scaling.
    """
    X = frame[feats].to_numpy(float).copy()
    bad = ~np.isfinite(X)
    for j in range(X.shape[1]):
        X[bad[:, j], j] = np.nanmedian(X[:, j])
    Z = StandardScaler().fit_transform(X)
    pca = PCA().fit(Z)
    score = pca.transform(Z)[:, 0]
    return -score if pca.components_[0][feats.index(anchor)] < 0 else score


def load_orfs():
    """One row per steady-state OPS ORF, with N/C, puncta scores, master-table
    annotations and PSI (NaN when the ORF has no PSI).

    Puncta scores are fit on all OPS ORFs, before the PSI filter.
    """
    prof = pd.read_csv(SS_PROFILES, sep="\t",
                       usecols=["gene_id", "gene_symbol_0", NUC, CYTO] + NUC_PUNCTA + CYTO_PUNCTA)
    prof["log2_nc"] = np.log2(prof[NUC] / prof[CYTO])
    prof["nuc_puncta"] = _puncta_score(prof, NUC_PUNCTA, "nucleus_mNeonGreen_mad")
    prof["cyto_puncta"] = _puncta_score(prof, CYTO_PUNCTA, "cytoplasm_mNeonGreen_mad")

    master = pd.read_csv(MASTER, usecols=["Ref_ID", "TFORF_ID", "gene", "isoform_name",
                                          "category", "reference_Ref_ID",
                                          "similarity_to_reference", "DBD"])
    psi = (pd.read_csv(PSI_CSV, usecols=["Ref_ID", "PSI_t0_mean"], float_precision="round_trip")
             .rename(columns={"PSI_t0_mean": "psi"}))
    master = master.merge(psi, on="Ref_ID", how="left", validate="1:1")

    orfs = prof.merge(master, left_on="gene_id", right_on="TFORF_ID", how="left", validate="1:1")
    assert orfs["TFORF_ID"].notna().all(), "OPS ORF missing from the master table"
    assert (orfs["gene_symbol_0"] == orfs["gene"]).all(), "OPS / master gene names differ"
    return orfs, master


# ══════════════════════════════════════════════════════════════════════════════
# Panel 1 -- log2(N/C) vs PSI, one dot per ORF
# ══════════════════════════════════════════════════════════════════════════════
def panel_1_nuccyto_vs_psi_orf_level(orfs):
    """Scatter of every ORF with both values; Spearman rho across ORFs."""
    df = orfs[orfs["psi"].notna()]
    rho, p = stats.spearmanr(df["log2_nc"], df["psi"])

    fig = plt.figure(figsize=(4.6, 4.5))
    ax = fig.add_axes([0.1758, 0.1652, 0.7916, 0.7892])   # same plot area as panel 3
    ax.scatter(df["log2_nc"], df["psi"], s=22, color=BLUE, alpha=0.5,
               edgecolors="none", zorder=2)
    ax.text(0.97, 0.03, f"Spearman ρ = {rho:+.2f}\np = {p:.1e}\nn = {len(df):,} ORFs",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color="0.2")
    ax.set_xlabel("log2(N/C)", fontsize=10, labelpad=6)
    ax.set_ylabel("PSI", fontsize=10, labelpad=6)
    ax.set_ylim(0.8, 4.2)
    style_axes(ax)
    save_pdf(fig, "nuccyto_vs_psi_orf_level")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 2 -- log2(N/C) by DBD family, filled by family median PSI
# ══════════════════════════════════════════════════════════════════════════════
def panel_2_nuccyto_boxplot_by_dbd_family_psi(orfs):
    """Box per DBD family with >= 10 ORFs, ordered by median log2(N/C); smaller
    families are pooled as "Other" and unannotated ORFs as "Unknown" (right of
    the dotted separator, not tested).

    Fill: family median PSI on RdBu_r, a linear scale centered on the median PSI
    of all plotted ORFs (white = that median).
    Test on log2(N/C) (same as Figures 3 B and S5): each named family vs the
    ORFs of the other named families pooled ("Other" and "Unknown" ORFs are
    left out of both groups), two-sided Mann-Whitney at the ORF level,
    Benjamini-Hochberg FDR across the named families.
    Black outline and stars = FDR < 0.05 (* < 0.05, ** < 0.01, *** < 0.001).
    Printed, not drawn: Spearman rho between the family median log2(N/C) and
    the family median PSI, across the named families.
    Dashed line: median log2(N/C) of all plotted ORFs.
    """
    min_orfs = 10
    catch_all = ["Other", "Unknown"]
    cmap = plt.get_cmap("RdBu_r")
    sig_edge, ns_edge = "black", "#777777"
    sig_lw, ns_lw = 1.6, 0.8

    df = orfs[orfs["psi"].notna()].copy()
    counts = df.loc[df["DBD"].notna() & (df["DBD"] != "Unknown"), "DBD"].value_counts()
    keep = counts[counts >= min_orfs]
    df["family"] = df["DBD"].apply(
        lambda x: x if x in keep.index else ("Unknown" if x == "Unknown" else "Other"))

    def summary(frame):
        return frame.groupby("family").agg(n=("log2_nc", "size"),
                                           median=("log2_nc", "median"),
                                           median_psi=("psi", "median"))

    named = summary(df[df["family"].isin(keep.index)]).sort_values("median", ascending=False)
    fam = pd.concat([named, summary(df[df["family"].isin(catch_all)]).loc[catch_all]])
    order = list(fam.index)
    groups = [df.loc[df["family"] == f, "log2_nc"].to_numpy() for f in order]

    # ORF-level Mann-Whitney of each named family vs the ORFs of the other named families,
    # BH-corrected across the named families.
    in_named = df[df["family"].isin(keep.index)]
    p_raw = [stats.mannwhitneyu(in_named.loc[in_named["family"] == f, "log2_nc"],
                                in_named.loc[in_named["family"] != f, "log2_nc"],
                                alternative="two-sided").pvalue for f in keep.index]
    q = dict(zip(keep.index, multipletests(p_raw, method="fdr_bh")[1]))
    is_sig = [q.get(f, 1.0) < 0.05 for f in order]

    # Spearman of family median log2(N/C) vs family median PSI, across the named families.
    rho, p_rho = stats.spearmanr(named["median"], named["median_psi"])
    print(f"Family box plot: ORF-level Mann-Whitney on {len(in_named):,} ORFs in {len(named)} families; "
          "FDR < 0.05: " + ", ".join(f"{f} ({q[f]:.2g})" for f in named.index if q[f] < 0.05)
          + f"; family medians log2(N/C) vs PSI: Spearman rho = {rho:+.3f}, p = {p_rho:.3g}")

    def stars(qv):
        return "" if qv >= 0.05 else "***" if qv < 1e-3 else "**" if qv < 1e-2 else "*"

    all_median, all_psi = df["log2_nc"].median(), df["psi"].median()
    half = max(all_psi - fam["median_psi"].min(), fam["median_psi"].max() - all_psi, 0.05)
    norm = Normalize(vmin=all_psi - half, vmax=all_psi + half)

    x_lo, x_hi = -0.6, len(order) - 0.4
    fig, ax = plt.subplots(figsize=(6.53, 4.6), constrained_layout=True)
    ax.hlines(all_median, x_lo, x_hi, color="#808080", lw=1.2, ls="--", zorder=1)

    bp = ax.boxplot(groups, positions=range(len(order)), widths=0.62, patch_artist=True,
                    showfliers=False, zorder=3)
    for k, (box, med) in enumerate(zip(bp["boxes"], bp["medians"])):
        edge = sig_edge if is_sig[k] else ns_edge
        box.set_facecolor(cmap(norm(fam["median_psi"].iloc[k])))
        box.set_edgecolor(edge)
        box.set_linewidth(sig_lw if is_sig[k] else ns_lw)
        med.set_color("black")
        med.set_linewidth(1.6)
        for part in (bp["whiskers"][2 * k], bp["whiskers"][2 * k + 1],
                     bp["caps"][2 * k], bp["caps"][2 * k + 1]):
            part.set_color(edge)
            part.set_linewidth(sig_lw * 0.85 if is_sig[k] else 1.0)
    ax.axvline(len(named) - 0.5, color="#cccccc", lw=0.8, ls=":", zorder=1)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{f} (n={fam.loc[f, 'n']:,})" for f in order], rotation=60,
                       ha="right", rotation_mode="anchor", fontsize=7.5)
    ax.set_ylabel("log2(N/C)", fontsize=10, labelpad=6)
    ax.set_xlim(x_lo, x_hi)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["bottom"].set_bounds(x_lo, x_hi)
    ax.tick_params(axis="y", labelsize=9)
    ax.tick_params(axis="x", length=4, width=1.0, direction="out")

    # Stars above the upper whisker of each significant family (outliers are not drawn).
    tops = [bp["caps"][2 * k + 1].get_ydata()[0] for k in range(len(order))]
    y0, y1 = ax.get_ylim()
    need = max(tops) + 0.08 * (y1 - y0)
    if need > y1:
        ax.set_ylim(y0, need)
    y_span = ax.get_ylim()[1] - ax.get_ylim()[0]
    for k, f in enumerate(order):
        s = stars(q.get(f, 1.0))
        if s:
            ax.text(k, tops[k] + 0.025 * y_span, s, ha="center", va="bottom", fontsize=9)

    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.015,
                      fraction=0.035, aspect=22)
    cb.set_label("median PSI", fontsize=8.5, labelpad=6)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)
    save_pdf(fig, "nuccyto_boxplot_by_dbd_family_psi")


# ══════════════════════════════════════════════════════════════════════════════
# Shared label placement (panels 3-5)
# ══════════════════════════════════════════════════════════════════════════════
def place_labels(fig, ax, xs, ys, names, fontsize, dx, min_gap, allow_left):
    """Label each dot to its right (to its left if it would leave the axes and
    `allow_left`). Labels that would overlap are stacked in one column, ordered by
    y, and joined to their dots by thin leader lines. Distances are in points."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    to_pt = 72.0 / fig.dpi
    ax_right = ax.get_window_extent(rend).x1 * to_pt
    pts = ax.transData.transform(np.column_stack([xs, ys])) * to_pt
    px, py = pts[:, 0], pts[:, 1]
    w = []
    for name in names:
        t = ax.text(0, 0, name, fontsize=fontsize)
        w.append(t.get_window_extent(rend).width * to_pt)
        t.remove()
    n = len(names)
    side = [-1 if allow_left and px[i] + dx + w[i] >= ax_right else 1 for i in range(n)]
    x0 = [px[i] + dx if side[i] > 0 else px[i] - dx - w[i] for i in range(n)]

    def collide(a, b):
        return (side[a] == side[b]
                and not (x0[a] > x0[b] + w[b] or x0[b] > x0[a] + w[a])
                and abs(py[a] - py[b]) < min_gap)

    parent = list(range(n))                        # group colliding labels

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for a in range(n):
        for b in range(a + 1, n):
            if collide(a, b):
                parent[find(a)] = find(b)

    lx, ly = list(px + dx * np.array(side)), list(py)
    for g in {find(i) for i in range(n)}:
        members = sorted((i for i in range(n) if find(i) == g), key=lambda i: py[i])
        if len(members) < 2:
            continue
        s = side[members[0]]
        col = (max(px[i] for i in members) + dx + 6 if s > 0
               else min(px[i] for i in members) - dx - 6)
        start = np.mean([py[i] for i in members]) - (len(members) - 1) * min_gap / 2
        for k, i in enumerate(members):
            lx[i], ly[i] = col, start + k * min_gap

    for i in range(n):
        ddx, ddy = lx[i] - px[i], ly[i] - py[i]
        moved = abs(ddy) > 2 or abs(abs(ddx) - dx) > 2
        ax.annotate(names[i], xy=(xs[i], ys[i]), xycoords="data",
                    xytext=(ddx, ddy), textcoords="offset points",
                    ha="left" if side[i] > 0 else "right", va="center",
                    fontsize=fontsize, color="0.1", annotation_clip=False, zorder=6,
                    arrowprops=(dict(arrowstyle="-", color="0.45", lw=0.4, shrinkA=0, shrinkB=3)
                                if moved else None))


# ══════════════════════════════════════════════════════════════════════════════
# Panel 3 -- isoform pairs: delta log2(N/C) vs delta PSI
# ══════════════════════════════════════════════════════════════════════════════
def panel_3_density_scatter_SP110_PDCD2(orfs, master):
    """Each alternative ORF paired with its gene's reference ORF (master table);
    deltas are alternative minus reference. Pairs need both ORFs in OPS with PSI.
    All SP110 and PDCD2 pairs are drawn in red and labeled by isoform name.
    """
    highlight = ["SP110", "PDCD2"]
    id2lnc = dict(zip(orfs["TFORF_ID"], orfs["log2_nc"]))
    id2psi = dict(zip(master["TFORF_ID"], master["psi"]))
    ref2id = dict(zip(master["Ref_ID"], master["TFORF_ID"]))

    alt = master[(master["category"] == "alternative") & master["reference_Ref_ID"].notna()].copy()
    alt["ref_id"] = alt["reference_Ref_ID"].map(ref2id)
    alt = alt[alt["TFORF_ID"].isin(id2lnc) & alt["ref_id"].isin(id2lnc)]
    pairs = pd.DataFrame({
        "gene": alt["gene"].to_numpy(),
        "label": alt["isoform_name"].to_numpy(),
        "dx": (alt["TFORF_ID"].map(id2lnc) - alt["ref_id"].map(id2lnc)).to_numpy(),
        "dy": (alt["TFORF_ID"].map(id2psi) - alt["ref_id"].map(id2psi)).to_numpy(),
    }).dropna(subset=["dy"]).reset_index(drop=True)
    rho, p = stats.spearmanr(pairs["dx"], pairs["dy"])

    fig, ax = plt.subplots(figsize=(4.6, 4.5))
    ax.scatter(pairs["dx"], pairs["dy"], s=22, c=BLUE, alpha=0.5, edgecolors="none", zorder=2)
    ax.axhline(0, color="0.6", ls="--", lw=1, zorder=1)
    ax.axvline(0, color="0.6", ls="--", lw=1, zorder=1)
    ax.text(0.97, 0.03, f"Spearman ρ = {rho:+.3f}\np = {p:.2g}\nn = {len(pairs)} pairs",
            transform=ax.transAxes, fontsize=7.5, color="0.2", ha="right", va="bottom")
    hl = pd.concat([pairs[pairs["gene"].str.upper() == g] for g in highlight])
    for g in highlight:
        h = hl[hl["gene"].str.upper() == g]
        ax.scatter(h["dx"], h["dy"], s=40, c=RED, alpha=0.95, edgecolors="black",
                   linewidths=0.6, zorder=4)
    ax.set_xlabel("Δlog2(N/C) (alternative - reference)", fontsize=10, labelpad=6)
    ax.set_ylabel("ΔPSI (alternative - reference)", fontsize=10, labelpad=6)
    ax.set_xlim(-5, 5)
    ax.set_ylim(-3, 3)
    style_axes(ax)
    fig.tight_layout()
    place_labels(fig, ax, hl["dx"].to_numpy(), hl["dy"].to_numpy(), list(hl["label"]),
                 fontsize=7, dx=7, min_gap=9.5, allow_left=True)
    save_pdf(fig, "density_scatter_SP110_PDCD2")


# ══════════════════════════════════════════════════════════════════════════════
# Panels 4-5 -- one gene's isoforms: log2(N/C) vs PSI
# ══════════════════════════════════════════════════════════════════════════════
def panel_gene_nuccyto_vs_psi(orfs, gene):
    """One dot per isoform of `gene`, labeled GENE-n; the reference isoform is
    labeled "GENE-n (ref)". Axis limits are fixed so genes can be compared."""
    d = orfs[(orfs["gene"] == gene) & orfs["psi"].notna()].sort_values("isoform_name")
    labels = (d["isoform_name"]
              + d["category"].eq("reference").map({True: " (ref)", False: ""})).tolist()

    fig = plt.figure(figsize=(3.4, 3.2))
    ax = fig.add_axes([0.17, 0.16, 0.72, 0.74])
    ax.scatter(d["log2_nc"], d["psi"], s=40, color=BLUE, alpha=0.8, edgecolors="none", zorder=3)
    ax.set_xlim(0.0, 5.6)
    ax.set_ylim(0.8, 4.2)
    ax.set_xlabel("log2(N/C)", fontsize=9, labelpad=6)
    ax.set_ylabel("PSI", fontsize=9, labelpad=6)
    ax.set_title(gene, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", length=3, direction="out")
    place_labels(fig, ax, d["log2_nc"].to_numpy(), d["psi"].to_numpy(), labels,
                 fontsize=8, dx=6, min_gap=10.5, allow_left=False)
    save_pdf(fig, f"nuccyto_vs_psi_{gene}")


def panel_4_nuccyto_vs_psi_SP110(orfs):
    panel_gene_nuccyto_vs_psi(orfs, "SP110")


def panel_5_nuccyto_vs_psi_PDCD2(orfs):
    panel_gene_nuccyto_vs_psi(orfs, "PDCD2")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 6 -- nuclear vs cytoplasmic puncta score, colored by PSI
# ══════════════════════════════════════════════════════════════════════════════
def panel_6_nuc_vs_cyto_score_psi(orfs):
    """Puncta score = PC1 of the compartment's texture features (see NUC_PUNCTA,
    CYTO_PUNCTA). Dotted lines: top-10 % cutoff of each score. Test: are fewer
    ORFs in the top 10 % of both scores than independence predicts (one-sided
    Fisher's exact)? Dots are drawn from low to high PSI.
    """
    df = orfs[orfs["psi"].notna()].reset_index(drop=True)
    n = len(df)
    top = 0.10
    nuc_cut, cyt_cut = df["nuc_puncta"].quantile(1 - top), df["cyto_puncta"].quantile(1 - top)
    nh = (df["nuc_puncta"] >= nuc_cut).to_numpy()
    ch = (df["cyto_puncta"] >= cyt_cut).to_numpy()
    both = int((nh & ch).sum())
    expected = nh.sum() * ch.sum() / n
    _, p = stats.fisher_exact([[both, int((nh & ~ch).sum())],
                               [int((~nh & ch).sum()), int((~nh & ~ch).sum())]],
                              alternative="less")

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_box_aspect(1)
    order = np.argsort(df["psi"].to_numpy())
    sc = ax.scatter(df["nuc_puncta"].to_numpy()[order], df["cyto_puncta"].to_numpy()[order],
                    c=df["psi"].to_numpy()[order], cmap=PSI_CMAP, vmin=PSI_VMIN, vmax=PSI_VMAX,
                    s=20, alpha=0.75, edgecolors="none", zorder=2)
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, aspect=25, pad=0.02)
    cb.set_label("PSI", fontsize=8)
    cb.ax.tick_params(labelsize=7, length=6, width=1.6)
    cb.outline.set_visible(False)
    ax.axhline(0, color="0.6", ls="--", lw=1, zorder=1)
    ax.axvline(0, color="0.6", ls="--", lw=1, zorder=1)
    ax.axvline(nuc_cut, color="0.35", ls=":", lw=1, zorder=1)
    ax.axhline(cyt_cut, color="0.35", ls=":", lw=1, zorder=1)
    ax.text(0.97, 0.97, f"Top 10% on both: {both} ORFs\n({expected:.1f} expected)\n"
            f"one-sided Fisher p = {p:.2g}\nn = {n:,} ORFs",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color="0.2")
    ax.set_xlabel("Nuclear puncta score (PC1)", fontsize=10, labelpad=6)
    ax.set_ylabel("Cytoplasmic puncta score (PC1)", fontsize=10, labelpad=6)
    ax.set_xlim(-3, 10)
    ax.set_ylim(-3, 10)
    style_axes(ax)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(2))
    fig.tight_layout()
    save_pdf(fig, "nuc_vs_cyto_score_psi")


# ══════════════════════════════════════════════════════════════════════════════
# Panels 7-8 -- ORFs ranked by nuclear / cytoplasmic puncta score
# ══════════════════════════════════════════════════════════════════════════════
def panel_puncta_rankplot(orfs, compartment):
    """Every ORF ranked by its `compartment` ("nuclear" or "cytoplasmic") puncta
    score, colored by PSI. The top 25 are outlined and labeled (isoform name) in
    a column between the plot and the colorbar, with leader lines. Plot area and
    colorbar match panel 6.
    """
    n_top, label_fs, line_gap = 25, 9, 1.35
    fig_w, fig_h = 6.0, 5.0                    # canvas; the saved PDF is cropped to content
    ax_x0, ax_y0, ax_size = 0.66, 0.78, 2.629  # plot area, inches
    cb_w, cb_h = 0.084, 2.106                  # colorbar, inches
    label_gap, cb_gap = 0.12, 0.15             # plot -> labels -> colorbar, inches

    score = {"nuclear": "nuc_puncta", "cytoplasmic": "cyto_puncta"}[compartment]
    d = (orfs[orfs["psi"].notna()].sort_values(score, ascending=False)
         .reset_index(drop=True))
    d["rank"] = np.arange(1, len(d) + 1)
    top = d.head(n_top)

    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([ax_x0 / fig_w, ax_y0 / fig_h, ax_size / fig_w, ax_size / fig_h])
    sc = ax.scatter(d["rank"], d[score], s=20, c=d["psi"], cmap=PSI_CMAP,
                    vmin=PSI_VMIN, vmax=PSI_VMAX, alpha=0.75, edgecolors="none", zorder=2)
    ax.scatter(top["rank"], top[score], s=36, c=top["psi"], cmap=PSI_CMAP,
               vmin=PSI_VMIN, vmax=PSI_VMAX, alpha=0.95, edgecolors="black",
               linewidths=0.6, zorder=4)
    ax.axhline(0, color="0.6", ls="--", lw=1, zorder=1)
    ax.set_xlabel("Rank", fontsize=10, labelpad=6)
    ax.set_ylabel(f"{compartment.capitalize()} puncta score (PC1)", fontsize=10, labelpad=6)
    style_axes(ax)
    ax.set_xlim(-0.02 * len(d), 1.02 * len(d))
    ax.set_ylim(-3, 10)

    # Label column, vertically centered on the plot area (axes-fraction coordinates,
    # so labels and leader lines stay aligned when the PDF is cropped).
    probe = fig.text(0, 0, "Ag", fontsize=label_fs)
    fig.canvas.draw()
    pitch = probe.get_window_extent().height / fig.dpi * line_gap
    probe.remove()
    ys = ax_y0 + ax_size / 2 + (np.arange(n_top)[::-1] - (n_top - 1) / 2) * pitch
    x_in = ax_x0 + ax_size + label_gap
    to_ax = lambda xi, yi: ((xi - ax_x0) / ax_size, (yi - ax_y0) / ax_size)  # noqa: E731
    texts = []
    for y, (_, r) in zip(ys, top.iterrows()):
        texts.append(ax.text(*to_ax(x_in, y), r["isoform_name"], transform=ax.transAxes,
                             ha="left", va="center", fontsize=label_fs, color="0.1",
                             zorder=6, clip_on=False))
        ax.annotate("", xy=(r["rank"], r[score]), xycoords="data",
                    xytext=to_ax(x_in - 0.02, y), textcoords="axes fraction",
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color="0.45", lw=0.4, shrinkA=0, shrinkB=3))
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    col_right = max(t.get_window_extent(rend).x1 for t in texts) / fig.dpi

    cax = fig.add_axes([(col_right + cb_gap) / fig_w, (ax_y0 + (ax_size - cb_h) / 2) / fig_h,
                        cb_w / fig_w, cb_h / fig_h])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("PSI", fontsize=8)
    cb.ax.tick_params(labelsize=7, length=6, width=1.6)
    cb.outline.set_visible(False)
    save_pdf(fig, f"{compartment}_puncta_rankplot_top25_square")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    apply_illustrator_rc(font=FONT)
    orfs, master = load_orfs()
    print(f"OPS ORFs: {len(orfs):,}; with PSI: {orfs['psi'].notna().sum():,}")

    panel_1_nuccyto_vs_psi_orf_level(orfs)
    panel_2_nuccyto_boxplot_by_dbd_family_psi(orfs)
    panel_3_density_scatter_SP110_PDCD2(orfs, master)
    panel_4_nuccyto_vs_psi_SP110(orfs)
    panel_5_nuccyto_vs_psi_PDCD2(orfs)
    panel_6_nuc_vs_cyto_score_psi(orfs)
    panel_puncta_rankplot(orfs, "nuclear")        # panel 7
    panel_puncta_rankplot(orfs, "cytoplasmic")    # panel 8
