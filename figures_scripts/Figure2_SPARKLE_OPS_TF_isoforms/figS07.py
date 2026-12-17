#!/usr/bin/env python3
"""
Figure S7 -- localization diversity among isoforms of the same gene, and
nuclear localization signals (NLS).

Generates the Figure S7 panels, in this order, as Illustrator-editable PDFs:

  1. figS07_isoform_pair_distance_hist.pdf
       Profile distance between isoforms of the same gene vs ORFs of different genes.
  2. figS07_isoform_cluster_diversity_hist.pdf
       Number of clusters spanned by the isoforms of each multi-isoform gene.
  3. figS07_reference_alternative_cluster_flow.pdf
       Cluster of each reference isoform -> cluster of its alternative isoforms.
  4. figS07_isoform_diversity_dot_top20.pdf
       Clusters of the isoforms of the 20 most and 20 least diverse genes.
  5. figS07_uniprot_nls_type_coverage.pdf
       Genes / ORFs by curated UniProt NLS type.
  6. figS07_nls_vs_cluster_nuccyto.pdf
       Per cluster: % ORFs with a predicted NLS vs nuclear/cytoplasmic ratio.
  7. figS07_cnls_mapper_vs_uniprot_concordance.pdf
       Genes / ORFs with an NLS from cNLS Mapper, UniProt, both or neither.
  8. figS07_cnls_nls_type_coverage.pdf
       Genes / ORFs by predicted (cNLS Mapper) NLS type.

Panels 1-4 and 6 use the 1,793 steady-state ORFs and their 9 clusters;
"multi-isoform gene" = gene with >= 2 of these ORFs (397 genes). Panels 5, 7
and 8 cover the whole library (2,955 ORFs / 1,584 genes).
cNLS Mapper: predicted classical NLS with score >= 5.0. UniProt: curated NLS
features of the gene's reviewed human entry (gene level; every ORF of a gene
inherits it); two features that state the absence of an NLS are ignored.

Inputs  (../../data/):
  TF_isoform_master_table.csv
  OPS_TF_isoforms/ops_steady_state_orf_profiles.tsv
  OPS_TF_isoforms/ops_steady_state_clusters.tsv
  OPS_TF_isoforms/ops_selected_59_features.tsv
  OPS_TF_isoforms/TF_isoform_cNLS_mapper.tsv
  OPS_TF_isoforms/TF_isoform_uniprot_NLS_NES.tsv
Output  (../../figures_output/Figure_S07/)

Run from anywhere:
  python figS07.py
Requires: numpy, pandas, scipy, scikit-learn, matplotlib.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42          # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory
from scipy import stats
from sklearn.preprocessing import StandardScaler

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure2_.../
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
DATA = ROOT / "data"
OPS = DATA / "OPS_TF_isoforms"
OUT_DIR = ROOT / "figures_output" / "Figure_S07"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MASTER = DATA / "TF_isoform_master_table.csv"
PROFILES = OPS / "ops_steady_state_orf_profiles.tsv"
CLUSTERS = OPS / "ops_steady_state_clusters.tsv"
FEATURES_59 = OPS / "ops_selected_59_features.tsv"
CNLS = OPS / "TF_isoform_cNLS_mapper.tsv"
UNIPROT = OPS / "TF_isoform_uniprot_NLS_NES.tsv"

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"

RED, BLUE = "#d8443c", "#1f6e9c"                   # Signac red / dark blue


def save_pdf(fig, name, bbox_inches="tight"):
    """Save `fig` as OUT_DIR/figS07_<name>.pdf and check the PDF text is editable."""
    savefig_illustrator(fig, OUT_DIR / f"figS07_{name}", formats=("pdf",),
                        bbox_inches=bbox_inches)
    plt.close(fig)


def style_axes(ax, lw=1.6):
    """Open axes (no top/right spines) with thick lines and ticks."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ax.spines.values():
        sp.set_linewidth(lw)
    ax.tick_params(axis="both", length=6, width=lw, direction="out", labelsize=9)


def multi_isoform(df):
    """Rows of genes (gene_symbol_0) with >= 2 ORFs in df."""
    n = df["gene_symbol_0"].value_counts()
    return df[df["gene_symbol_0"].isin(n[n >= 2].index)]


# ══════════════════════════════════════════════════════════════════════════════
# Panel 1 -- within-gene vs between-gene profile distance
# ══════════════════════════════════════════════════════════════════════════════
def panel_1_isoform_pair_distance(prof):
    """Euclidean distance between ORF profiles (59 selected features,
    median-imputed, z-scored across ORFs), among ORFs of multi-isoform genes.

    Within: every pair of ORFs of the same gene. Between: as many random pairs of
    ORFs from different genes (seed 42). Dashed lines = medians; two-sided
    Mann-Whitney U.
    """
    feats = pd.read_csv(FEATURES_59, sep="\t")["feature"].tolist()
    X = prof[feats].to_numpy(np.float64)
    for j in range(X.shape[1]):
        bad = ~np.isfinite(X[:, j])
        if bad.any():
            X[bad, j] = np.nanmedian(X[:, j])
    Xz = StandardScaler().fit_transform(X)
    keep = prof["gene_symbol_0"].isin(multi_isoform(prof)["gene_symbol_0"]).to_numpy()
    multi = prof[keep].reset_index(drop=True)
    Xm = Xz[keep]

    within = []
    for _, grp in multi.groupby("gene_symbol_0"):
        idx = grp.index.to_numpy()
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                within.append(np.linalg.norm(Xm[idx[a]] - Xm[idx[b]]))
    within = np.array(within)

    rng = np.random.default_rng(42)
    genes = multi["gene_symbol_0"].to_numpy()
    between, attempts = [], 0
    while len(between) < len(within) and attempts < len(within) * 10:
        i, j = rng.choice(len(multi), size=2, replace=False)
        if genes[i] != genes[j]:
            between.append(np.linalg.norm(Xm[i] - Xm[j]))
        attempts += 1
    between = np.array(between)

    p = stats.mannwhitneyu(within, between, alternative="two-sided").pvalue
    p_str = "p < 1e-10" if p < 1e-10 else f"p = {p:.2g}"
    med_w, med_b = np.median(within), np.median(between)

    fig, ax = plt.subplots(figsize=(4, 4), constrained_layout=True)
    bins = np.linspace(0, max(within.max(), between.max()) * 1.02, 60)
    ax.hist(between, bins=bins, density=True, color="#1F6E9C", alpha=0.80,
            label="Between-gene pairs")
    ax.hist(within, bins=bins, density=True, color="#D8443C", alpha=0.85,
            label="Within-gene pairs")
    ax.axvline(med_w, color="black", ls="--", lw=2.6)
    ax.axvline(med_b, color="black", ls="--", lw=2.6)
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(med_w - 0.5, 0.98, f"median\n{med_w:.1f}", transform=tr, ha="right", va="top",
            fontsize=8)
    ax.text(med_b + 0.5, 0.98, f"median\n{med_b:.1f}", transform=tr, ha="left", va="top",
            fontsize=8)
    ax.set_xlabel("Euclidean distance between ORF localization profiles", fontsize=10,
                  labelpad=6)
    ax.set_ylabel("Density", fontsize=10, labelpad=6)
    ax.legend(fontsize=8, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.90))
    ax.text(0.98, 0.70, f"Mann-Whitney U\n(two-sided)\n{p_str}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8)
    style_axes(ax)
    save_pdf(fig, "isoform_pair_distance_hist")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 2 -- clusters spanned per multi-isoform gene
# ══════════════════════════════════════════════════════════════════════════════
def panel_2_isoform_cluster_diversity(prof):
    """Genes by the number of distinct clusters their isoforms fall in."""
    n_cl = multi_isoform(prof).groupby("gene_symbol_0")["cluster_v8_r07"].nunique()
    dist = n_cl.value_counts().sort_index()
    bar_w, spacing = 0.35, 0.50
    x = [i * spacing for i in range(len(dist))]

    fig, ax = plt.subplots(figsize=(4, 4), constrained_layout=True)
    for xi, h in zip(x, dist.values):
        ax.bar(xi, h, color=BLUE, width=bar_w, edgecolor="none", zorder=2)
        ax.text(xi, h + 1.5, str(h), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in dist.index])
    ax.set_xlabel("Number of distinct clusters\nspanned by a TF's isoforms", fontsize=10,
                  labelpad=6)
    ax.set_ylabel("Number of genes", fontsize=10, labelpad=6)
    ax.set_xlim(-bar_w, x[-1] + bar_w)
    ax.set_ylim(0, dist.max() * 1.18)
    ax.text(0.97, 0.97, f"n={len(n_cl)}\nmulti-isoform genes", transform=ax.transAxes,
            ha="right", va="top", fontsize=8)
    style_axes(ax)
    save_pdf(fig, "isoform_cluster_diversity_hist")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 3 -- reference -> alternative cluster flow
# ══════════════════════════════════════════════════════════════════════════════
def panel_3_reference_alternative_flow(prof, master, cl):
    """Flow diagram over reference-alternative ORF pairs of multi-isoform genes.

    Alternative ORF paired with its gene's reference ORF (master table
    reference_Ref_ID). A pair counts when both ORFs are clustered.
    Ribbons are colored by the reference cluster; stronger color = same cluster.
    """
    clusters = list(cl.index)
    col = cl["color"].to_dict()
    orf_cl = prof[["gene_id", "gene_symbol_0", "cluster_v8_r07"]]
    d = orf_cl.merge(master, left_on="gene_id", right_on="TFORF_ID", how="left")
    alt = multi_isoform(d)
    alt = alt[alt["category"] == "alternative"].copy()
    alt["ref_TFORF"] = alt["reference_Ref_ID"].map(master.set_index("Ref_ID")["TFORF_ID"])
    alt = alt.merge(orf_cl[["gene_id", "cluster_v8_r07"]].rename(
        columns={"gene_id": "ref_TFORF", "cluster_v8_r07": "ref_cluster"}),
        on="ref_TFORF", how="left")
    pairs = alt[alt["ref_cluster"].notna()]
    M = pd.crosstab(pairs["ref_cluster"].astype(int), pairs["cluster_v8_r07"].astype(int)) \
        .reindex(index=clusters, columns=clusters, fill_value=0)
    n_pairs, n_genes = len(pairs), pairs["gene_symbol_0"].nunique()
    n_diff = int((pairs["ref_cluster"] != pairs["cluster_v8_r07"]).sum())

    gap, node_w, x_l, x_r = 8.0, 0.06, 0.0, 1.0    # gap in pair units

    def stack(totals):                               # CL-1 at top: {cluster: (y_top, h)}
        pos, y = {}, 0.0
        for c in clusters:
            pos[c] = (y, float(totals[c]))
            y -= float(totals[c]) + gap
        return pos

    left_tot, right_tot = M.sum(axis=1), M.sum(axis=0)
    L, R = stack(left_tot), stack(right_tot)
    l_off = {c: L[c][0] for c in clusters}           # next free y on each node
    r_off = {c: R[c][0] for c in clusters}

    fig, ax = plt.subplots(figsize=(5.2, 6.2))
    t = np.linspace(0, 1, 100)
    s = 3 * t ** 2 - 2 * t ** 3                      # smooth step
    x0, x1 = x_l + node_w, x_r
    for a in clusters:
        for b in clusters:
            w = M.loc[a, b]
            if w == 0:
                continue
            top = l_off[a] + (r_off[b] - l_off[a]) * s
            ax.fill_between(x0 + (x1 - x0) * t, top - w, top, color=col[a],
                            alpha=0.75 if a == b else 0.45, lw=0)
            l_off[a] -= w
            r_off[b] -= w
    for pos, x, tot, side in ((L, x_l, left_tot, "left"), (R, x_r, right_tot, "right")):
        for c in clusters:
            y_top, h = pos[c]
            if h == 0:
                continue
            ax.add_patch(Rectangle((x, y_top - h), node_w, h, color=col[c], lw=0))
            lx = x - 0.02 if side == "left" else x + node_w + 0.02
            ax.text(lx, y_top - h / 2, f"CL-{c} ({int(tot[c])})", va="center",
                    ha="right" if side == "left" else "left", fontsize=8)

    ax.text(x_l + node_w / 2, 14, "Reference", ha="center", va="bottom", fontsize=10)
    ax.text(x_r + node_w / 2, 14, "Alternative", ha="center", va="bottom", fontsize=10)
    last = clusters[-1]
    y_lo = min(L[last][0] - L[last][1], R[last][0] - R[last][1])
    ax.text(0.5 + node_w / 2, y_lo - 14,
            f"{n_pairs} reference-alternative ORF pairs, {n_genes} genes\n"
            f"different cluster: {n_diff}/{n_pairs} ({n_diff / n_pairs:.0%})",
            ha="center", va="top", fontsize=8)
    ax.set_xlim(-0.32, 1.38)
    ax.set_ylim(y_lo - 50, 35)
    ax.axis("off")
    fig.tight_layout()
    save_pdf(fig, "reference_alternative_cluster_flow")


# ══════════════════════════════════════════════════════════════════════════════
# Panel 4 -- most / least diverse genes
# ══════════════════════════════════════════════════════════════════════════════
def panel_4_isoform_diversity_dot(prof, n_show=20):
    """One row per gene, one dot per ORF at its cluster (stacked when ORFs share
    a cluster), line = cluster range. Right: the n_show genes with the widest
    cluster range (ties: more distinct clusters, more ORFs). Left: n_show genes
    whose ORFs all share one cluster, most ORFs first. CUX1 ORFs here encode
    CASP and are labeled CASP.
    """
    a = prof[["gene_symbol_0", "gene_id", "cell_count", "cluster_v8_r07"]] \
        .sort_values("cell_count", ascending=False).reset_index(drop=True) \
        .rename(columns={"cluster_v8_r07": "cluster"})
    multi = multi_isoform(a)
    div = (multi.groupby("gene_symbol_0", sort=False)["cluster"]
           .agg(n_orfs="size", n_distinct="nunique",
                cluster_range=lambda s: int(s.max() - s.min())).reset_index())
    top = div.sort_values(["cluster_range", "n_distinct", "n_orfs"], ascending=False) \
        .head(n_show).reset_index(drop=True)
    bot = div[div["cluster_range"] == 0].sort_values("n_orfs", ascending=False) \
        .head(n_show).reset_index(drop=True)

    n_cl = 9
    # CL-1 red -> CL-9 blue through purple (no white center, so mid clusters show)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "RdPuBu", ["#67001f", "#b2182b", "#d6604d", "#8c6bb1", "#4393c3", "#2166ac", "#053061"])
    norm = mcolors.Normalize(vmin=1, vmax=n_cl)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.5, 8.6), gridspec_kw={"wspace": 0.55})

    def draw(ax, gene_df, title):
        genes = gene_df["gene_symbol_0"].tolist()
        n, step, all_y = len(genes), 0.18, []
        for i, gene in enumerate(genes):
            row_y = n - 1 - i
            c = multi.loc[multi["gene_symbol_0"] == gene, "cluster"].to_numpy()
            if c.min() < c.max():
                ax.plot([c.min(), c.max()], [row_y, row_y], color="black", lw=1.5, zorder=2,
                        solid_capstyle="round")
            y = np.full(len(c), float(row_y))
            for k in np.unique(c):
                m = c == k
                if m.sum() > 1:
                    y[m] = row_y + np.linspace(-(m.sum() - 1) * step / 2,
                                               (m.sum() - 1) * step / 2, m.sum())
            all_y += y.tolist()
            ax.scatter(c, y, c=[cmap(norm(k)) for k in c], s=45, edgecolors="none", zorder=4)
        n_orfs = gene_df.set_index("gene_symbol_0")["n_orfs"].to_dict()
        ax.set_yticks(range(n))
        ax.set_yticklabels([f"{'CASP' if g == 'CUX1' else g}  (n={n_orfs[g]})"
                            for g in reversed(genes)], fontsize=11)
        ax.set_ylim(min(all_y) - 0.35, max(all_y) + 0.35)
        ax.set_xticks(range(1, n_cl + 1))
        ax.set_xticklabels([f"CL-{k}" for k in range(1, n_cl + 1)], fontsize=10, rotation=45,
                           ha="right", rotation_mode="anchor")
        ax.set_xlim(0.35, n_cl + 0.65)
        ax.set_xlabel("← more nuclear            more cytoplasmic →", fontsize=11, labelpad=4)
        ax.set_title(title, fontsize=12, pad=9, loc="left")
        ax.set_box_aspect(1.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(1.1)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=4, direction="out")

    draw(ax_r, top, f"Top {n_show} genes with the most\nheterogeneous isoform localizations")
    draw(ax_l, bot, f"Bottom {n_show} genes with the most\nconcordant isoform localizations")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=[ax_l, ax_r], orientation="vertical", fraction=0.025, pad=0.02,
                        aspect=25 * 2 / 3, shrink=2 / 3)
    cbar.outline.set_visible(False)
    cbar.set_ticks(range(1, n_cl + 1))
    cbar.set_ticklabels([f"CL-{k}" for k in range(1, n_cl + 1)], fontsize=10)
    cbar.set_label("Localization cluster", fontsize=11, labelpad=8)
    cbar.ax.invert_yaxis()                           # CL-1 at top
    save_pdf(fig, "isoform_diversity_dot_top20")


# ══════════════════════════════════════════════════════════════════════════════
# NLS annotations (panels 5-8)
# ══════════════════════════════════════════════════════════════════════════════
GRAY_NONE, GRAY_DARK = "#c8c8c8", "#6e6e6e"
PURPLE, PURPLE_LIGHT = "#633372", "#9f5691"
GREEN_DARK, GREEN_LIGHT = "#2b9b81", "#92c051"
DARK_FILLS = {RED, PURPLE, PURPLE_LIGHT, BLUE, GREEN_DARK, GRAY_DARK}   # white text on these

# UniProt features whose text says there is NO functional NLS
NEGATIVE_NLS = [("PLAG1", "lack of NLS"), ("ZFP1", "Does not affect nuclear localization")]


def load_cnls():
    """cNLS Mapper table (one row per hit; ORFs without a hit have a blank nls_type)."""
    return pd.read_csv(CNLS, sep="\t")


def uniprot_gene_nls():
    """{gene: NLS type} for genes with >= 1 curated UniProt NLS.

    bipartite = description mentions bipartite; any other NLS feature counts as
    monopartite/unspecified.
    """
    u = pd.read_csv(UNIPROT, sep="\t")
    nls = u[u["category"] == "NLS"].copy()
    drop = pd.Series(False, index=nls.index)
    for gene, text in NEGATIVE_NLS:
        drop |= (nls["gene"] == gene) & nls["description"].str.contains(text, regex=False)
    nls = nls[~drop]
    nls["bipartite"] = nls["description"].str.contains(r"bi-?partite", case=False)
    g = nls.groupby("gene")["bipartite"].agg(has_bi="any", has_mono=lambda x: (~x).any())

    def kind(r):
        if r.has_mono and r.has_bi:
            return "both"
        return "bipartite only" if r.has_bi else "monopartite/unspecified only"
    return g.apply(kind, axis=1).to_dict()


def uniprot_status():
    """{gene: 'found' / 'not_found'} (reviewed human UniProt entry or not)."""
    u = pd.read_csv(UNIPROT, sep="\t")
    return u.drop_duplicates("gene").set_index("gene")["status"]


# Shared layout of the three stacked-column NLS figures (fixed canvas, inches)
COL_FIG = (4.4, 4.9)
COL_AXES = (0.85, 1.05, 2.25, 3.4)                  # left, bottom, width, height
MIN_INSIDE = 0.06            # shorter segments: label outside with a leader line
MIN_LABEL_GAP = 0.055        # min vertical gap between outside labels
MIN_DRAW = 0.015             # tiny segments drawn at least this tall (labels keep true %)


def _display_heights(fracs):
    """Enlarge non-zero fractions below MIN_DRAW; take the excess from the largest."""
    h = [max(f, MIN_DRAW) if f > 0 else 0.0 for f in fracs]
    excess = sum(h) - sum(fracs)
    if excess > 0:
        h[max(range(len(fracs)), key=lambda i: fracs[i])] -= excess
    return h


def _spread(ys, gap, lo=0.03, hi=0.97):
    """Move label positions apart to at least `gap`, staying in [lo, hi]."""
    if not ys:
        return []
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [min(max(ys[i], lo), hi) for i in order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + gap)
    if pos[-1] > hi:
        pos[-1] = hi
        for k in range(len(pos) - 2, -1, -1):
            pos[k] = min(pos[k], pos[k + 1] - gap)
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def stacked_columns_figure(name, counts, totals, order, colors, title=None):
    """100%-stacked Genes / ORFs columns. `order` is bottom -> top; optional title.

    Each segment is labeled with its true %, inside when tall enough, otherwise
    outside the column with a leader line. Legend top entry = top segment.
    """
    fw, fh = COL_FIG
    l, b, w, h = COL_AXES
    fig = plt.figure(figsize=COL_FIG)
    ax = fig.add_axes([l / fw, b / fh, w / fw, h / fh])
    col_w, widened = 0.70, False
    for xi, (cnt, tot) in enumerate(zip(counts, totals)):
        fracs = [cnt.get(c, 0) / tot for c in order]
        heights = _display_heights(fracs)
        widened |= any(0 < f < MIN_DRAW for f in fracs)
        bottom, small = 0.0, []
        for cat, frac, hgt in zip(order, fracs, heights):
            if frac == 0:
                continue
            ax.bar(xi, hgt, bottom=bottom, width=col_w, color=colors[cat], edgecolor="white",
                   linewidth=0.5)
            label = f"{100 * frac:.1f}%"
            if frac >= MIN_INSIDE:
                ax.text(xi, bottom + hgt / 2, label, ha="center", va="center", fontsize=8,
                        color="white" if colors[cat] in DARK_FILLS else "black")
            else:
                small.append((bottom + hgt / 2, label))
            bottom += hgt
        side = -1 if xi == 0 else 1                   # labels on the outer side only
        edge = xi + side * col_w / 2
        for (y_seg, label), y_txt in zip(small, _spread([y for y, _ in small], MIN_LABEL_GAP)):
            ax.annotate(label, xy=(edge, y_seg), xytext=(edge + side * 0.07, y_txt),
                        ha="right" if side < 0 else "left", va="center", fontsize=7,
                        arrowprops=dict(arrowstyle="-", color="gray", lw=0.7, shrinkA=1,
                                        shrinkB=0))
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Genes\n(n={totals[0]:,})", f"ORFs\n(n={totals[1]:,})"])
    ax.set_xlim(-0.85, 1.85)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{100 * y:.0f}%"))
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(axis="both", width=1.0, length=4, labelsize=9)
    ax.tick_params(axis="x", bottom=False)
    ax.legend(handles=[mpatches.Patch(facecolor=colors[c], edgecolor="white",
                                      label=c.replace("/", "/\n")) for c in reversed(order)],
              loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7.5, frameon=False,
              handlelength=1.0, handletextpad=0.5, borderaxespad=0.2, labelspacing=0.6)
    ax.set_ylabel("% of genes / ORFs", fontsize=9)
    if title:
        ax.set_title(title, fontsize=10)
    if widened:
        ax.annotate(f"Segments <{100 * MIN_DRAW:.1f}% drawn at {100 * MIN_DRAW:.1f}% "
                    f"height for visibility;\nlabels show true %",
                    xy=(0.5, -0.20), xycoords="axes fraction", ha="center", va="top",
                    fontsize=6, color="0.35")
    save_pdf(fig, name, bbox_inches=None)            # fixed canvas for the whole set


def panel_5_uniprot_nls_type_coverage(master):
    """Genes / ORFs by UniProt NLS type (gene level; ORFs inherit their gene's)."""
    colors = {"monopartite/unspecified only": BLUE, "bipartite only": GREEN_DARK,
              "both": GREEN_LIGHT, "no NLS annotated": GRAY_NONE, "not in UniProt": GRAY_DARK}
    orfs = master[["Ref_ID", "gene"]].copy()
    orfs["cat"] = orfs["gene"].map(uniprot_gene_nls()).fillna("no NLS annotated")
    orfs.loc[orfs["gene"].map(uniprot_status()) == "not_found", "cat"] = "not in UniProt"
    genes = orfs.drop_duplicates("gene")
    stacked_columns_figure("uniprot_nls_type_coverage",
                           [genes["cat"].value_counts().to_dict(),
                            orfs["cat"].value_counts().to_dict()],
                           [len(genes), len(orfs)], list(reversed(colors)), colors)


def panel_6_nls_vs_cluster_nuccyto(prof, cl):
    """One point per cluster: x = % of its ORFs with a cNLS Mapper NLS,
    y = log2(median N/C), bars = IQR of N/C, dashed = least-squares line.
    N/C = nuclear / cytoplasmic mean TF intensity per ORF. Spearman rho over the
    9 clusters.
    """
    c = load_cnls()
    has_hit = set(c.loc[c["nls_type"].notna(), "Ref_ID"].str.extract(r"(TFORF\d+)")[0])
    iso = prof[["gene_id", "cluster_v8_r07"]].copy()
    iso["nuc_cyto"] = prof["nucleus_mNeonGreen_mean"] / prof["cytoplasm_mNeonGreen_mean"]
    iso = iso.dropna(subset=["cluster_v8_r07", "nuc_cyto"])
    iso["has_nls"] = iso["gene_id"].isin(has_hit)
    g = (iso.groupby("cluster_v8_r07")
         .agg(n=("gene_id", "size"), n_nls=("has_nls", "sum"),
              med=("nuc_cyto", "median"),
              q1=("nuc_cyto", lambda x: x.quantile(0.25)),
              q3=("nuc_cyto", lambda x: x.quantile(0.75)))
         .reset_index().sort_values("cluster_v8_r07"))
    g["pct_nls"] = 100 * g["n_nls"] / g["n"]
    rho, p_rho = stats.spearmanr(g["med"], g["pct_nls"])
    y = np.log2(g["med"])
    slope, intercept = np.polyfit(g["pct_nls"], y, 1)

    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    xfit = np.linspace(g["pct_nls"].min() - 4, g["pct_nls"].max() + 4, 100)
    ax.plot(xfit, slope * xfit + intercept, color="#888888", lw=1.2, ls="--", zorder=1)
    ax.errorbar(g["pct_nls"], y,
                yerr=[(y - np.log2(g["q1"])).clip(lower=0), (np.log2(g["q3"]) - y).clip(lower=0)],
                fmt="none", ecolor="black", elinewidth=1.1, capsize=2.5, zorder=2)
    ax.scatter(g["pct_nls"], y, s=90, c=[cl.loc[int(k), "color"] for k in g["cluster_v8_r07"]],
               edgecolor="none", linewidth=0, zorder=3)
    for (_, r), yi in zip(g.iterrows(), y):
        k = int(r["cluster_v8_r07"])
        dx, ha = (-11, "right") if k == 4 else (11, "left")   # CL-4 left of its dot
        ax.annotate(f"CL-{k}", (r["pct_nls"], yi), textcoords="offset points", xytext=(dx, 0),
                    ha=ha, va="center", fontsize=7.5)
    ax.set_xlabel("% ORFs with predicted NLS", fontsize=9)
    ax.set_ylabel("log2(N/C), cluster median", fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)
    ax.set_box_aspect(1)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.5)
    ax.tick_params(axis="both", length=4, width=1.5, direction="out")
    ax.text(0.03, 0.97,
            f"Spearman ρ = {rho:.2f}, p = {p_rho:.1e}\n"
            f"n = {len(g)} clusters, {len(iso):,} ORFs",
            transform=ax.transAxes, va="top", ha="left", fontsize=8)
    fig.tight_layout()
    save_pdf(fig, "nls_vs_cluster_nuccyto")


def panel_7_cnls_vs_uniprot_concordance(master):
    """Genes / ORFs with an NLS from both sources, one source, or neither.
    A gene is positive for a source if any of its ORFs is."""
    colors = {"both": RED, "cNLS only": PURPLE_LIGHT, "UniProt only": PURPLE,
              "neither": GRAY_NONE}
    c = load_cnls()
    df = master[["Ref_ID", "gene"]].copy()
    df["has_nls"] = df["gene"].isin(set(uniprot_gene_nls()))
    df["has_cnls"] = df["Ref_ID"].isin(set(c.loc[c["nls_type"].notna(), "Ref_ID"]))
    genes = df.groupby("gene")[["has_nls", "has_cnls"]].any().reset_index()

    def cat(r):
        if r["has_nls"] and r["has_cnls"]:
            return "both"
        if r["has_cnls"]:
            return "cNLS only"
        return "UniProt only" if r["has_nls"] else "neither"
    for t in (df, genes):
        t["cat"] = t.apply(cat, axis=1)
    stacked_columns_figure("cnls_mapper_vs_uniprot_concordance",
                           [genes["cat"].value_counts().to_dict(),
                            df["cat"].value_counts().to_dict()],
                           [len(genes), len(df)], list(reversed(colors)), colors,
                           title="cNLS Mapper vs. UniProt")


def panel_8_cnls_nls_type_coverage():
    """Genes / ORFs by predicted NLS type (cNLS Mapper). A gene takes the
    highest-ranked type among its ORFs: both > monopartite > bipartite > none."""
    colors = {"monopartite only": BLUE, "bipartite only": GREEN_DARK, "both": GREEN_LIGHT,
              "no NLS": GRAY_NONE}
    c = load_cnls()
    hits = c[c["nls_type"].notna()]
    orfs = hits.groupby("Ref_ID").agg(gene=("gene", "first"),
                                      mono=("nls_type", lambda x: "monopartite" in x.values),
                                      bi=("nls_type", lambda x: "bipartite" in x.values))
    orfs["cat"] = np.where(orfs["mono"] & orfs["bi"], "both",
                           np.where(orfs["mono"], "monopartite only", "bipartite only"))
    none = c[c["nls_type"].isna()].assign(cat="no NLS")
    allo = pd.concat([orfs[["gene", "cat"]], none[["gene", "cat"]]], ignore_index=True)
    rank = {"both": 0, "monopartite only": 1, "bipartite only": 2, "no NLS": 3}
    genes = allo.assign(r=allo["cat"].map(rank)).sort_values("r").drop_duplicates("gene")
    stacked_columns_figure("cnls_nls_type_coverage",
                           [genes["cat"].value_counts().to_dict(),
                            allo["cat"].value_counts().to_dict()],
                           [len(genes), len(allo)], list(reversed(colors)), colors)


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    apply_illustrator_rc(font=FONT)
    profiles = pd.read_csv(PROFILES, sep="\t", low_memory=False)
    master_tbl = pd.read_csv(MASTER, usecols=["Ref_ID", "gene", "TFORF_ID", "category",
                                              "reference_Ref_ID"])
    cluster_tbl = pd.read_csv(CLUSTERS, sep="\t", index_col="cluster")
    panel_1_isoform_pair_distance(profiles)
    panel_2_isoform_cluster_diversity(profiles)
    panel_3_reference_alternative_flow(profiles, master_tbl, cluster_tbl)
    panel_4_isoform_diversity_dot(profiles)
    panel_5_uniprot_nls_type_coverage(master_tbl)
    panel_6_nls_vs_cluster_nuccyto(profiles, cluster_tbl)
    panel_7_cnls_vs_uniprot_concordance(master_tbl)
    panel_8_cnls_nls_type_coverage()
