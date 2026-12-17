#!/usr/bin/env python3
"""
Figure S8 -- localization during synthesis (30, 60, 120 min) vs steady state.

Generates the Figure S8 panels, in this order, as Illustrator-editable PDFs:

  1. figS08_shared_phate_tc3_trajectories.pdf
       Per-ORF 30 -> 60 -> 120 min paths on the shared PHATE embedding of the
       timecourse profiles (the embedding of fig02_shared_phate_tc3), one panel
       per steady-state cluster.
  2. figS08_nuccyto_vs_ss_scatter.pdf
       Per ORF: log2(N/C) at 30, 60 and 120 min vs log2(N/C) at steady state.
  3. figS08_nuccyto_vs_ss_rho_vs_time.pdf
       Spearman rho of those relationships against synthesis time, with a 95%
       bootstrap confidence band.

N/C = nuclear / cytoplasmic mean TF (mNeonGreen) intensity of an ORF.
ORFs are identified by the first 12 nt of their barcode (the 30 and 60 min
conditions were sequenced for 12 cycles).

Inputs  (../../data/OPS_TF_isoforms/):
  ops_all_conditions_orf_features.tsv per-ORF features in each condition
  ops_steady_state_orf_profiles.tsv  steady-state cluster per ORF
  ops_steady_state_clusters.tsv      cluster colors
  ops_selected_59_features.tsv       features of the shared embedding (via fig02.py)
Output  (../../figures_output/Figure_S08/)

Run from anywhere:
  python figS08.py
Requires: numpy, pandas, scipy, scikit-learn, phate, matplotlib.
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
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure2_.../
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
OPS = ROOT / "data" / "OPS_TF_isoforms"
OUT_DIR = ROOT / "figures_output" / "Figure_S08"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_CONDITIONS = OPS / "ops_all_conditions_orf_features.tsv"
PROFILES = OPS / "ops_steady_state_orf_profiles.tsv"
CLUSTERS = OPS / "ops_steady_state_clusters.tsv"

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE))                      # fig02.py (shared embedding)
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402
from fig02 import TC_COLORS, TC_TIMEPOINTS, shared_phate_tc3_embedding  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"

SEED = 42
NUC, CYTO = "nucleus_mNeonGreen_mean", "cytoplasm_mNeonGreen_mean"


def save_pdf(fig, name):
    """Save `fig` as OUT_DIR/figS08_<name>.pdf and check the PDF text is editable."""
    savefig_illustrator(fig, OUT_DIR / f"figS08_{name}", formats=("pdf",))
    plt.close(fig)


def cluster_colors():
    """{cluster number: color}."""
    cl = pd.read_csv(CLUSTERS, sep="\t")
    return dict(zip(cl["cluster"].astype(int), cl["color"]))


# ══════════════════════════════════════════════════════════════════════════════
# Panel 1 -- per-cluster trajectories on the shared PHATE embedding
# ══════════════════════════════════════════════════════════════════════════════
def panel_1_shared_phate_trajectories():
    """3 x 3 panels, one per steady-state cluster. Each panel: all points in
    light gray; the cluster's ORFs as thin 30 -> 60 -> 120 min lines in the
    cluster color and as dots colored by timepoint; black arrows join the
    cluster's median position at each timepoint. Same limits in every panel.
    """
    co = shared_phate_tc3_embedding()
    # PHATE coordinates are plotted at 6-decimal precision.
    co[["PHATE_0", "PHATE_1"]] = co[["PHATE_0", "PHATE_1"]].round(6)
    col = cluster_colors()
    tps = TC_TIMEPOINTS
    wide = co.pivot(index="barcode_12", columns="timepoint", values=["PHATE_0", "PHATE_1"])
    cl_of = co.drop_duplicates("barcode_12").set_index("barcode_12")["cluster"]
    px, py = co["PHATE_0"].to_numpy(), co["PHATE_1"].to_numpy()
    xmid, ymid = (px.min() + px.max()) / 2, (py.min() + py.max()) / 2
    half = max(np.ptp(px), np.ptp(py)) / 2 * 1.05

    fig, axes = plt.subplots(3, 3, figsize=(10.5, 11.0),
                             gridspec_kw=dict(hspace=0.12, wspace=0.06, left=0.02, right=0.98,
                                              top=0.95, bottom=0.02))
    for c, ax in zip(sorted(col), axes.flat):
        bcs = cl_of.index[cl_of == c]
        n = len(bcs)
        ax.scatter(px, py, s=1.5, c="#e4e4e4", linewidths=0, rasterized=True, zorder=0)
        segs = np.stack([np.column_stack([wide.loc[bcs, ("PHATE_0", t)],
                                          wide.loc[bcs, ("PHATE_1", t)]]) for t in tps], axis=1)
        alpha = 0.35 if n < 60 else 0.18 if n < 200 else 0.12      # fainter for big clusters
        ax.add_collection(LineCollection(segs, colors=col[c], linewidths=0.5, alpha=alpha,
                                         zorder=1, rasterized=True))
        sub = co[co["cluster"] == c]
        sub = sub.iloc[np.random.default_rng(SEED).permutation(len(sub))]
        ax.scatter(sub["PHATE_0"], sub["PHATE_1"], s=4, c=sub["timepoint"].map(TC_COLORS),
                   alpha=0.8, linewidths=0, rasterized=True, zorder=2)
        med = np.array([[np.median(wide.loc[bcs, ("PHATE_0", t)]),
                         np.median(wide.loc[bcs, ("PHATE_1", t)])] for t in tps])
        for a, b in zip(med[:-1], med[1:]):
            ax.annotate("", xy=b, xytext=a, zorder=4,
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.8,
                                        mutation_scale=12, shrinkA=0, shrinkB=2))
        ax.scatter(med[:, 0], med[:, 1], s=34, c=[TC_COLORS[t] for t in tps],
                   edgecolors="black", linewidths=0.9, zorder=5)
        ax.set_xlim(xmid - half, xmid + half)
        ax.set_ylim(ymid - half, ymid + half)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.8)
        ax.text(0.03, 0.97, f"CL-{c}", transform=ax.transAxes, ha="left", va="top",
                fontsize=12, color=col[c])
        ax.text(0.03, 0.89, f"n = {n:,} ORFs", transform=ax.transAxes, ha="left", va="top",
                fontsize=9, color="#444444")

    handles = ([Line2D([], [], ls="", marker="o", ms=6, color=TC_COLORS[t], label=f"{t} min")
                for t in tps]
               + [Line2D([], [], color="#888888", lw=0.8, label="ORF trajectory (cluster color)"),
                  Line2D([], [], color="black", lw=1.8, marker="o", ms=6, mfc="white",
                         mec="black", label="cluster median 30 -> 60 -> 120 min")])
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.995), handletextpad=0.4, columnspacing=1.4)
    save_pdf(fig, "shared_phate_tc3_trajectories")


# ══════════════════════════════════════════════════════════════════════════════
# Panels 2-3 -- N/C during synthesis vs steady state
# ══════════════════════════════════════════════════════════════════════════════
def load_nuccyto():
    """log2(N/C) per ORF in each condition.

    ORFs: >= 5 cells and positive nuclear and cytoplasmic intensity in all four
    conditions, with a steady-state cluster (one row per 12-nt barcode; the row with
    most cells is kept). Columns: cluster, log2nc_30/_60/_120/_SS.
    """
    ss = pd.read_csv(PROFILES, sep="\t", usecols=["cell_barcode_0", "cluster_v8_r07"])
    ss["barcode_12"] = ss["cell_barcode_0"].str[:12]
    cl = ss.drop_duplicates("barcode_12").set_index("barcode_12")["cluster_v8_r07"]
    allp = pd.read_csv(ALL_CONDITIONS, sep="\t",
                       usecols=["condition", "cell_barcode_0", "cell_count", NUC, CYTO])
    per = {}
    for tp in ("30", "60", "120", "SS"):
        d = allp[allp["condition"] == (f"{tp}min" if tp != "SS" else "steady_state")].copy()
        d["barcode_12"] = d["cell_barcode_0"].str[:12]
        d = (d.sort_values("cell_count", ascending=False)
              .drop_duplicates("barcode_12").set_index("barcode_12"))
        per[tp] = d[(d["cell_count"] >= 5) & (d[CYTO] > 0) & (d[NUC] > 0)]
    common = set(cl.index)
    for d in per.values():
        common &= set(d.index)
    common = sorted(common)
    df = pd.DataFrame({"cluster": cl.loc[common].astype(int).to_numpy()},
                      index=pd.Index(common, name="barcode_12"))
    for tp, d in per.items():
        df[f"log2nc_{tp}"] = np.log2(d.loc[common, NUC] / d.loc[common, CYTO])
    return df


def spearman_with_ci(df, n_boot=2000):
    """Spearman rho (time t vs SS) per timepoint with a 95% bootstrap CI
    (n_boot resamples of ORFs, seed 42)."""
    rng = np.random.default_rng(SEED)
    xs, n = df["log2nc_SS"].to_numpy(), len(df)
    rows = []
    for tp in TC_TIMEPOINTS:
        ys = df[f"log2nc_{tp}"].to_numpy()
        rho, p = spearmanr(xs, ys)
        boot = np.empty(n_boot)
        for b in range(n_boot):
            i = rng.integers(0, n, n)
            boot[b] = spearmanr(xs[i], ys[i])[0]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append(dict(timepoint=tp, rho=rho, p=p, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows), n_boot


def fmt_p(p):
    """p-value as plain text (no superscripts)."""
    if p == 0:
        return "p < 1e-300"
    m, e = f"{p:.1e}".split("e")
    return f"p = {m}e{int(e)}"


def panel_2_nuccyto_vs_ss_scatter(df, st):
    """One dot per ORF, colored by steady-state cluster; same axes in all three."""
    col = cluster_colors()
    tps = TC_TIMEPOINTS
    xs = df["log2nc_SS"].to_numpy()
    yall = df[[f"log2nc_{t}" for t in tps]].to_numpy()
    ylo, yhi = np.nanmin(yall), np.nanmax(yall)
    pad = 0.05 * (yhi - ylo)
    xlo, xhi = np.nanmin(xs), np.nanmax(xs)
    xpad = 0.04 * (xhi - xlo)
    order = np.random.default_rng(SEED).permutation(len(df))   # no cluster drawn on top
    colors = df["cluster"].map(col).to_numpy()

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.9), gridspec_kw=dict(wspace=0.28))
    for ax, tp, s in zip(axes, tps, st.itertuples()):
        ys = df[f"log2nc_{tp}"].to_numpy()
        ax.scatter(xs[order], ys[order], c=colors[order], s=9, alpha=0.75, linewidths=0,
                   rasterized=True)
        ax.axhline(0, color="#bbbbbb", lw=0.7, ls=":")
        ax.axvline(0, color="#bbbbbb", lw=0.7, ls=":")
        ax.set_xlim(xlo - xpad, xhi + xpad)
        ax.set_ylim(ylo - pad, yhi + pad)
        ax.set_xlabel("log2(N/C), steady state", fontsize=10)
        ax.set_ylabel(f"log2(N/C), {tp} min", fontsize=10)
        ax.set_title(f"{tp} min vs steady state", loc="left", fontsize=11)
        ax.text(0.03, 0.97,
                f"Spearman ρ = {s.rho:.3f}\n{fmt_p(s.p)}\nn = {len(df):,} ORFs",
                transform=ax.transAxes, va="top", ha="left", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=2))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    ns = df["cluster"].value_counts()
    axes[0].legend(handles=[Line2D([], [], ls="", marker="o", ms=6, color=col[c],
                                   label=f"CL-{c} (n={ns.get(c, 0)})") for c in sorted(col)],
                   title="SS cluster", fontsize=8, title_fontsize=8.5, frameon=False,
                   loc="upper left", bbox_to_anchor=(0.0, 0.80), ncol=2, columnspacing=0.8,
                   handletextpad=0.2, alignment="left")
    save_pdf(fig, "nuccyto_vs_ss_scatter")


def panel_3_rho_vs_time(st, n_boot):
    """Spearman rho vs synthesis time; shaded = 95% bootstrap CI."""
    blue = "#1f6e9c"
    t, r = st["timepoint"].to_numpy(), st["rho"].to_numpy()
    fig, ax = plt.subplots(figsize=(4.6, 4.9))
    ax.fill_between(t, st["ci_lo"], st["ci_hi"], color=blue, alpha=0.22, lw=0, zorder=1)
    ax.plot(t, r, "-o", color=blue, ms=7, lw=2.0, zorder=3)
    for ti, ri, hi in zip(t, r, st["ci_hi"]):
        ax.text(ti, hi + 0.01, f"{ri:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks([30, 60, 90, 120])
    ax.set_xlim(15, 135)
    ax.set_ylim(max(0, r.min() - 0.12), min(1.0, r.max() + 0.08))
    ax.set_xlabel("Synthesis time (min)", fontsize=10)
    ax.set_ylabel("Spearman ρ, log2(N/C) vs steady state", fontsize=10)
    ax.text(0.97, 0.03, f"shaded band: 95% bootstrap CI\n({n_boot:,} resamples of ORFs)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#555555")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    save_pdf(fig, "nuccyto_vs_ss_rho_vs_time")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    apply_illustrator_rc(font=FONT)
    panel_1_shared_phate_trajectories()
    nc_table = load_nuccyto()
    rho_table, n_resamples = spearman_with_ci(nc_table)
    panel_2_nuccyto_vs_ss_scatter(nc_table, rho_table)
    panel_3_rho_vs_time(rho_table, n_resamples)
