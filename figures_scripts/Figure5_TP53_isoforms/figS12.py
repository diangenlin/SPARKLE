#!/usr/bin/env python3
"""
Figure S12 -- live-cell HaloTag pulse-chase of 10 TP53 isoforms in U2OS cells:
time courses, and live-cell localization and stability vs OPS and FACS.

Generates two Illustrator-editable PDFs:

  figS12_live-cell_timecourse_quantification.pdf
  figS12_comparison_live-cell_OPS_FACS.pdf

── figS12_live-cell_timecourse_quantification.pdf ────────────────────────────
A grid with one row per isoform (10 rows) and two columns, plotted against
hours since chase (mean +/- SEM over cells at each timepoint, shaded band):

  1. Pulse-chase: whole-cell HaloTag-JF646 / eGFP (pre-existing protein, red)
     and HaloTag-JF549 / eGFP (newly synthesized protein, purple).
  2. Degradation rate fit: mean per-cell ln(JF549 / JF646 + 1) at each
     timepoint (points, SEM band) and the OLS line fitted to those means over
     all timepoints. Text: slope beta +/- its standard error, t1/2 = ln2 / beta,
     and R^2 of the fit.

Each timepoint is an independent sample of cells (new stage positions; cells are
not tracked). Replicate wells are pooled; the isoforms in cell lines 1252
(Delta40p53beta) and 1256 (p53gamma) have one replicate well.

── figS12_comparison_live-cell_OPS_FACS.pdf ──────────────────────────────────
Seven panels plus a legend; one marker per isoform (n = 10 cell lines),
colored by C-terminal domain (alpha, beta, gamma) and shaped by N-terminus.

  a  Live-cell localization: log2(N/C) at t0, grouped by C-terminal domain
  b  OPS log2(N/C) vs live-cell log2(N/C)
  c  Live-cell relative stability (HaloTagJF646/eGFP at t0), grouped
  d  Live-cell half-life t1/2 = ln2 / beta, grouped
  e  Live-cell half-life vs live-cell relative stability
  f  FACS stability (PSI) vs live-cell relative stability
  g  Live-cell relative stability vs live-cell log2(N/C)

Per-isoform values:
  live-cell log2(N/C)  nc_JF646_median at t0: median over t0 cells of
                       log2(nucleus JF646 mean / cytoplasm JF646 mean)
  live-cell stability  r_pulse_median at t0: median over t0 cells of
                       whole-cell JF646 / whole-cell eGFP
  beta                 OLS slope of ln_ratio_mean (mean per-cell ln(JF549/JF646 + 1))
                       vs hours since chase, all timepoints; half-life = ln2 / beta
  OPS log2(N/C)        log2(nuc_cyto_ratio): steady-state OPS, nucleus / cytoplasm
                       mean mNeonGreen intensity of the ORF
  FACS PSI             PSI

Statistics: the unit is the isoform (n = 3 alpha, 4 beta, 3 gamma); cells are not
treated as replicates. Grouped panels (a, c, d): bar = mean of isoform values;
one-way ANOVA on isoform values (log10 for stability and half-life, log2(N/C)
as is) with Tukey HSD pairwise tests, shown as n.s. (p >= 0.05), * (< 0.05),
** (< 0.01), *** (< 0.001). Scatter panels (b, e, f, g): Spearman rho; dashed line =
OLS fit in the plotted (log or linear) coordinates, for display only. Panel b
leaves out isoforms with < 20 OPS cells (1253, 1260).

Both PDFs: hours since chase = `hours` + 0.3655 h (`hours` is measured from the
median t0 acquisition time; the chase began 0.3655 h before it).

Inputs  (../../data/live-cell_TP53_isoforms/):
  live-cell_timecourse.csv   per isoform x timepoint summary of the per-cell readouts
  tp53_isoforms.csv          per TP53 ORF: OPS nuc_cyto_ratio and cell_count, FACS PSI
Output  (../../figures_output/Figure_S12/)

Run from anywhere:
  python figS12.py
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter
from scipy import stats

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure5_TP53_isoforms/
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
DATA = ROOT / "data" / "live-cell_TP53_isoforms"
OUT_DIR = ROOT / "figures_output" / "Figure_S12"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TIMECOURSE = DATA / "live-cell_timecourse.csv"
ISOFORMS = DATA / "tp53_isoforms.csv"

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"

OFFSET = 0.3655                                    # h from chase start to median t0 acquisition

# ── Constants: time-course grid ───────────────────────────────────────────────
TC_RED, TC_PURPLE = "#d8443c", "#9f5691"           # JF646 (pulse), JF549 (chase)
TC_FIT_COLOR = "#2a78d6"
TC_ORDER = [1253, 1259, 1254, 1260, 1252, 1261, 1262, 1256, 1258, 1263]   # cell lines, row order
TC_NAME = {1253: "Δ40p53α", 1259: "Δ133p53α", 1254: "Δ160p53α", 1260: "p53β", 1252: "Δ40p53β",
           1261: "Δ133p53β", 1262: "Δ160p53β", 1256: "p53γ", 1258: "Δ40p53γ", 1263: "Δ160p53γ"}
# Plain-text labels (no mathtext), so each label stays one editable text object.
TC_COLHEAD = ["Pulse-chase\n(HaloTag ligand/eGFP)",
              "Degradation rate fit\nln(HaloTagJF549/HaloTagJF646+1) (1/hr)"]
TC_NCOL = len(TC_COLHEAD)

# ── Constants: live-cell vs OPS vs FACS comparison ────────────────────────────
OPS_QC_MIN = 20                                    # min OPS cells for panel b
TAIL_COL = {"α": "#85CCF1", "β": "#009999", "γ": "#F47E67"}
TAILS = ["α", "β", "γ"]
MARKER_S = 190                                     # marker area (pt^2), black outline
NTERM_MARK = {"FL": "o", "Δ40": "s", "Δ133": "^", "Δ160": "D"}
NTERM_DX = {"FL": -0.27, "Δ40": -0.09, "Δ133": 0.09, "Δ160": 0.27}
# cell line -> (N-terminus, C-terminal domain)
CON = {"1253": ("Δ40", "α"), "1259": ("Δ133", "α"), "1254": ("Δ160", "α"),
       "1260": ("FL", "β"), "1252": ("Δ40", "β"), "1261": ("Δ133", "β"), "1262": ("Δ160", "β"),
       "1256": ("FL", "γ"), "1258": ("Δ40", "γ"), "1263": ("Δ160", "γ")}
# Plain-text labels (no mathtext), so each label stays one editable text object.
STAB_LBL = "HaloTagJF646/eGFP"
LOC_LBL = "log2(N/C)"
STAB_LIM = (0.07, 12)                              # common stability axis for e-g
HL_LIM = (1.5, 110)                                # half-life axis (hr)
HL_TICKS = [2, 5, 10, 20, 50, 100]


def set_style_timecourse():
    apply_illustrator_rc(font=FONT)
    matplotlib.rcParams.update({
        "font.size": 19, "axes.linewidth": 1.8,
        "xtick.major.width": 1.8, "ytick.major.width": 1.8,
        "xtick.major.size": 6, "ytick.major.size": 6,
        "xtick.labelsize": 18, "ytick.labelsize": 18,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def set_style_comparison():
    apply_illustrator_rc(font=FONT)
    matplotlib.rcParams.update({
        "font.size": 15, "axes.labelsize": 16, "axes.titlesize": 16,
        "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.linewidth": 1.8,
        "xtick.major.width": 1.8, "ytick.major.width": 1.8,
        "xtick.major.size": 6, "ytick.major.size": 6,
        "xtick.minor.width": 1.2, "ytick.minor.width": 1.2,
        "axes.spines.top": False, "axes.spines.right": False,
    })


# ── Time-course grid ──────────────────────────────────────────────────────────
def band(ax, h, m, e, color):
    """Mean line with markers and a shaded mean +/- SEM band."""
    ax.fill_between(h, m - e, m + e, color=color, alpha=0.18, lw=0)
    ax.plot(h, m, "-", color=color, marker="o", ms=8, lw=2.2)


def plot_timecourse():
    """figS12_live-cell_timecourse_quantification.pdf"""
    set_style_timecourse()
    d = pd.read_csv(TIMECOURSE)
    d["h"] = d["hours"] + OFFSET
    nrow = len(TC_ORDER)
    fig, axes = plt.subplots(nrow, TC_NCOL, figsize=(5 * TC_NCOL, 3.4 * nrow + 1.2))

    for ri, cl in enumerate(TC_ORDER):
        s = d[d.cell_line == cl].sort_values("h")
        h = s.h.to_numpy()

        # 1. pulse and chase, whole cell
        ax = axes[ri, 0]
        band(ax, h, s.r_pulse_mean.values, s.r_pulse_sem.values, TC_RED)
        band(ax, h, s.r_chase_mean.values, s.r_chase_sem.values, TC_PURPLE)
        ax.set_ylabel(TC_NAME[cl], fontsize=23, rotation=90, labelpad=10)
        ax.set_ylim(bottom=0)

        # 2. ln(JF549/JF646 + 1) and OLS fit over all timepoints
        ax = axes[ri, 1]
        yv, ev = s.ln_ratio_mean.values, s.ln_ratio_sem.values
        ax.fill_between(h, yv - ev, yv + ev, color="0.6", alpha=0.2, lw=0)
        ax.plot(h, yv, "o", color="0.2", ms=8.5)
        lr = stats.linregress(h, yv)
        th = np.log(2) / lr.slope if lr.slope > 0 else np.nan
        xw = np.array([h[0], h[-1]])
        ax.plot(xw, lr.intercept + lr.slope * xw, "-", color=TC_FIT_COLOR, lw=2.4)
        ax.text(0.04, 0.96,
                f"β = {lr.slope:.3f} ± {lr.stderr:.3f} /hr\nt½ = {th:.1f} hr\nR² = {lr.rvalue**2:.2f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=18, linespacing=1.3)
        lo, hi = min((yv - ev).min(), 0), (yv + ev).max()   # headroom so the text clears the data
        ax.set_ylim(lo - 0.04 * (hi - lo), hi + 0.6 * (hi - lo))

        for c in range(TC_NCOL):
            axes[ri, c].set_xticks([0, 4, 8, 12])
            if ri == nrow - 1:
                axes[ri, c].set_xlabel("Hours since chase", fontsize=21)

    for c in range(TC_NCOL):
        axes[0, c].set_title(TC_COLHEAD[c], fontsize=21, pad=14)
    handles = [Line2D([0], [0], color=TC_RED, marker="o", ms=10, lw=2.6, label="HaloTagJF646/eGFP (degradation)"),
               Line2D([0], [0], color=TC_PURPLE, marker="o", ms=10, lw=2.6, label="HaloTagJF549/eGFP (synthesis)")]
    fig.tight_layout(rect=[0, 0, 1, 0.965], h_pad=1.6, w_pad=0.3)   # top strip holds the 2-line legend
    # column gaps = 1.5x the tight_layout gap
    p0, p1 = axes[0, 0].get_position(), axes[0, 1].get_position()
    g, W = p1.x0 - p0.x1, axes[0, TC_NCOL - 1].get_position().x1 - p0.x0
    g2 = 1.5 * g
    fig.subplots_adjust(wspace=g2 / ((W - (TC_NCOL - 1) * g2) / TC_NCOL))
    fig.legend(handles=handles, loc="upper center", ncol=1, frameon=False, fontsize=22,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=2.5)

    savefig_illustrator(fig, OUT_DIR / "figS12_live-cell_timecourse_quantification", formats=("pdf",))
    plt.close(fig)


# ── Live-cell vs OPS vs FACS comparison ───────────────────────────────────────
def load():
    """One row per isoform with the live-cell, OPS and FACS values."""
    pts = pd.read_csv(TIMECOURSE)
    pts["cell_line"] = pts.cell_line.astype(str)
    pts["h"] = pts.hours + OFFSET
    beta = {cl: stats.linregress(g.sort_values("h").h, g.sort_values("h").ln_ratio_mean).slope
            for cl, g in pts.groupby("cell_line")}
    t0 = pts[pts.timepoint == "t0"].set_index("cell_line")

    iso = pd.read_csv(ISOFORMS)
    iso["cell_line"] = iso.TFORF.str.extract(r"(\d+)", expand=False)
    iso = iso.set_index("cell_line")
    rows = []
    for cl, (nt, tail) in CON.items():
        rows.append(dict(cell_line=cl, nterm=nt, ctail=tail, n_cells=int(t0.loc[cl, "n_cells"]),
                         stab=t0.loc[cl, "r_pulse_median"], nc=t0.loc[cl, "nc_JF646_median"],
                         beta=beta[cl], hl=np.log(2) / beta[cl],
                         ops_loc=np.log2(iso.loc[cl, "nuc_cyto_ratio"]),
                         ops_ok=iso.loc[cl, "cell_count"] >= OPS_QC_MIN, psi=iso.loc[cl, "PSI"]))
    return pd.DataFrame(rows)


def pfmt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def markers(ax, c, x, y):
    for xi, yi, nt, tail in zip(x, y, c.nterm, c.ctail):
        ax.scatter(xi, yi, s=MARKER_S, marker=NTERM_MARK[nt], color=TAIL_COL[tail], edgecolor="k",
                   lw=1.2, zorder=4)


def grouped(ax, c, col, ylabel, log, title, drange, yticks, ylabels):
    """Isoform markers by C-terminal domain; ANOVA + Tukey HSD on isoform values.
    drange = (bottom, top) of the data region in raw units; significance brackets
    are drawn above it. log: values plotted as log10, with minor ticks."""
    tf = np.log10 if log else (lambda v: np.asarray(v, float))
    vals = {t: tf(c.loc[c.ctail == t, col].to_numpy()) for t in TAILS}
    for i, t in enumerate(TAILS):
        ax.hlines(vals[t].mean(), i - 0.36, i + 0.36, color="k", lw=2.8, zorder=3)
    x = np.array([TAILS.index(t) + NTERM_DX[n] for t, n in zip(c.ctail, c.nterm)])
    markers(ax, c, x, tf(c[col].to_numpy()))

    _, p_anova = stats.f_oneway(*[vals[t] for t in TAILS])
    pw = stats.tukey_hsd(*[vals[t] for t in TAILS]).pvalue
    bottom, top = (float(v) for v in tf(np.array(drange, float)))
    span = top - bottom
    lvl = top + 0.03 * span
    for (i, j) in [(0, 1), (1, 2), (0, 2)]:
        ax.plot([i, i, j, j], [lvl, lvl + 0.025 * span, lvl + 0.025 * span, lvl], color="k", lw=1.6)
        ns = pw[i, j] >= 0.05
        ax.text((i + j) / 2, lvl + (0.035 if ns else 0.0) * span, stars(pw[i, j]), ha="center",
                va="bottom", fontsize=13 if ns else 18)
        lvl += 0.13 * span
    lvl += 0.02 * span
    lvl = max(lvl, float(tf(np.array([yticks[-1]], float))[0]))   # axis ends on the last tick
    ax.set_ylim(bottom, lvl)
    ax.set_yticks(tf(np.array(yticks, float)))
    ax.set_yticklabels(ylabels)
    if log:
        minor = [np.log10(m * 10.0 ** d) for d in range(int(np.floor(bottom)) - 1, int(np.ceil(lvl)) + 1)
                 for m in range(2, 10)]
        ax.set_yticks([m for m in minor if bottom <= m <= lvl], minor=True)
    ax.set_xticks(range(3))
    ax.set_xticklabels(TAILS, fontsize=17)
    ax.set_xlabel("C-terminal domain")
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="center", pad=10)
    ax.set_box_aspect(1)
    return p_anova, pw


def corr(ax, c, xcol, ycol, xlabel, ylabel, logx, logy, title, keep=None, xlim=None, ylim=None):
    """Isoform scatter with Spearman rho and a dashed OLS line (display only)."""
    keep = np.ones(len(c), bool) if keep is None else np.asarray(keep, bool)
    s = c[keep]
    markers(ax, s, s[xcol], s[ycol])
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    lx = np.log10(s[xcol]) if logx else s[xcol]
    ly = np.log10(s[ycol]) if logy else s[ycol]
    a, b = np.polyfit(lx, ly, 1)
    xr = np.linspace(lx.min(), lx.max(), 50)
    ax.plot(10 ** xr if logx else xr, 10 ** (a * xr + b) if logy else a * xr + b,
            ls="--", color="0.45", lw=1.8, zorder=2)
    rho, p = stats.spearmanr(s[xcol], s[ycol])
    ax.text(0.04, 0.97, f"ρ = {rho:+.2f}\n{pfmt(p)}\nn = {len(s)}",
            transform=ax.transAxes, va="top", ha="left", fontsize=13)
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="center", pad=10)
    ax.set_box_aspect(1)
    return rho, p


def plot_comparison():
    """figS12_comparison_live-cell_OPS_FACS.pdf"""
    set_style_comparison()
    c = load()
    fig = plt.figure(figsize=(14.7, 8.4))
    gs = fig.add_gridspec(2, 4, wspace=0.40, hspace=0.5, left=0.05, right=0.99, bottom=0.08, top=0.94)
    ax = {k: fig.add_subplot(gs[i // 4, i % 4]) for i, k in enumerate("abcdefgh")}

    res = {}
    res["a"] = grouped(ax["a"], c, "nc", f"Live-cell {LOC_LBL}", False, "Live-cell localization",
                       drange=(0, 7), yticks=[0, 2, 4, 6, 8, 10], ylabels=["0", "2", "4", "6", "8", "10"])
    res["b"] = corr(ax["b"], c, "nc", "ops_loc", f"Live-cell {LOC_LBL}", f"OPS {LOC_LBL}", False, False,
                    "OPS vs live-cell localization", keep=c.ops_ok, xlim=(0, 6.5), ylim=(0, 6.5))
    ax["b"].set_xticks([0, 2, 4, 6])
    ax["b"].set_yticks([0, 2, 4, 6])
    res["c"] = grouped(ax["c"], c, "stab", f"Live-cell stability\n({STAB_LBL})", True,
                       "Live-cell relative stability", drange=(0.05, 12),
                       yticks=[0.1, 1, 10, 100], ylabels=["0.1", "1", "10", "100"])
    res["d"] = grouped(ax["d"], c, "hl", "Live-cell half-life ln2/β (hr)", True, "Live-cell half-life",
                       drange=(1, 120), yticks=[1, 10, 100, 1000], ylabels=["1", "10", "100", "1000"])
    res["e"] = corr(ax["e"], c, "stab", "hl", f"Live-cell stability\n({STAB_LBL})",
                    "Live-cell half-life t1/2 (hr)", True, True,
                    "Live-cell half-life vs relative stability", xlim=STAB_LIM, ylim=HL_LIM)
    ax["e"].set_yticks(HL_TICKS)
    ax["e"].set_yticklabels([f"{t:g}" for t in HL_TICKS])
    ax["e"].yaxis.set_minor_formatter(NullFormatter())
    res["f"] = corr(ax["f"], c, "stab", "psi", f"Live-cell stability\n({STAB_LBL})", "FACS stability (PSI)",
                    True, False, "FACS vs live-cell stability", xlim=STAB_LIM)
    res["g"] = corr(ax["g"], c, "nc", "stab", f"Live-cell {LOC_LBL}", f"Live-cell stability\n({STAB_LBL})",
                    False, True, "Live-cell relative stability vs localization", ylim=STAB_LIM)
    # decade ticks on the log stability axes as plain numbers (no mathtext)
    for k, axis in (("e", "x"), ("f", "x"), ("g", "y")):
        a = ax[k].xaxis if axis == "x" else ax[k].yaxis
        a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))

    lg = ax["h"]
    lg.axis("off")
    h1 = [Patch(facecolor=TAIL_COL[t], edgecolor="k", linewidth=1.2, label=t) for t in TAILS]
    h2 = [Line2D([0], [0], marker=m, ls="", mfc="white", mec="k", mew=1.4, ms=14,
                 label="full length" if n == "FL" else n) for n, m in NTERM_MARK.items()]
    l1 = lg.legend(handles=h1, title="C-terminal domain", loc="upper left", frameon=False,
                   fontsize=15, title_fontsize=15, bbox_to_anchor=(0.0, 1.0))
    l1._legend_box.align = "left"
    lg.add_artist(l1)
    l2 = lg.legend(handles=h2, title="N-terminus", loc="upper left", frameon=False,
                   fontsize=15, title_fontsize=15, bbox_to_anchor=(0.0, 0.55))
    l2._legend_box.align = "left"

    savefig_illustrator(fig, OUT_DIR / "figS12_comparison_live-cell_OPS_FACS", formats=("pdf",))
    plt.close(fig)

    for k in "acd":
        p, tk = res[k]
        print(f"{k}: ANOVA p = {p:.4f} | Tukey α-β {tk[0, 1]:.4f}  β-γ {tk[1, 2]:.4f}  α-γ {tk[0, 2]:.4f}")
    for k in "befg":
        print(f"{k}: Spearman rho = {res[k][0]:+.3f}  p = {res[k][1]:.4f}")


def main():
    # separate rc contexts, so neither figure inherits the other's style
    with matplotlib.rc_context():
        plot_timecourse()
    with matplotlib.rc_context():
        plot_comparison()


if __name__ == "__main__":
    main()
