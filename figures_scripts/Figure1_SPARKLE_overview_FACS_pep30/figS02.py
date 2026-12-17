#!/usr/bin/env python3
"""
Figure S2 -- pep30 peptide-library stability: replicate and readout agreement (A-D) and
the conventional steady-state versions of the Figure 1 E-G panels (E-G).

Generates seven Illustrator-editable PDFs:

  figS02_pep30_pulse-chase_replicates.pdf            (A) pulse-chase rep 1 vs rep 2
  figS02_pep30_steady_state_replicates.pdf           (B) steady state rep 1 vs rep 2
  figS02_pep30_pulse-chase_vs_steady_state.pdf       (C) pulse-chase vs steady state
  figS02_pep30_Kesner_vs_steady_state.pdf            (D) Kesner et al. vs steady state
  figS02_pep30_hydrophobicity_vs_stability.pdf       (E) as Figure 1 E, steady state
  figS02_pep30_stability_by_length.pdf               (F) as Figure 1 F, steady state
  figS02_pep30_position_aa_tstat.pdf                 (G) as Figure 1 G, steady state

A-D: log2 relative stability per peptide, log-count hexbin density, Pearson r.
Replicate panels use log2 of the per-replicate high/low ratios; C and D use the
replicate-averaged log2 ratios. Kesner et al. = og_log2_ratio_external.
E-G use the drawing functions of fig01.py.

Input   (../../data/):
  FACS_pep30/TableS2_Peptide_library_FACS.xlsx   sheet 'S1_library_readouts'
Output  (../../figures_output/Figure_S02/)

Run from anywhere:
  python figS02.py
Requires: numpy, pandas, scipy, matplotlib, openpyxl, peptides.
"""
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42          # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))                      # fig01.py (shared loader and panels)
from fig01 import ROOT, load_table, plain_log_ticks, save_readout_panels, set_style  # noqa: E402
from pubfig_style import savefig_illustrator       # noqa: E402  (path set by fig01)

OUT_DIR = ROOT / "figures_output" / "Figure_S02"

DENSITY_CMAP = "Blues"
LIM = (-9, 9)          # shared symmetric axis range for steady state / pulse-chase
F_YLIM = (-11, 14)     # y-axis range for the Kesner et al. panel

SS = "Relative stability (steady state)"
T6 = "Relative stability (pulse-chase)"
OG = "Relative stability (Kesner et al.)"


def ss_rep(n):
    return f"Relative stability (steady state rep {n})"


def t6_rep(n):
    return f"Relative stability (pulse-chase rep {n})"


def finite_xy(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    return x[keep], y[keep]


def correlation_panel(ax, x, y, xlabel, ylabel, title, mode):
    """mode 'equal': square on the shared LIM scale; 'squareF': y on the wider F_YLIM."""
    xf, yf = finite_xy(x, y)
    rp, rs = pearsonr(xf, yf)[0], spearmanr(xf, yf)[0]
    ylim = LIM if mode == "equal" else F_YLIM
    hb = ax.hexbin(xf, yf, gridsize=45, cmap=DENSITY_CMAP, mincnt=1, norm=LogNorm(vmin=1),
                   linewidths=0, extent=(LIM[0], LIM[1], ylim[0], ylim[1]))
    hb.set_rasterized(True)
    ax.set_xlim(*LIM); ax.set_ylim(*ylim)
    if mode == "equal":
        ax.set_aspect("equal", "box")
        ax.set_yticks([-5, 0, 5])
    else:
        ax.set_box_aspect(1)
        ax.set_yticks([-10, -5, 0, 5, 10])
    ax.set_xticks([-5, 0, 5])
    ax.set_xlabel(xlabel, fontsize=9, labelpad=4)
    ax.set_ylabel(ylabel, fontsize=9, labelpad=4)
    ax.tick_params(labelsize=8)
    ax.set_title("\n".join(textwrap.wrap(title, width=38)), fontsize=9.5, pad=8)
    ax.text(0.05, 0.96, f"Pearson r = {rp:.2f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=9, color="#111")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return hb, rp, rs, len(xf)


def main():
    set_style()
    m = load_table()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lg = lambda c: np.log2(m[c])

    specs = [  # (panel, file stem, x, y, x label, y label, title, mode)
        ("A", "pulse-chase_replicates", lg("t6_R1_ratio"), lg("t6_R2_ratio"),
         t6_rep(1), t6_rep(2), "SPARKLE pulse-chase", "equal"),
        ("B", "steady_state_replicates", lg("ss_R1_ratio"), lg("ss_R2_ratio"),
         ss_rep(1), ss_rep(2), "Conventional steady state", "equal"),
        ("C", "pulse-chase_vs_steady_state", m["ss_log2_ratio"], m["t6_log2_ratio"], SS, T6,
         "SPARKLE pulse-chase vs conventional steady state", "equal"),
        ("D", "Kesner_vs_steady_state", m["ss_log2_ratio"], m["og_log2_ratio_external"], SS, OG,
         "Kesner et al. vs conventional steady state", "squareF"),
    ]
    for panel, stem, x, y, xl, yl, title, mode in specs:
        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        hb, rp, rs, n = correlation_panel(ax, x, y, xl, yl, title, mode)
        cb = fig.colorbar(hb, ax=ax, fraction=0.035, pad=0.04, shrink=0.65)
        plain_log_ticks(cb)
        cb.set_label("Peptide density", fontsize=8); cb.ax.tick_params(labelsize=7)
        cb.outline.set_visible(False)
        fig.tight_layout()
        savefig_illustrator(fig, OUT_DIR / f"figS02_pep30_{stem}", formats=("pdf",))
        plt.close(fig)
        print(f"{panel}: Pearson r = {rp:.4f}, Spearman rho = {rs:.4f}, n = {n}")

    save_readout_panels(m, "ss", OUT_DIR, "figS02")


if __name__ == "__main__":
    main()
