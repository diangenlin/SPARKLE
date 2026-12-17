#!/usr/bin/env python3
"""
Figure 1 E-G -- pep30 peptide-library stability, SPARKLE pulse-chase FACS readout.

Generates three Illustrator-editable PDFs:

  fig01_pep30_hydrophobicity_vs_stability.pdf   (E) average Miyazawa hydrophobicity vs
                                                    relative stability, 30-aa peptides
                                                    (log-count hexbin, Pearson r)
  fig01_pep30_stability_by_length.pdf           (F) relative stability across peptide
                                                    lengths (violin)
  fig01_pep30_position_aa_tstat.pdf             (G) position x amino-acid association with
                                                    stability over the last 30 residues:
                                                    two-sided Student t (peptides with vs
                                                    without that residue at that position),
                                                    capped at +/-5; left strip = per-residue
                                                    hydrophobicity

The same three panels for the conventional steady-state readout are Figure S2 E-G (figS02.py,
which imports the drawing functions from this file).

Input   (../../data/):
  FACS_pep30/TableS2_Peptide_library_FACS.xlsx   sheet 'S1_library_readouts'
Output  (../../figures_output/Figure_1/)

Run from anywhere:
  python fig01.py
Requires: numpy, pandas, scipy, matplotlib, openpyxl, peptides.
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
import peptides
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter, NullFormatter
from scipy.stats import pearsonr, ttest_ind

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure1_SPARKLE_overview_FACS_pep30/
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
DATA = ROOT / "data"
TABLE = DATA / "FACS_pep30" / "TableS2_Peptide_library_FACS.xlsx"
SHEET = "S1_library_readouts"

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"

# ── Constants ─────────────────────────────────────────────────────────────────
HYDRO_AA_ORDER = list("FMILCWVYAHTGRSPQNEDK")      # amino acids by Miyazawa hydrophobicity, descending
CL_BLUE = "#2e86ab"
DENS = "Blues"                                     # density colour map
HCMAP = "Purples"                                  # hydrophobicity strip colour map
TL = 30                                            # peptide tail length (C-terminal residues)
CAP = 5.0                                          # t-statistic cap for the heat map

# (tag, log2 relative-stability column, averaged-ratio column, title, y-axis label)
READOUTS = {
    "ss": ("ss_log2_ratio", "ss_averaged_ratio",
           "Conventional steady state", "Relative stability (steady state)"),
    "t6": ("t6_log2_ratio", "t6_averaged_ratio",
           "SPARKLE pulse-chase", "Relative stability (pulse-chase)"),
}


def set_style():
    apply_illustrator_rc(font=FONT)
    matplotlib.rcParams.update({"font.size": 11, "axes.linewidth": 0.8})


def load_table():
    return pd.read_excel(TABLE, sheet_name=SHEET)


def inch_axes(fig, x, y, w, h):
    """Add axes at (x, y, w, h) given in inches from the figure's lower-left corner."""
    FW, FH = fig.get_size_inches()
    return fig.add_axes([x / FW, y / FH, w / FW, h / FH])


def style_classic(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plain_log_ticks(cb):
    """Label a log-scale colorbar 1, 10, 100, ... as plain text. The default 10^n
    labels are mathtext, which Illustrator splits into one text object per glyph."""
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    cb.ax.yaxis.set_minor_formatter(NullFormatter())


def fig_colorbar(cax, mappable, label):
    cb = cax.figure.colorbar(mappable, cax=cax)
    if isinstance(mappable.norm, LogNorm):
        plain_log_ticks(cb)
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    return cb


def miyazawa(seq):
    return peptides.Peptide(str(seq)).hydrophobicity(scale="Miyazawa")


# ── Panel E: average hydrophobicity vs peptide stability (hexbin density) ─────
def draw_hydro(m, ax, cax, col, title, ylab):
    sub = m[(m["tail_length"] == TL) & m["peptide_sequence"].notna()].copy()
    sub["h"] = sub["peptide_sequence"].map(miyazawa)
    d = sub[sub[col].notna() & sub["h"].notna()]
    x, y = d["h"].to_numpy(), d[col].to_numpy()
    r = pearsonr(x, y)[0]
    hb = ax.hexbin(x, y, gridsize=34, cmap=DENS, mincnt=1,
                   norm=LogNorm(vmin=1), linewidths=0)
    hb.set_rasterized(True)
    ax.set_box_aspect(1)
    ax.set_xlabel("Average hydrophobicity")
    ax.set_ylabel(ylab)
    ax.set_title(title, pad=7)
    ax.text(0.95, 0.96, f"Pearson r = {r:.2f}\n{len(d):,} peptides",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.75))
    fig_colorbar(cax, hb, "Peptide density")
    style_classic(ax)
    return r, len(d)


# ── Panel F: stability across peptide lengths (violin) ────────────────────────
def draw_violin(m, ax, col, title, ylab):
    sub = m[m["tail_length"].notna()][["tail_length", col]].copy()
    sub = sub[np.isfinite(sub[col])]
    keys = sorted(sub["tail_length"].unique(), key=lambda v: float(v))
    data = [sub.loc[sub["tail_length"] == k, col].values for k in keys]
    keys = [k for k, dd in zip(keys, data) if len(dd) > 0]
    data = [dd for dd in data if len(dd) > 0]
    pos = range(1, len(keys) + 1)
    vp = ax.violinplot(data, positions=pos, showextrema=False)
    for body in vp["bodies"]:
        body.set_facecolor(CL_BLUE); body.set_edgecolor(CL_BLUE); body.set_alpha(0.5)
    ax.set_xticks(list(pos))
    # label only even lengths so the axis is not crowded
    ax.set_xticklabels([str(int(k)) if (float(k) == int(k) and int(k) % 2 == 0) else ""
                        for k in keys])
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("Peptide length (aa)")
    ax.set_ylabel(ylab)
    ax.set_ylim(-8, 8)
    ax.set_title(title)
    style_classic(ax)
    return len(keys), int(sum(len(dd) for dd in data))


# ── Panel G: position x amino-acid t-statistic heat map ───────────────────────
def position_aa_tstat(m, ratio_col, cap=CAP):
    """Rows = HYDRO_AA_ORDER, columns = positions -30..-1 from the C-terminus."""
    sub = m[m["tail_length"] >= TL].copy()
    sub = sub[sub["peptide_sequence"].notna()]
    sub["last"] = sub["peptide_sequence"].str[-TL:]
    sub["stab"] = np.log2(sub[ratio_col].astype(float))
    sub = sub[np.isfinite(sub["stab"])]
    vals = sub["stab"].values
    positions = list(range(-TL, 0))
    aa_set = set(HYDRO_AA_ORDER)
    mat = np.full((len(HYDRO_AA_ORDER), len(positions)), np.nan)
    for j, p in enumerate(positions):
        col_aa = sub["last"].map(lambda s: s[p] if len(s) >= -p else None).values
        valid = np.array([a in aa_set for a in col_aa])
        for i, aa in enumerate(HYDRO_AA_ORDER):
            present = vals[col_aa == aa]
            absent = vals[valid & (col_aa != aa)]
            if present.size >= 2 and absent.size >= 2:
                t, _ = ttest_ind(present, absent, equal_var=True)
                mat[i, j] = np.clip(t, -cap, cap)
    return mat, positions


def heatmap_axes(fig, left_in, bottom_in, cell=0.16, strip_w=0.18, gap=0.12,
                 cbar_w=0.11, cbar_hfrac=0.6, hcbar_w=0.7, hcbar_drop=0.45):
    """Heat-map axes with square cells (30 positions x 20 amino acids)."""
    hw, hh = 30 * cell, 20 * cell
    axh = inch_axes(fig, left_in, bottom_in, strip_w, hh)
    axm = inch_axes(fig, left_in + strip_w + gap, bottom_in, hw, hh)
    cbh = hh * cbar_hfrac
    cax = inch_axes(fig, left_in + strip_w + gap + hw + 0.18, bottom_in + (hh - cbh) / 2, cbar_w, cbh)
    chx = inch_axes(fig, left_in, bottom_in - hcbar_drop, hcbar_w, 0.12)
    return axh, axm, cax, chx


def draw_heatmap(m, axh, axm, cax, chx, ratio_col, title):
    mat, positions = position_aa_tstat(m, ratio_col)
    hvals = np.array([miyazawa(aa) for aa in HYDRO_AA_ORDER]).reshape(-1, 1)
    hm = axh.imshow(hvals, cmap=HCMAP, aspect="auto")
    axh.set_xticks([])
    axh.set_yticks(range(len(HYDRO_AA_ORDER)))
    axh.set_yticklabels(HYDRO_AA_ORDER, fontsize=9)
    axh.tick_params(length=0)
    for s in axh.spines.values():
        s.set_visible(False)

    im = axm.imshow(mat, cmap="RdBu_r", aspect="auto", vmin=-CAP, vmax=CAP)
    axm.set_yticks([])
    xt = [i for i, p in enumerate(positions) if p % 5 == 0]
    axm.set_xticks(xt); axm.set_xticklabels([positions[i] for i in xt])
    axm.set_xlabel("Position from C-terminus")
    axm.set_title(title)

    fig_colorbar(cax, im, "t-statistic")
    cbh = chx.figure.colorbar(hm, cax=chx, orientation="horizontal")
    cbh.set_label("Hydrophobicity", fontsize=8); cbh.ax.tick_params(labelsize=7)
    cbh.outline.set_visible(False)
    return mat


# ── One PDF per panel (shared by fig01.py and figS02.py) ──────────────────────
def save_readout_panels(m, tag, out_dir, prefix):
    """Draw panels hydrophobicity / length / position heat map for one readout."""
    col, ratio_col, title, ylab = READOUTS[tag]
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(5.2, 4.6))
    ax = inch_axes(fig, 0.9, 0.7, 3.78, 3.525)
    cax = inch_axes(fig, 0.9 + 3.99, 0.7 + 0.675, 0.154, 2.175)
    r, n = draw_hydro(m, ax, cax, col, title, ylab)
    savefig_illustrator(fig, out_dir / f"{prefix}_pep30_hydrophobicity_vs_stability", formats=("pdf",))
    plt.close(fig)

    fig = plt.figure(figsize=(6.9, 4.0))
    ax = inch_axes(fig, 0.9, 0.7, 5.81, 3.075)
    n_len, n_pep = draw_violin(m, ax, col, title, ylab)
    savefig_illustrator(fig, out_dir / f"{prefix}_pep30_stability_by_length", formats=("pdf",))
    plt.close(fig)

    fig = plt.figure(figsize=(6.4, 4.9))
    axh, axm, cax, chx = heatmap_axes(fig, left_in=0.5, bottom_in=1.05)
    mat = draw_heatmap(m, axh, axm, cax, chx, ratio_col, title)
    savefig_illustrator(fig, out_dir / f"{prefix}_pep30_position_aa_tstat", formats=("pdf",))
    plt.close(fig)

    print(f"{tag}: hydrophobicity Pearson r = {r:.4f} (n = {n}); "
          f"{n_len} lengths, {n_pep} peptides in violin; heat map {mat.shape}, "
          f"{np.isfinite(mat).sum()} cells")
    return r, n, mat


def main():
    set_style()
    m = load_table()
    save_readout_panels(m, "t6", ROOT / "figures_output" / "Figure_1", "fig01")


if __name__ == "__main__":
    main()
