#!/usr/bin/env python3
"""
Figure S11 -- degradation dynamics of NF-Y / MEIS2 isoforms, with two reference proteins measured by
an independent method.

Generates six Illustrator-editable PDFs:

  figS11_aha_pulse-chase_references.pdf       (A) AHA nascent-chain pulse-chase (Zavodszky et al. 2021),
                                                  % of protein signal over time for PSMB4 (NED) and
                                                  ZNF593 (ED); gene / protein level, not isoform-resolved
  figS11_halotag_pulse-chase_references.pdf   (B) our HaloTag pulse-chase for the cloned isoforms
                                                  PSMB4-1 and ZNF593-2: PSI(t) - PSI(t0), mean of R1 and R2
  figS11_bin_fraction_references.pdf          (C) sort-bin fractions over the chase, PSMB4-1 / ZNF593-2
  figS11_bin_fraction_MEIS2.pdf               (D) sort-bin fractions over the chase, MEIS2-1 ... MEIS2-5
  figS11_bin_fraction_NFYC.pdf                (E) sort-bin fractions over the chase, NFYC-1 ... NFYC-6
  figS11_partner_expression_K562.pdf          (F) endogenous K562 expression (TPM) of the dimerisation
                                                  partners of NFYC (NF-Y) and MEIS2 (MEIS-PBX); NFYB and
                                                  PBX2 bold, replicate values as dots

Sort-bin fraction (C-E): CPM_b = count_b / (column total over the 2,955-ORF library) x 1e6 for each
bin b of a sample; fraction = CPM_b / sum over the 4 bins; mean of the two replicates.
NED / ED = non-exponentially / exponentially degraded (McShane et al., Cell 2016). Table S1 has no
NED / ED column; the class of each reference protein is computed from its average AHA profile in A as
delta = ln p(2 h) - [ln p(0 h) + 0.25 (ln p(8 h) - ln p(0 h))], the deviation of the 2 h point from the
0-8 h exponential line; delta < -0.10 = NED, otherwise ED (PSMB4 -0.65, ZNF593 +0.01).

Input   (../../data/FACS_TF_isoforms/):
  TF_isoform_FACS_bin_counts.csv                sorted bin counts t0-t12 (C-E)
  TF_isoform_PSI_kinetics.csv                   PSI per chase time and replicate (B)
  external/science.abc6500_Table_S1.xlsx        Zavodszky et al. Science 2021, Table S1 (A)
  external/k562_partner_expression_encode.csv   ENCODE K562 RNA-seq (ENCSR792OIJ), TPM per replicate (F)
Output  (../../figures_output/Figure_S11/)

Run from anywhere:
  python figS11.py
Requires: numpy, pandas, matplotlib, openpyxl.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42          # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure3_SPARKLE_FACS_TF_isoforms/
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
FACS = ROOT / "data" / "FACS_TF_isoforms"
EXT = FACS / "external"
OUT_DIR = ROOT / "figures_output" / "Figure_S11"

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"

# ── Constants ─────────────────────────────────────────────────────────────────
NED, ED = "#D8443C", "#1F6E9C"
TPS = ["t0", "t2", "t4", "t6", "t8", "t12"]
TP_H = [0, 2, 4, 6, 8, 12]
REPS = ["R1", "R2"]
CMAP = cm.viridis
REFS = [("PSMB4", "PSMB4_TFORF3171", "PSMB4-1", NED), ("ZNF593", "ZNF593_TFORF0226", "ZNF593-2", ED)]


def set_style():
    apply_illustrator_rc(font=FONT)
    matplotlib.rcParams.update({"font.size": 6, "axes.linewidth": 0.5, "lines.linewidth": 1.0,
                                "xtick.major.width": 0.5, "ytick.major.width": 0.5})


# ── Sort-bin fractions (C-E) ──────────────────────────────────────────────────
_B = pd.read_csv(FACS / "TF_isoform_FACS_bin_counts.csv")
_B["Ref_ID"] = _B.Ref_ID.astype(str).str.strip()
_TOT = {c: _B[c].sum() for c in (f"{t}_{r}_bin{b}" for t in TPS for r in REPS for b in (1, 2, 3, 4))}


def _frac(rid, t, r):
    row = _B[_B.Ref_ID == rid]
    if not len(row):
        return np.array([np.nan] * 4)
    cpm = np.array([row[f"{t}_{r}_bin{b}"].iloc[0] / _TOT[f"{t}_{r}_bin{b}"] * 1e6 for b in (1, 2, 3, 4)])
    s = np.nansum(cpm)
    return cpm / s if s > 0 else cpm * np.nan


def profile(rid, t):
    return np.nanmean([_frac(rid, t, "R1"), _frac(rid, t, "R2")], axis=0)


def save(fig, stem):
    savefig_illustrator(fig, OUT_DIR / f"figS11_{stem}", formats=("pdf",))
    plt.close(fig)


def draw_grid(iso, panel, stem, ncol=3, panel_w=2.5, panel_h=2.2):
    iso = [(rid, lab) for rid, lab in iso if rid in set(_B.Ref_ID)]
    n = len(iso); nr = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nr, ncol, figsize=(panel_w * ncol, panel_h * nr), squeeze=False)
    for k, (rid, lab) in enumerate(iso):
        ax = axes[k // ncol][k % ncol]
        for ti, t in enumerate(TPS):
            ax.plot([1, 2, 3, 4], profile(rid, t), "-o", ms=2.8, lw=1.0,
                    color=CMAP(ti / (len(TPS) - 1)), label=f"{TP_H[ti]} h")
        ax.set_title(lab, fontsize=6, fontweight="bold", loc="left")
        ax.set_xticks([1, 2, 3, 4]); ax.set_ylim(0, None)
        ax.set_xlabel("Sort bin", fontsize=6)
        if k % ncol == 0:
            ax.set_ylabel("bin fraction (Σ = 1)", fontsize=6)
        ax.tick_params(labelsize=6, width=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if k == 0:
            ax.legend(fontsize=6, loc="upper left", frameon=False, title="chase", title_fontsize=6, ncol=2,
                      handlelength=1.2, columnspacing=0.8, handletextpad=0.4, labelspacing=0.3)
    for k in range(n, nr * ncol):
        axes[k // ncol][k % ncol].axis("off")
    fig.tight_layout()
    save(fig, stem)
    print(f"{panel}: {', '.join(l for _, l in iso)}")


# ── A: AHA pulse-chase (Zavodszky et al. 2021), gene level ───────────────────
def panel_A():
    aha_t = [0, 1, 2, 4, 8]
    d = pd.read_excel(EXT / "science.abc6500_Table_S1.xlsx", sheet_name="All proteins", header=[0, 1])
    g = d[("Protein and gene IDs and names", "Gene names")].astype(str).str.upper().str.split(";").str[0]
    cols = [("Heat map data, average", f"proportion {t}hr Avg") for t in aha_t]
    for gene, rid, lab, col in REFS:
        p = dict(zip(aha_t, d.loc[g[g == gene].index[0], cols].astype(float).values))
        delta = np.log(p[2]) - (np.log(p[0]) + 0.25 * (np.log(p[8]) - np.log(p[0])))
        cls = "NED" if delta < -0.10 else "ED"
        assert (col == NED) == (cls == "NED"), (gene, delta)
        print(f"A {gene} delta = {delta:+.2f} -> {cls}")
    fig, ax = plt.subplots(figsize=(3.1, 2.6))
    for gene, rid, lab, col in REFS:
        v = d.loc[g[g == gene].index[0], cols].astype(float).values
        ax.plot(aha_t, v, "-o", ms=3, lw=1.0, color=col, label=gene)
        print(f"A {gene} AHA % at {aha_t} h: {np.round(v, 2).tolist()}")
    ax.set_xlabel("time after synthesis (h)", fontsize=6); ax.set_ylabel("% of protein signal", fontsize=6)
    ax.set_title("AHA nascent pulse-chase", fontsize=6, loc="left"); ax.set_xticks(aha_t)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=6, frameon=False, loc="best"); ax.tick_params(labelsize=6, width=0.5)
    fig.tight_layout()
    save(fig, "aha_pulse-chase_references")


# ── B: our HaloTag pulse-chase, isoform level ────────────────────────────────
def panel_B():
    halo_h = [0, 2, 4, 6, 8, 12]
    psi = pd.read_csv(FACS / "TF_isoform_PSI_kinetics.csv")
    psi["Ref_ID"] = psi.Ref_ID.astype(str).str.strip()
    fig, ax = plt.subplots(figsize=(3.1, 2.6))
    ax.axhline(0, color="0.6", lw=0.5, ls="--", zorder=0)
    for gene, rid, lab, col in REFS:
        r = psi[psi.Ref_ID == rid].iloc[0]
        tr = np.array([np.nanmean([r[f"{t}_R1"], r[f"{t}_R2"]]) for t in TPS])
        ax.plot(halo_h, tr - tr[0], "-o", ms=3, lw=1.0, color=col, label=lab)
        print(f"B {lab} PSI(t) - PSI(t0): {np.round(tr - tr[0], 3).tolist()}")
    ax.set_xlabel("chase time (h)", fontsize=6); ax.set_ylabel("ΔPSI (t − t0)", fontsize=6)
    ax.set_title("HaloTag pulse-chase", fontsize=6, loc="left"); ax.set_xticks(halo_h)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=6, frameon=False, loc="best"); ax.tick_params(labelsize=6, width=0.5)
    fig.tight_layout()
    save(fig, "halotag_pulse-chase_references")


# ── F: endogenous K562 partner expression (ENCODE) ───────────────────────────
def panel_F():
    blue, teal = "#1F6E9C", "#2B9B81"; gcol = {"NF-Y": blue, "MEIS-PBX": teal}
    d = pd.read_csv(EXT / "k562_partner_expression_encode.csv")
    rows = []
    for grp in ["NF-Y", "MEIS-PBX"]:
        sub = d[d.group == grp]
        partner = sub[sub.role == "partner"]
        alts = sub[sub.role == "partner_alt"].sort_values("k562_tpm_mean", ascending=False)
        for _, r in pd.concat([partner, alts]).iterrows():
            rows.append((grp, r))
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    yl = []
    for i, (grp, r) in enumerate(rows):
        base = gcol[grp]; alpha = 1.0 if r.role == "partner" else 0.42
        ax.barh(i, r.k562_tpm_mean, color=base, alpha=alpha, edgecolor="white", height=0.72, zorder=2, lw=0.5)
        ax.scatter([r.k562_tpm_rep1, r.k562_tpm_rep2], [i, i], s=7, color="#33383d", zorder=4, alpha=0.8)
        ax.text(max(r.k562_tpm_rep1, r.k562_tpm_rep2, r.k562_tpm_mean) + 1.4, i, f"{r.k562_tpm_mean:.1f}",
                va="center", fontsize=6, color="#2b2723", fontweight="bold" if r.role == "partner" else "normal")
        yl.append(r.gene)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(yl, fontsize=6)
    for t, (grp, r) in zip(ax.get_yticklabels(), rows):
        if r.role == "partner":
            t.set_fontweight("bold")
    ax.axvline(1, color="#9aa0a6", ls=":", lw=0.5); ax.text(1.6, 0.48, "1 TPM", fontsize=6, color="#8a8f94")
    ax.set_xlabel("K562 expression (TPM)", fontsize=6)
    ax.tick_params(labelsize=6, width=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    xmax = max(r.k562_tpm_mean for _, r in rows)
    ax.set_xlim(0, xmax * 1.16); ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.legend(handles=[Patch(fc=blue, label="NF-Y partner"), Patch(fc=teal, label="MEIS–PBX partner"),
                       plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#33383d", markersize=4,
                                  label="replicate")],
              fontsize=6, frameon=False, loc="lower right", handlelength=1.3, handletextpad=0.5, labelspacing=0.4)
    fig.tight_layout()
    save(fig, "partner_expression_K562")
    print("F K562 TPM: " + ", ".join(f"{r.gene} {r.k562_tpm_mean:.1f}" for _, r in rows[::-1]))


def main():
    set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel_A()
    panel_B()
    draw_grid([("PSMB4_TFORF3171", "PSMB4-1  (NED)"), ("ZNF593_TFORF0226", "ZNF593-2  (ED)")],
              "C", "bin_fraction_references", ncol=2, panel_w=2.7, panel_h=2.3)
    draw_grid([(f"MEIS2_TFORF{n}", f"MEIS2-{i}") for i, n in enumerate(range(1933, 1938), start=1)],
              "D", "bin_fraction_MEIS2", ncol=5)
    draw_grid([(f"NFYC_TFORF0{n}", f"NFYC-{i}") for i, n in enumerate(range(366, 372), start=1)],
              "E", "bin_fraction_NFYC", ncol=6)
    panel_F()


if __name__ == "__main__":
    main()
