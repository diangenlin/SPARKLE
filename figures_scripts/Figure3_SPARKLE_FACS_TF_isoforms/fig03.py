#!/usr/bin/env python3
"""
Figure 3 -- SPARKLE-FACS protein stability of the TF isoform library (panels B-H, J-R; A and I
are schematics drawn outside this code).

Generates fourteen Illustrator-editable PDFs:

  fig03_dbd_family_stability.pdf            (B) steady-state PSI by DNA-binding-domain family (raw
                                                `DBD` labels, families with >= 15 ORFs, Other / Unknown
                                                at the right); box colour = family median; black
                                                outline + '*' = ORF-level Mann-Whitney vs the ORFs
                                                of the other DBD families shown, BH-FDR < 0.05
                                                (* < 0.05, ** < 0.01, *** < 0.001); Other / Unknown
                                                not tested
  fig03_within_gene_psi_range.pdf           (C) within-gene steady-state PSI of the 10 genes (>= 3
                                                isoforms) with the widest PSI range; reference ringed
  fig03_delta_psi_vs_similarity.pdf         (D) dPSI (alternative - reference) vs sequence
                                                similarity to the reference isoform; high-confidence =
                                                both replicates concordant and |dPSI| >= 2 SE
  fig03_focus_gene_domains.pdf              (E-G) domain architecture of EHF (E), CREBZF (F) and EWSR1 (G)
                                                isoforms
                                                (UniProt features) with their sequence changes and PSI;
                                                one PDF for the three panels
  fig03_altregion_structure.pdf             (H) structural category (IDR / intermediate / folded /
                                                DBD) of the alternative regions of near-identical
                                                (>= 90 %) isoforms with a high-confidence dPSI
  fig03_psi_slope_vs_r2.pdf                 (J) PSI slope over the chase vs R^2 of the fit, all scored
                                                isoforms; NFYC and MEIS2 isoforms labelled
  fig03_meis2_psi_trajectories.pdf          (K) PSI over the chase, MEIS2 isoforms
  fig03_meis2_domains.pdf                   (L) domain architecture of all MEIS2 isoforms
  fig03_meis2_pbx2_ribbon.pdf               (M) MEIS2-3 / MEIS2-4 x PBX2 (AlphaFold3) ribbons
  fig03_meis2_pbx2_interface_contacts.pdf   (N) AlphaFold3 high-confidence interface contacts,
                                                MEIS2 isoforms x PBX2
  fig03_nfyc_psi_trajectories.pdf           (O) PSI over the chase, NFYC isoforms
  fig03_nfyc_domains.pdf                    (P) domain architecture of all NFYC isoforms (+ legend)
  fig03_nfyc_nfyb_ribbon.pdf                (Q) NF-Y histone-fold ribbons: NFYC-1 (PDB 1N1J) and
                                                NFYC-3 (AlphaFold), each with NFYB
  fig03_nfyc_nfyb_interface_contacts.pdf    (R) AlphaFold3 high-confidence interface contacts,
                                                NFYC isoforms x NFYB

PSI (protein stability index) = abundance-weighted mean sort bin, 1 (least stable) - 4 (most stable).
Steady-state PSI = mean(t0_R1, t0_R2), both replicates required (2,301 ORFs). Reference isoform =
UniProt (reviewed) canonical.

Interface contacts (N, R): per AlphaFold3 complex (untagged isoform + full-length partner, top model),
an unordered cross-chain residue pair (C-beta, C-alpha for Gly) closer than 8 A with
min(PAE_ij, PAE_ji) < 5 A. Recomputed here from the bundled .cif / .pae.json files.

Ribbons (M, Q): this script lays out the ray-traced images in structures/pymol_renders/. Those images
are made from the structure files by fig03_ribbons_pymol.py (needs PyMOL; optional).

Domain annotation (E-G, L, P) and structural annotation (H) come from UniProt and AlphaFold DB, bundled
in fig03_annotation_cache/ so the script runs offline; the InterPro domain spans used for MEIS2 (L)
and NFYC (P) are constants in panel_LP().

Input   (../../data/):
  TF_isoform_master_table.csv
  FACS_TF_isoforms/TF_isoform_PSI_kinetics.csv           PSI per ORF, t0 - t12 x R1 / R2
  FACS_TF_isoforms/TF_isoform_FACS_bin_counts.csv        sort-bin read counts (J)
  FACS_TF_isoforms/fig03_annotation_cache/uniprot_domain_features.json   UniProt features (E-G, L, P)
  FACS_TF_isoforms/fig03_annotation_cache/uniprot_dbd_cache.json         UniProt DBD spans (H)
  FACS_TF_isoforms/fig03_annotation_cache/alphafold_plddt.json           AlphaFold pLDDT (H)
  FACS_TF_isoforms/structures/interface_af3.zip           AlphaFold3 .cif + .pae.json (N, R)
  FACS_TF_isoforms/structures/pymol_renders/*.png         ray-traced ribbons (M, Q)
Output  (../../figures_output/Figure_3/)

Run from anywhere:
  python fig03.py
Requires: numpy, pandas, scipy, matplotlib, biopython, pillow, adjustText.
"""
import csv
import json
import math
import re
import sys
import warnings
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42          # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure3_SPARKLE_FACS_TF_isoforms/
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
DATA = ROOT / "data"
FACS = DATA / "FACS_TF_isoforms"
MASTER = DATA / "TF_isoform_master_table.csv"
PSI_TABLE = FACS / "TF_isoform_PSI_kinetics.csv"
BIN_COUNTS = FACS / "TF_isoform_FACS_bin_counts.csv"
CACHE = FACS / "fig03_annotation_cache"
STRUCT = FACS / "structures"
RENDERS = STRUCT / "pymol_renders"
AF3_ZIP = STRUCT / "interface_af3.zip"
OUT_DIR = ROOT / "figures_output" / "Figure_3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"
csv.field_size_limit(10**7)


# ── Shared helpers ────────────────────────────────────────────────────────────
class panel_style:
    """Matplotlib defaults + Illustrator settings + the panel's own rcParams, for one panel."""

    def __init__(self, rc=None):
        self.rc = rc or {}

    def __enter__(self):
        self._ctx = matplotlib.rc_context()
        self._ctx.__enter__()
        matplotlib.rcdefaults()
        apply_illustrator_rc(font=FONT)
        matplotlib.rcParams.update(self.rc)
        return self

    def __exit__(self, *exc):
        plt.close("all")
        return self._ctx.__exit__(*exc)


def save(fig, stem, dpi):
    # dpi only sets the resolution of embedded rasters (colorbar gradients, ribbon images).
    savefig_illustrator(fig, OUT_DIR / stem, dpi=dpi, formats=("pdf",))


def save_subset(fig, stem, keep, dpi, hide=()):
    """Save one panel of a multi-panel figure: every other axes (and the artists in `hide`) is made
    invisible, so the panel keeps exactly its size and position in the combined layout."""
    axes_state = {a: a.get_visible() for a in fig.axes}
    art_state = [(h, h.get_visible()) for h in hide]
    for a in fig.axes:
        a.set_visible(a in keep)
    for h in hide:
        h.set_visible(False)
    save(fig, stem, dpi)
    for a, v in axes_state.items():
        a.set_visible(v)
    for h, v in art_state:
        h.set_visible(v)


def read_csv_dict(path):
    """Ref_ID -> row (all values as strings), as csv.DictReader."""
    return {r["Ref_ID"]: r for r in csv.DictReader(open(path))}


def to_float(x):
    try:
        return float(x)
    except Exception:
        return None


def load_uniprot_features():
    entries = json.load(open(CACHE / "uniprot_domain_features.json"))["entries"]

    def get(acc):
        if acc not in entries:
            raise KeyError(f"{acc} missing from {CACHE / 'uniprot_domain_features.json'}")
        return entries[acc]
    return get


# =============================================================================
# Panel B -- DBD-family stability
# =============================================================================
def panel_B():
    from scipy.stats import mannwhitneyu
    from matplotlib.colors import Normalize
    import matplotlib.cm as cm

    MIN_N = 15

    def bh_fdr(p):                                                 # Benjamini-Hochberg
        p = np.asarray(p, float); n = len(p); order = np.argsort(p)
        q = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
        out = np.empty(n); out[order] = np.clip(q, 0, 1); return out

    u = pd.read_csv(PSI_TABLE); u["Ref_ID"] = u.Ref_ID.astype(str).str.strip()
    _t0 = u[["t0_R1", "t0_R2"]].apply(pd.to_numeric, errors="coerce")
    u["PSI"] = _t0.mean(axis=1).where(_t0.notna().all(axis=1))   # both replicates required
    mt = pd.read_csv(MASTER, usecols=["Ref_ID", "DBD"]); mt["Ref_ID"] = mt.Ref_ID.astype(str).str.strip()
    t = mt.merge(u[["Ref_ID", "PSI"]], on="Ref_ID", how="left")
    t["fam"] = t.DBD.astype(str).str.strip()                       # raw DBD labels (no merging)
    t.loc[t.DBD.isna() | t.fam.isin(["nan", "None", ""]), "fam"] = "Other"

    tp = t.dropna(subset=["PSI"])
    fams = [f for f, n in tp.fam.value_counts().items() if n >= MIN_N]
    overall = tp.PSI.median()
    CATCH = [c for c in ["Unknown", "Other"] if c in fams]         # non-specific -> far right
    real = [f for f in fams if f not in CATCH]
    order = sorted(real, key=lambda f: tp[tp.fam == f].PSI.median())[::-1]
    order += [c for c in ["Other", "Unknown"] if c in CATCH]
    NREAL = len(real)
    # ORF-level Mann-Whitney of each DBD family vs the ORFs of the other DBD families shown, BH across
    # those families -- the same test as Figure S5. Other / Unknown are not tested and are left out of
    # the comparison group.
    tn = tp[tp.fam.isin(real)]
    fdr = dict(zip(real, bh_fdr([mannwhitneyu(tn[tn.fam == f].PSI, tn[tn.fam != f].PSI,
                                              alternative="two-sided")[1] for f in real])))
    sig = np.array([fdr.get(f, 1.0) < 0.05 for f in order])
    stars = ["" if (q := fdr.get(f, 1.0)) >= 0.05 else "***" if q < 1e-3 else "**" if q < 1e-2 else "*"
             for f in order]
    mv = np.array([tp[tp.fam == f].PSI.median() for f in order]); nn = [int((tp.fam == f).sum()) for f in order]

    span = max(overall - mv.min(), mv.max() - overall)
    norm = Normalize(vmin=overall - span, vmax=overall + span); cmap = cm.RdBu_r
    STEP = 0.95                                                    # family spacing; box width 0.5
    x = np.arange(len(order)) * STEP; data = [tp[tp.fam == f].PSI.values for f in order]

    with panel_style({"font.size": 6, "axes.linewidth": 0.5, "lines.linewidth": 0.5,
                      "xtick.major.width": 0.5, "ytick.major.width": 0.5}):
        fig, ax = plt.subplots(figsize=(0.2602 * STEP * len(order) + 1.3, 3.9))
        bp = ax.boxplot(data, orientation="vertical", positions=x, widths=0.5, patch_artist=True,
                        showfliers=False, medianprops=dict(color="black", lw=0.5),
                        whiskerprops=dict(color="0.5", lw=0.5), capprops=dict(color="0.5", lw=0.5))
        for i, m in enumerate(mv):                                 # FDR < 0.05: black outline + stars
            bp["boxes"][i].set_facecolor(cmap(norm(m))); bp["boxes"][i].set_alpha(0.92)
            bp["boxes"][i].set_edgecolor("black" if sig[i] else "0.55"); bp["boxes"][i].set_linewidth(0.5)
            if sig[i]:
                for j in (2 * i, 2 * i + 1):
                    bp["whiskers"][j].set_color("black"); bp["whiskers"][j].set_linewidth(0.5)
                    bp["caps"][j].set_color("black"); bp["caps"][j].set_linewidth(0.5)
                ytop = bp["caps"][2 * i + 1].get_ydata()[0]
                ax.text(x[i], ytop + 0.07, stars[i], ha="center", va="bottom", fontsize=6, fontweight="bold",
                        color="black", clip_on=False)
        ax.axhline(overall, color="0.4", ls="--", lw=0.5, zorder=0)
        div_x = (NREAL - 0.5) * STEP
        ax.axvline(div_x, color="0.45", ls=(0, (4, 3)), lw=0.5, zorder=4)
        ax.set_xticks(x); ax.set_xticklabels([f"{f} (n={n})" for f, n in zip(order, nn)], fontsize=6,
                                             rotation=45, ha="right")
        ax.set_xlim(x.min() - 0.45, x.max() + 0.45); ax.set_ylim(1, 4.3)
        ax.set_ylabel("Steady-state PSI", fontsize=6); ax.tick_params(axis="y", labelsize=6, width=0.5)
        sm = cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, fraction=0.018, pad=0.015); cb.outline.set_visible(False)
        cb.set_label("Median PSI", fontsize=6); cb.ax.tick_params(labelsize=6, width=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        save(fig, "fig03_dbd_family_stability", dpi=210)
    print(f"B: {len(order)} families (>= {MIN_N} ORFs), {len(tp)} ORFs, library median PSI = {overall:.2f}; "
          f"ORF-level test on {len(tn)} ORFs in {len(real)} DBD families, "
          f"FDR < 0.05: {[order[i] + ' ' + stars[i] for i in range(len(order)) if sig[i]]}")


# =============================================================================
# Panels C, D -- within-gene PSI range; dPSI vs similarity to the reference
# =============================================================================
def panel_CD():
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.cm import ScalarMappable
    from matplotlib.lines import Line2D

    CMAP = plt.cm.RdBu_r
    INK = "#222222"
    RED, BLUE, FAINT = "#D8443C", "#1F6E9C", "#d9d9d9"

    M = read_csv_dict(MASTER)
    P = read_csv_dict(PSI_TABLE)
    f = to_float
    r1 = {rid: f(P.get(rid, {}).get("t0_R1", "")) for rid in M}
    r2 = {rid: f(P.get(rid, {}).get("t0_R2", "")) for rid in M}

    def ss(rid):
        a, b = r1.get(rid), r2.get(rid)
        return (a + b) / 2 if (a is not None and b is not None) else None
    PSIv = {rid: ss(rid) for rid in M}
    cohort = [rid for rid in M if PSIv[rid] is not None]
    lib_med = float(np.median([PSIv[rid] for rid in cohort]))
    norm = TwoSlopeNorm(vcenter=lib_med, vmin=1.0, vmax=4.0)

    def strip(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK, labelcolor=INK)

    def thin_cbar(fig, ax, the_norm, label):
        sm = ScalarMappable(norm=the_norm, cmap=CMAP); sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, fraction=0.030, pad=0.02, shrink=0.62, aspect=26)
        cb.outline.set_visible(False); cb.ax.tick_params(length=2.0, labelsize=6.5, colors=INK)
        cb.set_label(label, fontsize=7, color=INK); return cb

    # C: genes with >= 3 isoforms, ranked by within-gene PSI range; top 10 shown
    MIN_ISO, TOPN = 3, 10
    bygene = {}
    for rid in cohort:
        bygene.setdefault(M[rid]["gene"], []).append(rid)
    genes = {g: v for g, v in bygene.items() if len(v) >= MIN_ISO}
    rangeC = {g: max(PSIv[r] for r in v) - min(PSIv[r] for r in v) for g, v in genes.items()}
    ordC = sorted(genes, key=lambda g: rangeC[g], reverse=True)[:TOPN]

    # D: dPSI per replicate; noise SE = SE of the 2-rep mean dPSI; high-confidence = concordant & |dPSI| >= 2 SE
    xs, ys, lab, labg = [], [], [], []
    dR1l, dR2l = [], []
    for rid in cohort:
        if M[rid]["category"] != "alternative":
            continue
        ref_id = M[rid]["reference_Ref_ID"]; sim = f(M[rid]["similarity_to_reference"])
        if not ref_id or sim is None or PSIv.get(ref_id) is None:
            continue
        if None in (r1[rid], r2[rid], r1.get(ref_id), r2.get(ref_id)):
            continue
        d1 = r1[rid] - r1[ref_id]; d2 = r2[rid] - r2[ref_id]
        xs.append(sim); ys.append((d1 + d2) / 2); dR1l.append(d1); dR2l.append(d2)
        lab.append(M[rid]["isoform_name"]); labg.append(M[rid]["gene"])
    xs, ys = np.array(xs), np.array(ys)
    dR1, dR2 = np.array(dR1l), np.array(dR2l)
    SE = math.sqrt(float(np.mean((dR1 - dR2) ** 2) / 2) / 2.0)
    THRESH = 2 * SE
    trust = (np.sign(dR1) == np.sign(dR2)) & (np.abs(ys) >= THRESH)

    with panel_style({"axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8}):
        fig = plt.figure(figsize=(8.52, 4.6))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.12], wspace=0.30)
        axC = fig.add_subplot(gs[0]); axD = fig.add_subplot(gs[1])

        # C: within-gene dots, reference ringed
        axC.axhline(lib_med, color="0.6", ls="--", lw=0.9, zorder=1)
        axC.scatter([], [], s=34, color="0.6", label="alternative")
        axC.scatter([], [], s=46, facecolor="0.6", edgecolor=INK, linewidths=1.1, label="reference")
        for i, g in enumerate(ordC):
            v = genes[g]; vals = np.array([PSIv[r] for r in v])
            is_ref = np.array([M[r]["category"] == "reference" for r in v])
            axC.plot([i, i], [vals.min(), vals.max()], color="0.8", lw=1.0, zorder=1)
            axC.scatter(np.full((~is_ref).sum(), i), vals[~is_ref], s=34, c=vals[~is_ref], cmap=CMAP, norm=norm,
                        linewidths=0, zorder=3)
            if is_ref.any():
                axC.scatter(np.full(is_ref.sum(), i), vals[is_ref], s=46, c=vals[is_ref], cmap=CMAP, norm=norm,
                            edgecolor=INK, linewidths=1.1, zorder=4)
        axC.set_xticks(range(len(ordC))); axC.set_xticklabels(ordC, rotation=60, ha="right", fontsize=7.5)
        axC.set_ylabel("Steady-state PSI", fontsize=9.5); axC.set_xlim(-0.7, len(ordC) - 0.3); axC.set_ylim(0.9, 4.1)
        axC.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.10), ncol=2, frameon=False,
                   handletextpad=0.25, columnspacing=1.2)
        strip(axC); cbC = thin_cbar(fig, axC, norm, "PSI")

        # D: dPSI vs similarity, direction colours
        SIM_HI, DPSI_BIG = 90.0, 0.5
        axD.axhline(0, color="0.5", ls="--", lw=0.9, zorder=0)
        axD.axvspan(SIM_HI, 101.5, color="#f2e8c9", alpha=0.55, zorder=0)
        axD.scatter(xs[~trust], ys[~trust], s=11, color=FAINT, linewidths=0, zorder=1)
        cc = np.where(trust)[0]
        axD.scatter(xs[cc], ys[cc], s=19, c=np.where(ys[cc] > 0, RED, BLUE), linewidths=0, alpha=0.9, zorder=2)
        LABEL_POS = {"ZEB1": (84, 2.42), "SOX5": (84, 2.06), "EWSR1": (84, 1.70), "SP110": (84, 1.36),
                     "CREBZF": (80, -1.5), "EHF": (80, -1.98)}
        sel = (xs >= SIM_HI) & (np.abs(ys) >= DPSI_BIG) & trust
        best = {}
        for i in np.where(sel)[0]:
            g = labg[i]
            if g in LABEL_POS and (g not in best or abs(ys[i]) > abs(ys[best[g]])):
                best[g] = i
        for g, i in best.items():
            col = RED if ys[i] > 0 else BLUE
            axD.annotate(lab[i], xy=(xs[i], ys[i]), xytext=LABEL_POS[g], textcoords="data",
                         fontsize=7.5, fontweight="bold", color=col, ha="right", va="center", zorder=6,
                         arrowprops=dict(arrowstyle="-", color=col, lw=0.6, shrinkA=1, shrinkB=2))
        axD.set_xlabel("sequence similarity to reference (%)", fontsize=9.5)
        axD.set_ylabel("ΔPSI (alternative − reference)", fontsize=9.5)
        axD.set_xlim(xs.min() - 2, 102)
        strip(axD)
        axD.legend(handles=[Line2D([], [], marker="o", ls="", color=RED, ms=6.5, label="more stable"),
                            Line2D([], [], marker="o", ls="", color=BLUE, ms=6.5, label="less stable"),
                            Line2D([], [], marker="o", ls="", color=FAINT, ms=6.5, label="within noise")],
                   fontsize=7, loc="upper left", frameon=False, labelspacing=0.3)
        axC.set_box_aspect(1.0)                                    # C and D both square, same size
        axD.set_box_aspect(1.0)

        save_subset(fig, "fig03_within_gene_psi_range", keep=[axC, cbC.ax], dpi=100)
        save_subset(fig, "fig03_delta_psi_vs_similarity", keep=[axD], dpi=100)
    print(f"C: {len(genes)} genes with >= {MIN_ISO} isoforms; top {TOPN} by within-gene PSI range: {ordC}")
    print(f"D: cohort {len(cohort)} ORFs, library median {lib_med:.3f}; {len(xs)} alternative vs reference "
          f"pairs; noise SE = {SE:.3f}, 2 SE = {THRESH:.3f}; high-confidence = {int(trust.sum())}")


# =============================================================================
# Panels E, F, G -- domain architecture of EHF, CREBZF, EWSR1 (one PDF)
# =============================================================================
def panel_EFG():
    from matplotlib.patches import Rectangle, Patch

    MT = read_csv_dict(MASTER)
    PT = read_csv_dict(PSI_TABLE)
    _f = to_float

    def psi_of(rid):
        r = PT.get(rid)
        if not r:
            return None
        a, b = _f(r.get("t0_R1")), _f(r.get("t0_R2"))
        return (a + b) / 2 if (a is not None and b is not None) else None

    def iso_name(rid): return MT.get(rid, {}).get("isoform_name", "")
    def len_of(rid): return _f(MT.get(rid, {}).get("length"))

    # DBD blue, other folded green, disordered orange, deletion red, insertion purple, backbone grey
    C_DBD = "#1f6e9c"; C_DOM = "#2b9b81"; C_ZNF = "#2b9b81"; C_IDR = "#e9a13b"
    BB = "#d9d9d9"; RED = "#d8443c"; INS = "#9f5691"; GREY = "#8a8a8a"; BLACK = "#000000"
    uni_features = load_uniprot_features()

    def classify(ft):
        """Map a UniProt feature to (layer, color, label) from its type/description."""
        t = ft["type"]; d = ft.get("description", "") or ""; dl = d.lower()
        if t == "DNA binding": return ("block", C_DBD, d or "DNA binding")
        if t == "Zinc finger": return ("block", C_ZNF, d or "Zinc finger")
        if t == "Domain": return ("block", C_DOM, d)
        if t == "Coiled coil": return ("block", C_DOM, d or "Coiled coil")
        if t == "Region" and "disorder" in dl: return ("band", C_IDR, d)
        return (None, None, d)                                     # Motif, low-complexity, other Regions

    GENES = [
        dict(gene="EHF", acc="Q9NZC4",
             rows=[dict(tid="TFORF2231", ref=True, ext=0, ch=[]),
                   dict(tid="TFORF2232", ref=False, ext=22, ch=[("next", 22)])]),
        dict(gene="EWSR1", acc="Q01844",
             rows=[dict(tid="TFORF0158", ref=True, ext=0, ch=[]),
                   dict(tid="TFORF0160", ref=False, ext=0, ch=[("del", 326, "S")]),
                   dict(tid="TFORF0156", ref=False, ext=0, ch=[("ins", 74, "TVEGTS"), ("del", 326, "S")])]),
        dict(gene="CREBZF", acc="Q9NS37",
             rows=[dict(tid="TFORF1879", ref=True, ext=0, ch=[]),
                   dict(tid="TFORF1880", ref=False, ext=0, ch=[("ctail", "M354→IFFFR")])]),
    ]
    ORDER = ["EHF", "CREBZF", "EWSR1"]                             # left to right
    GBY = {g["gene"]: g for g in GENES}
    genes_ordered = [GBY[nm] for nm in ORDER]
    MAXROWS = max(len(g["rows"]) for g in genes_ordered)

    with panel_style({"font.size": 6}):
        fig, axes = plt.subplots(1, 3, figsize=(15, 3.2))
        for ax, G in zip(axes, genes_ordered):
            gene = G["gene"]
            ref_tid = next(r["tid"] for r in G["rows"] if r["ref"])
            L = int(len_of(f"{gene}_{ref_tid}"))
            uni = uni_features(G["acc"])
            dbd = (MT.get(f"{gene}_{ref_tid}", {}).get("DBD", "") or "").strip()
            feats = []
            for ft in (uni.get("features", []) if uni else []):
                layer, col, lab = classify(ft)
                if layer is None:
                    continue
                s = ft["location"]["start"].get("value"); e = ft["location"]["end"].get("value")
                if s is None or e is None:
                    continue
                # a folded domain named after the gene's DBD family is its DNA-binding domain (e.g. CREBZF bZIP)
                if layer == "block" and dbd and dbd.lower() not in ("unknown", "") and dbd.lower() in lab.lower():
                    col = C_DBD
                feats.append((layer, col, lab, int(s), int(e)))
            for ri, r in enumerate(G["rows"]):
                rid = f"{gene}_{r['tid']}"
                y = (MAXROWS - 1) - ri
                ext = r["ext"]; H = 0.30; hh = H / 2
                ax.add_patch(Rectangle((0, y - hh), L, H, fc=BB, ec="none", zorder=1))
                for layer, col, lab, s, e in sorted(feats, key=lambda f: 0 if f[0] == "band" else 1):
                    ax.add_patch(Rectangle((s, y - hh), e - s, H, fc=col, ec="none",
                                           zorder=3 if layer == "band" else 4))
                for xa, ya, xb, yb in [(0, y + hh, L, y + hh), (0, y - hh, L, y - hh),
                                       (0, y - hh, 0, y + hh), (L, y - hh, L, y + hh)]:
                    ax.plot([xa, xb], [ya, yb], color=GREY, lw=1.0, zorder=5)
                LBLY = y + hh + 0.07
                for c in r["ch"]:
                    if c[0] == "del":
                        p = c[1]
                        ax.plot([p - 3, p + 3], [y, y], color=RED, lw=1.2, zorder=6)
                        ax.plot(p, y + hh, marker="v", color=RED, markersize=5, zorder=6)
                        ax.text(p, LBLY, f"Δ{c[2]}{c[1]}", ha="center", va="bottom", fontsize=6, color=RED)
                    elif c[0] == "ins":
                        p = c[1]
                        ax.plot([p, p], [y - hh, y + hh], color=INS, lw=1.5, zorder=6)
                        ax.plot(p, y + hh, marker="v", color=INS, markersize=5, zorder=6)
                        ax.text(p, LBLY, f"+{c[2]}", ha="center", va="bottom", fontsize=6, color=INS)
                    elif c[0] == "ctail":                          # C-terminal substitution + insertion
                        ax.plot([L, L], [y - hh, y + hh], color=INS, lw=1.5, zorder=6)
                        ax.plot(L, y + hh, marker="v", color=INS, markersize=5, zorder=6)
                        ax.text(L, LBLY, c[1], ha="right", va="bottom", fontsize=6, color=INS)
                if ext:                                            # N-terminal extension: inserted sequence
                    nseq = (MT.get(rid, {}).get("protein_sequence", "") or "")[:ext]
                    ax.plot([0, 0], [y - hh, y + hh], color=INS, lw=1.5, zorder=6)
                    ax.plot(0, y + hh, marker="v", color=INS, markersize=5, zorder=6)
                    ax.text(0, LBLY, f"+{nseq}", ha="left", va="bottom", fontsize=6, color=INS)
                pv = psi_of(rid)
                ax.text(-0.012 * L, y, iso_name(rid), ha="right", va="center", fontsize=6, color=BLACK,
                        fontweight="bold" if not r["ref"] else "normal")
                ax.text(L + 0.012 * L, y, f"PSI {pv:.2f}" if pv is not None else "PSI n/a",
                        ha="left", va="center", fontsize=6, color=BLACK)
            topy = MAXROWS - 1
            seen = set()
            for layer, col, lab, s, e in feats:
                if layer == "block" and lab and lab not in seen:
                    seen.add(lab)
                    ax.text((s + e) / 2, topy + 0.15 + 0.08, lab, ha="center", va="bottom", fontsize=6, color=col)
            ax.set_xlim(-0.22 * L, L * 1.08); ax.set_ylim(-0.45, MAXROWS + 0.18); ax.set_yticks([])
            xt = [1] + list(range(100, L + 1, 100))
            ax.set_xticks(xt); ax.set_xticklabels([str(t) for t in xt], fontsize=6, color=BLACK)
            ax.text(-0.22 * L, MAXROWS - 0.02, gene, ha="left", va="top", fontsize=6, fontweight="bold", color=BLACK)
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color(BLACK); ax.tick_params(labelsize=6, colors=BLACK)
        leg = [Patch(fc=C_DBD, label="DNA-binding domain"),
               Patch(fc=C_DOM, label="other folded domain"),
               Patch(fc=C_IDR, label="disordered region"),
               Patch(fc=INS, label="insertion/addition"),
               Patch(fc=RED, label="deletion"),
               Patch(fc=BB, label="non-domain sequence")]
        lg = fig.legend(handles=leg, ncol=1, fontsize=6, loc="upper left", frameon=False,
                        bbox_to_anchor=(0.035, 0.085), handlelength=1.1, handleheight=1.1, labelspacing=0.55)
        for t in lg.get_texts():
            t.set_color(BLACK)
        fig.subplots_adjust(left=0.03, right=0.99, top=0.90, bottom=0.26, wspace=0.26)
        save(fig, "fig03_focus_gene_domains", dpi=100)
    rids = [G["gene"] + "_" + r["tid"] for G in genes_ordered for r in G["rows"]]
    print("E-G: EHF, CREBZF, EWSR1 isoforms; PSI " + ", ".join(f"{iso_name(x)} {psi_of(x):.2f}" for x in rids))


# =============================================================================
# Panel H -- structural category of alternative regions
# =============================================================================
def panel_H():
    from Bio.Align import PairwiseAligner, substitution_matrices

    # IDR orange, folded green, DBD blue, intermediate plum
    IDRC = "#FE9B00"; FOLD = "#2B9B81"; DBDC = "#1F6E9C"; INT = "#633372"; INK = "#2b2b2b"
    MT = read_csv_dict(MASTER)
    PT = read_csv_dict(PSI_TABLE)
    _f = to_float

    def reps(rid):
        r = PT.get(rid)
        if not r:
            return None
        a, b = _f(r.get("t0_R1")), _f(r.get("t0_R2"))
        return (a, b) if (a is not None and b is not None) else None

    def prot(rid): return (MT.get(rid, {}).get("protein_sequence", "") or "")

    # BLOSUM62 global alignment with free terminal gaps: indel blocks vs the reference, and clone -> UniProt
    # residue mapping
    al = PairwiseAligner(); al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score = -10; al.extend_gap_score = -0.5; al.mode = "global"; al.end_gap_score = 0

    def align_indels(pa, pc):
        """align isoform pa vs reference pc -> indel blocks in reference coordinates."""
        aln = al.align(pa, pc)[0]; a, c = str(aln[0]), str(aln[1]); L = len(a)
        out = []; cpos = 0; i = 0
        while i < L:
            if a[i] == c[i]:
                cpos += 1; i += 1; continue
            kind = "sub" if (a[i] != "-" and c[i] != "-") else ("del" if a[i] == "-" else "ins")
            cstart = cpos + 1; j = i
            while j < L and a[j] != c[j]:
                k = "sub" if (a[j] != "-" and c[j] != "-") else ("del" if a[j] == "-" else "ins")
                if k != kind:
                    break
                if c[j] != "-":
                    cpos += 1
                j += 1
            out.append(dict(kind=kind, cs=int(cstart), ce=int(cpos if kind != "ins" else cstart))); i = j
        return out

    # structural annotation, read-only from the bundled cache (UniProt DBD spans + AlphaFold pLDDT)
    cacheU = json.load(open(CACHE / "uniprot_dbd_cache.json"))
    cacheA = json.load(open(CACHE / "alphafold_plddt.json"))

    def uni(gene):
        if gene not in cacheU:
            raise KeyError(f"{gene} missing from {CACHE / 'uniprot_dbd_cache.json'}")
        return cacheU[gene]

    def plddt(acc):
        if acc not in cacheA:
            raise KeyError(f"{acc} missing from {CACHE / 'alphafold_plddt.json'}")
        return {int(k): v for k, v in cacheA[acc].items()} if cacheA[acc] else {}

    def lc2uni(lc, useq):
        aln = al.align(lc, useq)[0]; m = {}
        for (ls, le), (us, ue) in zip(aln.aligned[0], aln.aligned[1]):
            for o in range(le - ls):
                m[ls + o + 1] = us + o + 1
        return m

    # 1. alternative / reference pairs, dPSI, noise SE (same noise model as panel D)
    pairs = []
    for rid, r in MT.items():
        ref_id = r.get("reference_Ref_ID") or ""
        if not ref_id or ref_id == rid:
            continue
        ri, rc = reps(rid), reps(ref_id)
        if ri is None or rc is None:
            continue
        if len(prot(rid)) < 20 or len(prot(ref_id)) < 20:
            continue
        dR1, dR2 = ri[0] - rc[0], ri[1] - rc[1]
        pairs.append(dict(gene=r["gene"], iso=rid, ref=ref_id, dR1=dR1, dR2=dR2, dPSI=(dR1 + dR2) / 2,
                          sim=_f(r.get("similarity_to_reference"))))
    dd = np.array([(p["dR1"] - p["dR2"]) for p in pairs])
    SE = float(np.sqrt(np.mean(dd**2) / 2 / 2)); THR = 2 * SE
    for p in pairs:
        p["concordant"] = (np.sign(p["dR1"]) == np.sign(p["dR2"])) and p["dR1"] != 0 and p["dR2"] != 0
        p["trustworthy"] = bool(p["concordant"] and abs(p["dPSI"]) >= THR)

    # 2. near-identical pairs (similarity_to_reference >= 90, the panel D x-axis) + their indel blocks
    SIM_MIN = 90.0
    REF_ARR = {}                                                   # reference clone -> (isDBD[], pLDDT[])

    def ref_arrays(ref_rid, useq, dbd, pl):
        if ref_rid in REF_ARR:
            return REF_ARR[ref_rid]
        lc = prot(ref_rid); m = lc2uni(lc, useq)
        db = []; pv = []
        for q in range(1, len(lc) + 1):
            ui = m.get(q)
            db.append(bool(ui is not None and any(s <= ui <= e for s, e in dbd)))
            pv.append(pl.get(ui) if ui is not None else None)
        REF_ARR[ref_rid] = (db, pv); return REF_ARR[ref_rid]

    def region_span(db, pv, s, e):
        """region of reference span [s, e]: DBD if any residue is DBD, else mean-pLDDT class."""
        idx = [i for i in range(s - 1, e) if 0 <= i < len(db)]
        if not idx: return "unmapped"
        if any(db[i] for i in idx): return "DBD"
        vals = [pv[i] for i in idx if pv[i] is not None]
        if not vals: return "unmapped"
        mv = float(np.mean(vals))
        return "IDR" if mv < 50 else "folded" if mv > 70 else "intermediate"

    rows = []
    for p in pairs:
        if p["sim"] is None or p["sim"] < SIM_MIN:
            continue
        rec = uni(p["gene"])
        if not rec:
            continue
        pl = plddt(rec["acc"])
        if not pl:
            continue
        db, pv = ref_arrays(p["ref"], rec["seq"], rec["dbd"], pl)
        for b in align_indels(prot(p["iso"]), prot(p["ref"])):
            if b["kind"] == "sub":
                continue
            s, e = min(b["cs"], b["ce"]), max(b["cs"], b["ce"])
            rows.append(dict(gene=p["gene"], iso=p["iso"], kind=b["kind"], region=region_span(db, pv, s, e),
                             ref=p["ref"], s=s, e=e, length=e - s + 1,
                             dPSI=p["dPSI"], trustworthy=p["trustworthy"]))

    order = ["IDR", "intermediate", "folded", "DBD"]; cols = [IDRC, INT, FOLD, DBDC]
    mp = [r for r in rows if r["region"] in order]
    chg = [r for r in mp if r["trustworthy"]]
    Nc = len(chg)
    chg_frac = {k: (sum(1 for r in chg if r["region"] == k) / Nc if Nc else 0.0) for k in order}

    with panel_style({"font.size": 8}):
        fig, ax = plt.subplots(figsize=(4.4, 4.4))
        x = np.arange(len(order))
        for xi, k, c in zip(x, order, cols):
            ch = chg_frac[k] * 100
            ax.bar(xi, ch, 0.62, color=c, edgecolor="none", zorder=3)
            ax.text(xi, ch + 1.0, f"{ch:.0f}%", ha="center", va="bottom", fontsize=7, fontweight="bold", color=INK)
        ax.set_xticks(x); ax.set_xticklabels(order, fontsize=8)
        ax.set_ylabel("% of alternative regions", fontsize=7.5)
        ax.set_ylim(0, 70); ax.set_yticks(range(0, 71, 10))
        ax.set_title(f"n = {Nc} alternative regions", fontsize=7.5, color=INK, pad=6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.set_box_aspect(1)
        fig.tight_layout()
        save(fig, "fig03_altregion_structure", dpi=100)
    print(f"H: {len(pairs)} pairs with both replicates; noise SE = {SE:.3f} (2 SE = {THR:.3f}); "
          f"alternative regions with a high-confidence dPSI n = {Nc} ({len({r['gene'] for r in chg})} genes, "
          f"{len({r['iso'] for r in chg})} isoforms)")
    for k in order:
        print(f"   {k:12} {sum(1 for r in chg if r['region'] == k):4d}  {chg_frac[k] * 100:5.1f}%")


# =============================================================================
# Panel J -- PSI slope x R^2
# =============================================================================
def panel_J():
    from scipy.stats import linregress
    from adjustText import adjust_text

    TAU_R2, TAU_COR, SLOPE_PCT = 0.75, 0.80, 90
    GENE_MIN_HIT = 2          # count a gene if it carries >= this many selected isoforms
    MIN_BIN_READS = 20        # per-ORF per-timepoint-rep read floor for a bin-fraction vector
    MIN_PTS = 5               # min non-NA timepoints for the PSI slope fit (of 6)
    TP = [0, 2, 4, 6, 8, 12]
    BINS = [1, 2, 3, 4]
    BLUE, RED = "#1F6E9C", "#D8443C"

    psi = pd.read_csv(PSI_TABLE)
    psi["Ref_ID"] = psi.Ref_ID.astype(str).str.strip()

    def fit_slope(vals):
        v = np.asarray(vals, float); t = np.asarray(TP, float); ok = ~np.isnan(v)
        if ok.sum() < MIN_PTS: return np.nan, np.nan
        lr = linregress(t[ok], v[ok]); return lr.slope, lr.rvalue**2

    rows = []
    for _, r in psi.iterrows():
        mean_t = [np.nanmean([r.get(f"t{t}_R1", np.nan), r.get(f"t{t}_R2", np.nan)]) for t in TP]
        slope, r2v = fit_slope(mean_t)
        sR1, _ = fit_slope([r.get(f"t{t}_R1", np.nan) for t in TP])
        sR2, _ = fit_slope([r.get(f"t{t}_R2", np.nan) for t in TP])
        rows.append(dict(Ref_ID=r.Ref_ID, gene=r.gene, isoform_name=r.get("isoform_name"),
                         slope=slope, R2=r2v, slope_R1=sR1, slope_R2=sR2))
    m = pd.DataFrame(rows)
    m["testable_slope"] = m.slope.notna() & m.slope_R1.notna() & m.slope_R2.notna()

    cnt = pd.read_csv(BIN_COUNTS)
    cnt["Ref_ID"] = cnt.Ref_ID.astype(str).str.strip(); cnt = cnt.set_index("Ref_ID")

    def frac_vec(ref, t, rep):
        if ref not in cnt.index: return np.full(4, np.nan)
        v = np.array([cnt.at[ref, f"t{t}_R{rep}_bin{b}"] for b in BINS], float)
        s = np.nansum(v)
        return v / s if s >= MIN_BIN_READS else np.full(4, np.nan)

    def binprofile_cor(ref):
        cors = []
        for t in TP:
            a, b = frac_vec(ref, t, 1), frac_vec(ref, t, 2)
            if (~np.isnan(a)).sum() == 4 and (~np.isnan(b)).sum() == 4 and np.std(a) > 0 and np.std(b) > 0:
                cors.append(np.corrcoef(a, b)[0, 1])
        return np.mean(cors) if cors else np.nan

    m["binprofile_cor"] = m.Ref_ID.apply(binprofile_cor)
    m["testable_bin"] = m.binprofile_cor.notna()

    u = m[m.testable_slope & m.testable_bin].copy()
    slope_gate = np.nanpercentile(u.slope, SLOPE_PCT)
    m["hit"] = ((m.slope_R1 > 0) & (m.slope_R2 > 0) & (m.R2 >= TAU_R2) &
                (m.slope >= slope_gate) & (m.binprofile_cor >= TAU_COR) &
                m.testable_slope & m.testable_bin)
    u = m[m.testable_slope & m.testable_bin]
    g = u.groupby("gene").agg(n=("Ref_ID", "size"), k=("hit", "sum")).reset_index()
    cand = g[g.k >= GENE_MIN_HIT].sort_values(["k", "n"], ascending=[False, True]).reset_index(drop=True)

    with panel_style({"font.size": 10}):
        fig, ax = plt.subplots(figsize=(6.6, 6.2))
        ax.axvline(0, color="0.80", lw=1, zorder=0)                # origin reference (not a gate)
        ax.scatter(u.slope, u.R2, s=8, c="0.78", alpha=.45, edgecolors="none", zorder=1)
        texts = []
        for gname, col in [("NFYC", BLUE), ("MEIS2", RED)]:
            s = u[u.gene == gname]
            ax.scatter(s.slope, s.R2, s=46, c=col, edgecolors="k", lw=.5, zorder=5, label=gname)
            for _, r in s.iterrows():
                if pd.isna(r.isoform_name):
                    continue
                texts.append(ax.text(r.slope, r.R2, r.isoform_name, fontsize=7.6, color="#2b2723",
                                     fontweight="bold", zorder=6))
        adjust_text(texts, ax=ax, expand=(1.25, 1.5), arrowprops=dict(arrowstyle="-", color="0.55", lw=.5))
        ax.set_xlabel("PSI slope   (PSI/h, t0–t12)", fontsize=11)
        ax.set_ylabel("R²   (linearity of the rise)", fontsize=11)
        ax.set_title("PSI-slope × R²", loc="left", fontweight="bold", fontsize=12.5, pad=8)
        ax.legend(fontsize=9.5, frameon=False, loc="upper left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.margins(x=0.04)
        fig.tight_layout()
        save(fig, "fig03_psi_slope_vs_r2", dpi=100)
    print(f"J: scored n = {len(u)}; slope 90th percentile = {slope_gate:.4f} PSI/h; selected = {int(m.hit.sum())}; "
          f"genes with >= {GENE_MIN_HIT} selected isoforms: {len(cand)} {list(cand.gene)}")
    for gname in ("NFYC", "MEIS2"):
        s = u[u.gene == gname]
        print(f"   {gname}", [(r.isoform_name, round(r.slope, 3), round(r.R2, 2)) for _, r in s.iterrows()])


# =============================================================================
# Panels K, O -- MEIS2 (K) and NFYC (O) PSI trajectories
# =============================================================================
def panel_KO():
    from matplotlib.lines import Line2D

    TP = [0, 2, 4, 6, 8, 12]
    HI = "#2B9B81"        # teal -> NFYC-3, MEIS2-4
    OTH = "#9F5691"       # plum -> every other isoform
    HILITE = {"NFYC-3", "MEIS2-4"}

    psi = pd.read_csv(PSI_TABLE)
    psi["Ref_ID"] = psi.Ref_ID.astype(str).str.strip()

    def iso_num(name):
        m = re.search(r"-(\d+)$", str(name)); return int(m.group(1)) if m else 999

    with panel_style({"font.size": 10}):
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.8))
        for ax, gene in zip(axes, ["NFYC", "MEIS2"]):
            sub = psi[psi.gene == gene].copy().sort_values("isoform_name", key=lambda s: s.map(iso_num))
            for _, r in sub.iterrows():
                y = np.array([np.nanmean([r.get(f"t{t}_R1", np.nan), r.get(f"t{t}_R2", np.nan)]) for t in TP], float)
                if np.all(np.isnan(y)):
                    continue
                name = r.isoform_name
                hot = name in HILITE
                col = HI if hot else OTH
                ax.plot(TP, y, "-", color=col, lw=2.6 if hot else 2.3, alpha=1.0,
                        solid_capstyle="round", marker="o", ms=5.5 if hot else 5,
                        markerfacecolor=col, markeredgecolor=col, zorder=5 if hot else 3)
                xi = max(i for i in range(len(TP)) if not np.isnan(y[i]))     # label at last finite point
                ax.annotate(name, (TP[xi], y[xi]), xytext=(5, 0), textcoords="offset points",
                            fontsize=8.2, color=col if hot else "0.35",
                            fontweight="bold" if hot else "normal", va="center", zorder=6)
            ax.set_xticks(TP)
            ax.set_xlabel("chase time (h)", fontsize=10.5)
            ax.set_title(gene, fontsize=13, fontweight="bold", loc="left", pad=8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.margins(x=0.10)
        axes[0].set_ylabel("PSI   (weighted sort-bin, 1–4)", fontsize=10.5)
        handles = [Line2D([0], [0], color=HI, lw=2.6, marker="o", ms=5, label="NFYC-3 / MEIS2-4"),
                   Line2D([0], [0], color=OTH, lw=1.6, marker="o", ms=3.5, label="other isoforms")]
        axes[1].legend(handles=handles, fontsize=8.6, frameon=False, loc="best")
        fig.tight_layout(rect=(0, 0, 1, 0.93333))
        save_subset(fig, "fig03_nfyc_psi_trajectories", keep=[axes[0]], dpi=100)                 # O
        save_subset(fig, "fig03_meis2_psi_trajectories", keep=[axes[1]], dpi=100)                # K
    for gene in ["NFYC", "MEIS2"]:
        sub = psi[psi.gene == gene].sort_values("isoform_name", key=lambda s: s.map(iso_num))
        txt = []
        for _, r in sub.iterrows():
            y = [np.nanmean([r.get(f"t{t}_R1", np.nan), r.get(f"t{t}_R2", np.nan)]) for t in TP]
            txt.append(f"{r.isoform_name} {y[0]:.2f}->{y[-1]:.2f}")
        print(f"{'O' if gene == 'NFYC' else 'K'}: {gene} PSI t0->t12: " + ", ".join(txt))


# =============================================================================
# Panels L, P -- MEIS2 (L) and NFYC (P) isoform domain architecture
# =============================================================================
def panel_LP():
    from matplotlib.patches import Rectangle, Patch
    from Bio.Align import PairwiseAligner, substitution_matrices
    warnings.filterwarnings("ignore")

    MT = read_csv_dict(MASTER)
    PT = read_csv_dict(PSI_TABLE)
    _f = to_float

    def psi_of(rid):
        r = PT.get(rid)
        if not r:
            return None
        a, b = _f(r.get("t0_R1")), _f(r.get("t0_R2"))
        return (a + b) / 2 if (a is not None and b is not None) else None

    def iso_name(rid): return MT.get(rid, {}).get("isoform_name", "")
    def len_of(rid): return _f(MT.get(rid, {}).get("length"))
    def seq_of(rid): return MT.get(rid, {}).get("protein_sequence", "") or ""

    # same palette as panels E-G
    C_DBD = "#1f6e9c"; C_DOM = "#2b9b81"; C_IDR = "#e9a13b"; BB = "#d9d9d9"; RED = "#d8443c"; GREY = "#8a8a8a"; BLACK = "#000000"
    uni_features = load_uniprot_features()

    def classify(ft):
        t = ft["type"]; d = ft.get("description", "") or ""; dl = d.lower()
        if t == "DNA binding": return ("block", C_DBD, d or "DNA binding")
        if t == "Zinc finger": return ("block", C_DBD, d or "Zinc finger")
        if t == "Domain": return ("block", C_DOM, d)
        if t == "Coiled coil": return ("block", C_DOM, d or "Coiled coil")
        if t == "Region" and "disorder" in dl: return ("band", C_IDR, d)
        return (None, None, d)

    # retained vs deleted reference residues per isoform (BLOSUM62 global, free end gaps)
    AL = PairwiseAligner(); AL.substitution_matrix = substitution_matrices.load("BLOSUM62")
    AL.mode = "global"; AL.open_gap_score = -11; AL.extend_gap_score = -1
    AL.target_end_gap_score = 0.0; AL.query_end_gap_score = 0.0
    MINSEG = 18     # retained islands shorter than this count as absent
    MINDEL = 12     # deletion trough drawn only for gaps at least this long

    def retained_blocks(ref_seq, iso, minseg=MINSEG):
        a = AL.align(ref_seq, iso)[0]
        blocks = sorted((int(s), int(e)) for s, e in a.aligned[0])
        merged = []
        for s, e in blocks:
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        return [(s, e) for s, e in merged if e - s >= minseg]

    def gaps_from(blocks, L, mindel=MINDEL):
        pres = np.zeros(L, bool)
        for s, e in blocks:
            pres[s:e] = True
        out = []; i = 0
        while i < L:
            if not pres[i]:
                j = i
                while j < L and not pres[j]:
                    j += 1
                if j - i >= mindel:
                    out.append((i, j))
                i = j
            else:
                i += 1
        return out

    def covered(blocks, s, e):
        out = []
        for a, b in blocks:
            x0, x1 = max(a, s), min(b, e)
            if x1 > x0:
                out.append((x0, x1))
        return out

    # extra: folded domains UniProt does not annotate (NFYC histone fold, InterPro);
    # interpro_blocks: folded / DBD blocks taken from InterPro (UniProt disordered band still used)
    GENES = [
        dict(gene="NFYC", acc="Q13952", ref="NFYC_TFORF0366",
             extra=[("histone-fold domain (InterPro cd22908)", 37, 119, C_DOM)]),
        dict(gene="MEIS2", acc="O14770", ref="MEIS2_TFORF1935", extra=[],
             interpro_blocks=[("MEINOX / HM domain (InterPro 73–186)", 73, 186, C_DOM),
                              ("Homeodomain; TALE (InterPro 274–341)", 274, 341, C_DBD)]),
    ]
    SPECIAL = {"NFYC": "NFYC-3", "MEIS2": "MEIS2-4"}             # highlighted isoform, top row

    def iso_num(rid):
        n = iso_name(rid)
        try: return int(n.split("-")[-1])
        except Exception: return 999

    with panel_style({"font.size": 7}):
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"wspace": 0.30})
        for ax, G in zip(axes, GENES):
            gene = G["gene"]; ref_rid = G["ref"]; L = int(len_of(ref_rid)); cseq = seq_of(ref_rid)
            uni = uni_features(G["acc"])
            dbd_fam = (MT.get(ref_rid, {}).get("DBD", "") or "").strip()
            ipr = G.get("interpro_blocks")
            feats = []
            for ft in (uni.get("features", []) if uni else []):
                layer, col, lab = classify(ft)
                if layer is None:
                    continue
                if layer == "block" and ipr:
                    continue
                s = ft["location"]["start"].get("value"); e = ft["location"]["end"].get("value")
                if s is None or e is None:
                    continue
                if layer == "block" and dbd_fam and dbd_fam.lower() not in ("unknown", "") and dbd_fam.lower() in lab.lower():
                    col = C_DBD
                feats.append((layer, col, lab, int(s), int(e)))
            for (lab, s, e, col) in (ipr or []):
                feats.append(("block", col, lab, int(s), int(e)))
            for (lab, s, e, col) in G["extra"]:
                feats.append(("block", col, lab, int(s), int(e)))

            rids = sorted((rid for rid, r in MT.items() if r.get("gene") == gene), key=iso_num)
            spec_rid = next((r for r in rids if iso_name(r) == SPECIAL[gene]), None)
            rest = sorted((r for r in rids if r not in (spec_rid, ref_rid)), key=iso_num)
            rids = [x for x in (spec_rid, ref_rid) if x] + rest      # highlighted, reference, rest
            NROW = len(rids)
            for ri, rid in enumerate(rids):
                y = (NROW - 1) - ri; H = 0.32; hh = H / 2; is_ref = (rid == ref_rid)
                ret = [(0, L)] if is_ref else retained_blocks(cseq, seq_of(rid))
                for (s, e) in ret:
                    ax.add_patch(Rectangle((s, y - hh), e - s, H, fc=BB, ec=GREY, lw=0.8, zorder=2))
                for layer, col, lab, ds, de in sorted(feats, key=lambda f: 0 if f[0] == "band" else 1):
                    for (s, e) in covered(ret, ds, de):
                        ax.add_patch(Rectangle((s, y - hh), e - s, H, fc=col, ec="none",
                                               zorder=3 if layer == "band" else 4))
                if not is_ref:                                     # deletions: dashed trough + red line + marker
                    th = hh * 0.62
                    for (s, e) in gaps_from(ret, L):
                        ax.add_patch(Rectangle((s, y - th), e - s, 2 * th, fc="none", ec=GREY,
                                               lw=0.7, ls=(0, (3, 2)), zorder=2))
                        ax.plot([s, e], [y, y], color=RED, lw=1.3, zorder=7, solid_capstyle="butt")
                        ax.plot((s + e) / 2, y + th + 0.03, marker="v", color=RED, markersize=4.5, zorder=8)
                pv = psi_of(rid)
                nm = iso_name(rid) + (" (ref)" if is_ref else "")
                ax.text(-0.014 * L, y, nm, ha="right", va="center", fontsize=7,
                        color=BLACK, fontweight="normal" if is_ref else "bold")
                ax.text(L + 0.012 * L, y, f"PSI {pv:.2f}" if pv is not None else "PSI n/a",
                        ha="left", va="center", fontsize=7, color=BLACK)
            topy = NROW - 1; seen = set()
            for layer, col, lab, s, e in feats:
                if layer == "block" and lab and lab not in seen:
                    seen.add(lab)
                    ax.text((s + e) / 2, topy + hh + 0.30, lab.split(" (")[0].split(" —")[0],
                            ha="center", va="bottom", fontsize=5.8, color=col, fontweight="bold")
            ax.set_xlim(-0.26 * L, L * 1.14); ax.set_ylim(-0.55, NROW + 0.25); ax.set_yticks([])
            xt = [1] + list(range(100, L + 1, 100))
            ax.set_xticks(xt); ax.set_xticklabels([str(t) for t in xt], fontsize=6.5, color=BLACK)
            ax.set_xlabel("Amino acid position", fontsize=8)
            ax.text(-0.26 * L, NROW + 0.10, f"{gene}   (UniProt {G['acc']}, {L} aa)",
                    ha="left", va="top", fontsize=9, fontweight="bold", color=BLACK)
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color(BLACK); ax.tick_params(labelsize=6.5, colors=BLACK)

        leg = [Patch(fc=C_DBD, label="DNA-binding domain"),
               Patch(fc=C_DOM, label="other folded domain"),
               Patch(fc=C_IDR, label="disordered region"),
               Patch(fc=RED, label="deletion vs reference"),
               Patch(fc=BB, label="non-domain backbone")]
        lg = fig.legend(handles=leg, ncol=5, fontsize=7, loc="lower center", frameon=False,
                        bbox_to_anchor=(0.5, -0.02), handlelength=1.1, handleheight=1.1)
        for t in lg.get_texts():
            t.set_color(BLACK)
        fig.subplots_adjust(left=0.05, right=0.98, top=0.93, bottom=0.12)
        # The shared legend goes with P, centred under that panel.
        pos = axes[0].get_position()
        lg.set_bbox_to_anchor(((pos.x0 + pos.x1) / 2, -0.02), transform=fig.transFigure)
        save_subset(fig, "fig03_nfyc_domains", keep=[axes[0]], dpi=100)                   # P (+ legend)
        save_subset(fig, "fig03_meis2_domains", keep=[axes[1]], dpi=100, hide=[lg])       # L
    for G, letter in zip(GENES, "PL"):
        cseq = seq_of(G["ref"]); parts = []
        for rid in sorted((r for r, v in MT.items() if v.get("gene") == G["gene"]), key=iso_num):
            if rid == G["ref"]:
                parts.append(f"{iso_name(rid)} reference ({len(cseq)} aa)"); continue
            dels = gaps_from(retained_blocks(cseq, seq_of(rid)), len(cseq))
            parts.append(f"{iso_name(rid)} PSI {psi_of(rid):.2f} del {[(s + 1, e) for s, e in dels]}")
        print(f"{letter}: " + "; ".join(parts))


# =============================================================================
# Panels M, Q -- structural ribbons (layout of the ray-traced images)
# =============================================================================
def panel_MQ():
    from matplotlib.patches import Patch
    from PIL import Image

    HEX_BLUE, HEX_DOM, HEX_GREY = "#1F6E9C", "#D8443C", "#c9c9c9"

    # Q: NF-Y histone fold, crystal (1N1J) and AlphaFold NFYC-3, shared camera
    PA = mpimg.imread(RENDERS / "nfyc_panel_a.png"); PB = mpimg.imread(RENDERS / "nfyc_panel_b.png")

    def alpha_bbox(img):
        a = img[..., 3] if img.shape[2] == 4 else np.ones(img.shape[:2])
        ys, xs = np.where(a > 0.02); return ys.min(), ys.max(), xs.min(), xs.max()

    y0 = min(alpha_bbox(PA)[0], alpha_bbox(PB)[0]); y1 = max(alpha_bbox(PA)[1], alpha_bbox(PB)[1])
    x0 = min(alpha_bbox(PA)[2], alpha_bbox(PB)[2]); x1 = max(alpha_bbox(PA)[3], alpha_bbox(PB)[3])
    pad = 24
    y0 = max(0, y0 - pad); x0 = max(0, x0 - pad)
    y1 = min(PA.shape[0] - 1, y1 + pad); x1 = min(PA.shape[1] - 1, x1 + pad)
    PAc = PA[y0:y1 + 1, x0:x1 + 1]; PBc = PB[y0:y1 + 1, x0:x1 + 1]
    with panel_style():
        fig = plt.figure(figsize=(11.2, 5.3))
        gs = fig.add_gridspec(1, 2, left=0.012, right=0.988, top=0.90, bottom=0.11, wspace=0.03)

        def panel(col, img, title, legend):
            ax = fig.add_subplot(gs[0, col]); ax.imshow(img); ax.set_axis_off()
            ax.set_title(title, fontsize=12, fontweight="bold", loc="center", pad=8)
            handles = [Patch(fc=c, ec="none") for c, _ in legend]
            ax.legend(handles, [t for _, t in legend], fontsize=9, loc="upper right",
                      frameon=False, handlelength=1.1, borderaxespad=0.3, labelspacing=0.35, labelcolor="black")

        panel(0, PAc, "NFYC-1 (ref) + NFYB HFD core",
              [(HEX_BLUE, "NFYB HFD (1N1J)"), (HEX_DOM, "NFYC-1 HFD (1N1J)")])
        panel(1, PBc, "NFYC-3 + NFYB HFD core",
              [(HEX_BLUE, "NFYB HFD (1N1J)"), (HEX_DOM, "NFYC-3 HFD")])
        save(fig, "fig03_nfyc_nfyb_ribbon", dpi=200)

    # M: MEIS2-3 / MEIS2-4 x PBX2, identical camera
    def contentbox(im):
        mask = (im < 200).any(2); ys, xs = np.where(mask); return ys.min(), ys.max(), xs.min(), xs.max()

    imA = np.asarray(Image.open(RENDERS / "meis2_panel_1935.png").convert("RGB")).astype(float)
    imB = np.asarray(Image.open(RENDERS / "meis2_panel_1936.png").convert("RGB")).astype(float)
    bA = contentbox(imA); bB = contentbox(imB); pad = 28
    y0 = max(min(bA[0], bB[0]) - pad, 0); y1 = min(max(bA[1], bB[1]) + pad, imA.shape[0])
    x0 = max(min(bA[2], bB[2]) - pad, 0); x1 = min(max(bA[3], bB[3]) + pad, imA.shape[1])
    a = imA[y0:y1, x0:x1].astype(np.uint8); b = imB[y0:y1, x0:x1].astype(np.uint8)
    with panel_style():
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.6))
        for ax, img, title in [(axes[0], a, "MEIS2-3 (ref) + PBX2"),
                               (axes[1], b, "MEIS2-4 + PBX2")]:
            ax.imshow(img); ax.axis("off")
            ax.set_title(title, fontsize=12.5, fontweight="bold", loc="center", pad=6)
        leg = [Patch(fc=HEX_BLUE, ec="none", label="PBX2"),
               Patch(fc=HEX_DOM, ec="none", label="MEIS2 (MEINOX / HM domain)"),
               Patch(fc=HEX_GREY, ec="none", label="MEIS2 (other / N-terminal)")]
        fig.legend(handles=leg, loc="lower center", ncol=3, fontsize=8.8, frameon=False,
                   bbox_to_anchor=(0.5, -0.02), handlelength=1.3, columnspacing=1.8, labelcolor="black")
        fig.tight_layout(rect=[0, 0.06, 1, 1.0])
        save(fig, "fig03_meis2_pbx2_ribbon", dpi=220)
    print(f"M, Q: ribbon images from {RENDERS.relative_to(ROOT)} (Q crop {PAc.shape[1]}x{PAc.shape[0]} px, "
          f"M crop {a.shape[1]}x{a.shape[0]} px)")


# =============================================================================
# Panels N, R -- AlphaFold3 high-confidence interface contacts
# =============================================================================
def cb_per_residue(cif_lines):
    """One interface point per residue: C-beta, or C-alpha for Gly. Returns {(chain, resid): xyz}."""
    cols, coords, in_loop = [], {}, False
    for line in cif_lines:
        if line.startswith("_atom_site."):
            cols.append(line.strip().split(".")[1]); in_loop = True; continue
        if in_loop and line.startswith("ATOM"):
            f = line.split()
            if len(f) != len(cols):
                continue
            g = dict(zip(cols, f))
            try:
                resid = int(g["label_seq_id"])
            except ValueError:
                continue
            if g["label_atom_id"] == "CB" or (g["label_comp_id"] == "GLY" and g["label_atom_id"] == "CA"):
                coords[(g["label_asym_id"], resid)] = np.array(
                    [float(g["Cartn_x"]), float(g["Cartn_y"]), float(g["Cartn_z"])])
        elif in_loop and line.startswith("#"):
            in_loop = False
    return coords


def hc_contacts(cif_lines, pae_json):
    """Cross-chain residue pairs with C-beta distance < 8 A and min(PAE_ij, PAE_ji) < 5 A."""
    cb_map = cb_per_residue(cif_lines)
    pae = np.array(pae_json["pae"])
    chain = np.array(pae_json["token_chain_ids"]); resid = np.array(pae_json["token_res_ids"])
    cb = np.full((len(chain), 3), np.nan)
    for i in range(len(chain)):
        v = cb_map.get((chain[i], int(resid[i])))
        if v is not None:
            cb[i] = v
    cross = chain[:, None] != chain[None, :]
    dist = np.linalg.norm(cb[:, None, :] - cb[None, :, :], axis=2)
    pae_s = np.minimum(pae, pae.T)
    hc = (dist < 8.0) & cross & (pae_s < 5.0)
    upper = np.triu(np.ones_like(cross), 1).astype(bool)
    return int((hc & upper).sum())


def panel_NR():
    from matplotlib.patches import Patch

    TEAL = "#2B9B81"   # domain-truncated (NFYC-3, MEIS2-4)
    PLUM = "#9F5691"   # intact
    # (isoform, contacts reported in the paper, is_truncated, AlphaFold3 complex)
    NFYC = [("NFYC-1", 185, 0, "NFYC-1_x_NFYB"), ("NFYC-2", 185, 0, "NFYC-2_x_NFYB"),
            ("NFYC-3", 65, 1, "NFYC-3_x_NFYB"), ("NFYC-4", 185, 0, "NFYC-4_x_NFYB"),
            ("NFYC-5", 184, 0, "NFYC-5_x_NFYB"), ("NFYC-6", 184, 0, "NFYC-6_x_NFYB")]
    MEIS2 = [("MEIS2-1", 115, 0, "MEIS2-1_x_PBX2"), ("MEIS2-2", 106, 0, "MEIS2-2_x_PBX2"),
             ("MEIS2-3", 105, 0, "MEIS2-3_x_PBX2"), ("MEIS2-4", 61, 1, "MEIS2-4_x_PBX2"),
             ("MEIS2-5", 103, 0, "MEIS2-5_x_PBX2")]

    # recompute every bar from the bundled AlphaFold3 models and check it against the reported value
    zf = zipfile.ZipFile(AF3_ZIP)
    panels = []
    for title, rows in [("NFYC × NFYB", NFYC), ("MEIS2 × PBX2", MEIS2)]:
        new = []
        for iso, reported, trunc, stem in rows:
            v = hc_contacts(zf.read(f"{stem}.cif").decode().splitlines(), json.loads(zf.read(f"{stem}.pae.json")))
            if v != reported:
                raise ValueError(f"{iso}: recomputed {v} contacts, reported {reported}")
            new.append((iso, v, trunc, stem))
        panels.append((title, new))

    with panel_style():
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8), gridspec_kw={"wspace": 0.26})
        for ax, (title, rows) in zip(axes, panels):
            labels = [r[0] for r in rows]
            vals = [r[1] for r in rows]
            colors = [TEAL if r[2] else PLUM for r in rows]
            ymax = max(vals) * 1.20
            x = np.arange(len(rows))
            ax.bar(x, vals, width=0.64, color=colors, edgecolor="white", lw=0.9, zorder=2)
            for xi, v in zip(x, vals):
                ax.text(xi, v + ymax * 0.015, str(v), ha="center", va="bottom",
                        fontsize=11, fontweight="bold", color="black")
            ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9.8, rotation=45, ha="right")
            ax.set_ylabel("high-confidence interface contacts", fontsize=10.3)
            ax.set_ylim(0, ymax); ax.set_xlim(-0.6, len(rows) - 0.4)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_title(title, loc="left", fontweight="bold", fontsize=11.5, pad=26)
            ax.legend(handles=[Patch(fc=TEAL, ec="none", label="domain-truncated"),
                               Patch(fc=PLUM, ec="none", label="intact")],
                      loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.6,
                      frameon=False, handlelength=1.3, columnspacing=1.6, labelcolor="black")
        save_subset(fig, "fig03_nfyc_nfyb_interface_contacts", keep=[axes[0]], dpi=220)     # R
        save_subset(fig, "fig03_meis2_pbx2_interface_contacts", keep=[axes[1]], dpi=220)    # N
    for (title, rows), letter in zip(panels, "RN"):
        print(f"{letter}: {title} interface contacts: "
              + ", ".join(f"{r[0]} {r[1]}" for r in rows))


def main():
    panel_B()
    panel_CD()
    panel_EFG()
    panel_H()
    panel_J()
    panel_KO()
    panel_LP()
    panel_MQ()
    panel_NR()


if __name__ == "__main__":
    main()
