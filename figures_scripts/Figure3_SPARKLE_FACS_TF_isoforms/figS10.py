#!/usr/bin/env python3
"""
Figure S10 -- steady-state stability (FACS PSI) across the TF ORF library.

Generates five Illustrator-editable PDFs:

  figS10_psi_distribution_reference_vs_alternative.pdf   (A) steady-state PSI histograms
                                                              (0.1 bins), reference (top) vs
                                                              alternative (bottom), median dashed;
                                                              no_uniprot ORFs excluded
  figS10_within_gene_psi_range.pdf                        (B) within-gene PSI range (max - min)
                                                              over genes with >= 2 measured
                                                              isoforms, median dashed
  figS10_tissue_enriched_isoform_psi.pdf                  (C) PSI of GTEx tissue-enriched isoforms
                                                              (expression > 2x the isoform's
                                                              cross-tissue mean and > 1 TPM),
                                                              tissues with >= 15 such isoforms,
                                                              grouped by organ system as in S3;
                                                              fill = median PSI; black box and
                                                              whiskers with '*' above =
                                                              BH-FDR < 0.05 (Mann-Whitney vs all)
  figS10_go_enrichment_stable_unstable.pdf                (D) GO Biological Process enrichment of
                                                              unstable (gene PSI < 2) and stable
                                                              (gene PSI >= 3) genes vs the library:
                                                              log2 fold enrichment, top 7 terms per
                                                              side, '*' = BH-FDR < 0.05 (one-sided
                                                              Fisher); gene PSI = mean over all of
                                                              the gene's isoforms
  figS10_regional_aa_composition_vs_psi.pdf               (E) Spearman rho between amino-acid
                                                              composition and PSI in five regions
                                                              (full ORF, N-terminal 50, C-terminal
                                                              50, predicted IDR, predicted ordered);
                                                              dot area = -log10 BH-FDR over all
                                                              region x amino-acid tests, ring =
                                                              FDR < 0.05

Steady-state PSI = mean(t0_R1, t0_R2); only ORFs with both replicates are used (2,301 ORFs).
PSI ranges from 1 (least stable sort bin) to 4 (most stable).

Input   (../../data/):
  TF_isoform_master_table.csv                                  category, length (A, C)
  FACS_TF_isoforms/TF_isoform_PSI_kinetics.csv                 t0_R1, t0_R2 (A-D)
  OPS_TF_isoforms/TF_isoform_gtex_expression.csv               GTEx tissue expression (C); ORFs
                                                               with gtex_match_status == "mapped"
  FACS_TF_isoforms/external/GO_Biological_Process_2021.txt     Enrichr GO BP 2021 gene sets (D)
  FACS_TF_isoforms/TF_isoform_regional_aa_composition.csv      per-region composition + PSI (E)
Output  (../../figures_output/Figure_S10/)

Run from anywhere:
  python figS10.py
Requires: numpy, pandas, scipy, matplotlib.
"""
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42          # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy import stats
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent             # figures_scripts/Figure3_SPARKLE_FACS_TF_isoforms/
ROOT = HERE.parents[1]                             # folder holding data/, figures_output/
DATA = ROOT / "data"
OUT_DIR = ROOT / "figures_output" / "Figure_S10"

MASTER = DATA / "TF_isoform_master_table.csv"
PSI_TABLE = DATA / "FACS_TF_isoforms" / "TF_isoform_PSI_kinetics.csv"
GTEX = DATA / "OPS_TF_isoforms" / "TF_isoform_gtex_expression.csv"
GO_BP = DATA / "FACS_TF_isoforms" / "external" / "GO_Biological_Process_2021.txt"
REGIONAL = DATA / "FACS_TF_isoforms" / "TF_isoform_regional_aa_composition.csv"

sys.dont_write_bytecode = True                     # no __pycache__ beside the scripts
sys.path.insert(0, str(HERE.parent))               # figures_scripts/pubfig_style.py
from pubfig_style import apply_illustrator_rc, savefig_illustrator  # noqa: E402

# Liberation Sans is metric-compatible with Arial; swap to Arial in Illustrator
# without changing the layout.
FONT = "Liberation Sans"

# ── Constants ─────────────────────────────────────────────────────────────────
BLUE, RED = "#1F6E9C", "#D8443C"                   # A: reference (blue) vs alternative (red); B: blue
RC_THIN = {"font.size": 6, "axes.linewidth": 0.5, "lines.linewidth": 0.5,
           "xtick.major.width": 0.5, "ytick.major.width": 0.5}

ORGANS = ["Brain", "Peripheral nerve", "Endocrine", "Cardiovascular", "Blood/Immune",
          "Respiratory", "Digestive", "Urinary", "Reproductive", "Adipose/Breast",
          "Muscle/Skin", "Other"]                   # same grouping, order and colours as figS03
SYSCOL = dict(zip(ORGANS, ["#d8443c", "#aa7aa1", "#1f6e9c", "#2b9b81", "#fe9b00",
                           "#633372", "#92c051", "#9f5691", "#f4c40f", "#e6a2a6",
                           "#9b3441", "#bbbbbb"]))
GTEX_META = {"TFORF_ID", "isoform_name", "gene", "category", "gtex_match_status", "matched_gene",
             "n_tx", "ensts", "cross_gene"}        # non-tissue columns of the GTEx table

AA = list("AVLIMFYWCGPSTNQHKRDE")
AA_GROUPS = [("Aliphatic", 0, 5), ("Aromatic", 5, 8), ("Special", 8, 11),
             ("Polar", 11, 15), ("Basic", 15, 18), ("Acidic", 18, 20)]
REGIONS = ["full", "N50", "C50", "IDR", "structured"]
RLAB = {"full": "Full ORF", "N50": "N-term (50)", "C50": "C-term (50)",
        "IDR": "IDR\n(pred. disord.)", "structured": "Structured\n(pred. ordered)"}


def set_style():
    apply_illustrator_rc(font=FONT)


def bh_fdr(p):
    """Benjamini-Hochberg FDR (NaNs preserved)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    n = pv.size
    order = np.argsort(pv)
    q = np.minimum.accumulate((pv[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    adj = np.empty(n)
    adj[order] = np.clip(q, 0, 1)
    out[ok] = adj
    return out


def load_steady_state():
    """ORFs with both t0 replicates; PSI = mean(t0_R1, t0_R2)."""
    m = pd.read_csv(PSI_TABLE)
    m["Ref_ID"] = m.Ref_ID.astype(str).str.strip()
    m = m.dropna(subset=["t0_R1", "t0_R2"]).copy()
    m["gene"] = m.gene.astype(str).str.upper()
    m["PSI"] = m[["t0_R1", "t0_R2"]].mean(axis=1)
    return m


def load_master(cols):
    mt = pd.read_csv(MASTER, usecols=["Ref_ID"] + cols)
    mt["Ref_ID"] = mt.Ref_ID.astype(str).str.strip()
    return mt


# ── Panel A: PSI distribution, reference vs alternative ───────────────────────
def panel_a(ss):
    order = ["reference", "alternative"]
    m = ss.merge(load_master(["category", "length"]), on="Ref_ID", how="left")
    n_nouni = int((m.category == "no_uniprot").sum())
    m = m[m.category != "no_uniprot"].copy()
    G = {c: m[m.category == c] for c in order}
    _, p_raw = mannwhitneyu(G["reference"].PSI, G["alternative"].PSI, alternative="two-sided")
    rho_len = spearmanr(m.PSI, m.length)[0]
    X = np.log(m.length.values)
    b1, b0 = np.polyfit(X, m.PSI.values, 1)
    m["resid"] = m.PSI.values - (b0 + b1 * X)
    G = {c: m[m.category == c] for c in order}
    _, p_resid = mannwhitneyu(G["reference"].resid, G["alternative"].resid, alternative="two-sided")

    bins = np.arange(1.0, 4.0 + 1e-9, 0.1)
    with plt.rc_context(RC_THIN):
        fig, axes = plt.subplots(2, 1, figsize=(5.6, 5.2), sharex=True, sharey=True,
                                 gridspec_kw=dict(hspace=0.16))
        for ax, grp, color in [(axes[0], "reference", BLUE), (axes[1], "alternative", RED)]:
            x = G[grp]["PSI"].dropna().values
            ax.hist(x, bins=bins, histtype="bar", facecolor=color, edgecolor=color, lw=0.5, alpha=0.45, zorder=3)
            ax.axvline(np.median(x), color="black", lw=0.5, ls="--", zorder=6)
            ax.set_ylabel("number of ORFs", fontsize=6)
            ax.set_yticks([0, 20, 40, 60, 80])
            ax.text(0.03, 0.84, f"{grp}  (n={len(x)})\nmedian PSI = {np.median(x):.2f}", transform=ax.transAxes,
                    color=color, fontweight="bold", fontsize=6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axes[1].set_xlabel("steady-state PSI", fontsize=6)
        fig.subplots_adjust(left=0.13, right=0.97, top=0.97, bottom=0.11)
        savefig_illustrator(fig, OUT_DIR / "figS10_psi_distribution_reference_vs_alternative", formats=("pdf",))
        plt.close(fig)

    print(f"A: {n_nouni} no_uniprot ORFs excluded")
    for c in order:
        print(f"   {c:14} n = {len(G[c]):5}  genes = {G[c].gene.nunique()}  median PSI = {G[c].PSI.median():.3f}  "
              f"median length = {G[c].length.median():.0f}")
    print(f"   reference vs alternative Mann-Whitney p = {p_raw:.3e}; PSI ~ length Spearman rho = {rho_len:.3f}; "
          f"length-residualized p = {p_resid:.3e}")
    return {"reference": G["reference"].PSI.values, "alternative": G["alternative"].PSI.values,
            "p_raw": p_raw, "rho_len": rho_len, "p_resid": p_resid}


# ── Panel B: within-gene PSI range ────────────────────────────────────────────
def panel_b(ss):
    g = ss.groupby("gene")["PSI"].agg(["size", "min", "max"])
    gm = g[g["size"] >= 2].copy()
    gm["range"] = gm["max"] - gm["min"]
    med = gm["range"].median()
    with plt.rc_context(RC_THIN):
        fig, ax = plt.subplots(figsize=(4.4, 3.7))
        ax.hist(gm["range"], bins=np.arange(0, 3.01, 0.1), color=BLUE, alpha=0.5, edgecolor=BLUE, lw=0.5)
        ax.axvline(med, color="black", ls="--", lw=0.5)
        ax.text(med + 0.06, ax.get_ylim()[1] * 0.92, f"median = {med:.2f}", fontsize=6)
        ax.set_xlabel("within-gene PSI range (max - min)", fontsize=6)
        ax.set_ylabel("number of genes", fontsize=6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        savefig_illustrator(fig, OUT_DIR / "figS10_within_gene_psi_range", formats=("pdf",))
        plt.close(fig)
    print(f"B: {len(gm)} genes with >= 2 isoforms; median within-gene range = {med:.3f}")
    return {"range": gm["range"], "median": med}


# ── Panel C: PSI of GTEx tissue-enriched isoforms ─────────────────────────────
def organ_of(t):
    """Organ system of a GTEx tissue name (as in figS03)."""
    if t.startswith("Brain"):
        return "Brain"
    if t.startswith("Nerve"):
        return "Peripheral nerve"
    if t == "Pituitary" or t in ("Adrenal_Gland", "Thyroid"):
        return "Endocrine"
    if t.startswith("Heart") or t.startswith("Artery"):
        return "Cardiovascular"
    if t in ("Whole_Blood", "Spleen") or "lymphocyte" in t:
        return "Blood/Immune"
    if t == "Lung":
        return "Respiratory"
    if (t.startswith(("Esophagus", "Colon", "Stomach", "Small_Intestine"))
            or t in ("Liver", "Pancreas", "Minor_Salivary_Gland")):
        return "Digestive"
    if t.startswith(("Kidney", "Bladder")):
        return "Urinary"
    if (t in ("Testis", "Prostate", "Ovary", "Uterus", "Vagina", "Fallopian_Tube")
            or t.startswith("Cervix")):
        return "Reproductive"
    if t.startswith(("Breast", "Adipose")):
        return "Adipose/Breast"
    if t.startswith(("Muscle", "Skin")) or "fibroblast" in t:
        return "Muscle/Skin"
    return "Other"


def panel_c(ss):
    cat = load_master(["category"])
    keep = set(cat[cat.category.isin(["reference", "alternative"])].Ref_ID)
    psi = ss[ss.Ref_ID.isin(keep)].drop_duplicates("Ref_ID").set_index("Ref_ID").PSI

    G = pd.read_csv(GTEX)
    G = G[G.gtex_match_status == "mapped"].copy()            # ORFs whose protein matches a GTEx transcript
    G["Ref_ID"] = G.Ref_ID.astype(str).str.strip()
    G = G.set_index("Ref_ID")
    P = G[[c for c in G.columns if c not in GTEX_META]].apply(pd.to_numeric, errors="coerce")
    P = P.loc[P.index.isin(psi.index)]
    psi = psi.reindex(P.index)
    gmed = psi.median()
    mean = P.mean(axis=1)                                     # per-isoform cross-tissue mean
    rows = []
    for t in P.columns:
        enr = (P[t] > 2 * mean) & (P[t] > 1)
        pe = psi[enr].dropna()
        if len(pe) < 15:
            continue
        rows.append(dict(tissue=t, n=len(pe), med=pe.median(), vals=pe.values,
                         members=tuple(pe.index), p=mannwhitneyu(pe, psi.dropna())[1]))
    r = pd.DataFrame(rows)
    r["fdr"] = bh_fdr(r.p.values)
    r["sig"] = r.fdr < 0.05
    r["sysname"] = r.tissue.map(organ_of)
    r["sysord"] = r.sysname.map(ORGANS.index)
    r = r.sort_values(["sysord", "med"]).reset_index(drop=True)

    span = max(gmed - r.med.min(), r.med.max() - gmed)
    norm = Normalize(vmin=gmed - span, vmax=gmed + span)
    cmap = cm.RdBu_r
    with plt.rc_context(RC_THIN):
        fig, ax = plt.subplots(figsize=(0.235 * len(r) + 1.8, 4.9))
        pos = np.arange(len(r))
        bp = ax.boxplot([row.vals for _, row in r.iterrows()], orientation="vertical", positions=pos, widths=0.64,
                        patch_artist=True, showfliers=False, medianprops=dict(color="black", lw=0.5),
                        whiskerprops=dict(color="0.55", lw=0.5), capprops=dict(color="0.55", lw=0.5))
        for box, row in zip(bp["boxes"], r.itertuples()):
            box.set_facecolor(cmap(norm(row.med)))
            box.set_edgecolor("black" if row.sig else "0.6")
            box.set_linewidth(0.5)
        for i, row in enumerate(r.itertuples()):
            if row.sig:                                       # black whiskers/caps, '*' above the upper whisker
                for ln in bp["whiskers"][2 * i:2 * i + 2] + bp["caps"][2 * i:2 * i + 2]:
                    ln.set_color("black")
                top = max(bp["caps"][2 * i + 1].get_ydata())
                ax.text(i, top + 0.03, "*", ha="center", va="bottom", fontsize=8, color="black")
        ax.axhline(gmed, color="0.3", ls="--", lw=0.5, zorder=0)
        ax.set_xticks(pos)
        ax.set_xticklabels([f"{t.replace('_', ' ')[:24]} (n={n})" for t, n in zip(r.tissue, r.n)],
                           fontsize=6, rotation=90, ha="center", va="top")
        ax.set_xlim(-0.6, len(r) - 0.4)
        ax.set_ylim(1, 5)
        ax.set_ylabel("PSI of tissue-enriched isoforms\n(unstable <-> stable)", fontsize=6)
        ax.tick_params(axis="both", width=0.5)
        # contiguous anatomical-system blocks -> coloured band across the top
        blocks, i, sq = [], 0, r.sysname.tolist()
        while i < len(sq):
            j = i
            while j < len(sq) and sq[j] == sq[i]:
                j += 1
            blocks.append((i, j, sq[i]))
            i = j
        trans = ax.get_xaxis_transform()
        for a, b, name in blocks:
            if a > 0:
                ax.axvline(a - 0.5, color="0.88", lw=0.5, zorder=0)
            ax.add_patch(Rectangle((a - 0.5, 1.005), (b - a), 0.035, transform=trans,
                                   facecolor=SYSCOL[name], edgecolor="white", lw=0.5,
                                   clip_on=False, zorder=5))
            ax.text((a + b - 1) / 2, 1.05 if b - a > 1 else 1.10, name, transform=trans, rotation=0, fontsize=6, ha="center",
                    va="bottom", color=SYSCOL[name], clip_on=False)
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, fraction=0.015, pad=0.015)
        cb.outline.set_visible(False)
        cb.set_label("median PSI", fontsize=6)
        cb.ax.tick_params(labelsize=6, width=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        savefig_illustrator(fig, OUT_DIR / "figS10_tissue_enriched_isoform_psi", formats=("pdf",))
        plt.close(fig)
    print(f"C: {len(psi)} isoforms with PSI and GTEx expression; median PSI = {gmed:.3f}; "
          f"{len(r)} tissues shown, {int(r.sig.sum())} with FDR < 0.05: {r[r.sig].tissue.tolist()}")
    return {"r": r, "gmed": gmed, "n_iso": len(psi)}


# ── Panel D: GO Biological Process enrichment of unstable / stable genes ──────
def go_term_short(t):
    if len(t) <= 34:
        return t
    w = textwrap.wrap(t, width=32)
    return "\n".join(w[:2]) if len(w) <= 2 else w[0] + "\n" + " ".join(w[1:])


def panel_d(ss):
    unstable, stable = "#1f6e9c", "#d8443c"
    gene_psi = ss.groupby("gene").PSI.mean()                  # gene PSI = mean over all of its isoforms
    raw = [(l.split("\t")[0].rsplit(" (GO:", 1)[0], set(x.split(",")[0].upper() for x in l.split("\t")[2:] if x))
           for l in GO_BP.read_text().strip().split("\n")]
    cg = gene_psi.copy()
    cg.index = cg.index.str.upper()
    lib = set(cg.index)
    N = len(lib)
    uns, sta = set(cg[cg < 2].index), set(cg[cg >= 3].index)
    rows = []
    for term, mem in raw:
        mm = mem & lib
        K = len(mm)
        if not (5 <= K <= 300):
            continue
        ku, ks = len(mm & uns), len(mm & sta)
        l2u = np.log2(((ku + 0.5) / len(uns)) / ((K + 0.5) / N))
        l2s = np.log2(((ks + 0.5) / len(sta)) / ((K + 0.5) / N))
        pu = fisher_exact([[ku, len(uns) - ku], [K - ku, (N - len(uns)) - (K - ku)]], alternative="greater")[1]
        ps = fisher_exact([[ks, len(sta) - ks], [K - ks, (N - len(sta)) - (K - ks)]], alternative="greater")[1]
        rows.append(dict(Term=term, K=K, k_uns=ku, k_sta=ks, l2fe_uns=l2u, l2fe_sta=l2s, p_uns=pu, p_sta=ps))
    R = pd.DataFrame(rows)
    R["q_uns"] = bh_fdr(R.p_uns.values)
    R["q_sta"] = bh_fdr(R.p_sta.values)

    u = R[R.l2fe_uns > 0].sort_values("p_uns").head(7).copy()
    s = R[R.l2fe_sta > 0].sort_values("p_sta").head(7).copy()
    P = pd.concat([s.sort_values("l2fe_sta", ascending=False), u.sort_values("l2fe_uns")]).reset_index(drop=True)
    y = np.arange(len(P))
    h = 0.34
    mx = np.abs(np.r_[P.l2fe_uns.values, P.l2fe_sta.values]).max() * 1.16
    with plt.rc_context(RC_THIN):
        fig, ax = plt.subplots(figsize=(8.8, 5.6))
        ax.barh(y, P.l2fe_uns, height=h, color=unstable, edgecolor="white", lw=0.5, zorder=2)
        ax.barh(y, P.l2fe_sta, height=h, color=stable, edgecolor="white", lw=0.5, zorder=2)
        for yi, row in zip(y, P.itertuples()):               # '*' at the bar tip when that side is FDR < 0.05
            for val, q, col in ((row.l2fe_uns, row.q_uns, unstable), (row.l2fe_sta, row.q_sta, stable)):
                if q < 0.05:
                    ax.text(val + (0.04 * mx if val >= 0 else -0.04 * mx), yi, "*", ha="left" if val >= 0 else "right",
                            va="center", fontsize=6, color=col, fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels([go_term_short(t) for t in P.Term], fontsize=6)
        ax.invert_yaxis()
        ax.axvline(0, color="0.4", lw=0.5, zorder=3)
        ax.set_xlim(-mx, mx)
        ax.set_ylim(len(P) - 0.4, -0.6)
        ax.set_xlabel("log2 fold enrichment vs TF library    (negative = depleted)", fontsize=6)
        ax.tick_params(width=0.5)
        ax.legend(handles=[Patch(facecolor=unstable, label="unstable group (PSI<2)"),
                           Patch(facecolor=stable, label="stable group (PSI≥3)")],
                  fontsize=6, frameon=False, loc="lower right")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        savefig_illustrator(fig, OUT_DIR / "figS10_go_enrichment_stable_unstable", formats=("pdf",))
        plt.close(fig)
    print(f"D: {N} genes ({len(uns)} unstable PSI < 2, {len(sta)} stable PSI >= 3); {len(R)} GO terms tested")
    print(f"   unstable FDR < 0.05: {list(R[(R.l2fe_uns > 0) & (R.q_uns < 0.05)].sort_values('q_uns').Term)}")
    print(f"   stable   FDR < 0.05: {list(R[(R.l2fe_sta > 0) & (R.q_sta < 0.05)].sort_values('q_sta').Term)}")
    return {"R": R, "P": P, "n_uns": len(uns), "n_sta": len(sta)}


# ── Panel E: regional amino-acid composition vs PSI ───────────────────────────
def panel_e():
    df = pd.read_csv(REGIONAL)
    psi = df["t0_PSI"].values
    rho = np.full((len(REGIONS), len(AA)), np.nan)
    pval = np.full((len(REGIONS), len(AA)), np.nan)
    for i, reg in enumerate(REGIONS):
        for j, a in enumerate(AA):
            x = df[f"{reg}__{a}"].values
            ok = np.isfinite(x) & np.isfinite(psi)
            if ok.sum() < 30 or np.ptp(x[ok]) == 0:          # >= 30 observations, non-constant composition
                continue
            rho[i, j], pval[i, j] = stats.spearmanr(x[ok], psi[ok])
    fdr = bh_fdr(pval.flatten()).reshape(pval.shape)
    neglogfdr = -np.log10(np.clip(fdr, 1e-12, 1))

    vmax, smax = 0.30, 6.0                                    # rho colour range; -log10 FDR cap for dot area
    cmap = plt.get_cmap("RdBu_r")
    norm = Normalize(vmin=-vmax, vmax=vmax)

    def area(nl):
        return 20 + 230 * (np.clip(nl, 0, smax) / smax)

    with plt.rc_context({"font.size": 6, "axes.linewidth": 0.5}):
        fig, ax = plt.subplots(figsize=(10.4, 4.4))
        for i in range(len(REGIONS)):
            for j in range(len(AA)):
                if np.isfinite(rho[i, j]):
                    ax.scatter(j, i, s=area(neglogfdr[i, j]), c=[cmap(norm(rho[i, j]))], edgecolors="none", zorder=3)
        sig = fdr < 0.05
        ys, xs = np.where(sig)
        ax.scatter(xs, ys, s=area(neglogfdr[sig]), facecolors="none", edgecolors="#000", linewidths=0.5, zorder=4)
        ax.set_xticks(range(len(AA)))
        ax.set_xticklabels(AA, fontsize=6)
        ax.set_yticks(range(len(REGIONS)))
        ax.set_yticklabels([RLAB[r] for r in REGIONS], fontsize=6)
        ax.set_ylim(len(REGIONS) - 0.5, -0.5)                 # full ORF on top
        ax.set_xlim(-0.6, len(AA) - 0.4)
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0)
        ytop = -0.72                                          # amino-acid group brackets on top
        for gname, a, b in AA_GROUPS:
            ax.plot([a - 0.35, b - 0.65], [ytop, ytop], color="#888", lw=0.5, clip_on=False)
            ax.text((a + b - 1) / 2, ytop - 0.14, gname, ha="center", va="bottom", fontsize=6, color="#555", clip_on=False)
        cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.022, pad=0.02,
                          ticks=[-vmax, 0, vmax])
        cb.outline.set_visible(False)
        cb.set_label("Spearman ρ  (composition vs stability)", fontsize=6)
        cb.ax.tick_params(labelsize=6, width=0.5)
        handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor="#bbb", markeredgecolor="none",
                          markersize=2 * np.sqrt(area(v) / np.pi), label=f"{v:g}") for v in [1, 3, 6]]
        leg = ax.legend(handles=handles, title="-log10 FDR", loc="upper left", bbox_to_anchor=(1.14, 1.02),
                        fontsize=6, title_fontsize=6, labelspacing=1.3, handletextpad=0.7, frameon=False, borderpad=0.4)
        ax.add_artist(leg)
        ax.text(1.14, 0.34, "○ ring = FDR<0.05", transform=ax.transAxes, fontsize=6, color="#333")
        fig.tight_layout(rect=[0, 0, 0.99, 0.86])
        savefig_illustrator(fig, OUT_DIR / "figS10_regional_aa_composition_vs_psi", formats=("pdf",),
                            bbox_inches=None)
        plt.close(fig)
    n_sig = int(np.nansum(fdr < 0.05))
    print(f"E: {len(df)} isoforms; {int(np.isfinite(rho).sum())}/{rho.size} region x amino-acid tests; "
          f"{n_sig} with FDR < 0.05")
    return {"rho": rho, "pval": pval, "fdr": fdr}


def main():
    set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ss = load_steady_state()
    return {"A": panel_a(ss), "B": panel_b(ss), "C": panel_c(ss), "D": panel_d(ss), "E": panel_e()}


if __name__ == "__main__":
    main()
