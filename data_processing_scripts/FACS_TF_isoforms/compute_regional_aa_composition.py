#!/usr/bin/env python3
"""
Per-isoform amino-acid composition in five protein regions, with steady-state PSI
(input to the region x amino-acid vs stability panel of Figure S10).

Regions per protein:
  full        whole ORF protein
  N50         first 50 residues        (proteins >= 50 aa)
  C50         last 50 residues         (proteins >= 50 aa)
  IDR         residues in intrinsically disordered regions (metapredict disorder >= 0.5)
  structured  residues not in IDRs
A region's composition is computed only when it has >= 20 residues (N50 / C50: protein >= 50 aa).
Composition = fraction of each of the 20 standard amino acids within the region.

Cohort: ORFs with steady-state PSI, i.e. both t0 replicates present (n = 2,301);
t0_PSI = mean(t0_R1, t0_R2). Protein sequences are the master table's `protein_sequence`
(standard code, terminal stop removed, near-cognate CTG/ATA/ATT starts set to Met).

Input   (../../data/):
  FACS_TF_isoforms/TF_isoform_PSI_kinetics.csv       t0_R1, t0_R2
  TF_isoform_master_table.csv                         gene, TFORF_ID, protein_sequence
Output  (../../data/FACS_TF_isoforms/, or --out-dir):
  TF_isoform_regional_aa_composition.csv
      Ref_ID, gene, TFORF_ID, length, idr_len, struct_len, t0_PSI,
      <region>__<AA> for region in {full, N50, C50, IDR, structured} and the 20 amino acids
  TF_isoform_regional_aa_composition.metadata.json   inputs (SHA-256), parameters, versions

Run from anywhere:
  python compute_regional_aa_composition.py [--out-dir DIR]
Requires: numpy, pandas, scipy, metapredict (V3 network; the published table used 3.0.2).
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import scipy
import metapredict as meta

HERE = Path(__file__).resolve().parent              # data_processing_scripts/FACS_TF_isoforms/
ROOT = HERE.parents[1]                              # folder holding data/
DATA = ROOT / "data"
PSI_CSV = DATA / "FACS_TF_isoforms" / "TF_isoform_PSI_kinetics.csv"
MASTER = DATA / "TF_isoform_master_table.csv"
STEM = "TF_isoform_regional_aa_composition"

AA = list("AVLIMFYWCGPSTNQHKRDE")                    # aliphatic | aromatic | special | polar | basic | acidic
STD = set("ACDEFGHIKLMNPQRSTVWY")
MIN_REGION = 20
WIN = 50
IDR_THRESHOLD = 0.5
BATCH = 500


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def composition(sub):
    """20-amino-acid fraction vector of a residue string; None if shorter than MIN_REGION."""
    n = len(sub)
    if n < MIN_REGION:
        return None
    return {a: sub.count(a) / n for a in AA}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out-dir", type=Path, default=DATA / "FACS_TF_isoforms")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # steady-state cohort: both t0 replicates present
    m = pd.read_csv(PSI_CSV)
    m["Ref_ID"] = m.Ref_ID.astype(str).str.strip()
    m = m[m.t0_R1.notna() & m.t0_R2.notna()].copy()
    m["t0_PSI"] = m[["t0_R1", "t0_R2"]].mean(axis=1)
    psi = m.set_index("Ref_ID").t0_PSI.to_dict()

    mt = pd.read_csv(MASTER, usecols=["Ref_ID", "gene", "TFORF_ID", "protein_sequence"])
    mt["Ref_ID"] = mt.Ref_ID.astype(str).str.strip()
    recs, flt = [], dict(not_in_cohort=0, no_sequence=0, nonstandard_aa=0, prot_lt5=0)
    for r in mt.itertuples():
        if r.Ref_ID not in psi:
            flt["not_in_cohort"] += 1; continue
        prot = r.protein_sequence
        if not isinstance(prot, str) or not prot.strip():
            flt["no_sequence"] += 1; continue
        prot = prot.strip().rstrip("*")
        if len(prot) < 5:
            flt["prot_lt5"] += 1; continue
        if set(prot) - STD:
            flt["nonstandard_aa"] += 1; continue
        recs.append((r.Ref_ID, r.gene, r.TFORF_ID, prot))
    print(f"[input] {len(recs)} ORFs (protein_sequence + t0_PSI); filtered: {flt}")

    # per-residue disorder (metapredict, batched)
    seqs = [x[3] for x in recs]
    dis = {}
    for i in range(0, len(seqs), BATCH):
        for seq, arr in meta.predict_disorder_batch(seqs[i:i + BATCH]):
            dis[seq] = np.asarray(arr)
        print(f"  disorder {min(i + BATCH, len(seqs))}/{len(seqs)}")

    rows = []
    for ref, gene, tforf, prot in recs:
        idr_mask = dis[prot] >= IDR_THRESHOLD
        res = np.array(list(prot))
        idr_seq, struct_seq = "".join(res[idr_mask]), "".join(res[~idr_mask])
        L = len(prot)
        regions = {"full": prot,
                   "N50": prot[:WIN] if L >= WIN else None,
                   "C50": prot[-WIN:] if L >= WIN else None,
                   "IDR": idr_seq,
                   "structured": struct_seq}
        row = dict(Ref_ID=ref, gene=gene, TFORF_ID=tforf, length=L,
                   idr_len=len(idr_seq), struct_len=len(struct_seq), t0_PSI=psi[ref])
        for rname, rseq in regions.items():
            c = composition(rseq) if rseq is not None else None
            for a in AA:
                row[f"{rname}__{a}"] = c[a] if c is not None else np.nan
        rows.append(row)

    out = pd.DataFrame(rows)
    csv_path = args.out_dir / f"{STEM}.csv"
    out.to_csv(csv_path, index=False)
    print(f"[output] {len(out)} ORFs -> {csv_path}")
    for rname in ["full", "N50", "C50", "IDR", "structured"]:
        print(f"  region {rname:11s}: {int(out[f'{rname}__A'].notna().sum())} ORFs with a composition")

    meta_json = {
        "description": "Per-isoform amino-acid composition in 5 protein regions + steady-state PSI; "
                       "input to the Figure S10 region x amino-acid panel.",
        "library": "TF ORF library, 2,955 ORFs",
        "n_isoforms": len(out),
        "cohort": "ORFs with steady-state PSI (both t0 replicates present)",
        "inputs": {
            PSI_CSV.name: {"role": "steady-state PSI", "sha256_16": sha16(PSI_CSV)},
            MASTER.name: {"role": "gene, TFORF_ID, protein_sequence", "sha256_16": sha16(MASTER)},
        },
        "method": {
            "composition": "per-amino-acid fraction within each region, from master protein_sequence",
            "disorder": f"metapredict per-residue disorder; IDR = residues with disorder >= {IDR_THRESHOLD}, "
                        "structured = complement",
            "regions": ["full", "N50", "C50", "IDR", "structured"],
            "t0_PSI": "mean(t0_R1, t0_R2), both replicates required",
        },
        "params": {"idr_threshold": IDR_THRESHOLD, "WIN": WIN, "MIN_REGION": MIN_REGION},
        "filters": flt,
        "versions": {"metapredict": importlib.metadata.version("metapredict"),
                     "python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
    }
    with open(args.out_dir / f"{STEM}.metadata.json", "w") as fh:
        json.dump(meta_json, fh, indent=2)
    print(f"[meta] -> {args.out_dir / (STEM + '.metadata.json')}")


if __name__ == "__main__":
    main()
