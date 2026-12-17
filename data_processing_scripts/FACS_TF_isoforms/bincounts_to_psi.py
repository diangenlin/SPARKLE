#!/usr/bin/env python3
"""
FACS sort-bin read counts -> protein stability index (PSI) per ORF, timepoint and replicate.

For each sort-bin column, counts are normalized to counts per million (CPM) over the 2,955
analyzed ORFs: CPM = count / column total * 1e6. For each ORF, timepoint and replicate:

  PSI = sum_b(b * CPM_b) / sum_b(CPM_b),   b = 1..4

(bin 1 = least stable ... bin 4 = most stable, so PSI is in [1, 4]). PSI is set to missing
when the four raw bin counts sum to < 20, and is rounded to 2 decimals. Steady-state PSI used
in the figures is mean(t0_R1, t0_R2), with both replicates required.

Input   (../../data/FACS_TF_isoforms/):
  TF_isoform_FACS_bin_counts.csv     isoform_name, Ref_ID, gene, Barcode Sequence,
                                     t{0,2,4,6,8,12}_R{1,2}_bin{1-4} (sorted-bin counts),
                                     unsorted_t{0,12}_R{1,2} (pre-sort input; not used here)
Output  (../../data/FACS_TF_isoforms/, or --out):
  TF_isoform_PSI_kinetics.csv        Ref_ID, gene, isoform_name, Barcode Sequence,
                                     t{0,2,4,6,8,12}_R{1,2} (PSI)

Run from anywhere:
  python bincounts_to_psi.py [--out PATH]
Standard library only.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent              # data_processing_scripts/FACS_TF_isoforms/
ROOT = HERE.parents[1]                              # folder holding data/
DIR = ROOT / "data" / "FACS_TF_isoforms"
IN = DIR / "TF_isoform_FACS_bin_counts.csv"

MIN_READS = 20                                      # 4-bin raw sum below this -> missing
ROUND = 2
TPS = ["t0", "t2", "t4", "t6", "t8", "t12"]
REPS = ["R1", "R2"]


def main():
    ap = argparse.ArgumentParser(description="FACS bin counts -> PSI")
    ap.add_argument("--out", type=Path, default=DIR / "TF_isoform_PSI_kinetics.csv")
    args = ap.parse_args()

    with open(IN) as fh:
        rows = list(csv.reader(fh))
    hdr, body = rows[0], rows[1:]
    hi = {c: i for i, c in enumerate(hdr)}

    # sorted-bin columns: t0_R1_bin1 .. t12_R2_bin4
    pat = re.compile(r"^(t\d+)_(R\d)_bin([1-4])$")
    bincols = {}
    for c in hdr:
        mt = pat.match(c)
        if mt:
            bincols.setdefault((mt.group(1), mt.group(2)), {})[int(mt.group(3))] = hi[c]

    # CPM denominators: each bin column's total over the analyzed ORFs
    colsum = {(key, b): sum(int(r[j] or 0) for r in body)
              for key, bins in bincols.items() for b, j in bins.items()}

    def psi_for(r, tp, rep):
        bins = bincols.get((tp, rep))
        if not bins or len(bins) != 4:
            return None
        raw = {b: int(r[bins[b]] or 0) for b in (1, 2, 3, 4)}
        if sum(raw.values()) < MIN_READS:
            return None
        cpm = {b: (raw[b] / colsum[((tp, rep), b)] * 1e6 if colsum[((tp, rep), b)] else 0.0)
               for b in (1, 2, 3, 4)}
        den = sum(cpm.values())
        if den <= 0:
            return None
        return round(sum(b * cpm[b] for b in (1, 2, 3, 4)) / den, ROUND)

    out_cols = ["Ref_ID", "gene", "isoform_name", "Barcode Sequence"] + \
               [f"{tp}_{rep}" for tp in TPS for rep in REPS]
    n_cells = n_na = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")   # LF, matching the repository (.gitattributes eol=lf)
        w.writerow(out_cols)
        for r in body:
            psis = [psi_for(r, tp, rep) for tp in TPS for rep in REPS]
            n_na += psis.count(None)
            n_cells += len(psis) - psis.count(None)
            w.writerow([r[hi[c]] for c in out_cols[:4]] +
                       ["" if p is None else f"{p:.2f}" for p in psis])
    print(f"wrote {args.out}")
    print(f"  ORFs = {len(body)}; PSI values = {n_cells}; missing = {n_na}")


if __name__ == "__main__":
    main()
