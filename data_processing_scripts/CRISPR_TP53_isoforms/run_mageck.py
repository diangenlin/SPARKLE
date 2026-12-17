#!/usr/bin/env python3
"""
sgRNA read counts -> MAGeCK RRA gene summaries, HIGH vs LOW reporter bin, one per cell line.

For each of the 9 TP53-isoform reporter lines:

  mageck test -k sgRNA_counts.tsv -t <line>_high_r1,r2,r3 -c <line>_low_r1,r2,r3 \
              --norm-method control --control-sgrna <the 500 (NEG_CONTROL) sgRNAs> \
              --gene-lfc-method median -n <line>_HvL

Treatment = HIGH reporter bin, control = LOW reporter bin, so LFC > 0 means the gene's sgRNAs are
enriched in the HIGH bin (knockout raises the isoform's reporter level). Counts are normalized to the
negative-control sgRNAs; gene LFC = median of its sgRNA LFCs.

Input   (../../data/CRISPR_TP53_isoforms/):
  sgRNA_counts.tsv      sgRNA, Gene, one column per sample
  samples.csv           sample_id, cell_line, fraction (high / low / unsorted)
  sgRNA_library.csv     sgRNA, sequence, gene ('(NEG_CONTROL)' = negative controls)
Output  (../../data/CRISPR_TP53_isoforms/mageck_gene_summary/, or --out-dir):
  <cell_line>_HvL.gene_summary.txt
  with --keep-all, also MAGeCK's sgRNA summary, log and report files

Run from anywhere:
  python run_mageck.py [--out-dir DIR] [--keep-all]
Requires: pandas and MAGeCK 0.5.9.5 (`mageck` on PATH).
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent              # data_processing_scripts/CRISPR_TP53_isoforms/
ROOT = HERE.parents[1]                              # folder holding data/
DIR = ROOT / "data" / "CRISPR_TP53_isoforms"
COUNTS = DIR / "sgRNA_counts.tsv"
SAMPLES = DIR / "samples.csv"
LIBRARY = DIR / "sgRNA_library.csv"


def main():
    ap = argparse.ArgumentParser(description="MAGeCK RRA, HIGH vs LOW, per cell line")
    ap.add_argument("--out-dir", type=Path, default=DIR / "mageck_gene_summary")
    ap.add_argument("--keep-all", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    samples = pd.read_csv(SAMPLES, dtype=str)
    lib = pd.read_csv(LIBRARY)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        neg = tmp / "neg_ctrl_sgRNAs.txt"
        neg.write_text("\n".join(lib.loc[lib.gene == "(NEG_CONTROL)", "sgRNA"]) + "\n")
        for line, s in samples.groupby("cell_line"):
            hi = s.loc[s.fraction == "high", "sample_id"]
            lo = s.loc[s.fraction == "low", "sample_id"]
            prefix = tmp / f"{line}_HvL"
            cmd = ["mageck", "test", "-k", str(COUNTS), "-t", ",".join(hi), "-c", ",".join(lo),
                   "--norm-method", "control", "--control-sgrna", str(neg),
                   "--gene-lfc-method", "median", "-n", str(prefix)]
            print(f"{line}  HIGH = {','.join(hi)}  LOW = {','.join(lo)}", flush=True)
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            keep = tmp.glob(f"{line}_HvL*") if args.keep_all else [Path(f"{prefix}.gene_summary.txt")]
            for f in keep:
                shutil.copyfile(f, args.out_dir / f.name)
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
