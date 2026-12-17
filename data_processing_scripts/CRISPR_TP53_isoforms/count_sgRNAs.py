#!/usr/bin/env python3
"""
FASTQ -> sgRNA read-count matrix for the TP53-isoform CRISPR screens (both screens, 72 samples).

Reads carry a variable 5' offset (0-8 nt), the U6 promoter end ...GAAACACCG, the 20-nt spacer and
the scaffold GTTTTAGAGC... Each read is anchored on the 7-mer AACACCG immediately 5' of the spacer
and the next 20 nt are matched to the library:

  1. exact match;
  2. otherwise, if the 20-mer has no N: a unique library guide at Hamming distance 1 (20-mers within
     1 mismatch of two guides are ambiguous and dropped);
  3. otherwise, if the 20-mer has exactly one N: the unique guide matching one of the four bases.

Reads without the anchor, or with < 20 nt after it, are not counted.

Input   (../../data/CRISPR_TP53_isoforms/):
  sgRNA_library.csv     sgRNA, sequence, gene
  samples.csv           sample_id, ..., fastq (file name of the sample's FASTQ)
  FASTQ files           in --fastq-dir
Output  (../../data/CRISPR_TP53_isoforms/, or --out):
  sgRNA_counts.tsv      sgRNA, Gene, one column per sample (samples.csv order)

Run from anywhere:
  python count_sgRNAs.py --fastq-dir DIR [--workers N] [--out PATH]
Requires: pandas.
"""
import argparse
import gzip
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent              # data_processing_scripts/CRISPR_TP53_isoforms/
ROOT = HERE.parents[1]                              # folder holding data/
DIR = ROOT / "data" / "CRISPR_TP53_isoforms"
LIBRARY = DIR / "sgRNA_library.csv"
SAMPLES = DIR / "samples.csv"

ANCHOR = "AACACCG"
GLEN = 20
BASES = "ACGT"
AMBIG = "__AMBIG__"

_LIB = {}


def load_library(path):
    lib = pd.read_csv(path)
    exact = dict(zip(lib.sequence, lib.sgRNA))
    ham1 = {}
    for seq, gid in exact.items():
        for i, orig in enumerate(seq):
            for b in BASES:
                if b == orig:
                    continue
                var = seq[:i] + b + seq[i + 1:]
                if var in exact:
                    continue
                if var in ham1 and ham1[var] != gid:
                    ham1[var] = AMBIG
                elif var not in ham1:
                    ham1[var] = gid
    return lib, exact, ham1


def resolve_single_n(g, exact):
    j = g.index("N")
    hits = {exact[g[:j] + b + g[j + 1:]] for b in BASES if g[:j] + b + g[j + 1:] in exact}
    return next(iter(hits)) if len(hits) == 1 else None


def count_fastq(path, exact, ham1):
    counts = dict.fromkeys(exact.values(), 0)
    reads = mapped = 0
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for i, line in enumerate(fh):
            if i % 4 != 1:
                continue
            reads += 1
            p = line.find(ANCHOR)
            if p < 0:
                continue
            g = line[p + len(ANCHOR): p + len(ANCHOR) + GLEN]
            if len(g) < GLEN:
                continue
            gid = exact.get(g)
            if gid is None:
                n_n = g.count("N")
                if n_n == 0:
                    gid = ham1.get(g)
                    if gid == AMBIG:
                        continue
                elif n_n == 1:
                    gid = resolve_single_n(g, exact)
            if gid:
                counts[gid] += 1
                mapped += 1
    return counts, reads, mapped


def _init(lib_path):
    _, _LIB["exact"], _LIB["ham1"] = load_library(lib_path)


def _count(task):
    sample_id, path = task
    counts, reads, mapped = count_fastq(path, _LIB["exact"], _LIB["ham1"])
    return sample_id, counts, reads, mapped


def main():
    ap = argparse.ArgumentParser(description="FASTQ -> sgRNA read counts")
    ap.add_argument("--fastq-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=DIR / "sgRNA_counts.tsv")
    args = ap.parse_args()

    lib = pd.read_csv(LIBRARY)
    samples = pd.read_csv(SAMPLES, dtype=str)
    tasks = [(s, args.fastq_dir / f) for s, f in zip(samples.sample_id, samples.fastq)]

    res = {}
    with Pool(args.workers, initializer=_init, initargs=(str(LIBRARY),)) as pool:
        for sample_id, counts, reads, mapped in pool.imap_unordered(_count, tasks):
            res[sample_id] = counts
            print(f"{sample_id:18s} reads {reads:>10,d}  mapped {100 * mapped / max(reads, 1):5.1f} %")

    out = lib[["sgRNA", "gene"]].rename(columns={"gene": "Gene"})
    for s in samples.sample_id:
        out[s] = out.sgRNA.map(res[s])
    out.to_csv(args.out, sep="\t", index=False, lineterminator="\n")
    print(f"wrote {args.out} ({len(out):,} sgRNAs x {len(samples)} samples)")


if __name__ == "__main__":
    main()
