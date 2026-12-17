#!/usr/bin/env python
"""
Extract the per-read ORF barcode from one demultiplexed FASTQ and count reads per ORF barcode.

For each read (Read 1, the template read):
  1. Locate the two constant vector segments that flank the barcode, using edlib
     infix ("HW") alignment allowing up to one edit each.
  2. Take the insert between them as the candidate barcode.
  3. Discard reads missing either constant segment, or with an insert < 20 nt.
  4. Assign the barcode to a library ORF by EXACT match to the barcode whitelist.
  5. Fallback only if no exact match: align the candidate to the barcode reference with
     minimap2 (via mappy, short-read `sr` preset) and accept the best primary hit when
     its edit distance (NM) <= 4.  (In this study's data this fallback assigned 0 reads;
     every assigned count came from an exact match.)

Each assigned read contributes one count (no UMI collapsing). Output is a two-column TSV
(Barcode, Count), and a per-sample log with exact/fuzzy/unmapped tallies.

Usage:
  python extract_barcode_from_reads.py \
      --fq SAMPLE_R1_001.fastq.gz \
      --barcode ref/barcodes_only.csv \
      --reference ref/barcode_reference.fa \
      --output results/SAMPLE_counts.tsv

Dependencies: mappy (minimap2), edlib, biopython. See README.md in this folder for the full
pipeline and software versions.
"""
import os
import sys
import argparse
import logging
import gzip

import mappy as mp
import edlib
from Bio import SeqIO

# ------------------------------------------------------------------
# Constant vector segments flanking the 24-nt ORF barcode, from the plasmid map.
# ------------------------------------------------------------------
FRONT_CONSTANT = "CTTTATATATCTTGTGGAAAGGACGA"  # immediately 5' of the barcode
BACK_CONSTANT = "ACGCGTTAAGTCGACAATCA"         # immediately 3' of the barcode
# ------------------------------------------------------------------

# Barcode extraction / matching parameters
MAX_FLANK_EDITS = 1     # edits allowed when locating each constant segment (edlib)
MIN_BARCODE_LEN = 20    # discard inserts shorter than this (barcodes are 24 nt)
MAX_MAP_NM = 4          # max edit distance for the minimap2 fallback (no exact match)


def start_logger(outfile="barcode_match.log"):
    logging.basicConfig(
        datefmt="%H:%M:%S",
        handlers=[logging.FileHandler(outfile), logging.StreamHandler(sys.stdout)],
        format="%(asctime)s - %(message)s",
        level=logging.INFO,
    )


def find_substring_with_mismatches(dna_string, substring, max_mismatches):
    """Locate `substring` inside `dna_string` by edlib infix alignment (HW mode),
    tolerating up to `max_mismatches` edits. Return (start, end_exclusive) or (None, None)."""
    result = edlib.align(
        substring, dna_string, mode="HW", task="locations", k=max_mismatches
    )
    if result["locations"]:
        start, end = result["locations"][0]
        return start, end + 1
    return None, None


def parse_args():
    parser = argparse.ArgumentParser(description="Extract ORF barcode from reads and count per barcode")
    parser.add_argument("--fq", type=str, required=True, help="gzipped FASTQ of Read 1")
    parser.add_argument("--barcode", type=str, required=True, help="CSV of barcode whitelist (one per line)")
    parser.add_argument("--reference", type=str, required=True, help="FASTA of all library barcodes")
    parser.add_argument("--output", type=str, required=True, help="output counts TSV")
    return parser.parse_args()


def read_barcode_file_as_dict(barcode_file):
    barcode_dict = {}
    with open(barcode_file, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                barcode_dict[line.upper()] = 0
    return barcode_dict


def get_barcode_match_for_fq(fq_file, barcode_dict, barcode_fasta_path):
    barcode_exact_match = 0
    barcode_inexact_match = 0
    no_constant_seq = 0
    barcode_too_short = 0
    not_mapped = 0
    output_bc_dict = {}

    # minimap2 aligner over the barcode reference, for the fuzzy fallback only
    aln = mp.Aligner(barcode_fasta_path, preset="sr")

    read_counter = 0
    with gzip.open(fq_file, "rt") as unzipped_file:
        for fq in SeqIO.parse(unzipped_file, "fastq"):
            read_counter += 1
            if read_counter % 100000 == 0:
                logging.info(f"processed {read_counter} reads...")

            seq = str(fq.seq).upper()

            # 1. locate the flanking constant segments (<= 1 edit each)
            front_start, front_end = find_substring_with_mismatches(seq, FRONT_CONSTANT, MAX_FLANK_EDITS)
            back_start, back_end = find_substring_with_mismatches(seq, BACK_CONSTANT, MAX_FLANK_EDITS)

            if front_start is None or back_start is None:
                no_constant_seq += 1
                continue

            # 2. the insert between the two constants is the candidate barcode
            bc_candidate = seq[front_end:back_start]

            # 3. length filter (barcodes are 24 nt)
            if len(bc_candidate) < MIN_BARCODE_LEN:
                barcode_too_short += 1
                continue

            # 4. exact match to the whitelist
            if bc_candidate in barcode_dict:
                output_bc_dict[bc_candidate] = output_bc_dict.get(bc_candidate, 0) + 1
                barcode_exact_match += 1
                continue

            # 5. fallback: minimap2 best primary hit with edit distance <= MAX_MAP_NM
            hit_found = False
            for al in aln.map(bc_candidate):
                if al.is_primary and al.NM <= MAX_MAP_NM:
                    output_bc_dict[al.ctg] = output_bc_dict.get(al.ctg, 0) + 1
                    barcode_inexact_match += 1
                    hit_found = True
                    break

            if not hit_found:
                not_mapped += 1

    logging.info("--- summary ---")
    logging.info(f"total reads:            {read_counter}")
    logging.info(f"exact matches:          {barcode_exact_match}")
    logging.info(f"fuzzy (minimap2) matches: {barcode_inexact_match}")
    logging.info(f"no constant segment:    {no_constant_seq}")
    logging.info(f"barcode too short:      {barcode_too_short}")
    logging.info(f"unmapped:               {not_mapped}")
    denom = float(read_counter) if read_counter else 1.0
    logging.info(f"mapping rate:           {(barcode_exact_match + barcode_inexact_match) / denom:.2%}")

    return output_bc_dict


if __name__ == "__main__":
    args = parse_args()
    basename = os.path.basename(args.fq).split(".")[0]
    start_logger(f"{basename}_count.log")

    barcode_dict = read_barcode_file_as_dict(args.barcode)
    output_bc_dict = get_barcode_match_for_fq(args.fq, barcode_dict, args.reference)

    with open(args.output, "w") as f:
        f.write("Barcode\tCount\n")
        for bc in sorted(output_bc_dict, key=output_bc_dict.get, reverse=True):
            f.write(f"{bc}\t{output_bc_dict[bc]}\n")
