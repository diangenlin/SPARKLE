#!/usr/bin/env python
"""
Step 3 — Merge per-sample barcode counts into a single raw count matrix.

Reads every results/*_counts.tsv produced by extract_barcode_from_reads.py and joins them,
by barcode, onto the library reference (Ref_ID + Barcode Sequence). Missing barcodes in a
sample are filled with 0. Output columns: Ref_ID, Barcode Sequence, then one integer column
per sample; written to merged_barcode_counts.csv.

Usage:  python 03_merge_barcode_counts.py
  (expects ./results/*_counts.tsv and ./ref/library_barcode_reference.csv)
"""
import glob
import os
import pandas as pd

RESULTS_DIR = "results"
LIBRARY_FILE = "ref/library_barcode_reference.csv"   # columns: Ref_ID, Barcode Sequence
OUTPUT_FILE = "merged_barcode_counts.csv"

REF_ID_COL = "Ref_ID"
BARCODE_COL = "Barcode Sequence"


def merge_and_map():
    # --- load the barcode -> Ref_ID reference ---
    print(f"Loading reference: {LIBRARY_FILE}")
    if not os.path.exists(LIBRARY_FILE):
        raise SystemExit(f"ERROR: reference not found: {LIBRARY_FILE}")

    lib_df = pd.read_csv(LIBRARY_FILE)
    lib_df[BARCODE_COL] = lib_df[BARCODE_COL].astype(str).str.strip().str.upper()
    master_df = lib_df[[REF_ID_COL, BARCODE_COL]].copy().set_index(BARCODE_COL)
    print(f"Reference loaded: {len(master_df)} barcodes.")

    # --- collect per-sample count files ---
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*_counts.tsv")))
    if not files:
        raise SystemExit(f"ERROR: no *_counts.tsv found in {RESULTS_DIR}/")
    print(f"Found {len(files)} sample files; merging...")

    # --- join each sample's Count column onto the reference backbone ---
    for i, f in enumerate(files):
        sample_name = os.path.basename(f).replace("_counts.tsv", "")
        sample_df = pd.read_csv(f, sep="\t")
        sample_df["Barcode"] = sample_df["Barcode"].astype(str).str.strip().str.upper()
        sample_df = sample_df.set_index("Barcode")[["Count"]]
        sample_df.columns = [sample_name]
        master_df = master_df.join(sample_df, how="left")
        if (i + 1) % 20 == 0:
            print(f"  merged {i + 1} samples...")

    # --- fill, cast, reorder, save ---
    master_df = master_df.fillna(0)
    count_cols = [c for c in master_df.columns if c != REF_ID_COL]
    master_df[count_cols] = master_df[count_cols].astype(int)
    master_df = master_df.reset_index()
    master_df = master_df[[REF_ID_COL, BARCODE_COL] + count_cols]

    master_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved: {OUTPUT_FILE}  ({len(master_df)} barcodes x {len(count_cols)} samples)")


if __name__ == "__main__":
    merge_and_map()
