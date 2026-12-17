#!/bin/bash
# Step 1 — Demultiplex the sequencing run into per-sample FASTQ files with bcl2fastq.
#
# Run layout (NextSeq 1000/2000, instrument VL00297): Read 1 = 100 nt template (carries the
# barcode), Read 2 = 8 nt i7 index, Read 3 = 8 nt i5 index. The bases mask below keeps Read 1
# (y*), uses the i7 index for demultiplexing (i8) and masks the i5 index (n*). There is no UMI.
# Sample index assignment is exact (0 mismatches).
#
# Usage:  ./01_demultiplex.sh <run_folder> <output_dir>
# The run folder must contain a SampleSheet.csv with the sample indices.
set -euo pipefail

RUN_DIR="${1:?usage: 01_demultiplex.sh <run_folder> <output_dir>}"
OUTPUT_DIR="${2:?usage: 01_demultiplex.sh <run_folder> <output_dir>}"

bcl2fastq \
    --runfolder-dir   "$RUN_DIR" \
    --output-dir      "$OUTPUT_DIR" \
    --no-lane-splitting \
    --use-bases-mask  'y*,i8,n*' \
    --mask-short-adapter-reads 8 \
    --barcode-mismatches 0

# Output: one <SAMPLE>_R1_001.fastq.gz per sample under $OUTPUT_DIR.
