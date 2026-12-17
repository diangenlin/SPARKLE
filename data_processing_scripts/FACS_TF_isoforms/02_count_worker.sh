#!/bin/bash
# Step 2b — UGER/SGE worker: count barcodes for a single sample FASTQ.
# Invoked by 02_submit_all.sh with FASTQ_PATH and SAMPLE_NAME passed via `qsub -v`.
#
#$ -l h_vmem=16G
#$ -l h_rt=04:00:00
#$ -pe smp 1
#$ -binding linear:1
#$ -j y
#$ -o logs/
set -euo pipefail

# Point PYTHON at the analysis environment (conda env with mappy, edlib, biopython).
# Override by exporting PYTHON before submitting, e.g. export PYTHON=$(which python).
PYTHON="${PYTHON:-python}"
CUR_DIR=$(pwd)

echo "--- Job start: $(date) ---"
echo "Sample: $SAMPLE_NAME"
echo "Python: $PYTHON"

"$PYTHON" "$CUR_DIR/extract_barcode_from_reads.py" \
    --fq        "$FASTQ_PATH" \
    --barcode   "$CUR_DIR/ref/barcodes_only.csv" \
    --reference "$CUR_DIR/ref/barcode_reference.fa" \
    --output    "$CUR_DIR/results/${SAMPLE_NAME}_counts.tsv"

echo "--- Job finished: $(date) ---"
