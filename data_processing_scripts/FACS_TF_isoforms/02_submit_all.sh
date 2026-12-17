#!/bin/bash
# Step 2a — Submit one barcode-counting job per sample FASTQ to a UGER/SGE cluster.
# Each job runs extract_barcode_from_reads.py on one *_R1_001.fastq.gz (see 02_count_worker.sh).
#
# Usage:  ./02_submit_all.sh <dir_with_R1_fastq.gz>
set -euo pipefail

DATA_DIR="${1:?usage: 02_submit_all.sh <dir_with_R1_fastq.gz>}"
CUR_DIR=$(pwd)

mkdir -p results logs

for FILE in "${DATA_DIR}"/*_R1_001.fastq.gz; do
    SAMPLENAME=$(basename "$FILE" "_R1_001.fastq.gz")
    echo "Submitting job for: $SAMPLENAME"
    qsub -cwd \
         -v FASTQ_PATH="$FILE",SAMPLE_NAME="$SAMPLENAME" \
         -N "cnt_$SAMPLENAME" \
         "$CUR_DIR/02_count_worker.sh"
done

echo "All jobs submitted. Use 'qstat' to monitor."
