#!/bin/bash
# Stage 4 -- Genotype-phenotype alignment (Brieflow "merge"): match each 20x phenotype cell to its
# 10x SBS cell so every phenotyped cell gets a barcode.
# Representative of how Brieflow (v1.4.13, commit 2e41c7f, unmodified) was run for each plate.
#
# Steps (Brieflow rules): fast alignment of SBS and phenotype tiles from stage coordinates (accepted
# transforms set by det_range) -> match cells -> format -> remove duplicate matches -> final per-well
# cell table (merge_final.parquet). det_range was set from a test run on one well.
#
# Usage:  BRIEFLOW=/path/to/brieflow OUT=/path/to/output bash 04_merge.sh <plate>
set -euo pipefail
PLATE=${1:?usage: bash 04_merge.sh <plate>}
SNAKEFILE=${BRIEFLOW:?set BRIEFLOW to a Brieflow clone}/workflow/Snakefile
cd "${OUT:-$PWD/ops_processing}/$PLATE"          # work folder set up by 01_preprocess.sh

snakemake --snakefile "$SNAKEFILE" --configfile config/config.yml --until all_merge --cores 8
