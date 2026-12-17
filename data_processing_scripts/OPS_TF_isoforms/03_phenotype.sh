#!/bin/bash
# Stage 3 -- Phenotyping: segment nuclei and cells, then measure features in every channel.
# Representative of how Brieflow (v1.4.13, commit 2e41c7f, unmodified) was run for each plate.
#
# Channels: 0 PacBlue (DAPI), 1 AF555 (TOMM20), 2 AF647 (fibrillarin), 3 mNeonGreen (HaloTag ligand),
# 4 AF750 (phalloidin). Nuclei are segmented on DAPI and cells on phalloidin with Cellpose;
# CellProfiler-style intensity, texture, shape and colocalization features are measured per cell.
#
# Usage:  BRIEFLOW=/path/to/brieflow OUT=/path/to/output bash 03_phenotype.sh <plate>
set -euo pipefail
PLATE=${1:?usage: bash 03_phenotype.sh <plate>}
SNAKEFILE=${BRIEFLOW:?set BRIEFLOW to a Brieflow clone}/workflow/Snakefile
cd "${OUT:-$PWD/ops_processing}/$PLATE"          # work folder set up by 01_preprocess.sh

snakemake --snakefile "$SNAKEFILE" --configfile config/config.yml \
    --until all_phenotype --rerun-incomplete --cores 32
