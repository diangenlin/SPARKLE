#!/bin/bash
# Stage 2 -- SBS genotyping: read each cell's barcode and map it to the TF ORF library.
# Representative of how Brieflow (v1.4.13, commit 2e41c7f, unmodified) was run for each plate.
#
# Steps (Brieflow rules): align cycles -> Laplacian-of-Gaussian filter -> per-pixel standard deviation
# across cycles -> find peaks -> extract base intensities (threshold_peaks = 600) -> crosstalk
# correction and base calling (median method) -> segment nuclei (Cellpose, nuclei only) -> assign the
# top 2 barcodes per cell -> map to the library (config/barcode_library.tsv). All cycles are used.
#
# Usage:  BRIEFLOW=/path/to/brieflow OUT=/path/to/output bash 02_sbs_genotyping.sh <plate>
set -euo pipefail
PLATE=${1:?usage: bash 02_sbs_genotyping.sh <plate>}
SNAKEFILE=${BRIEFLOW:?set BRIEFLOW to a Brieflow clone}/workflow/Snakefile
cd "${OUT:-$PWD/ops_processing}/$PLATE"          # work folder set up by 01_preprocess.sh

snakemake --snakefile "$SNAKEFILE" --configfile config/config.yml --until all_sbs --cores 32
# Note: with a 12-nt prefix, Brieflow's final QC rule (eval_mapping) stops with an error because it
# reads the 13-nt prefix column. It only draws QC plots; the barcode calls are already written.
