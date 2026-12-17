#!/bin/bash
# Stage 5 -- Aggregate: per-cell features -> one profile per TF ORF (barcode).
# Representative of how Brieflow (v1.4.13, commit 2e41c7f, unmodified) was run for each plate.
#
# Steps (Brieflow rules): keep cells mapped to a single ORF (mapped_single_gene == True) -> per-ORF
# median of each per-cell feature (features_constructs.tsv; cell_count = cells per ORF). Brieflow
# centers and scales features on control cells; the TF ORF library has no control cells, so the
# per-ORF values stay in the original units.
#
# Usage:  BRIEFLOW=/path/to/brieflow OUT=/path/to/output bash 05_aggregate.sh <plate>
set -euo pipefail
PLATE=${1:?usage: bash 05_aggregate.sh <plate>}
SNAKEFILE=${BRIEFLOW:?set BRIEFLOW to a Brieflow clone}/workflow/Snakefile
cd "${OUT:-$PWD/ops_processing}/$PLATE"          # work folder set up by 01_preprocess.sh

# Explicit output files are requested instead of "--until all_aggregate": this skips Brieflow's
# eval_aggregate QC rule, which fails on non-numeric plate names. config.yml also sets
# num_align_batches: 1 (the align rule fails when run in more than one batch).
# features_constructs.tsv is the table used for all downstream analysis.
TSV=brieflow_output/aggregate/tsvs/CeCl-all_ChCo-PacBlue_AF555_AF647_mNeonGreen_AF750
snakemake --snakefile "$SNAKEFILE" --configfile config/config.yml --cores 2 \
    "${TSV}__aggregated.tsv" "${TSV}__features_constructs.tsv" "${TSV}__features_genes.tsv"
