#!/bin/bash
# Stage 1 -- Preprocess: raw ND2 images -> TIFF + tile metadata + illumination-correction (IC) fields.
# Representative of how Brieflow (v1.4.13, commit 2e41c7f, unmodified) was run for each plate.
#
# Usage:  BRIEFLOW=/path/to/brieflow OUT=/path/to/output \
#         bash 01_preprocess.sh <plate> <sbs_image_folder> <phenotype_image_folder>
# Sets up the work folder $OUT/<plate>/ used by every later stage: a copy of config/brieflow/ as
# ./config/, the sample manifests (config/brieflow/build_manifests.py) and the SBS cycle settings.
set -euo pipefail
PLATE=${1:?usage: bash 01_preprocess.sh <plate> <sbs_image_folder> <phenotype_image_folder>}
SBS_IMAGES=${2:?}; PHENOTYPE_IMAGES=${3:?}
SNAKEFILE=${BRIEFLOW:?set BRIEFLOW to a Brieflow clone}/workflow/Snakefile
SPARKLE=$(cd "$(dirname "$0")/../.." && pwd)
WORK=${OUT:-$PWD/ops_processing}/$PLATE

mkdir -p "$WORK/config" && cp -r "$SPARKLE/config/brieflow/." "$WORK/config/" && cd "$WORK"
python config/build_manifests.py "$PLATE" "$SBS_IMAGES" "$PHENOTYPE_IMAGES" config

# The number of SBS cycles (12 or 13 here) sets the last cycle and the barcode prefix to map.
N=$(tail -n +2 config/sbs_combo.tsv | cut -f2 | sort -u | wc -l)
if [ "$N" -eq 13 ]; then PREFIX=prefix; else PREFIX=prefix_$N; fi
sed -i -e "s/^  cyto_cycle: [0-9]*/  cyto_cycle: $N/" -e "s/^  cyto_cycle_index: [0-9]*/  cyto_cycle_index: $((N - 1))/" \
       -e "s/^  prefix_col: [a-z_0-9]*/  prefix_col: $PREFIX/" config/config.yml
echo "$PLATE: $N SBS cycles, mapping on barcode column $PREFIX"

run() { snakemake --snakefile "$SNAKEFILE" --configfile config/config.yml "$@"; }
# ND2 -> TIFF for SBS (10x, DAPI + G/T/A/C per cycle) and phenotype (20x, 5 channels, 3 z-planes,
# max projection) images
run --until convert_sbs convert_phenotype --cores 32
# Phenotype IC fields load every tile of a well into memory (~30 GB each): one well at a time.
run --cores 1 $(tail -n +2 config/merge_combo.tsv | cut -f2 |
    sed "s|.*|brieflow_output/preprocess/ic_fields/phenotype/P-${PLATE}_W-&__ic_field.tiff|")
# Remaining preprocessing (SBS IC fields, tile metadata)
run --until all_preprocess --cores 32
