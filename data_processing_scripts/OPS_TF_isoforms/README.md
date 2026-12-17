# OPS_TF_isoforms

Image processing of the optical pooled screen (OPS) with
[Brieflow](https://github.com/cheeseman-lab/brieflow) v1.4.13 (commit `2e41c7f`, unmodified) and the
configuration in [`config/brieflow/`](../../config/README.md). The scripts are a condensed record of
how each plate was processed.

| Script | Stage | Main output (in `brieflow_output/`) |
|--------|-------|-------------------------------------|
| `01_preprocess.sh` | Manifests, ND2 → TIFF, illumination correction | `preprocess/` |
| `02_sbs_genotyping.sh` | Base calling, barcode → ORF mapping | `sbs/parquets/` |
| `03_phenotype.sh` | Segmentation (Cellpose), per-cell features | `phenotype/parquets/` |
| `04_merge.sh` | Match each phenotype cell to its SBS cell | `merge/parquets/` |
| `05_aggregate.sh` | Single-ORF cells → per-ORF median profiles | `aggregate/tsvs/*__features_constructs.tsv` |
| `06_feature_selection_clustering.py` | Steady-state plate: 59 features → PCA → PHATE → Leiden (9 clusters) | cluster assignments |

Run in order, once per plate:

```bash
export BRIEFLOW=/path/to/brieflow      # clone checked out at commit 2e41c7f
export OUT=/path/to/output
S=data_processing_scripts/OPS_TF_isoforms
bash $S/01_preprocess.sh plate_60min /path/to/sbs_images /path/to/phenotype_images
for stage in 02_sbs_genotyping 03_phenotype 04_merge 05_aggregate; do
    bash $S/$stage.sh plate_60min
done
```

## Plates

Four plates, one per condition, with the same settings except the number of SBS cycles:
`plate_30min` and `plate_60min` 12 cycles (12-nt barcode prefix), `plate_120min` and `plate_SS`
13 cycles (13-nt prefix).

Phenotype channels: PacBlue (DAPI), AF555 (TOMM20), AF647 (fibrillarin), mNeonGreen (HaloTag ligand)
and AF750 (phalloidin, used for cell segmentation).

## Differences from a default Brieflow run

- Phenotype illumination correction was computed one well at a time (~30 GB per well).
- `05_aggregate.sh` names its output files as targets and `config.yml` sets `num_align_batches: 1`,
  because Brieflow's `eval_aggregate` and multi-batch `align` rules fail on these plates.
- Brieflow's `eval_mapping` QC rule fails on the 12-cycle plates. Barcode calls are not affected.

## Tables in `data/OPS_TF_isoforms/`

- `ops_all_conditions_orf_features.tsv`: the `features_constructs.tsv` of each plate, restricted to
  the library ORFs and the columns used in the figures.
- The steady-state profile, cluster, feature and co-assignment tables come from
  `06_feature_selection_clustering.py` on `plate_SS`.
