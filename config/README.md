# Brieflow configuration

Representative configuration for one plate of the optical pooled screen, for
[Brieflow](https://github.com/cheeseman-lab/brieflow) v1.4.13 (unmodified; commit `2e41c7f` on
`diangenlin/brieflow`). All four plates used the same settings except the number of SBS cycles
(12 or 13).

| File in `config/brieflow/` | Contents |
|----------------------------|----------|
| `config.yml` | Brieflow settings for every module |
| `build_manifests.py` | Writes the sample manifests from folders of raw ND2 images |
| `barcode_library.tsv` | TF ORF barcode library (3,550 barcodes) |
| `barcode_library_filtered.tsv` | The same without Gateway constructs (2,957 barcodes) |
| `cell_data_metadata_cols.tsv` | Non-feature columns of the merged cell table |

The scripts in [`data_processing_scripts/OPS_TF_isoforms/`](../data_processing_scripts/OPS_TF_isoforms/README.md)
copy this folder into a work folder and run Brieflow with it.

`build_manifests.py` expects Nikon NIS-Elements file names
(`Well<W>_Point<W>_<tile>_Channel<name>_Seq<n>.nd2`) and one folder per SBS cycle named with
`cyc<N>`.
