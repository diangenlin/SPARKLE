# Data-processing scripts

Code that turns raw data into the tables in `data/`. Folder names match those in `data/`; each has
its own README.

| Folder | From → to |
|--------|-----------|
| [`FACS_TF_isoforms/`](FACS_TF_isoforms/README.md) | FASTQ → barcode counts per sort bin → PSI |
| [`OPS_TF_isoforms/`](OPS_TF_isoforms/README.md) | ND2 images → per-ORF profiles (Brieflow) → clusters |
| [`CRISPR_TP53_isoforms/`](CRISPR_TP53_isoforms/README.md) | FASTQ → sgRNA counts → MAGeCK gene summaries |
| [`live-cell_TP53_isoforms/`](live-cell_TP53_isoforms/README.md) | ND2 images → per-isoform timecourse table |
| [`live-cell_HaloTag-degrons/`](live-cell_HaloTag-degrons/README.md) | ND2 images → per-cell table |

Steps that start from raw images or FASTQ files need the raw data, which will be available upon
publication.
