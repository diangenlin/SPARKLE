# SPARKLE

Code, processed data and figure files for the paper "High-throughput spatiotemporal measurements of
protein dynamics at isoform resolution".

## Layout

| Folder | Contents |
|--------|----------|
| [`figures_scripts/`](figures_scripts/README.md) | One script per figure (`figNN.py`, `figSNN.py`), grouped by main figure |
| `figures_output/` | Figure panels as PDFs (`Figure_1` - `Figure_5`, `Figure_S01` - `Figure_S13`) |
| [`data/`](data/README.md) | Processed tables read by the figure scripts, one folder per experiment |
| [`data_processing_scripts/`](data_processing_scripts/README.md) | Code that turns raw data into the tables in `data/` |
| `supp_tables/` | Supplementary Tables S1 - S10 |
| `NoteS1/` | Supplementary Note S1: math model of the HaloTag pulse-chase (notebook and PDF) |
| [`config/`](config/README.md) | Representative Brieflow configuration for the optical pooled screen |

## Quick start

```
git clone https://github.com/diangenlin/SPARKLE.git
cd SPARKLE
conda env create -f environment.yml
conda activate sparkle
python figures_scripts/Figure2_SPARKLE_OPS_TF_isoforms/fig02.py
```

Each script reads `data/` and overwrites its PDFs in `figures_output/`. It can be run from any
directory. Install the Liberation Sans font first so that the text layout matches the PDFs.

## Image processing

Optical pooled screen images were processed with
[Brieflow](https://github.com/cheeseman-lab/brieflow) v1.4.13, unmodified (commit `2e41c7f` on
[`diangenlin/brieflow`](https://github.com/diangenlin/brieflow), installed by `environment.yml`).

## Data availability

Processed tables are in `data/`. Raw imaging and sequencing data will be available upon publication.

## License and citation

MIT License (see [`LICENSE`](LICENSE)). Please cite the paper; details will be added to
[`CITATION.cff`](CITATION.cff) on publication.
