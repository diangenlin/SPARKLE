# Figure scripts

Each script draws one figure and writes its panels as PDFs (text editable in Adobe Illustrator) to
`figures_output/Figure_NN/` or `figures_output/Figure_SNN/`. Supplementary-figure scripts sit in the
folder of the main figure they support. `pubfig_style.py` holds the shared plotting style.

## Running

```
conda activate sparkle
python figures_scripts/Figure2_SPARKLE_OPS_TF_isoforms/fig02.py
```

Scripts find `data/` and `figures_output/` relative to their own location. Each run overwrites that
figure's PDFs.

Figures use Liberation Sans (same metrics as Arial). Install it first (`apt install fonts-liberation`
on Linux, or from https://github.com/liberationfonts); otherwise the text layout will differ.

## Script index

| Script | Figure | Input folders in `data/` |
|--------|--------|--------------------------|
| `Figure1_.../fig01.py` | Figure 1 E - G | `FACS_pep30` |
| `Figure1_.../figS01.py` | Figure S1 | `live-cell_HaloTag-degrons` |
| `Figure1_.../figS02.py` | Figure S2 (E - G use the functions in `fig01.py`) | `FACS_pep30` |
| `Figure2_.../fig02.py` | Figure 2 | `OPS_TF_isoforms`, master table |
| `Figure2_.../figS03.py` - `figS08.py` | Figures S3 - S8 (`figS08.py` uses the shared embedding from `fig02.py`) | `OPS_TF_isoforms`, master table |
| `Figure3_.../fig03.py` | Figure 3 B - H, J - R (A and I are schematics) | `FACS_TF_isoforms`, master table |
| `Figure3_.../fig03_ribbons_pymol.py` | Optional: re-renders the structure images of Figure 3 M, Q (needs PyMOL) | `FACS_TF_isoforms/structures` |
| `Figure3_.../figS09.py` - `figS11.py` | Figures S9 - S11 | `FACS_TF_isoforms`, `OPS_TF_isoforms` (GTEx), master table |
| `Figure4_.../fig04.py` | Figure 4 | `OPS_TF_isoforms`, `FACS_TF_isoforms`, master table |
| `Figure5_.../fig05.py` | Figure 5 A, B, D - F, I, J (C and G are microscopy images, H is a schematic) | `FACS_TF_isoforms`, `OPS_TF_isoforms`, `CRISPR_TP53_isoforms` |
| `Figure5_.../figS12.py` | Figure S12 | `live-cell_TP53_isoforms` |
| `Figure5_.../figS13.py` | Figure S13 | `CRISPR_TP53_isoforms`, `FACS_TF_isoforms` |

Master table = `data/TF_isoform_master_table.csv`. PDF names describe the panel, e.g.
`fig03_dbd_family_stability.pdf`.
