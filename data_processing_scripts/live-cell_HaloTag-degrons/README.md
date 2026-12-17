# live-cell_HaloTag-degrons

Image processing for the live-cell HaloTag pulse-chase benchmark of HaloTag-only, HaloTag-Degron1
and HaloTag-Degron2 in U2OS cells. `HaloTag-degrons_live-cell_image_processing.py` turns the raw ND2
images into `data/live-cell_HaloTag-degrons/live-cell_pulse-chase_cells.csv` (one row per kept
cell), read by `figS01.py`.

## Running

Needs the raw images (available upon publication) and a Brieflow clone at commit `2e41c7f`.

```
conda activate sparkle
git clone https://github.com/diangenlin/brieflow.git && git -C brieflow checkout 2e41c7f
python data_processing_scripts/live-cell_HaloTag-degrons/HaloTag-degrons_live-cell_image_processing.py \
    --raw-dir /path/to/raw_images \
    --work-dir /local/disk/benchmark_work \
    --brieflow brieflow \
    --workers 16 \
    --out data/live-cell_HaloTag-degrons/live-cell_pulse-chase_cells.csv
```

Intermediates take about 5 GB. Run single steps with `--steps`, e.g. `--steps measure`. Run on CPU
from the raw images, the script reproduces the table in `data/` exactly.

## Steps

| Step | What it does |
|------|--------------|
| `convert` | ND2 → TIFF (DAPI, GFP, JF549, JF646); acquisition time → hours of chase |
| `ic` | Illumination field from the t0 fields (used for segmentation only) |
| `segment` | Cellpose 3 (cyto3): nuclei from DAPI, cells from GFP; cytoplasm = cell − nucleus |
| `background` | Pixel-wise median of an empty well (B11) |
| `measure` | Subtract background, measure each cell, filter, write the per-cell table |

## Key settings

- **Plate.** Rows C, D, E = HaloTag-only, Degron1, Degron2. Columns 06 / 09 = JF646 → 7-BRO (pulse
  only), 07 / 10 = 7-BRO → JF549 (chase only), 08 / 11 = JF646 → JF549. Columns 06 - 08 are
  replicate 1 and 09 - 11 replicate 2. 7-BRO is the non-fluorescent HaloTag ligand.
- **Cell filter.** 4×10⁵ < whole-cell integrated GFP < 1×10⁶ (same expression level for the three
  constructs); nucleus inside its cell and ≥ 120 µm²; cell/nucleus area ≥ 2; no saturated pixel.
  7,859 of 218,242 segmented cells are kept.
- **Timepoints.** t0, t1, t3, t4, t6 and t24_extra (a repeat of t24, used in its place).
