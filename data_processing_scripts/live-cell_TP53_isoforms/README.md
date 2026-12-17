# live-cell_TP53_isoforms

Image processing for the live-cell HaloTag pulse-chase of 10 TP53 isoforms in U2OS cells.
`TP53_live-cell_image_processing.py` turns the raw ND2 images into
`data/live-cell_TP53_isoforms/live-cell_timecourse.csv`, read by `figS12.py`.

## Running

Needs the raw images (available upon publication) and a Brieflow clone at commit `2e41c7f`.

```
conda activate sparkle
git clone https://github.com/diangenlin/brieflow.git && git -C brieflow checkout 2e41c7f
python data_processing_scripts/live-cell_TP53_isoforms/TP53_live-cell_image_processing.py \
    --raw-dir /path/to/Dana_96W_TP53_U2OS_stable_timecourse \
    --work-dir /local/disk/tp53_work \
    --brieflow brieflow \
    --out data/live-cell_TP53_isoforms/live-cell_timecourse.csv
```

Intermediates take about 10 GB. Run single steps with `--steps`, e.g. `--steps measure`.

## Steps

| Step | What it does |
|------|--------------|
| `convert` | ND2 → TIFF (DAPI, GFP, JF549, JF646); acquisition time → hours since t0 |
| `segment` | Cellpose 3 (cyto3): nuclei from DAPI, cells from GFP; cytoplasm = cell − nucleus |
| `background` | Pixel-wise median of 5 cell-free fields (well E08) |
| `measure` | Subtract background, measure each cell, filter, summarize per isoform × timepoint |

## Key settings

- **Cell filter.** 1×10⁶ ≤ whole-cell integrated GFP ≤ 2×10⁶; nucleus ≥ 400 px; cell/nucleus
  area ≥ 4; no saturated pixel.
- **Excluded wells.** D02 (Δ40p53β, replicate 1): cells dying. E05 (p53γ, replicate 2): JF646/GFP
  about twice its replicate.
- **Timepoints.** t0 - t12 are analyzed. t19-5 and t24 are excluded (most cells no longer viable).

## Reproducibility

A re-run from the raw images gives the table in `data/` except for small differences from 96 of the
1,728 fields, whose masks came from an earlier segmentation run: 3 of 110 rows lose one cell and
20 rows change by a median of 0.01%. The statistics in Figure S12 are unchanged at the precision
shown, except one ANOVA p value (0.0069 → 0.0070).
