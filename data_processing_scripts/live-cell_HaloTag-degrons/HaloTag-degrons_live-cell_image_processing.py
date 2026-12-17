#!/usr/bin/env python3
"""
Image processing for the live-cell HaloTag pulse-chase benchmark of three constructs in U2OS cells
(HaloTag-only, HaloTag-Degron1, HaloTag-Degron2).

Raw Nikon ND2 images in, one table out:
    data/live-cell_HaloTag-degrons/live-cell_pulse-chase_cells.csv
(one row per kept cell; read by figures_scripts/Figure1_SPARKLE_overview_FACS_pep30/figS01.py).

Experiment
    96-well plate. Rows C / D / E = HaloTag-only / HaloTag-Degron1 / HaloTag-Degron2; each
    cell line also expresses an eGFP expression normalizer.
    Columns 06-08 = replicate 1 and 09-11 = replicate 2 of three labeling conditions:
        06 / 09  JF646 -> dark    (pulse only: pre-existing protein; "dark" = 7-BRO, non-fluorescent)
        07 / 10  dark -> JF549    (chase only: newly synthesized protein)
        08 / 11  JF646 -> JF549   (pulse and chase)
    Four fields (tiles) per well, imaged at new positions each timepoint (cells are not tracked).
    Analyzed timepoints t0, t1, t3, t4, t6 and t24_extra. Pixel size 0.65 um; fields 1024 x 1024 px.
    Time: hours since chase start = ND2 acquisition time - CHASE_START (t0 folder time - 15 min);
    each cell gets the mean time of its well's 4 fields.

Steps (run all, or a subset with --steps; each step reads the previous step's files)
    convert     ND2 -> one TIFF per field, channels reordered to [DAPI, GFP, JF549, JF646];
                records the acquisition time of every field.
    ic          Illumination field: Brieflow calculate_ic_field over the 72 t0 fields, which is
                used only to correct the images given to Cellpose (not the measurements).
    segment     Brieflow segment_cellpose (Cellpose 3, cyto3) on the illumination-corrected field:
                nuclei from DAPI (diameter 21 px), cells from GFP (diameter 40 px); objects on the
                border removed, each nucleus matched to one cell ("consensus"); cytoplasm =
                cell - nucleus.
    background  Background image = pixel-wise median of an empty well (B11, 4th field) imaged at
                t0, t1, t3, t4 and t6, per channel.
    measure     Background image subtracted from each RAW field (no illumination correction);
                per cell, compartment (nucleus, cytoplasm, whole cell) and channel: area and
                integrated intensity; saturated raw pixels (65535) counted per cell.
                Cell filter, in order: (1) 4e5 < whole-cell integrated GFP < 1e6;
                (2) nucleus entirely inside its cell; (3) nucleus area >= 120 um2;
                (4) cell area / nucleus area >= 2; (5) no saturated pixel in the whole cell in
                GFP, JF646 or JF549.
                Per kept cell (whole-cell integrated values):
                    JF646_over_GFP, JF549_over_GFP,
                    ln_JF549_over_JF646_plus_1 = ln(JF549/JF646 + 1)  (pulse-and-chase wells
                    only; NaN where JF646 <= 0)

Inputs
    --raw-dir   the folder with the timepoint folders of ND2 files (TIMEPOINT_FOLDERS).
    --brieflow  Brieflow repository (v1.4.13, commit 2e41c7f), for the ic and segment steps.
Outputs (--work-dir)
    tiff/{field_id}.tif                          converted fields, uint16 (4, 1024, 1024)
    fields.csv                                   one row per field: well, layout, time
    ic_field.tif                                 illumination field (float, 4 channels)
    masks/{field_id}_{nuclei,cells,cytoplasms}.tif
    background_median5.tif                       uint16 (4, 1024, 1024)
    cells_measured.parquet                       every segmented cell, filter flags, `kept`
    filter_cascade.tsv                           cells left after each filter step, per timepoint
    live-cell_pulse-chase_cells.csv              the final table (or --out)

Example
    python HaloTag-degrons_live-cell_image_processing.py \\
        --raw-dir /path/to/raw_images \\
        --work-dir /local/disk/benchmark_work --brieflow /path/to/brieflow
Requires: numpy, pandas, pyarrow, tifffile, nd2, cellpose 3, torch, Brieflow.
"""
import argparse
import datetime
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tifffile import imread, imwrite

sys.dont_write_bytecode = True

# ── Experiment constants ──────────────────────────────────────────────────────
TIMEPOINT_FOLDERS = {   # timepoint -> raw folder
    "t0": "20261009_143329_273_t0",   "t1": "20261009_151720_588_t1",
    "t3": "20261009_165723_997_t3",   "t4": "20261009_183230_037_t4",
    "t6": "20261009_203042_300_t6",   "t24_extra": "20261010_125617_686_t24_extra",
}
TIMEPOINTS = list(TIMEPOINT_FOLDERS)            # analyzed, in time order
TP_INDEX = {t: i for i, t in enumerate(TIMEPOINTS)}
# Not analyzed: t24 (repeated ~20 min later as t24_extra).
CHASE_START = datetime.datetime(2026, 10, 9, 14, 18, 29)   # t0 folder time (14:33:29) - 15 min

CHANNELS = ["DAPI", "GFP", "JF549", "JF646"]   # channel order after conversion
PULSE, CHASE = "JF646", "JF549"
SAT = 65535                                    # 16-bit detector maximum
UM_PER_PX = 0.65

CONSTRUCTS = {"C": "HaloTag-only", "D": "HaloTag-Degron1", "E": "HaloTag-Degron2"}   # plate row -> construct
LAYOUT = {6: ("JF646", "dark", 1), 7: ("dark", "JF549", 1), 8: ("JF646", "JF549", 1),   # column ->
          9: ("JF646", "dark", 2), 10: ("dark", "JF549", 2), 11: ("JF646", "JF549", 2)}  # pulse, chase, rep
CONDITION = {("JF646", "dark"): "JF646 -> dark (protein degradation)",
             ("dark", "JF549"): "dark -> JF549 (protein synthesis)",
             ("JF646", "JF549"): "JF646 -> JF549 (joint degradation and synthesis)"}

SEG = dict(dapi_index=0, cyto_index=1, nuclei_diameter=21, cell_diameter=40,
           cellpose_model="cyto3", reconcile="consensus")
CELLPOSE_KW = dict(flow_threshold=0.4, cellprob_threshold=0)

BACKGROUND_WELL, BACKGROUND_TILE = "B11", 3    # empty warm-up well, 4th field
BACKGROUND_TIMEPOINTS = ["t0", "t1", "t3", "t4", "t6"]

GFP_MIN, GFP_MAX = 4e5, 1e6        # whole-cell integrated GFP window (exclusive)
MIN_NUCLEUS_UM2 = 120.0
MIN_CELL_OVER_NUCLEUS = 2.0

ND2_RE = re.compile(r"^Well(?P<well>[A-H]\d{2})_Point[A-H]\d{2}_(?P<tile>\d{4})_.*\.nd2$")
COMPS = ("nucleus", "cell", "cytoplasm")
MASK_SUFFIX = {"nucleus": "_nuclei.tif", "cell": "_cells.tif", "cytoplasm": "_cytoplasms.tif"}


def field_id(tp, well, tile):
    return f"{tp}_{well}_f{int(tile)}"


def list_nd2(raw_dir, timepoints, wells=None):
    rows = []
    for tp in timepoints:
        for p in sorted((raw_dir / TIMEPOINT_FOLDERS[tp]).glob("*.nd2")):
            m = ND2_RE.match(p.name)
            if not m:
                continue
            well = m["well"]
            layout = well[0] in CONSTRUCTS and int(well[1:]) in LAYOUT
            if (wells is None and layout) or (wells is not None and well in wells):
                rows.append(dict(field_id=field_id(tp, well, m["tile"]), timepoint=tp, well=well,
                                 tile=int(m["tile"]), nd2_path=str(p)))
    if not rows:
        raise SystemExit(f"No ND2 files found under {raw_dir}")
    return pd.DataFrame(rows)


def read_nd2(path):
    """(4, Y, X) uint16 in CHANNELS order (ND2 order is 640, 577, 488, 405 nm, i.e. reversed),
    plus the acquisition time from the ND2 header."""
    import nd2
    with nd2.ND2File(path) as f:
        data = np.asarray(f.asarray())[::-1]
        t = datetime.datetime.strptime(f.text_info["date"].strip(), "%m/%d/%Y %I:%M:%S %p")
    return np.ascontiguousarray(data), t.isoformat()


# ── Step 1: convert ───────────────────────────────────────────────────────────
def _convert_one(args):
    nd2_path, out = args
    data, t = read_nd2(nd2_path)
    if not Path(out).exists():
        imwrite(out, data, compression="zlib")
    return t


def step_convert(raw_dir, work, workers):
    tiff_dir = work / "tiff"
    tiff_dir.mkdir(parents=True, exist_ok=True)
    f = list_nd2(raw_dir, TIMEPOINTS)
    f["tiff_path"] = [str(tiff_dir / f"{i}.tif") for i in f.field_id]
    print(f"convert: {len(f)} fields from {f.timepoint.nunique()} timepoints -> {tiff_dir}")
    with ProcessPoolExecutor(workers) as ex:
        f["acquired_at"] = list(ex.map(_convert_one, zip(f.nd2_path, f.tiff_path), chunksize=4))
    t = pd.to_datetime(f.acquired_at)
    f["hours_tile"] = (t - CHASE_START).dt.total_seconds() / 3600
    f["hours_well"] = f.groupby(["timepoint", "well"]).hours_tile.transform("mean").round(4)
    lay = f.well.str[1:].astype(int).map(LAYOUT)
    f["construct"] = f.well.str[0].map(CONSTRUCTS)
    f["pulse"], f["chase"], f["replicate"] = zip(*lay)
    f["condition"] = [CONDITION[k] for k in zip(f.pulse, f.chase)]
    f.to_csv(work / "fields.csv", index=False)
    print(f"  wrote {work / 'fields.csv'}")


# ── Step 2: illumination field (for segmentation only) ────────────────────────
def step_ic(work, brieflow):
    sys.path.insert(0, str(Path(brieflow) / "workflow"))
    from lib.shared.illumination_correction import calculate_ic_field
    f = pd.read_csv(work / "fields.csv")
    t0 = f[f.timepoint == "t0"].sort_values("nd2_path")
    order = np.random.default_rng(0).choice(len(t0), len(t0), replace=False)   # fixed order
    field = calculate_ic_field(list(t0.tiff_path.iloc[order]), threading=True, sample_fraction=1.0)
    imwrite(work / "ic_field.tif", field)
    print(f"ic: field from {len(t0)} t0 fields -> {work / 'ic_field.tif'}")


# ── Step 3: segment ───────────────────────────────────────────────────────────
_SEG = {}


def _segment_one(args):
    fid, tiff_path, mask_dir, ic_path, brieflow, gpu = args
    if "init" not in _SEG:
        import torch
        torch.set_num_threads(1)
        sys.path.insert(0, str(Path(brieflow) / "workflow"))
        _SEG["init"] = True
        _SEG["field"] = imread(ic_path)
    import contextlib
    import io
    from lib.phenotype.identify_cytoplasm_cellpose import identify_cytoplasm_cellpose
    from lib.shared.illumination_correction import apply_ic_field
    from lib.shared.segment_cellpose import segment_cellpose
    corrected = apply_ic_field(imread(tiff_path), correction=_SEG["field"])
    with contextlib.redirect_stdout(io.StringIO()):
        nuclei, cells = segment_cellpose(data=corrected, **SEG, cells=True, gpu=gpu,
                                         cellpose_kwargs=dict(CELLPOSE_KW))
        cyto = identify_cytoplasm_cellpose(nuclei, cells)
    if cyto is None:
        cyto = np.zeros_like(cells)
    for comp, m in zip(COMPS, (nuclei, cells, cyto)):
        imwrite(Path(mask_dir) / f"{fid}{MASK_SUFFIX[comp]}", m.astype(np.uint16), compression="zlib")
    return fid, len(np.unique(cells)) - 1


def step_segment(work, brieflow, gpu, workers, overwrite, only=None):
    f = pd.read_csv(work / "fields.csv")
    mask_dir = work / "masks"
    mask_dir.mkdir(exist_ok=True)
    if only:                                            # --fields: a subset, e.g. for testing
        f = f[f.field_id.isin(only)]
    if not overwrite:
        f = f[[not (mask_dir / f"{i}{MASK_SUFFIX['cell']}").exists() for i in f.field_id]]
    print(f"segment: {len(f)} fields, {workers} processes on {'GPU' if gpu else 'CPU'}")
    tasks = [(r.field_id, r.tiff_path, str(mask_dir), str(work / "ic_field.tif"), str(brieflow), gpu)
             for r in f.itertuples()]
    with ProcessPoolExecutor(workers) as ex:
        for i, (fid, n) in enumerate(ex.map(_segment_one, tasks, chunksize=1), 1):
            if i % 24 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}", flush=True)


# ── Step 4: background image ──────────────────────────────────────────────────
def step_background(raw_dir, work):
    nd2s = list_nd2(raw_dir, BACKGROUND_TIMEPOINTS, wells={BACKGROUND_WELL})
    nd2s = nd2s[nd2s.tile == BACKGROUND_TILE]
    assert len(nd2s) == len(BACKGROUND_TIMEPOINTS), nd2s
    stack = np.stack([read_nd2(p)[0].astype(np.float64) for p in nd2s.nd2_path])
    bg = np.rint(np.median(stack, axis=0)).astype(np.uint16)
    imwrite(work / "background_median5.tif", bg, compression="zlib")
    print(f"background: median of {BACKGROUND_WELL} field {BACKGROUND_TILE} at "
          f"{', '.join(BACKGROUND_TIMEPOINTS)} -> {work / 'background_median5.tif'}")


# ── Step 5: measure, filter, per-cell table ───────────────────────────────────
_BG = {}


def _measure_one(args):
    fid, tiff_path, mask_dir, bg_path = args
    if "bg" not in _BG:
        _BG["bg"] = imread(bg_path).astype(np.float64)
    raw = imread(tiff_path).astype(np.float64)
    sub = raw - _BG["bg"]
    masks = {c: imread(Path(mask_dir) / f"{fid}{MASK_SUFFIX[c]}").astype(np.int64) for c in COMPS}
    labels = np.setdiff1d(np.unique(masks["cell"]), [0])
    if labels.size == 0:
        return None
    n = int(max(m.max() for m in masks.values())) + 1
    out = {"field_id": fid, "label": labels}
    for comp, m in masks.items():
        flat = m.ravel()
        out[f"{comp}_area_px"] = np.bincount(flat, minlength=n)[labels]
        for i, ch in enumerate(CHANNELS):
            out[f"{comp}_{ch}_int"] = np.bincount(flat, weights=sub[i].ravel(), minlength=n)[labels]
            out[f"{comp}_{ch}_satpx"] = np.bincount(flat, weights=(raw[i].ravel() >= SAT),
                                                    minlength=n)[labels].astype(np.int32)
    nuc, cel = masks["nucleus"], masks["cell"]   # nucleus pixels inside the cell with its label
    inside = np.bincount(nuc.ravel(), weights=(nuc == cel).ravel().astype(np.float64), minlength=n)
    out["nucleus_outside_px"] = out["nucleus_area_px"] - inside[labels].astype(np.int64)
    return pd.DataFrame(out)


def per_cell_table(d):
    t = pd.DataFrame({
        "construct": d.construct, "condition": d.condition, "pulse": d.pulse, "chase": d.chase, "replicate": d.replicate,
        "well": d.well, "fov": d.tile, "cell_id": d.label, "timepoint": d.timepoint,
        "hours_since_chase_well_mean": d.hours_well.round(4),
        "hours_since_chase_fov": d.hours_tile.round(4)})
    for comp in COMPS:
        t[f"{comp}_area_px"] = d[f"{comp}_area_px"].astype(int)
    for comp in COMPS:
        for ch in ["DAPI", "GFP", "JF646", "JF549"]:
            t[f"{comp}_{ch}_int"] = d[f"{comp}_{ch}_int"].round(0)
    g, p, c = (d[f"cell_{ch}_int"].to_numpy(float) for ch in ("GFP", PULSE, CHASE))
    with np.errstate(divide="ignore", invalid="ignore"):
        t["JF646_over_GFP"] = np.round(p / g, 5)
        t["JF549_over_GFP"] = np.round(c / g, 5)
        ratio = np.where(p > 0, c / p, np.nan)
        t["ln_JF549_over_JF646_plus_1"] = np.round(np.where(ratio > -1, np.log(ratio + 1.0), np.nan), 5)
    single = ((d.pulse == "dark") | (d.chase == "dark")).to_numpy()
    t.loc[single, "ln_JF549_over_JF646_plus_1"] = np.nan
    return t.sort_values(["construct", "condition", "replicate", "timepoint", "well", "fov", "cell_id"],
                         key=lambda s: s.map(TP_INDEX) if s.name == "timepoint" else s)


def step_measure(work, out_csv, workers):
    f = pd.read_csv(work / "fields.csv")
    tasks = [(r.field_id, r.tiff_path, str(work / "masks"), str(work / "background_median5.tif"))
             for r in f.itertuples()]
    print(f"measure: {len(tasks)} fields")
    with ProcessPoolExecutor(workers) as ex:
        parts = [p for p in ex.map(_measure_one, tasks, chunksize=4) if p is not None]
    meta = f[["field_id", "timepoint", "well", "tile", "construct", "condition", "pulse", "chase",
              "replicate", "hours_tile", "hours_well"]]
    d = pd.concat(parts, ignore_index=True).merge(meta, on="field_id", how="left", validate="m:1")

    steps = [("0. segmented", pd.Series(True, index=d.index))]
    m = (d.cell_GFP_int > GFP_MIN) & (d.cell_GFP_int < GFP_MAX)
    steps.append((f"1. {GFP_MIN:.0e} < integrated GFP < {GFP_MAX:.0e}", m))
    m = m & (d.nucleus_outside_px == 0)
    steps.append(("2. + nucleus entirely inside cell", m))
    m = m & (d.nucleus_area_px * UM_PER_PX ** 2 >= MIN_NUCLEUS_UM2)
    steps.append((f"3. + nucleus >= {MIN_NUCLEUS_UM2:g} um2", m))
    m = m & (d.cell_area_px / d.nucleus_area_px.clip(lower=1) >= MIN_CELL_OVER_NUCLEUS)
    steps.append((f"4. + cell/nucleus area >= {MIN_CELL_OVER_NUCLEUS:g}", m))
    sat = (d.cell_GFP_satpx + d[f"cell_{PULSE}_satpx"] + d[f"cell_{CHASE}_satpx"]) > 0
    m = m & ~sat
    steps.append(("5. + zero saturated px (GFP, JF646, JF549)", m))
    for i, (_, s) in enumerate(steps[1:], 1):
        d[f"pass_step{i}"] = s.to_numpy()
    d["kept"] = m.to_numpy()
    d.to_parquet(work / "cells_measured.parquet", index=False)
    casc = pd.DataFrame({k: s.groupby(d.timepoint).sum().reindex(TIMEPOINTS) for k, s in steps}).T
    casc["all"] = casc.sum(axis=1)
    casc.to_csv(work / "filter_cascade.tsv", sep="\t")
    print(f"  {int(d.kept.sum()):,} of {len(d):,} segmented cells kept")

    t = per_cell_table(d[d.kept])
    t.to_csv(out_csv, index=False)
    print(f"  {len(t):,} cells -> {out_csv}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, help="folder with the timepoint folders of ND2 files")
    ap.add_argument("--work-dir", type=Path, required=True, help="intermediates (~5 GB; local disk)")
    ap.add_argument("--brieflow", type=Path, help="Brieflow repository (ic and segment steps)")
    ap.add_argument("--out", type=Path, help="final table (default: WORK_DIR/live-cell_pulse-chase_cells.csv)")
    ap.add_argument("--steps", nargs="+", default=["convert", "ic", "segment", "background", "measure"],
                    choices=["convert", "ic", "segment", "background", "measure"])
    ap.add_argument("--workers", type=int, default=8, help="processes (each Cellpose process uses 1 thread)")
    ap.add_argument("--gpu", action="store_true", help="run Cellpose on the GPU")
    ap.add_argument("--overwrite", action="store_true", help="re-segment fields that have masks")
    ap.add_argument("--fields", nargs="+", help="segment only these field ids (testing)")
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    a.work_dir.mkdir(parents=True, exist_ok=True)
    if {"convert", "background"} & set(a.steps) and a.raw_dir is None:
        ap.error("--raw-dir is required for the convert and background steps")
    if {"ic", "segment"} & set(a.steps) and a.brieflow is None:
        ap.error("--brieflow is required for the ic and segment steps")

    if "convert" in a.steps:
        step_convert(a.raw_dir, a.work_dir, a.workers)
    if "ic" in a.steps:
        step_ic(a.work_dir, a.brieflow)
    if "segment" in a.steps:
        step_segment(a.work_dir, a.brieflow, a.gpu, a.workers, a.overwrite, a.fields)
    if "background" in a.steps:
        step_background(a.raw_dir, a.work_dir)
    if "measure" in a.steps:
        step_measure(a.work_dir, a.out or a.work_dir / "live-cell_pulse-chase_cells.csv", a.workers)


if __name__ == "__main__":
    main()
