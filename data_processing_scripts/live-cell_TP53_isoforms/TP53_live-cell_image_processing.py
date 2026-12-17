#!/usr/bin/env python3
"""
Image processing for the live-cell HaloTag pulse-chase of 10 TP53 isoforms in U2OS cells.

Raw Nikon ND2 images in, one table out:
    data/live-cell_TP53_isoforms/live-cell_timecourse.csv
(one row per isoform x timepoint; read by figures_scripts/Figure5_TP53_isoforms/figS12.py).

Experiment
    96-well plate, rows D and E = replicate wells 1 and 2, columns 2-11 = 10 U2OS cell lines,
    each expressing one HaloTag-TP53 isoform plus an eGFP expression normalizer.
    JF646 = pulse dye (labels HaloTag present at the chase start; pre-existing protein).
    JF549 = chase dye (labels HaloTag made after the chase start; newly synthesized protein).
    Timepoints t0-t12 (11 acquisitions over 12 h). Each timepoint is imaged at new stage
    positions, so cells are not tracked: each timepoint is an independent sample of cells.
    Pixel size 0.6498 um; fields are 1024 x 1024 px.

Steps (run all, or a subset with --steps; each step reads the previous step's files)
    convert     ND2 -> one TIFF per field, channels reordered to [DAPI, GFP, JF549, JF646].
                Records each field's acquisition time; hours_actual = hours since the median
                acquisition time of the t0 fields of all 20 wells.
    segment     Cellpose 3 (cyto3) through Brieflow: nuclei from DAPI (diameter 28 px), cells
                from GFP (diameter 65 px). DAPI is scaled to its 99.5th percentile pooled over
                all fields of the same timepoint (DAPI fades over the time course). Objects
                touching the border are removed, each nucleus is matched to one cell
                ("consensus"), and cytoplasm = cell - nucleus.
    background  Background image = pixel-wise median of 5 cell-free fields (BACKGROUND_FIELDS),
                per channel.
    measure     Background image subtracted from each raw field (no flat-field correction);
                per cell and compartment (nucleus, cytoplasm, whole cell) and channel: area,
                integrated intensity, mean intensity, number of saturated raw pixels (65535).
                Cell filter: (1) 1e6 <= whole-cell integrated GFP <= 2e6, (2) nucleus area
                >= 400 px, (3) cell area / nucleus area >= 4, (4) no saturated pixel in the
                whole cell in GFP, JF646 or JF549.
                Per kept cell (whole-cell integrated values unless stated):
                    r_pulse  = JF646 / GFP                 r_chase = JF549 / GFP
                    i_{comp}_{dye} = compartment dye / whole-cell GFP   (comp = nucleus, cytoplasm)
                    ln_ratio = ln(JF549 / JF646 + 1)       (NaN where JF646 <= 0)
                    ln_ratio_{comp} = same within the nucleus / cytoplasm
                    nc_{dye} = log2(nucleus mean / cytoplasm mean)   (NaN where either <= 0)
                Per isoform x timepoint (replicate wells pooled): hours (mean hours_actual of
                the cells), n_cells, n_fovs, and for each readout n, mean, SEM (SD/sqrt(n),
                ddof 1), median, 25th and 75th percentiles over finite values.

Wells D02 (Delta40p53beta, replicate 1) and E05 (p53gamma, replicate 2) are excluded from
segmentation onward, so cell lines 1252 and 1256 have one replicate well. Their fields are still
converted: they count toward the t0 time origin and the per-timepoint DAPI scale.

Inputs
    --raw-dir   folder holding the 13 timepoint folders of ND2 files (TIMEPOINT_FOLDERS);
                t19-5 is read only for one background field, t24 not at all.
    --brieflow  Brieflow repository (v1.4.13, commit 2e41c7f), for the segmentation step.
Outputs (--work-dir)
    tiff/{field_id}.tif                         converted fields, uint16 (4, 1024, 1024)
    masks/{field_id}_{nuclei,cells,cytoplasms}.tif
    fields.csv                                  one row per converted field
    segmentation_counts.csv, dapi_scales.csv
    background_median5.tif                      uint16 (4, 1024, 1024)
    cells_measured.parquet                      every segmented cell, filter flags, `kept`
    filter_cascade.tsv                          cells left after each filter step, per timepoint
    live-cell_timecourse.csv                    the final table (or --out)

Example
    python TP53_live-cell_image_processing.py --raw-dir /path/to/Dana_96W_TP53_U2OS_stable_timecourse \\
        --work-dir /local/disk/tp53_work --brieflow /path/to/brieflow
Requires: numpy, pandas, pyarrow, scikit-image, tifffile, nd2, cellpose 3, torch, Brieflow.
Runtime: convert ~15 min; segment ~3.5 h on 12 CPU threads (~1 h with --gpu); the rest ~10 min.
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
    "t0": "20260930_155127_878_TP53_t0",     "t1": "20260930_165426_818_TP53_t1",
    "t2": "20260930_174454_018_TP53_t2",     "t3": "20260930_184754_694_TP53_t3",
    "t4": "20260930_194515_497_TP53_t4",     "t5": "20260930_204621_468_TP53_t5",
    "t6": "20260930_214831_972_TP53_t6",     "t7": "20260930_224718_960_TP53_t7",
    "t8": "20260930_234925_723_TP53_t8",     "t10": "20261001_014753_215_TP53_t10",
    "t12": "20261001_034734_599_TP53_t12",
    "t19-5": "20261001_110931_904_TP53_t19-5",  # not analyzed (most cells no longer viable)
    "t24": "20261001_154500_340_TP53_t24",      # not analyzed
}
TIMEPOINTS = ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t10", "t12"]   # analyzed
TP_INDEX = {t: i for i, t in enumerate(TIMEPOINTS)}

CHANNELS = ["DAPI", "GFP", "JF549", "JF646"]   # channel order after conversion
ND2_ORDER = [3, 2, 1, 0]                       # ND2 native order is [640, 577, 488, 405] nm
PULSE, CHASE = "JF646", "JF549"
SAT = 65535                                    # 16-bit detector maximum

CELL_LINES = {2: "1252", 3: "1253", 4: "1254", 5: "1256", 6: "1258",   # plate column -> line
              7: "1259", 8: "1260", 9: "1261", 10: "1262", 11: "1263"}
REPLICATES = {"D": 1, "E": 2}                  # plate row -> replicate well
ISOFORM = {"1252": "∆40p53β", "1253": "∆40p53α", "1254": "∆160p53α", "1256": "p53γ",
           "1258": "∆40p53γ", "1259": "∆133p53α", "1260": "p53β", "1261": "∆133p53β",
           "1262": "∆160p53β", "1263": "∆160p53γ"}
EXCLUDED_WELLS = {"D02", "E05"}   # D02: dying cells; E05: JF646/GFP ~2x its replicate (D05)

SEG = dict(nuclei_diameter=28, cell_diameter=65, cellpose_model="cyto3",
           flow_threshold=0.4, cellprob_threshold=0, reconcile="consensus",
           dapi_scale_percentile=99.5)

# Cell-free fields (well E08; its other fields hold p53beta cells): the 5 with the fewest
# bright specks among the 13 cell-free fields of the run, after t12_E08_f00 was excluded on
# visual review.
BACKGROUND_FIELDS = ["t1_E08_f01", "t2_E08_f01", "t19-5_E08_f00", "t3_E08_f02", "t3_E08_f01"]

GFP_MIN, GFP_MAX = 1e6, 2e6        # whole-cell integrated GFP window
MIN_NUCLEUS_AREA = 400             # px
MIN_CELL_OVER_NUCLEUS = 4.0

ND2_RE = re.compile(r"^Well(?P<well>[A-H]\d{2})_Point[A-H]\d{2}_(?P<field>\d{4})_.*_Seq\d{4}\.nd2$")
JD_EPOCH = datetime.datetime(1858, 11, 17)     # ND2 stores time as a Julian day number
COMPS = ("nucleus", "cell", "cytoplasm")
MASK_SUFFIX = {"nucleus": "_nuclei.tif", "cell": "_cells.tif", "cytoplasm": "_cytoplasms.tif"}
READOUTS = (["r_pulse", "r_chase", "ln_ratio"]
            + [f"i_{c}_{ch}" for ch in (PULSE, CHASE) for c in ("nucleus", "cytoplasm")]
            + [f"nc_{PULSE}", f"nc_{CHASE}"]
            + ["ln_ratio_nucleus", "ln_ratio_cytoplasm"])


def field_id(tp, well, field):
    return f"{tp}_{well}_f{int(field):02d}"


def plate_wells():
    return {f"{r}{c:02d}" for r in REPLICATES for c in CELL_LINES}


def list_nd2(raw_dir, timepoints):
    rows = []
    for tp in timepoints:
        folder = raw_dir / TIMEPOINT_FOLDERS[tp]
        for p in sorted(folder.glob("*.nd2")):
            m = ND2_RE.match(p.name)
            if m and m["well"] in plate_wells():
                rows.append(dict(field_id=field_id(tp, m["well"], m["field"]), timepoint=tp,
                                 well=m["well"], field=int(m["field"]), nd2_path=str(p)))
    if not rows:
        raise SystemExit(f"No ND2 files found under {raw_dir}")
    return pd.DataFrame(rows)


def read_nd2(path):
    """(4, Y, X) uint16 in CHANNELS order, plus the acquisition time (ISO, seconds)."""
    import nd2
    with nd2.ND2File(path) as f:
        data = f.asarray()[ND2_ORDER]
        try:
            jd = f.frame_metadata(0).channels[0].time.absoluteJulianDayNumber
            t = (JD_EPOCH + datetime.timedelta(days=jd - 2400000.5)).isoformat(timespec="seconds")
        except Exception:
            t = None
    return data, t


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
    origin = t[f.timepoint == "t0"].median()              # all 20 wells, incl. excluded ones
    f["hours_actual"] = ((t - origin).dt.total_seconds() / 3600).round(3)
    col = f.well.str[1:].astype(int)
    f["cell_line"] = col.map(CELL_LINES)
    f["replicate"] = f.well.str[0].map(REPLICATES)
    f["analyzed"] = ~f.well.isin(EXCLUDED_WELLS)
    f["_tp"] = f.timepoint.map(TP_INDEX)
    f = f.sort_values(["_tp", "well", "field"]).drop(columns="_tp")
    f.to_csv(work / "fields.csv", index=False)
    print(f"  time origin (median t0 acquisition) = {origin}; wrote {work / 'fields.csv'}")


# ── Step 2: segment ───────────────────────────────────────────────────────────
def step_segment(work, brieflow, gpu, overwrite, only=None):
    sys.path.insert(0, str(Path(brieflow) / "workflow"))
    from skimage.segmentation import clear_border
    from skimage.util import img_as_ubyte
    from lib.phenotype.identify_cytoplasm_cellpose import identify_cytoplasm_cellpose
    from lib.shared.segment_cellpose import prepare_cellpose, segment_cellpose_rgb
    from lib.shared.segmentation_utils import reconcile_nuclei_cells
    if gpu:
        import torch
        gpu = torch.cuda.is_available()

    fields = pd.read_csv(work / "fields.csv")
    mask_dir = work / "masks"
    mask_dir.mkdir(exist_ok=True)

    # DAPI scale per timepoint: pooled over every converted field of that timepoint
    # (25th percentile reported for reference; the scaling divides by the high value only)
    scales = {}
    for tp, g in fields.groupby("timepoint", sort=False):
        px = np.concatenate([imread(p)[0][::4, ::4].ravel() for p in g.tiff_path])
        scales[tp] = (float(np.percentile(px, 25)), float(np.percentile(px, SEG["dapi_scale_percentile"])))
    pd.DataFrame([dict(timepoint=k, dapi_low=v[0], dapi_high=v[1]) for k, v in scales.items()]).to_csv(
        work / "dapi_scales.csv", index=False)

    todo = fields[fields.analyzed]
    if only:                                            # --fields: a subset, e.g. for testing
        todo = todo[todo.field_id.isin(only)]
    print(f"segment: {len(todo)} fields on {'GPU' if gpu else 'CPU'}")
    counts = []
    norm = {"lowhigh": [0, 255]}
    for i, r in enumerate(todo.itertuples(), 1):
        out = {c: mask_dir / f"{r.field_id}{MASK_SUFFIX[c]}" for c in COMPS}
        if out["nucleus"].exists() and not overwrite:
            continue
        data = imread(r.tiff_path)
        rgb = prepare_cellpose(data, 0, 1, logscale=True)                     # DAPI 0, GFP 1
        rgb[2] = img_as_ubyte(np.clip(data[0] / scales[r.timepoint][1], 0, 1))  # blue = DAPI
        nuclei, cells, c = segment_cellpose_rgb(
            rgb, SEG["nuclei_diameter"], SEG["cell_diameter"], cellpose_model=SEG["cellpose_model"],
            reconcile=None, remove_edges=False, return_counts=True, gpu=gpu,
            nuclei_kwargs=dict(flow_threshold=SEG["flow_threshold"],
                               cellprob_threshold=SEG["cellprob_threshold"], normalize=norm),
            cell_kwargs=dict(flow_threshold=SEG["flow_threshold"],
                             cellprob_threshold=SEG["cellprob_threshold"], normalize=norm))
        nuclei, cells = clear_border(nuclei), clear_border(cells)
        if nuclei.max() > 0 and cells.max() > 0:
            nuclei, cells = reconcile_nuclei_cells(nuclei, cells, how=SEG["reconcile"])
        else:
            nuclei, cells = np.zeros_like(nuclei), np.zeros_like(cells)
        cyto = identify_cytoplasm_cellpose(nuclei, cells)
        for comp, m in zip(COMPS, (nuclei, cells, cyto)):
            imwrite(out[comp], m.astype(np.uint16), compression="zlib")
        counts.append({"field_id": r.field_id, **c, "final_cells": len(np.unique(cells)) - 1})
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
    if counts:
        p = work / "segmentation_counts.csv"
        new = pd.DataFrame(counts)
        if p.exists():
            old = pd.read_csv(p)
            new = pd.concat([old[~old.field_id.isin(new.field_id)], new], ignore_index=True)
        new.to_csv(p, index=False)


# ── Step 3: background image ──────────────────────────────────────────────────
def step_background(raw_dir, work):
    tps = sorted({f.split("_")[0] for f in BACKGROUND_FIELDS})
    nd2s = list_nd2(raw_dir, tps).set_index("field_id")
    stack = np.stack([read_nd2(nd2s.at[f, "nd2_path"])[0] for f in BACKGROUND_FIELDS])
    bg = np.rint(np.median(stack, axis=0)).astype(np.uint16)
    imwrite(work / "background_median5.tif", bg, compression="zlib")
    print(f"background: median of {', '.join(BACKGROUND_FIELDS)} -> {work / 'background_median5.tif'}")


# ── Step 4: measure, filter, summarize ────────────────────────────────────────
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
        area = np.bincount(flat, minlength=n)[labels].astype(float)
        out[f"{comp}_area_px"] = area
        for i, ch in enumerate(CHANNELS):
            integ = np.bincount(flat, weights=sub[i].ravel(), minlength=n)[labels]
            sat = np.bincount(flat, weights=(raw[i].ravel() >= SAT), minlength=n)[labels]
            out[f"{comp}_{ch}_int"] = integ
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"{comp}_{ch}_mean"] = np.where(area > 0, integ / area, np.nan)
            out[f"{comp}_{ch}_satpx"] = sat.astype(np.int32)
    return pd.DataFrame(out)


def add_readouts(d):
    g = d.cell_GFP_int.to_numpy(float)
    p = d[f"cell_{PULSE}_int"].to_numpy(float)
    c = d[f"cell_{CHASE}_int"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        d["r_pulse"] = p / g
        d["r_chase"] = c / g
        for ch in (PULSE, CHASE):
            for comp in ("nucleus", "cytoplasm"):
                d[f"i_{comp}_{ch}"] = d[f"{comp}_{ch}_int"].to_numpy(float) / g
        ratio = np.where(p > 0, c / p, np.nan)
        d["ln_ratio"] = np.where(ratio > -1, np.log(ratio + 1.0), np.nan)
        for comp in ("nucleus", "cytoplasm"):
            pc = d[f"{comp}_{PULSE}_int"].to_numpy(float)
            cc = d[f"{comp}_{CHASE}_int"].to_numpy(float)
            rc = np.where(pc > 0, cc / pc, np.nan)
            d[f"ln_ratio_{comp}"] = np.where(rc > -1, np.log(rc + 1.0), np.nan)
        for ch in (PULSE, CHASE):
            nm = d[f"nucleus_{ch}_mean"].to_numpy(float)
            cm = d[f"cytoplasm_{ch}_mean"].to_numpy(float)
            d[f"nc_{ch}"] = np.where((nm > 0) & (cm > 0), np.log2(nm / cm), np.nan)
    return d


def summarize(cells):
    rows = []
    for (line, tp), g in cells.groupby(["cell_line", "timepoint"], observed=True):
        r = dict(cell_line=line, isoform=ISOFORM[line], well="/".join(sorted(g.well.unique())),
                 timepoint=tp, hours=float(g.hours_actual.mean()), n_cells=len(g),
                 n_fovs=g.field_id.nunique())
        for col in READOUTS:
            v = g[col].to_numpy(float)
            v = v[np.isfinite(v)]
            n = len(v)
            r |= {f"{col}_n": n,
                  f"{col}_mean": v.mean() if n else np.nan,
                  f"{col}_sem": v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                  f"{col}_median": np.median(v) if n else np.nan,
                  f"{col}_q25": np.percentile(v, 25) if n else np.nan,
                  f"{col}_q75": np.percentile(v, 75) if n else np.nan}
        rows.append(r)
    s = pd.DataFrame(rows)
    s["_tp"] = s.timepoint.map(TP_INDEX)
    return s.sort_values(["cell_line", "_tp"]).drop(columns="_tp").reset_index(drop=True)


def step_measure(work, out_csv, workers):
    fields = pd.read_csv(work / "fields.csv", dtype={"cell_line": str})
    fields = fields[fields.analyzed]
    tasks = [(r.field_id, r.tiff_path, str(work / "masks"), str(work / "background_median5.tif"))
             for r in fields.itertuples()]
    print(f"measure: {len(tasks)} fields")
    with ProcessPoolExecutor(workers) as ex:
        parts = [p for p in ex.map(_measure_one, tasks, chunksize=4) if p is not None]
    meta = fields[["field_id", "timepoint", "hours_actual", "well", "field", "cell_line", "replicate"]]
    d = pd.concat(parts, ignore_index=True).merge(meta, on="field_id", how="left", validate="m:1")
    d["cell_over_nucleus_area"] = d.cell_area_px / d.nucleus_area_px

    steps = [("0. segmented", pd.Series(True, index=d.index))]
    m = d.cell_GFP_int.between(GFP_MIN, GFP_MAX)
    steps.append((f"1. {GFP_MIN:.0e} <= integrated GFP <= {GFP_MAX:.0e}", m))
    m = m & (d.nucleus_area_px >= MIN_NUCLEUS_AREA)
    steps.append((f"2. + nucleus >= {MIN_NUCLEUS_AREA} px", m))
    m = m & (d.cell_over_nucleus_area >= MIN_CELL_OVER_NUCLEUS)
    steps.append((f"3. + cell/nucleus area >= {MIN_CELL_OVER_NUCLEUS}", m))
    sat = (d.cell_GFP_satpx + d[f"cell_{PULSE}_satpx"] + d[f"cell_{CHASE}_satpx"]) > 0
    m = m & ~sat
    steps.append(("4. + zero saturated px (GFP, JF646, JF549)", m))
    for i, (_, s) in enumerate(steps[1:], 1):
        d[f"pass_step{i}"] = s.to_numpy()
    d["kept"] = m.to_numpy()
    d.to_parquet(work / "cells_measured.parquet", index=False)
    casc = pd.DataFrame({k: s.groupby(d.timepoint).sum().reindex(TIMEPOINTS) for k, s in steps}).T
    casc["all"] = casc.sum(axis=1)
    casc.to_csv(work / "filter_cascade.tsv", sep="\t")
    print(f"  {int(d.kept.sum()):,} of {len(d):,} segmented cells kept")

    s = summarize(add_readouts(d[d.kept].copy()))
    s.to_csv(out_csv, index=False)
    print(f"  {len(s)} isoform x timepoint rows -> {out_csv}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, help="folder with the timepoint folders of ND2 files")
    ap.add_argument("--work-dir", type=Path, required=True, help="intermediates (~15 GB; local disk)")
    ap.add_argument("--brieflow", type=Path, help="Brieflow repository (segment step)")
    ap.add_argument("--out", type=Path, help="final table (default: WORK_DIR/live-cell_timecourse.csv)")
    ap.add_argument("--steps", nargs="+", default=["convert", "segment", "background", "measure"],
                    choices=["convert", "segment", "background", "measure"])
    ap.add_argument("--workers", type=int, default=8, help="processes for convert / measure")
    ap.add_argument("--threads", type=int, default=12, help="CPU threads for Cellpose")
    ap.add_argument("--gpu", action="store_true", help="run Cellpose on the GPU if available")
    ap.add_argument("--overwrite", action="store_true", help="re-segment fields that have masks")
    ap.add_argument("--fields", nargs="+", help="segment only these field ids (testing)")
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # before torch loads
        os.environ.setdefault(v, str(a.threads))
    a.work_dir.mkdir(parents=True, exist_ok=True)
    if {"convert", "background"} & set(a.steps) and a.raw_dir is None:
        ap.error("--raw-dir is required for the convert and background steps")
    if "segment" in a.steps and a.brieflow is None:
        ap.error("--brieflow is required for the segment step")

    if "convert" in a.steps:
        step_convert(a.raw_dir, a.work_dir, a.workers)
    if "segment" in a.steps:
        import torch
        torch.set_num_threads(a.threads)
        step_segment(a.work_dir, a.brieflow, a.gpu, a.overwrite, a.fields)
    if "background" in a.steps:
        step_background(a.raw_dir, a.work_dir)
    if "measure" in a.steps:
        step_measure(a.work_dir, a.out or a.work_dir / "live-cell_timecourse.csv", a.workers)


if __name__ == "__main__":
    main()
