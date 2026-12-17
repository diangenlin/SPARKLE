#!/usr/bin/env python3
"""
Write the Brieflow sample manifests for one plate from folders of raw ND2 images.

Expected file names (Nikon NIS-Elements tiled acquisition):
  SBS:       <sbs_dir>/<any folder containing "cyc<N>">/Well<W>_Point<W>_<TTTT>_Channel<...>_Seq<NNNN>.nd2
             one file per well, tile and cycle (DAPI, G, T, A, C in one file). Folder names start
             with the acquisition date and time; if a cycle was imaged more than once, the last
             acquisition is used.
  Phenotype: <phenotype_dir>/Well<W>_Point<W>_<TTTT>_Channel<name>_Seq<NNNN>.nd2
             one file per well, tile and channel; <name> starts with PacBlue, AF555, AF647,
             mNeonGreen or AF750

Usage: python build_manifests.py <plate> <sbs_dir> <phenotype_dir> <out_dir>
Writes to <out_dir>: sbs_samples.tsv, sbs_combo.tsv, phenotype_samples.tsv, phenotype_combo.tsv,
phenotype_metadata_samples.tsv, merge_combo.tsv, aggregate_combo.tsv
"""
import re
import sys
from pathlib import Path
import pandas as pd

PLATE, SBS_DIR, PHENO_DIR, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
CHANNELS = ["PacBlue", "AF555", "AF647", "mNeonGreen", "AF750"]      # phenotype channel order
COMBO = "_".join(CHANNELS)                                             # all-channel combination
TILE = re.compile(r"Well(\d+)_Point\d+_(\d{4})_Channel(.+)_Seq\d+\.nd2$")

def scan(paths, extra):
    rows = []
    for fp in paths:
        m = TILE.match(fp.name)
        if m:
            rows.append({"sample_fp": str(fp.resolve()), "plate": PLATE, "well": int(m[1]),
                         "tile": int(m[2]), **extra(fp, m[3])})
    return pd.DataFrame(rows)

def save(df, name, cols):
    df[cols].sort_values(cols[1:] if cols[0] == "sample_fp" else cols).to_csv(OUT / name, sep="\t", index=False)
    print(f"{name}: {len(df):,} rows")

# SBS: cycle number from the folder name; keep the last acquisition of each cycle
cycle_dirs = {}
for d in sorted(p for p in SBS_DIR.iterdir() if re.search(r"cyc\d+", p.name)):
    cycle_dirs[int(re.search(r"cyc(\d+)", d.name)[1])] = d
sbs = scan((fp for c, d in cycle_dirs.items() for fp in d.glob("*.nd2")),
           lambda fp, ch: {"cycle": int(re.search(r"cyc(\d+)", fp.parent.name)[1])})
save(sbs, "sbs_samples.tsv", ["sample_fp", "plate", "well", "tile", "cycle"])
save(sbs, "sbs_combo.tsv", ["plate", "cycle", "well", "tile"])

# Phenotype: channel from the file name
pheno = scan(PHENO_DIR.glob("*.nd2"),
             lambda fp, ch: {"channel": next((c for c in CHANNELS if ch.startswith(c)), None)})
pheno = pheno.dropna(subset=["channel"])
save(pheno, "phenotype_samples.tsv", ["sample_fp", "plate", "well", "tile", "channel"])
save(pheno.drop_duplicates(["well", "tile"]), "phenotype_combo.tsv", ["plate", "well", "tile"])
save(pheno[pheno["channel"] == "PacBlue"], "phenotype_metadata_samples.tsv", ["sample_fp", "plate", "well", "tile"])

# Merge and aggregate run per well
wells = pd.DataFrame({"plate": PLATE, "well": sorted(pheno["well"].unique())})
save(wells, "merge_combo.tsv", ["plate", "well"])
save(wells.assign(cell_class="all", channel_combo=COMBO), "aggregate_combo.tsv",
     ["cell_class", "channel_combo", "plate", "well"])
