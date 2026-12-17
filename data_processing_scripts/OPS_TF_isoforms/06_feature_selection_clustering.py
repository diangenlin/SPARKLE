#!/usr/bin/env python3
"""
Stage 6 -- Feature selection and clustering of steady-state TF ORF profiles (plate_SS only).
Representative of the analysis run on the Brieflow per-ORF table from 05_aggregate.sh.

Input:  plate_SS features_constructs.tsv (all-channel combination), one row per barcode
        (per-ORF median of each per-cell feature), and the SBS barcode library.
Steps:
  1. ORFs: drop Gateway constructs, keep ORFs with >= 5 cells, keep one row per 12-nt barcode
     prefix (the one with the most cells) -> 1,793 ORFs.
  2. Candidate features: every numeric mNeonGreen feature that does not involve AF750 (the
     segmentation channel): mNeonGreen-only features and mNeonGreen x AF647/AF555/PacBlue
     colocalization -> 405.
  3. Z-score each feature across ORFs; keep features with IQR >= 1.0; rank them by
     IQR x (fraction of ORFs with |z| > 1.5); go down the ranking and keep a feature only if its
     Spearman |r| with every feature already kept is < 0.80 -> 59 features.
  4. PCA to 95% of variance (28 PCs) -> PHATE (knn = 10) -> Leiden clustering (RBConfiguration,
     resolution 0.7) on the PHATE diffusion graph (edges with weight > 1e-4) -> 9 clusters.
  5. Number clusters by mean nuclear/cytoplasmic mNeonGreen ratio, highest first (CL-1 = most nuclear).
Random seed 42 throughout. Cluster stability was checked separately by re-clustering 100 random
90% subsets of the ORFs at each resolution.

Usage: python 06_feature_selection_clustering.py <features_constructs.tsv> <barcode_library.tsv> <out.tsv>
  barcode_library.tsv: config/brieflow/barcode_library.tsv
  (Gateway constructs = barcodes not in barcode_library_filtered.tsv in the same folder)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import phate
import leidenalg
from igraph import Graph
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

FEATURES_TSV, LIBRARY_TSV, OUT_TSV = map(Path, sys.argv[1:4])
SEED, MIN_CELLS, IQR_MIN, HIT_Z, MAX_SPEARMAN = 42, 5, 1.0, 1.5, 0.80
PCA_VARIANCE, PHATE_KNN, EDGE_MIN, RESOLUTION = 0.95, 10, 1e-4, 0.7

# 1. ORFs
lib = pd.read_csv(LIBRARY_TSV, sep="\t")
non_gateway = set(pd.read_csv(LIBRARY_TSV.with_name("barcode_library_filtered.tsv"), sep="\t")["gene_id"])
gateway_12 = {b[:12] for b, g in zip(lib["Barcode Sequence Reverse Complement"], lib["gene_id"])
              if g not in non_gateway}
df = pd.read_csv(FEATURES_TSV, sep="\t", low_memory=False)
df["barcode_12"] = df["cell_barcode_0"].str[:12]
df = df[~df["barcode_12"].isin(gateway_12) & (df["cell_count"] >= MIN_CELLS)]
df = df.sort_values("cell_count", ascending=False).drop_duplicates("barcode_12").reset_index(drop=True)

# 2. Candidate features (missing values -> feature median)
cand = [c for c in df.columns if "mNeonGreen" in c and df[c].dtype != object
        and c not in ("cell_barcode_0", "gene_symbol_0", "cell_count")
        and "AF750" not in c]
X = df[cand].astype(float).replace([np.inf, -np.inf], np.nan)
Z = StandardScaler().fit_transform(X.fillna(X.median()).to_numpy())

# 3. Feature selection. Some features are exact duplicates (e.g. cell_ and cytoplasm_ min_edge: the
#    cell's outer edge is the cytoplasm's edge), so ties are broken by pandas' default sort, as in the
#    original run.
iqr = np.percentile(Z, 75, axis=0) - np.percentile(Z, 25, axis=0)
score = iqr * (np.abs(Z) > HIT_Z).mean(axis=0)
rank = pd.DataFrame({"col": range(len(cand)), "iqr": iqr, "score": score})
rank = rank.sort_values("score", ascending=False).reset_index(drop=True)
passing = rank[rank["iqr"] >= IQR_MIN].reset_index(drop=True)
rho = np.abs(np.corrcoef(np.apply_along_axis(rankdata, 0, Z[:, passing["col"]]).T))
np.fill_diagonal(rho, 0)
kept = []
for i in passing.sort_values("score", ascending=False).index:
    if not kept or rho[i, kept].max() < MAX_SPEARMAN:
        kept.append(i)
selected = passing["col"].to_numpy()[kept]

# 4. PCA -> PHATE -> Leiden
pcs = PCA(n_components=PCA_VARIANCE, random_state=SEED).fit_transform(Z[:, selected])
op = phate.PHATE(knn=PHATE_KNN, random_state=SEED, verbose=False)
coords = op.fit_transform(pcs)
M = op.graph.diff_op
M = M.toarray() if hasattr(M, "toarray") else np.asarray(M)
M = (M + M.T) / 2
ii, jj = np.triu_indices(len(df), k=1)
keep = M[ii, jj] > EDGE_MIN
graph = Graph(n=len(df), edges=list(zip(ii[keep].tolist(), jj[keep].tolist())))
labels = np.array(leidenalg.find_partition(
    graph, leidenalg.RBConfigurationVertexPartition, weights=M[ii, jj][keep].tolist(),
    n_iterations=-1, seed=SEED, resolution_parameter=RESOLUTION).membership)

# 5. Number clusters by nuclear/cytoplasmic ratio
nc = df["nucleus_mNeonGreen_mean"] / df["cytoplasm_mNeonGreen_mean"].clip(lower=1.0)
order = nc.groupby(labels).mean().sort_values(ascending=False).index
cluster = pd.Series(labels).map({old: new for new, old in enumerate(order, start=1)})

out = df[["cell_barcode_0", "gene_symbol_0", "cell_count"]].assign(
    cluster=cluster.to_numpy(), phate_0=coords[:, 0], phate_1=coords[:, 1])
out.to_csv(OUT_TSV, sep="\t", index=False)
pd.Series([cand[i] for i in selected], name="feature").to_csv(
    OUT_TSV.with_name(OUT_TSV.stem + "_features.tsv"), sep="\t", index=False)
print(f"{len(df):,} ORFs, {len(cand)} candidate features, {len(selected)} selected, "
      f"{pcs.shape[1]} PCs, {cluster.nunique()} clusters -> {OUT_TSV}")
