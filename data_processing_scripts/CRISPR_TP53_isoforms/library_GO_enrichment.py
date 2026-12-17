#!/usr/bin/env python3
"""
GO enrichment of the genes targeted by the CRISPR sgRNA library.

Study set   the 2,205 targeting genes of the library (control groups excluded).
Background  human genes with >= 1 GO annotation in UniProt-GOA (goa_human.gaf), per namespace;
            annotations with evidence code ND or a NOT qualifier are left out.
Test        one-sided Fisher's exact test per GO term (goatools), counts propagated through the GO
            DAG, Benjamini-Hochberg FDR. Terms with 5 - 2,000 background genes and FDR < 0.05 are
            kept, for Biological Process (BP), Molecular Function (MF) and Cellular Component (CC).
Rows are sorted by namespace, FDR, P value and GO ID.

Input:
  ../../data/CRISPR_TP53_isoforms/sgRNA_library.csv
  go-basic.obo and goa_human.gaf.gz in --go-dir (Gene Ontology releases; the published table used
  go-basic.obo data-version releases/2026-07-26 and goa_human.gaf generated 2026-05-21)
Output  (../../data/CRISPR_TP53_isoforms/, or --out):
  library_GO_enrichment.csv     namespace, GO_ID, Term, Study_genes, Background_genes,
                                Fold_enrichment, P_uncorrected, FDR_BH, Genes

Run from anywhere:
  python library_GO_enrichment.py --go-dir DIR [--out PATH]
Requires: pandas, goatools.
"""
import argparse
import gzip
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from goatools.go_enrichment import GOEnrichmentStudy
from goatools.obo_parser import GODag

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent              # data_processing_scripts/CRISPR_TP53_isoforms/
ROOT = HERE.parents[1]                              # folder holding data/
DIR = ROOT / "data" / "CRISPR_TP53_isoforms"
LIBRARY = DIR / "sgRNA_library.csv"

CONTROL_PREFIXES = ("(NEG_CONTROL)", "POS_CONTROL_")
ALPHA = 0.05
MIN_TERM, MAX_TERM = 5, 2000
ASPECT = {"P": "BP", "F": "MF", "C": "CC"}
COLS = ["namespace", "GO_ID", "Term", "Study_genes", "Background_genes", "Fold_enrichment",
        "P_uncorrected", "FDR_BH", "Genes"]


def load_gaf(path):
    assoc = {ns: defaultdict(set) for ns in ASPECT.values()}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("!"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) <= 8 or f[6] == "ND" or f[3].startswith("NOT"):
                continue
            ns = ASPECT.get(f[8])
            if ns and f[2]:
                assoc[ns][f[2]].add(f[4])
    return {ns: dict(d) for ns, d in assoc.items()}


def enrich(ns, assoc, study, godag):
    population = set(assoc)
    goea = GOEnrichmentStudy(population, assoc, godag, propagate_counts=True, alpha=ALPHA,
                             methods=["fdr_bh"], log=None)
    rows = []
    for r in goea.run_study(sorted(set(study) & population), prt=None):
        if r.NS != ns or r.enrichment != "e":
            continue
        n_study, tot_study = r.ratio_in_study
        n_pop, tot_pop = r.ratio_in_pop
        if not MIN_TERM <= n_pop <= MAX_TERM:
            continue
        rows.append({"namespace": ns, "GO_ID": r.GO, "Term": r.name, "Study_genes": n_study,
                     "Background_genes": n_pop,
                     "Fold_enrichment": round((n_study / tot_study) / (n_pop / tot_pop), 2),
                     "P_uncorrected": r.p_uncorrected, "FDR_BH": r.p_fdr_bh,
                     "Genes": ";".join(sorted(r.study_items))})
    df = pd.DataFrame(rows, columns=COLS)
    df = df[df.FDR_BH < ALPHA]
    print(f"{ns}: {len(df):,} terms with FDR < {ALPHA} "
          f"(study {len(set(study) & population):,} / background {len(population):,} genes)")
    return df


def main():
    ap = argparse.ArgumentParser(description="GO enrichment of the sgRNA-library genes")
    ap.add_argument("--go-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=DIR / "library_GO_enrichment.csv")
    args = ap.parse_args()

    lib = pd.read_csv(LIBRARY)
    study = sorted(lib.loc[~lib.gene.str.startswith(CONTROL_PREFIXES), "gene"].unique())
    print(f"{len(study):,} targeting genes")
    godag = GODag(str(args.go_dir / "go-basic.obo"), prt=None)
    assoc = load_gaf(args.go_dir / "goa_human.gaf.gz")
    out = pd.concat([enrich(ns, assoc[ns], study, godag) for ns in ASPECT.values()])
    out["_ns"] = out.namespace.map({ns: i for i, ns in enumerate(ASPECT.values())})
    out = out.sort_values(["_ns", "FDR_BH", "P_uncorrected", "GO_ID"]).drop(columns="_ns")
    out.to_csv(args.out, index=False, lineterminator="\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
