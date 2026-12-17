# CRISPR_TP53_isoforms

CRISPR screens of nine TP53-isoform reporter cell lines, each sorted into a high and a low reporter
bin: sequencing reads → sgRNA counts → MAGeCK gene summaries. Outputs are in
[`data/CRISPR_TP53_isoforms/`](../../data/README.md).

| Step | Script | Input → output |
|------|--------|----------------|
| 1. Count | `count_sgRNAs.py` | 72 FASTQs + `sgRNA_library.csv` + `samples.csv` → `sgRNA_counts.tsv` |
| 2. MAGeCK | `run_mageck.py` | `sgRNA_counts.tsv` → `mageck_gene_summary/<cell_line>_HvL.gene_summary.txt` |
| GO enrichment | `library_GO_enrichment.py` | `sgRNA_library.csv` + Gene Ontology files → `library_GO_enrichment.csv` |

Step 1 needs the raw sequencing data. The other two run from the files in `data/` and reproduce them:

```bash
python data_processing_scripts/CRISPR_TP53_isoforms/run_mageck.py
python data_processing_scripts/CRISPR_TP53_isoforms/library_GO_enrichment.py --go-dir DIR
```

`--go-dir` must hold `go-basic.obo` and `goa_human.gaf.gz` from https://geneontology.org.

## Key settings

- **Counting.** The 20-nt spacer after `AACACCG` is assigned to an sgRNA by exact match, or to the
  unique sgRNA within 1 mismatch.
- **MAGeCK** 0.5.9.5 `test`, per cell line: three high replicates vs three low replicates,
  normalized to the 500 negative-control sgRNAs, gene LFC = median of its sgRNAs. LFC > 0 means the
  knockout raises the isoform's reporter level.
- **GO enrichment.** One-sided Fisher's exact test (goatools 1.6.9) of the 2,205 library genes
  against all annotated human genes, Benjamini-Hochberg FDR < 0.05.
