# Data

Processed data read by the figure scripts, one folder per experiment. Raw imaging and sequencing
data will be available upon publication.

`TF_isoform_master_table.csv`: the TF ORF library, one row per ORF (2,955 ORFs, 1,584 genes), with
gene and isoform annotation, DNA-binding-domain family, reference isoform, protein features, coding
sequence and protein sequence.

## FACS_pep30

| File | Contents |
|------|----------|
| `TableS2_Peptide_library_FACS.xlsx` | pep30 peptide library FACS-seq (12,000 peptides): read counts and log2 relative stability for the steady-state and pulse-chase readouts. Column descriptions are in its `README` sheet |

## FACS_TF_isoforms

| File | Contents |
|------|----------|
| `TF_isoform_FACS_bin_counts.csv` | Read counts per ORF in the four sort bins (bin 1 = least stable, bin 4 = most stable) at 0, 2, 4, 6, 8 and 12 h of chase, two replicates, plus unsorted input |
| `TF_isoform_PSI_kinetics.csv` | Protein stability index (PSI, 1 - 4) per ORF, chase time and replicate. Steady-state PSI = mean of `t0_R1` and `t0_R2` |
| `TF_isoform_PSI_ops_facs.csv` | PSI per ORF, used with the OPS profiles in Figure 4 |
| `TF_isoform_regional_aa_composition.csv` (+ `.metadata.json`) | Amino-acid composition per ORF in five protein regions; Figure S10 E |
| `fig03_annotation_cache/` | UniProt domain features, DNA-binding-domain spans and AlphaFold pLDDT; Figure 3 |
| `structures/` | Structure models and rendered images for Figure 3 M, N, Q, R (see its `README.txt`) |
| `external/` | Published data from other studies (see its `README_external_reference.txt`) |

## OPS_TF_isoforms

| File | Contents |
|------|----------|
| `ops_steady_state_orf_profiles.tsv` | Steady-state profiles of 1,793 ORFs: cluster, PHATE coordinates, mNeonGreen image features |
| `ops_steady_state_clusters.tsv` | The 9 steady-state clusters: label, name, color, number of ORFs |
| `ops_selected_59_features.tsv` | The 59 features used for clustering |
| `ops_steady_state_coassignment_fraction.tsv` | ORF × ORF fraction of bootstrap re-clusterings in which two ORFs share a cluster |
| `ops_all_conditions_orf_features.tsv` | Per-ORF features and cell counts for the four conditions (30, 60, 120 min synthesis time, steady state) |
| `TF_isoform_barcode.csv` | ORF barcodes |
| `TF_isoform_cNLS_mapper.tsv`, `TF_isoform_uniprot_NLS_NES.tsv` | Predicted (cNLS Mapper) and UniProt-annotated NLS / NES per ORF |
| `TF_isoform_gtex_expression.csv` | GTEx expression (TPM) of library isoforms across tissues |

## CRISPR_TP53_isoforms

| File | Contents |
|------|----------|
| `sgRNA_library.csv` | 11,555 sgRNAs targeting 2,205 genes, plus 500 negative-control and 30 positive-control sgRNAs |
| `samples.csv` | The 72 sequenced samples: 9 reporter cell lines, high / low sort bin (3 replicates each) and unsorted (2 replicates) |
| `sgRNA_counts.tsv` | Read counts per sgRNA and sample |
| `mageck_gene_summary/` | MAGeCK gene summary, high vs low bin, one file per cell line |
| `library_GO_enrichment.csv` | GO enrichment of the library genes; Figure S13 A |

## Live-cell imaging

| File | Contents |
|------|----------|
| `live-cell_HaloTag-degrons/live-cell_pulse-chase_cells.csv` | Pulse-chase benchmark of HaloTag-only, HaloTag-Degron1 and HaloTag-Degron2 in U2OS cells, one row per cell; Figure S1 |
| `live-cell_TP53_isoforms/live-cell_timecourse.csv` | Pulse-chase of 10 TP53 isoforms in U2OS cells, summarized per isoform and timepoint; Figure S12 |
| `live-cell_TP53_isoforms/tp53_isoforms.csv` | The 12 TP53 ORFs of the library: steady-state OPS profile and FACS PSI |

## FACS_gating

Representative gates for the FACS experiments: `FlowJo_output_representative/` (PDF and its
[README](FACS_gating/FlowJo_output_representative/README.md)) and `FlowJo_data_representative/`
(FlowJo workspace files).
