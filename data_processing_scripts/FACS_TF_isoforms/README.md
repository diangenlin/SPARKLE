# FACS_TF_isoforms

FACS-seq stability screen of the TF ORF library: sequencing reads → barcode counts per sort bin →
protein stability index (PSI). Outputs are in [`data/FACS_TF_isoforms/`](../../data/README.md).

| Step | Script | Input → output |
|------|--------|----------------|
| 1. Demultiplex | `01_demultiplex.sh` (bcl2fastq) | BCL run folder → one FASTQ per sample |
| 2. Count | `02_submit_all.sh` → `02_count_worker.sh` → `extract_barcode_from_reads.py` | FASTQ → barcode counts per sample |
| 3. Merge | `03_merge_barcode_counts.py` | per-sample counts → `merged_barcode_counts.csv` |
| 4. PSI | `bincounts_to_psi.py` | `TF_isoform_FACS_bin_counts.csv` → `TF_isoform_PSI_kinetics.csv` |
| Regional composition | `compute_regional_aa_composition.py` | PSI + master table → `TF_isoform_regional_aa_composition.csv` |

Steps 1 - 3 need the raw sequencing data. Between steps 3 and 4 (no script), the sample columns were
renamed to `t{time}_R{replicate}_bin{1-4}` and the rows restricted to the 2,955 analyzed ORFs.

Step 4 and the regional composition run from the files in `data/` and reproduce them exactly:

```bash
python data_processing_scripts/FACS_TF_isoforms/bincounts_to_psi.py
python data_processing_scripts/FACS_TF_isoforms/compute_regional_aa_composition.py
```

## Key settings

- **Counting.** The 24-nt ORF barcode is taken between its two flanking vector segments (≤ 1 edit
  each) and assigned by exact match to the library. One read = one count (no UMI).
- **PSI** = Σ (b × CPM_b) / Σ CPM_b over bins b = 1 - 4 (bin 1 = least stable, bin 4 = most
  stable). Missing when the four bin counts sum to < 20.
- **Steady-state PSI** = mean of `t0_R1` and `t0_R2`, both required (2,301 ORFs).
- **Regional composition.** Fraction of each amino acid in the whole protein, the first and last
  50 residues, disordered residues (metapredict ≥ 0.5) and structured residues.

Software: Python 3.10, bcl2fastq, edlib, minimap2/mappy, Biopython, metapredict (V3).
