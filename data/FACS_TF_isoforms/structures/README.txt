Structure files for Figure 3 M, N (MEIS2 x PBX2) and Q, R (NFYC x NFYB)
=======================================================================
All coordinates are untagged (HaloTag removed).

NFYC-1_NFYB_crystal_1N1J.pdb
    Crystal structure of the NF-Y histone-fold dimer (PDB 1N1J).
    chain A = NFYB, chain B = NFYC (reference, NFYC-1)

NFYC-3_NFYB_AF.pdb
    AlphaFold model of NFYB x NFYC-3, superposed onto the 1N1J NFYB.
    chain B = NFYB, chain C = NFYC-3 (alpha-2 helix of the histone fold, res 60-97, deleted)

MEIS2-3_PBX2_AF.cif
    AlphaFold3 model. chain A = MEIS2-3 (reference, 477 aa; UniProt O14770-1), chain B = PBX2

MEIS2-4_PBX2_AF.cif
    AlphaFold3 model. chain A = MEIS2-4 (306 aa; UniProt O14770-6), chain B = PBX2
    An alternative first exon replaces reference residues 1-89 with a single Met
    (MEIS2-4 residue n = reference residue n + 88).

pymol_renders/
    The images laid out in panels M and Q by fig03.py. fig03_ribbons_pymol.py re-renders them;
    the MEIS2 images were made with an earlier camera, so a re-render shows a different angle.

interface_af3.zip
    AlphaFold3 models and predicted aligned error of six NFYC x NFYB and five MEIS2 x PBX2
    complexes, for panels N and R (see the README.txt inside it).

Colors in the figures
    red  (#D8443C)  domain of interest (NFYC histone fold / MEIS2 MEINOX-HM)
    blue (#1F6E9C)  partner subunit (NFYB / PBX2)
    gray (#c9c9c9)  other
