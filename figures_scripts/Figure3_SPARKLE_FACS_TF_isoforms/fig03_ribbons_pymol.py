#!/usr/bin/env python3
"""
Figure 3 M, Q -- ray-trace the ribbon images that fig03.py lays out (optional step; needs PyMOL).

fig03.py does not need PyMOL: it reads the four images this script writes, which are already in
data/FACS_TF_isoforms/structures/pymol_renders/. Run this only to regenerate them from the
structure files.

  nfyc_panel_a.png       (Q, left)  NF-Y histone-fold dimer, PDB 1N1J: NFYB (blue, 0.12 transparent)
                                    + NFYC-1 histone fold (red); transparent background
  nfyc_panel_b.png       (Q, right) same camera; NFYB from 1N1J + AlphaFold NFYC-3 histone fold
                                    (residues 43-82), AlphaFold NFYB superposed on crystal NFYB
  meis2_panel_1935.png   (M, left)  AlphaFold3 MEIS2-3 x PBX2: MEINOX / HM 73-186 red, rest of MEIS2
                                    grey, PBX2 blue (0.12 transparent); white background
  meis2_panel_1936.png   (M, right) AlphaFold3 MEIS2-4 x PBX2, same camera (superposed on PBX2);
                                    retained MEINOX / HM = residues 2-98 of MEIS2-4 (= reference 90-186)

Chain identities and residue ranges: structures/README.txt.

Note: re-rendering reproduces the bundled NFYC images (Q) with the same camera (small shading
differences). The bundled MEIS2 images (M; 1014 x 1113 px, RGB) were made with an earlier camera;
re-rendering them gives a different angle. Existing images are therefore overwritten only with --force.

Input   (../../data/FACS_TF_isoforms/structures/):
  NFYC-1_NFYB_crystal_1N1J.pdb   chain A = NFYB, chain B = NFYC (NFYC-1)
  NFYC-3_NFYB_AF.pdb             chain B = NFYB, chain C = NFYC-3
  MEIS2-3_PBX2_AF.cif            chain A = MEIS2-3, chain B = PBX2
  MEIS2-4_PBX2_AF.cif            chain A = MEIS2-4, chain B = PBX2
Output  (../../data/FACS_TF_isoforms/structures/pymol_renders/)

Run:
  pymol -cq fig03_ribbons_pymol.py -- --force     (or: python fig03_ribbons_pymol.py --force)
Requires: pymol (open-source PyMOL).
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True

# Under `pymol -cq`, __file__ names PyMOL's own package; the code object still carries this file's path.
HERE = Path((lambda: 0).__code__.co_filename).resolve().parent   # figures_scripts/Figure3_SPARKLE_FACS_TF_isoforms/
ROOT = HERE.parents[1]
STRUCT = ROOT / "data" / "FACS_TF_isoforms" / "structures"
RENDERS = STRUCT / "pymol_renders"

NFYC_CRYST = STRUCT / "NFYC-1_NFYB_crystal_1N1J.pdb"
NFYC_AFDIM = STRUCT / "NFYC-3_NFYB_AF.pdb"
M35_CIF = STRUCT / "MEIS2-3_PBX2_AF.cif"
M36_CIF = STRUCT / "MEIS2-4_PBX2_AF.cif"
P_A = RENDERS / "nfyc_panel_a.png"
P_B = RENDERS / "nfyc_panel_b.png"
R35 = RENDERS / "meis2_panel_1935.png"
R36 = RENDERS / "meis2_panel_1936.png"

RGB_BLUE = [0.1216, 0.4314, 0.6118]   # #1F6E9C partner (NFYB / PBX2)
RGB_DOM = [0.8471, 0.2667, 0.2353]    # #D8443C folded domain of interest
RGB_GREY = [0.7882, 0.7882, 0.7882]   # #c9c9c9 other
PARTNER_TRANSP = 0.12                 # partner cartoon transparency, both figures


def pymol_cmd():
    import pymol
    try:
        pymol.finish_launching(["pymol", "-cq"])
    except Exception:
        pass
    from pymol import cmd
    return cmd


def render_nfyc(cmd):
    """Crystal histone-fold dimer + AlphaFold NFYC-3 histone fold, one locked camera (2 images)."""
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)          # transparent background (cropped on alpha later)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_highlight_color", "grey60")
    cmd.set("antialias", 2); cmd.set("ray_shadows", 0); cmd.set("specular", 0.2)
    cmd.set_color("nfyb_blue", RGB_BLUE)
    cmd.set_color("hfd_red", RGB_DOM)            # both NFYC chains = the histone-fold domain

    cmd.load(str(NFYC_CRYST), "cryst")
    cmd.load(str(NFYC_AFDIM), "afdim")
    cmd.align("afdim and chain B", "cryst and chain A")   # AlphaFold NFYB onto crystal NFYB

    cmd.hide("everything")
    cmd.color("nfyb_blue", "cryst and chain A")           # NFYB partner
    cmd.color("hfd_red", "cryst and chain B")             # NFYC wild-type histone fold
    cmd.color("hfd_red", "afdim and chain C")             # NFYC-3 histone fold
    cmd.set("cartoon_transparency", PARTNER_TRANSP, "cryst and chain A")

    cmd.show("cartoon", "cryst")
    cmd.orient("cryst")                                   # shared camera: set once, locked
    cmd.turn("y", 15)

    cmd.hide("cartoon", "afdim")                          # image a: crystal NFYB / NFYC
    cmd.show("cartoon", "cryst")
    cmd.ray(1500, 1250); cmd.png(str(P_A), dpi=300)

    cmd.hide("cartoon", "cryst and chain B")              # image b: NFYC-3 histone fold in its place
    cmd.show("cartoon", "cryst and chain A")
    cmd.show("cartoon", "afdim and chain C and resi 43-82")
    cmd.ray(1500, 1250); cmd.png(str(P_B), dpi=300)
    print("NFYC images:", P_A, P_B)


def render_meis2(cmd):
    """MEIS2-3 / MEIS2-4 x PBX2 (AlphaFold3), identical camera via the shared PBX2 chain."""
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)          # opaque white background (cropped on content later)
    cmd.set("antialias", 2); cmd.set("ray_shadows", 0)
    cmd.set("cartoon_fancy_helices", 1); cmd.set("cartoon_highlight_color", "grey60")
    cmd.set("ambient", 0.38); cmd.set("specular", 0.22)
    cmd.set("ray_trace_mode", 1); cmd.set("ray_trace_color", "grey20")
    cmd.set("cartoon_transparency", 0.0)
    cmd.set_color("cl_red", RGB_DOM)
    cmd.set_color("cl_blue", RGB_BLUE)
    cmd.set_color("cl_grey", RGB_GREY)

    cmd.load(str(M35_CIF), "m35")
    cmd.load(str(M36_CIF), "m36")
    cmd.align("m36 and chain B", "m35 and chain B")       # superpose on the identical PBX2 chain

    cmd.hide("everything"); cmd.show("cartoon", "m35 or m36")
    cmd.color("cl_grey", "m35 and chain A")
    cmd.color("cl_red", "m35 and chain A and resi 73-186")    # MEINOX / HM 73-186
    cmd.color("cl_blue", "m35 and chain B")
    cmd.color("cl_grey", "m36 and chain A")
    cmd.color("cl_red", "m36 and chain A and resi 2-98")      # retained MEINOX / HM, MEIS2-4 numbering
    cmd.color("cl_blue", "m36 and chain B")

    PBX = "47-103+186-218"                                    # PBX2 residues shown (interface region)
    SHOW35 = f"(m35 and chain A and resi 59-160) or (m35 and chain B and resi {PBX})"
    SHOW36 = f"(m36 and chain A and resi 1-75)   or (m36 and chain B and resi {PBX})"
    MOD35 = f"(m35 and chain A and resi 18-162) or (m35 and chain B and resi {PBX})"
    cmd.hide("cartoon", "all")
    cmd.show("cartoon", SHOW35); cmd.show("cartoon", SHOW36)
    cmd.set("cartoon_transparency", PARTNER_TRANSP, "(m35 or m36) and chain B")

    cmd.disable("m36")
    cmd.orient(MOD35); cmd.turn("y", 30); cmd.zoom(SHOW35, 3)
    view = cmd.get_view()

    def render(obj, png):
        cmd.disable("all"); cmd.enable(obj); cmd.set_view(view)
        cmd.ray(1500, 1400); cmd.png(png, dpi=300)

    render("m35", str(R35)); render("m36", str(R36))
    print("MEIS2 images:", R35, R36)


def main():
    existing = [p.name for p in (P_A, P_B, R35, R36) if p.exists()]
    if existing and "--force" not in sys.argv:
        sys.exit(f"{RENDERS} already holds {existing}; pass --force to overwrite (see the module docstring).")
    RENDERS.mkdir(parents=True, exist_ok=True)
    cmd = pymol_cmd()
    render_nfyc(cmd)
    render_meis2(cmd)


if __name__ in ("__main__", "pymol"):
    main()
