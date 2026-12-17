#!/usr/bin/env python3
"""
Shared figure style for Adobe Illustrator-editable PDF output.

Use in every publication figure script:

    import sys
    sys.path.insert(0, str(PROJECT / "analysis/publication/scripts"))
    from pubfig_style import apply_illustrator_rc, savefig_illustrator

    apply_illustrator_rc()          # BEFORE creating any figure
    ...
    savefig_illustrator(fig, OUT_STEM)   # writes .pdf + .png and verifies

WHY THIS EXISTS
---------------
`pdf.fonttype = 42` alone is NOT sufficient for editable text in Illustrator.
It stops matplotlib emitting Type 3 fonts (outlines/paths, wholly uneditable),
but two further problems remain. Both were diagnosed empirically on 2026-08-27
by decompressing the PDF content stream.

1. **NEVER USE MATHTEXT.** This is the big one. matplotlib lays `$...$` out
   glyph-by-glyph and writes it as one `Tj` operator per character, each with its
   own `Td` offset. Illustrator faithfully reproduces that as **one text object
   per letter** -- so "log2(nuclear / cytoplasmic ratio)" arrives as ~35 separate
   objects and cannot be edited as a string. Ordinary labels are written as a
   single `[...] TJ` run and stay one editable text object.
   -> Write `log2(x)`, NOT `log$_2$(x)`. Apply subscripts in Illustrator.
   mathtext also drags in DejaVu Sans as a second embedded font unless
   `mathtext.rm` is redirected (this function does that as a safety net), but
   the per-glyph splitting happens regardless of font and is the real problem.

2. **Missing glyphs silently pull in a fallback font.** Arial does NOT contain
   U+2082 SUBSCRIPT TWO or the other Unicode sub/superscripts (verified against
   /System/Library/Fonts/Supplemental/Arial.ttf). Writing a literal "log₂" makes
   matplotlib fall back to DejaVu for that character -- and if no fallback has
   it, the glyph renders blank with a UserWarning. Arial DOES contain
   ρ (U+03C1), → (U+2192) and ≥ (U+2265), so those are safe as literals.
   Fonts that DO carry U+2082: Helvetica, Arial Unicode MS, DejaVu Sans,
   Lucida Grande -- switch the whole figure family to one of those if a real
   subscript glyph is required.

`savefig_illustrator()` checks all three failure modes (Type 3, multiple font
families, per-glyph text) on the written PDF and warns loudly, so these are
caught at render time rather than in Illustrator.
"""

from __future__ import annotations

import re
import zlib
from pathlib import Path

import matplotlib


# Glyphs ABSENT from Arial. Writing these literally either pulls in a fallback
# font or renders blank. The replacement is PLAIN TEXT -- deliberately not the
# mathtext form, which would split the label per-letter in Illustrator (see
# point 1 above). Add the real subscript/superscript in Illustrator instead.
KNOWN_MISSING_IN_ARIAL = {
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "⁻": "-", "⁰": "0", "¹": "1", "²": "2", "³": "3",
}


def apply_illustrator_rc(font: str = "Arial") -> None:
    """Set rcParams so saved PDFs open in Illustrator with editable text.

    Call once, before any figure is created.
    """
    rc = matplotlib.rcParams
    # Type 42 = embedded TrueType. Type 3 (the default) is outlines -> uneditable.
    rc["pdf.fonttype"] = 42
    rc["ps.fonttype"] = 42
    # Do not substitute the PDF base-14 fonts; keep our embedded subset.
    rc["pdf.use14corefonts"] = False
    # Keep text as text in SVG too, for the same reason.
    rc["svg.fonttype"] = "none"

    rc["font.family"] = "sans-serif"
    rc["font.sans-serif"] = [font, "Helvetica", "DejaVu Sans"]

    # THE KEY SETTING: render mathtext in the SAME family, so `$_2$` does not
    # drag DejaVu Sans into the PDF alongside Arial.
    rc["mathtext.fontset"] = "custom"
    rc["mathtext.rm"] = font
    rc["mathtext.it"] = f"{font}:italic"
    rc["mathtext.bf"] = f"{font}:bold"
    rc["mathtext.default"] = "regular"

    for k in ("text.color", "axes.labelcolor", "xtick.color", "ytick.color"):
        rc[k] = "black"


def audit_pdf_fonts(pdf_path: str | Path) -> dict:
    """Report embedded fonts, Type 3 usage, and per-glyph (split) text runs."""
    data = Path(pdf_path).read_bytes()
    fonts = sorted({m.decode() for m in
                    re.findall(rb"/BaseFont\s*/([A-Za-z0-9+\-_]+)", data)})
    # Strip the random 6-letter subset tag matplotlib prepends (e.g. "GOFYPY+").
    families = sorted({f.split("+", 1)[-1] for f in fonts})

    # Decompress the content streams and count how text is actually shown.
    #   "( ...) Tj"  preceded by its own Td  -> ONE GLYPH PER TEXT OBJECT.
    #                                           Illustrator splits every letter.
    #   "[ ...] TJ"                          -> one show-text op = one editable
    #                                           text object.
    # mathtext ($...$) is emitted per-glyph, which is what makes labels
    # uneditable-as-a-unit in Illustrator even when the font is fine.
    chunks = []
    for m in re.finditer(rb"stream\r?\n", data):
        start = m.end()
        end = data.find(b"endstream", start)
        try:
            chunks.append(zlib.decompress(data[start:end]))
        except Exception:
            pass
    body = b"\n".join(chunks).decode("latin-1")
    n_tj = len(re.findall(r"\)\s*Tj", body))
    n_TJ = len(re.findall(r"\]\s*TJ", body))

    return {"fonts": fonts, "families": families,
            "n_type3": data.count(b"/Type3"),
            "n_perglyph_tj": n_tj, "n_textrun_TJ": n_TJ}


def savefig_illustrator(fig, out_stem, dpi: int = 300, formats=("pdf", "png"),
                        verify: bool = True, quiet: bool = False,
                        bbox_inches="tight") -> None:
    """Save fig as {out_stem}.pdf/.png and verify the PDF is Illustrator-friendly.

    bbox_inches="tight" (default) crops to content. Pass None to keep the exact
    figsize canvas -- use this when a set of figures must share one page size.
    """
    out_stem = Path(out_stem)
    for ext in formats:
        p = out_stem.with_suffix(f".{ext}")
        fig.savefig(p, dpi=dpi, bbox_inches=bbox_inches)
        if not quiet:
            print(f"Saved: {p}")

    if not verify or "pdf" not in formats:
        return

    info = audit_pdf_fonts(out_stem.with_suffix(".pdf"))
    if info["n_type3"]:
        print(f"  !! {info['n_type3']} Type 3 font object(s) -- text will be "
              f"OUTLINES in Illustrator. Is pdf.fonttype=42 set before plotting?")
    elif len(info["families"]) > 1:
        print(f"  !! {len(info['families'])} font families embedded: "
              f"{info['families']}")
        print(f"     Text will arrive split across fonts. Usual cause: mathtext "
              f"not routed through the main family, or a glyph missing from it "
              f"(see KNOWN_MISSING_IN_ARIAL).")
    elif info["n_perglyph_tj"]:
        print(f"  !! {info['n_perglyph_tj']} glyphs drawn individually -- those "
              f"labels will split into ONE TEXT OBJECT PER LETTER in Illustrator.")
        print(f"     Cause: mathtext. Remove every $...$ from the figure's text "
              f"(e.g. use 'log2(x)' not 'log$_2$(x)') and re-render.")
    elif not quiet:
        print(f"  PDF text editable in Illustrator "
              f"(1 embedded font: {info['families'][0]}, no Type 3, "
              f"{info['n_textrun_TJ']} whole-string text runs)")


def find_mathtext(fig) -> list:
    """List figure text objects containing $...$ -- these split per-letter."""
    out = []
    for t in fig.findobj(match=lambda o: hasattr(o, "get_text")):
        s = t.get_text() or ""
        if s.count("$") >= 2:
            out.append(s)
    return out


def check_text_glyphs(fig) -> list:
    """List characters in the figure's text that Arial lacks. Empty == clean."""
    bad = []
    for t in fig.findobj(match=lambda o: hasattr(o, "get_text")):
        s = t.get_text() or ""
        for ch in s:
            if ch in KNOWN_MISSING_IN_ARIAL:
                bad.append((ch, s, KNOWN_MISSING_IN_ARIAL[ch]))
    return bad
