"""Build the one-page Solution Design Document as a .docx.

The content lives in SOLUTION_DESIGN.md so there is one source of truth; this
script only applies the typography.  Lead-in phrases written as **bold.** at
the start of a paragraph become bold runs, which is what keeps a one-page
document scannable without spending a line on each heading.

    python build_solution_design.py
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).parent
SOURCE = ROOT / "SOLUTION_DESIGN.md"
OUT = ROOT / "Group17865_Solution_Design_Document.docx"

INK = RGBColor(0x11, 0x11, 0x11)
GREY = RGBColor(0x55, 0x55, 0x55)


def main() -> None:
    lines = SOURCE.read_text().splitlines()
    doc = Document()

    section = doc.sections[0]
    section.top_margin = section.bottom_margin = Inches(0.7)
    section.left_margin = section.right_margin = Inches(0.85)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)
    normal.font.color.rgb = INK
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.03

    # --- title block -------------------------------------------------------
    title = doc.add_paragraph()
    run = title.add_run("Solution Design Document")
    run.bold = True
    run.font.size = Pt(16)
    title.paragraph_format.space_after = Pt(2)

    sub = doc.add_paragraph()
    run = sub.add_run("Factor-level views from deep learning in the "
                      "Black–Litterman model")
    run.bold = True
    run.font.size = Pt(11)
    sub.paragraph_format.space_after = Pt(1)

    meta = doc.add_paragraph()
    run = meta.add_run("MScFE 690 Capstone  ·  Group 17865  ·  "
                       "Haastrup Jim and Shivanshu Garg")
    run.font.size = Pt(9)
    run.font.color.rgb = GREY
    meta.paragraph_format.space_after = Pt(10)

    # --- body --------------------------------------------------------------
    body = [l for l in lines[5:] if l.strip() and not l.startswith("---")]
    blocks, current = [], []
    for line in body:
        if line.startswith("**") and current:
            blocks.append(" ".join(current))
            current = [line.strip()]
        else:
            current.append(line.strip())
    if current:
        blocks.append(" ".join(current))

    for block in blocks:
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for i, piece in enumerate(re.split(r"\*\*(.+?)\*\*", block)):
            if not piece:
                continue
            run = para.add_run(piece)
            run.bold = i % 2 == 1

    # --- one figure, because the result is easier to see than to read ------
    figure = ROOT / "results" / "figures" / "fig02_value_added_compact.png"
    if figure.exists():
        holder = doc.add_paragraph()
        holder.alignment = WD_ALIGN_PARAGRAPH.CENTER
        holder.paragraph_format.space_before = Pt(4)
        holder.paragraph_format.space_after = Pt(2)
        holder.add_run().add_picture(str(figure), width=Inches(5.6))

        caption = doc.add_paragraph()
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = caption.add_run(
            "Both approaches lose steadily to their own uninformative twin "
            "over the fifteen-year test. The question was which structure "
            "wins; the answer is that neither does.")
        run.italic = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = GREY

    doc.save(OUT)
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
