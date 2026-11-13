"""Build the condensed final report as an editable .docx.

The content lives in FINAL_REPORT_DRAFT.md so there is one source of truth.
This script applies the typography, places each figure at its ``<<FIGURE n>>``
marker with the caption taken from the "Figure captions" section, and renders
the one markdown table as a real Word table.

    python build_final_report.py
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).parent
SOURCE = ROOT / "FINAL_REPORT_DRAFT.md"
FIGS = ROOT / "results" / "figures"
OUT = ROOT / "Group17865_Final_Report_DRAFT.docx"

INK = RGBColor(0x11, 0x11, 0x11)
GREY = RGBColor(0x55, 0x55, 0x55)

FIGURE_FILES = {
    1: "fig01_eigenvalues.png",
    2: "fig02_value_added.png",
    3: "fig03_placebo.png",
    4: "fig04_clark_west.png",
    5: "fig05_target_effect.png",
    6: "fig06_mechanism.png",
    7: "fig07_headline_by_forecaster.png",
}


def captions(text: str) -> dict[int, str]:
    """Pull the caption paragraphs out of the appendix section."""
    tail = text.split("## Figure captions", 1)[1]
    out: dict[int, str] = {}
    for block in re.split(r"\n\s*\n", tail):
        block = " ".join(block.split())
        match = re.match(r"\*\*Figure (\d+)\.\*\*\s*(.+)", block)
        if match:
            out[int(match.group(1))] = match.group(2)
    return out


def add_runs(para, text: str) -> None:
    """Render **bold** and *italic* inline spans."""
    for i, piece in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not piece:
            continue
        if i % 2 == 1:
            para.add_run(piece).bold = True
            continue
        for j, inner in enumerate(re.split(r"(?<!\*)\*([^*]+?)\*(?!\*)", piece)):
            if inner:
                para.add_run(inner).italic = j % 2 == 1


def main() -> None:
    text = SOURCE.read_text()
    caps = captions(text)

    # Drop the note-to-co-author block and the caption appendix.
    body = text.split("## Abstract", 1)[1].split("## Figure captions", 1)[0]
    body = "## Abstract" + body

    doc = Document()
    section = doc.sections[0]
    section.top_margin = section.bottom_margin = Inches(0.85)
    section.left_margin = section.right_margin = Inches(1.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = INK
    normal.paragraph_format.space_after = Pt(8)
    normal.paragraph_format.line_spacing = 1.15

    for level, size in ((1, 15), (2, 12), (3, 11)):
        style = doc.styles[f"Heading {level}"]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = INK
        style.paragraph_format.space_before = Pt(14 if level == 1 else 10)
        style.paragraph_format.space_after = Pt(4)

    # --- title block -------------------------------------------------------
    title = doc.add_paragraph()
    run = title.add_run("Factor-Level Deep-Learning Views in the "
                        "Black–Litterman Model")
    run.bold = True
    run.font.size = Pt(18)
    title.paragraph_format.space_after = Pt(4)

    for line, size, grey in (
            ("MScFE 690 Capstone · Group 17865", 11, False),
            ("Haastrup Jim · Shivanshu Garg", 11, False),
            ("Supervisor: Ivan Rudenko · 12 November 2026", 9.5, True)):
        para = doc.add_paragraph()
        run = para.add_run(line)
        run.font.size = Pt(size)
        if grey:
            run.font.color.rgb = GREY
        para.paragraph_format.space_after = Pt(2)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)

    # --- body --------------------------------------------------------------
    lines = body.splitlines()
    i = 0
    paragraph: list[str] = []

    def flush() -> None:
        nonlocal paragraph
        if not paragraph:
            return
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_runs(para, " ".join(paragraph))
        paragraph = []

    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped or stripped == "---":
            flush()
            i += 1
            continue

        marker = re.match(r"<<FIGURE (\d+)>>", stripped)
        if marker:
            flush()
            number = int(marker.group(1))
            path = FIGS / FIGURE_FILES[number]
            holder = doc.add_paragraph()
            holder.alignment = WD_ALIGN_PARAGRAPH.CENTER
            holder.paragraph_format.space_before = Pt(6)
            holder.paragraph_format.space_after = Pt(2)
            holder.add_run().add_picture(str(path), width=Inches(6.0))

            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            cap.paragraph_format.space_after = Pt(12)
            run = cap.add_run(f"Figure {number}. ")
            run.bold = True
            run.font.size = Pt(9)
            run = cap.add_run(caps.get(number, ""))
            run.font.size = Pt(9)
            run.font.color.rgb = GREY
            i += 1
            continue

        if stripped.startswith("#"):
            flush()
            level = len(stripped) - len(stripped.lstrip("#"))
            heading = stripped.lstrip("#").strip()
            doc.add_heading(heading, level=min(level, 3))
            i += 1
            continue

        if stripped.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append(cells)
                i += 1
            table = doc.add_table(rows=len(rows), cols=len(rows[0]))
            table.style = "Table Grid"
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    para = table.cell(r, c).paragraphs[0]
                    add_runs(para, cell)
                    for run in para.runs:
                        run.font.size = Pt(9.5)
                        if r == 0:
                            run.bold = True
            doc.add_paragraph().paragraph_format.space_after = Pt(6)
            continue

        if stripped.startswith(("- ", "> ")):
            flush()
            para = doc.add_paragraph(style="List Bullet"
                                     if stripped.startswith("- ") else None)
            if stripped.startswith("> "):
                para.paragraph_format.left_indent = Inches(0.35)
                para.paragraph_format.right_indent = Inches(0.35)
            chunk = [stripped[2:]]
            i += 1
            while (i < len(lines) and lines[i].strip()
                   and not lines[i].strip().startswith(("-", ">", "#", "|", "<<"))):
                chunk.append(lines[i].strip())
                i += 1
            add_runs(para, " ".join(chunk))
            if stripped.startswith("> "):
                for run in para.runs:
                    run.italic = True
            continue

        paragraph.append(stripped)
        i += 1

    flush()
    doc.save(OUT)
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
