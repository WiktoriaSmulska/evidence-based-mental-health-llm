"""Render the supervisor Markdown files to simple, printable DOCX files.

This is a documentation helper, not part of the EmpathyRAG pipeline.  It keeps
the Markdown files as the source of truth and produces Word versions for a
supervisor meeting.

Usage:
    .\\.venv\\Scripts\\python.exe docs\\supervisor\\render_docx.py
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor


HERE = Path(__file__).resolve().parent
FILES = ("STATUS_BRIEF.md", "TRANSCRIPT.md", "MEETING_GUIDE.md", "PILOT_RESULTS.md")

INLINE = re.compile(
    r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`|\[[^\]]+?\]\([^)]+?\))"
)
LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
IMAGE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)$")
BOLD = re.compile(r"\*\*(.+?)\*\*")
ITALIC = re.compile(r"\*(.+?)\*")
CODE = re.compile(r"`(.+?)`")


def _add_runs(paragraph, text: str) -> None:
    """Add text to a paragraph, honouring the small inline subset used here."""
    position = 0
    for match in INLINE.finditer(text):
        if match.start() > position:
            paragraph.add_run(text[position:match.start()])
        token = match.group(0)
        link = LINK.fullmatch(token)
        bold = BOLD.fullmatch(token)
        italic = ITALIC.fullmatch(token)
        code = CODE.fullmatch(token)
        if link:
            paragraph.add_run(link.group(1))
            url = link.group(2)
            if url.startswith(("http://", "https://")):
                paragraph.add_run(f" ({url})")
        elif bold:
            paragraph.add_run(bold.group(1)).bold = True
        elif italic:
            paragraph.add_run(italic.group(1)).italic = True
        elif code:
            run = paragraph.add_run(code.group(1))
            run.font.name = "Consolas"
            run.font.size = Pt(9)
        else:  # pragma: no cover - exhaustive above
            paragraph.add_run(token)
        position = match.end()
    if position < len(text):
        paragraph.add_run(text[position:])


def _add_heading(doc: Document, level: int, text: str) -> None:
    heading = doc.add_heading(level=min(level, 3))
    _add_runs(heading, text)
    for run in heading.runs:
        run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x5A)
    if level == 1:
        heading.alignment = WD_ALIGN_PARAGRAPH.LEFT


def _add_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    width = max(len(row) for row in rows)
    table = doc.add_table(rows=len(rows), cols=width)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row_index, row in enumerate(rows):
        for column_index in range(width):
            cell = table.cell(row_index, column_index)
            cell.text = ""
            paragraph = cell.paragraphs[0]
            value = row[column_index] if column_index < len(row) else ""
            _add_runs(paragraph, value)
            for run in paragraph.runs:
                run.font.size = Pt(9)
                if row_index == 0:
                    run.bold = True


def render(source: Path, destination: Path) -> None:
    lines = source.read_text(encoding="utf-8").splitlines()
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    section.top_margin = Cm(1.8)
    section.bottom_margin = Cm(1.8)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(4)

    index = 0
    while index < len(lines):
        line = lines[index].rstrip()
        stripped = line.strip()

        if not stripped:
            index += 1
            continue

        if stripped.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                row_line = lines[index].strip()
                if not re.fullmatch(r"\|?[\s:|-]+\|?", row_line):
                    cells = [cell.strip() for cell in row_line.strip("|").split("|")]
                    rows.append(cells)
                index += 1
            _add_table(doc, rows)
            doc.add_paragraph()
            continue

        heading = re.match(r"^(#{1,3})\s+(.*)$", stripped)
        if heading:
            _add_heading(doc, len(heading.group(1)), heading.group(2))
            index += 1
            continue

        if stripped == "---":
            index += 1
            continue

        image = IMAGE.fullmatch(stripped)
        if image:
            alt, target = image.groups()
            image_path = (source.parent / target).resolve()
            if image_path.exists():
                doc.add_picture(str(image_path), width=Cm(16.5))
                picture = doc.paragraphs[-1]
                picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
                picture.paragraph_format.space_after = Pt(2)
                if alt.strip():
                    caption = doc.add_paragraph()
                    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    caption.paragraph_format.space_after = Pt(8)
                    run = caption.add_run(alt.strip())
                    run.italic = True
                    run.font.size = Pt(8.5)
                    run.font.color.rgb = RGBColor(0x5C, 0x67, 0x7D)
            else:
                print(f"WARNING: missing image {image_path}")
                paragraph = doc.add_paragraph()
                _add_runs(paragraph, alt.strip() or target)
            index += 1
            continue

        if stripped.startswith("> "):
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.6)
            _add_runs(paragraph, stripped[2:])
            for run in paragraph.runs:
                run.italic = True
            index += 1
            continue

        bullet = re.match(r"^[-*]\s+(.*)$", stripped)
        if bullet:
            paragraph = doc.add_paragraph(style="List Bullet")
            _add_runs(paragraph, bullet.group(1))
            index += 1
            continue

        numbered = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if numbered:
            paragraph = doc.add_paragraph(style="List Number")
            _add_runs(paragraph, numbered.group(2))
            index += 1
            continue

        paragraph = doc.add_paragraph()
        _add_runs(paragraph, stripped)
        index += 1

    doc.save(destination)
    print(f"{source.name} -> {destination.name}")


def main() -> None:
    for name in FILES:
        source = HERE / name
        if source.exists():
            render(source, source.with_suffix(".docx"))


if __name__ == "__main__":
    main()
