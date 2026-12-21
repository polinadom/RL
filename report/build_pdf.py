"""Собирает report/report.pdf из report/report.md. Запуск из корня: python report/build_pdf.py"""
import re
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY

ROOT = Path(__file__).resolve().parent
pdfmetrics.registerFont(TTFont("Arial", r"C:\Windows\Fonts\arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", r"C:\Windows\Fonts\arialbd.ttf"))

body = ParagraphStyle(
    "body", fontName="Arial", fontSize=9, leading=11.5, alignment=TA_JUSTIFY, spaceAfter=4,
)
h1 = ParagraphStyle(
    "h1", fontName="Arial-Bold", fontSize=13, leading=16, spaceAfter=6, spaceBefore=0,
)
h2 = ParagraphStyle(
    "h2", fontName="Arial-Bold", fontSize=11, leading=13, spaceBefore=7, spaceAfter=3,
)
cell = ParagraphStyle("cell", fontName="Arial", fontSize=7.5, leading=9)
cell_b = ParagraphStyle("cell_b", fontName="Arial-Bold", fontSize=7.5, leading=9)


def xml(text):
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"`([^`]+)`", r"<font face='Arial'>\1</font>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    return text


def table(lines):
    rows = []
    for line in lines:
        if re.match(r"^\|[-: |]+\|$", line):
            continue
        parts = [part.strip() for part in line.strip().strip("|").split("|")]
        style = cell_b if not rows else cell
        rows.append([Paragraph(xml(part), style) for part in parts])
    widths = [170 * mm / len(rows[0])] * len(rows[0])
    drawn = Table(rows, colWidths=widths, repeatRows=1)
    drawn.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Arial-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f2f2f2")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return drawn


def build():
    story = []
    buffer = []
    for raw in (ROOT / "report.md").read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if line.startswith("|"):
            buffer.append(line)
            continue
        if buffer:
            story.append(Spacer(1, 2))
            story.append(table(buffer))
            story.append(Spacer(1, 3))
            buffer = []
        if not line:
            continue
        if line.startswith("# "):
            story.append(Paragraph(xml(line[2:]), h1))
        elif line.startswith("## "):
            story.append(Paragraph(xml(line[3:]), h2))
        else:
            story.append(Paragraph(xml(line), body))
    if buffer:
        story.append(table(buffer))
    out = ROOT / "report.pdf"
    doc = SimpleDocTemplate(
        str(out), pagesize=A4,
        leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
        title="К08. Насколько можно доверять успеху среды BabyAI",
    )
    doc.build(story)
    print(out)


if __name__ == "__main__":
    build()
