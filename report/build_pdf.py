"""Собирает report/report.pdf из report/report.md. Запуск из корня: python report/build_pdf.py"""
import re
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, ListFlowable, ListItem,
)
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT

ROOT = Path(__file__).resolve().parent
pdfmetrics.registerFont(TTFont("Arial", r"C:\Windows\Fonts\arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", r"C:\Windows\Fonts\arialbd.ttf"))

PAGE_W, PAGE_H = A4
LEFT = 16 * mm
RIGHT = 16 * mm
TOP = 14 * mm
BOTTOM = 16 * mm
CONTENT_W = PAGE_W - LEFT - RIGHT

body = ParagraphStyle(
    "body", fontName="Arial", fontSize=9, leading=12, alignment=TA_JUSTIFY, spaceAfter=5,
)
h1 = ParagraphStyle(
    "h1", fontName="Arial-Bold", fontSize=13, leading=16, spaceAfter=6, spaceBefore=0,
)
h2 = ParagraphStyle(
    "h2", fontName="Arial-Bold", fontSize=11, leading=13.5, spaceBefore=9, spaceAfter=4,
)
h3 = ParagraphStyle(
    "h3", fontName="Arial-Bold", fontSize=10, leading=12.5, spaceBefore=7, spaceAfter=3,
)
cell = ParagraphStyle("cell", fontName="Arial", fontSize=7.2, leading=9)
cell_b = ParagraphStyle("cell_b", fontName="Arial-Bold", fontSize=7.2, leading=9)
caption = ParagraphStyle(
    "caption", fontName="Arial", fontSize=8, leading=10.5, alignment=TA_LEFT, spaceBefore=2, spaceAfter=8,
    textColor=colors.HexColor("#222222"),
)
bullet = ParagraphStyle(
    "bullet", fontName="Arial", fontSize=9, leading=12, alignment=TA_LEFT, leftIndent=8, spaceAfter=2,
)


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
    n = len(rows[0])
    widths = [CONTENT_W / n] * n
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


def figure(alt, rel):
    path = (ROOT / rel).resolve()
    img = Image(str(path))
    if path.name == "fdr_human.png":
        max_w = CONTENT_W
        max_h = 78 * mm
    else:
        max_w = 92 * mm
        max_h = 92 * mm
    scale = min(max_w / img.imageWidth, max_h / img.imageHeight, 1.0)
    img.drawWidth = img.imageWidth * scale
    img.drawHeight = img.imageHeight * scale
    img.hAlign = "CENTER"
    cap = Paragraph(xml(alt), caption)
    return KeepTogether([Spacer(1, 4), img, cap])


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Arial", 8)
    canvas.setFillColor(colors.HexColor("#444444"))
    canvas.drawCentredString(PAGE_W / 2, 8 * mm, f"{doc.page}")
    canvas.restoreState()


def flush_table(story, buffer):
    if buffer:
        story.append(Spacer(1, 2))
        story.append(table(buffer))
        story.append(Spacer(1, 4))
        buffer.clear()


def flush_list(story, items):
    if not items:
        return
    flow = []
    for item in items:
        flow.append(ListItem(Paragraph(xml(item), bullet), leftIndent=12, bulletColor=colors.black))
    story.append(ListFlowable(flow, bulletType="bullet", start="•", leftIndent=16, spaceAfter=6))
    items.clear()


def build():
    story = []
    table_buf = []
    list_buf = []
    image_re = re.compile(r"^!\[(.*)\]\((.*)\)$")
    for raw in (ROOT / "report.md").read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if line.startswith("|"):
            flush_list(story, list_buf)
            table_buf.append(line)
            continue
        flush_table(story, table_buf)
        if line.startswith("- "):
            list_buf.append(line[2:])
            continue
        flush_list(story, list_buf)
        if not line:
            continue
        m = image_re.match(line)
        if m:
            story.append(figure(m.group(1), m.group(2)))
        elif line.startswith("# "):
            story.append(Paragraph(xml(line[2:]), h1))
        elif line.startswith("## "):
            story.append(Paragraph(xml(line[3:]), h2))
        elif line.startswith("### "):
            story.append(Paragraph(xml(line[4:]), h3))
        else:
            story.append(Paragraph(xml(line), body))
    flush_table(story, table_buf)
    flush_list(story, list_buf)
    out = ROOT / "report.pdf"
    doc = SimpleDocTemplate(
        str(out), pagesize=A4,
        leftMargin=LEFT, rightMargin=RIGHT, topMargin=TOP, bottomMargin=BOTTOM,
        title="К08. Насколько можно доверять успеху среды BabyAI",
    )
    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(out)


if __name__ == "__main__":
    build()
