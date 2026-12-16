"""The experimenter's guide as a PDF, from ``experiment/protocol/guide/GUIDE.md`` (T7.0 §14.21).

    python -m campaign guide [--links <data folder>/questionnaires/links.json] [--images experiment/protocol/guide/images]

The source is a small Markdown subset, readable on GitHub as it is:

- ``#``, ``##``, ``###`` headings; paragraphs; ``- `` bullets; ``1. `` numbered items; ``- [ ]`` check boxes;
  ``**bold**``, ``*italic*``, ``[text](url)``; pipe tables (first row is the header); ``---pagebreak---``;
- ``> IMAGE 03_glasses_on.png | 60 | description``: an image slot 60 mm high. If the file is in the images folder it
  is placed; otherwise a blank frame is drawn with the file name, and the description is printed under it either way;
- ``> QR form_a, form_b, form_c, ipd``: one QR code per link key, with its caption and the link written out;
- ``> SAY text``: a box with words the experimenter says aloud; ``> NOTE text``: a shaded box;
- ``{{key}}``: replaced by the link of that key.

The links live in a gitignored JSON (the repository is public, the forms must not collect strangers' answers)::

    {"form_a": {"url": "https://example.org/...", "caption": "Form A - before the session"}, ...}
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "experiment" / "protocol" / "guide" / "GUIDE.md"


def load_links(path: Path) -> Dict[str, dict]:
    if not Path(path).exists():
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: (v if isinstance(v, dict) else {"url": v, "caption": k}) for k, v in raw.items()}


def inline(text: str, links: Dict[str, dict]) -> str:
    """Markdown inline to reportlab markup; {{key}} to the link."""
    text = re.sub(r"\{\{(\w+)\}\}", lambda m: links.get(m.group(1), {}).get("url", f"[{m.group(1)}: link not set]"), text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2" color="#1f4e79"><u>\1</u></a>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![*\w])\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"<i>\1</i>", text)
    text = re.sub(r"`(.+?)`", r'<font face="Courier">\1</font>', text)
    return text


def parse(md: str) -> List[tuple]:
    """Blocks: (kind, payload). Kinds: h1 h2 h3 p bullets numbers checks table image qr say note pagebreak."""
    blocks: List[tuple] = []
    lines = md.replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.strip().startswith("<!--"):
            while i < len(lines) and "-->" not in lines[i]:
                i += 1
            i += 1
            continue
        if not ln.strip():
            i += 1
            continue
        if ln.strip() == "---pagebreak---":
            blocks.append(("pagebreak", None))
            i += 1
            continue
        m = re.match(r"(#{1,3}) (.*)", ln)
        if m:
            blocks.append((f"h{len(m.group(1))}", m.group(2)))
            i += 1
            continue
        m = re.match(r">\s*(IMAGE|QR|SAY|NOTE)\s+(.*)", ln)
        if m:
            kind, rest = m.group(1).lower(), m.group(2)
            i += 1
            while i < len(lines) and lines[i].startswith(">") and not re.match(r">\s*(IMAGE|QR|SAY|NOTE)\s", lines[i]):
                rest += " " + lines[i][1:].strip()
                i += 1
            if kind == "image":
                parts = [p.strip() for p in rest.split("|", 2)]
                blocks.append(("image", (parts[0], float(parts[1]) if len(parts) > 1 and parts[1] else 55.0,
                                         parts[2] if len(parts) > 2 else "")))
            elif kind == "qr":
                blocks.append(("qr", [k.strip() for k in rest.split(",") if k.strip()]))
            else:
                blocks.append((kind, rest))
            continue
        if ln.lstrip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            blocks.append(("table", rows))
            continue
        for kind, pat in (("checks", r"\s*- \[ \] (.*)"), ("bullets", r"\s*- (.*)"), ("numbers", r"\s*\d+\. (.*)")):
            if re.match(pat, ln):
                items = []
                while i < len(lines) and lines[i].strip():
                    mm = re.match(pat, lines[i])
                    if mm:
                        items.append(mm.group(1))
                    elif lines[i].startswith("  ") and items:
                        items[-1] += " " + lines[i].strip()
                    else:
                        break
                    i += 1
                blocks.append((kind, items))
                break
        else:
            para = [ln.strip()]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"(#{1,3} |>|\||\s*- |\s*\d+\. |---pagebreak)", lines[i]):
                para.append(lines[i].strip())
                i += 1
            blocks.append(("p", " ".join(para)))
    return blocks


def image_slots(md: str) -> List[tuple]:
    """(file, height_mm, description) of every image slot, for the agent that draws them."""
    return [b[1] for b in parse(md) if b[0] == "image"]


def build(out: Path, links_path: Path, images: Path, source: Path = SOURCE) -> Path:
    import segno
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                    SimpleDocTemplate, Spacer, Table, TableStyle)

    links = load_links(links_path)
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.6, leading=12.6, spaceAfter=4)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10, textColor=colors.HexColor("#404040"))
    cap = ParagraphStyle("c", parent=small, fontName="Helvetica-Oblique")
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=20, leading=24, alignment=0, spaceAfter=6,
                        textColor=colors.HexColor("#1f4e79"))
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=14, leading=17, spaceBefore=10, spaceAfter=4,
                        textColor=colors.HexColor("#1f4e79"))
    h3 = ParagraphStyle("h3", parent=ss["Heading3"], fontSize=11, leading=14, spaceBefore=7, spaceAfter=2)
    W = A4[0] - 36 * mm
    story: list = []

    def box(text, bg, label):
        t = Table([[Paragraph(f"<b>{label}</b> " + inline(text, links), body)]], colWidths=[W])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                               ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#8faadc")),
                               ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                               ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        return [t, Spacer(1, 4)]

    for kind, data in parse(Path(source).read_text(encoding="utf-8")):
        if kind in ("h1", "h2", "h3"):
            story.append(Paragraph(inline(data, links), {"h1": h1, "h2": h2, "h3": h3}[kind]))
        elif kind == "p":
            story.append(Paragraph(inline(data, links), body))
        elif kind in ("bullets", "numbers", "checks"):
            items = [ListItem(Paragraph(inline(t, links), body), leftIndent=14,
                              value="square" if kind == "checks" else None) for t in data]
            if kind == "numbers":
                story.append(ListFlowable(items, bulletType="1", leftIndent=16, bulletFontSize=9.6))
            elif kind == "checks":
                story.append(ListFlowable(items, bulletType="bullet", start="□", leftIndent=16, bulletFontSize=11))
            else:
                story.append(ListFlowable(items, bulletType="bullet", start="•", leftIndent=16, bulletFontSize=9))
        elif kind == "table":
            rows = [[Paragraph(inline(c, links), small) for c in r] for r in data]
            n = max(len(r) for r in rows)
            rows = [r + [""] * (n - len(r)) for r in rows]
            t = Table(rows, colWidths=[W / n] * n, repeatRows=1)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#a0a0a0")),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story += [t, Spacer(1, 5)]
        elif kind == "image":
            name, h, desc = data
            p = Path(images) / name
            if p.exists():
                from reportlab.lib.utils import ImageReader
                iw, ih = ImageReader(str(p)).getSize()
                hh = h * mm
                ww = min(W, hh * iw / ih)
                el = Image(str(p), width=ww, height=ww * ih / iw)
            else:
                el = Table([[Paragraph(f"<b>IMAGE</b> {name}", small)]], colWidths=[W], rowHeights=[h * mm])
                el.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#a0a0a0")),
                                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fafafa")),
                                        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "LEFT")]))
            story.append(KeepTogether([el, Paragraph(inline(desc, links), cap), Spacer(1, 6)]))
        elif kind == "qr":
            cells = []
            for key in data:
                ln = links.get(key)
                if not ln:
                    cells.append(Paragraph(f"<b>{key}</b>: link not set (add it to {Path(links_path).name})", small))
                    continue
                buf = io.BytesIO()
                segno.make(ln["url"], error="m").save(buf, kind="png", scale=8, border=2)
                buf.seek(0)
                side = min(36 * mm, W / len(data) - 6 * mm)
                cells.append([Image(buf, width=side, height=side),
                              Paragraph(f"<b>{inline(ln.get('caption', key), {})}</b>", small),
                              Paragraph(f'<a href="{ln["url"]}" color="#1f4e79">{ln["url"]}</a>', small)])
            t = Table([cells], colWidths=[W / len(data)] * len(data))
            t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
            story += [t, Spacer(1, 6)]
        elif kind == "say":
            story += box(data, "#eaf3e6", "Say:")
        elif kind == "note":
            story += box(data, "#fff4dc", "Note:")
        elif kind == "pagebreak":
            story.append(PageBreak())

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#808080"))
        canvas.drawString(18 * mm, 10 * mm, "EyeLab campaign 0.5 - experimenter's guide")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"page {doc.page}")
        canvas.restoreState()

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm,
                            bottomMargin=16 * mm, title="EyeLab campaign 0.5 - experimenter's guide", author="EyeLab")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return out
