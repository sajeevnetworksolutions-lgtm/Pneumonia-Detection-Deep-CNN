"""
Builds publication-grade Word (.docx) and PDF (.pdf) research manuscripts directly
from the verified Markdown source (`research_paper.md`) and figures on disk.
"""

import html
import os
import re
import sys
from typing import Dict, List, Tuple

import matplotlib
from PIL import Image as PILImage

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MD_PATH = os.path.join(BASE_DIR, "research_paper.md")
DOCX_PATH = os.path.join(BASE_DIR, "research_paper.docx")
PDF_PATH = os.path.join(BASE_DIR, "research_paper.pdf")


def clean_math_tokens(text: str) -> str:
    """Converts inline LaTeX math snippets in research_paper.md into clean Unicode."""
    text = text.replace(r"I_{\text{gray}}(x, y) = 0.299\,R(x, y) + 0.587\,G(x, y) + 0.114\,B(x, y)",
                        "I_gray(x, y) = 0.299 R(x, y) + 0.587 G(x, y) + 0.114 B(x, y)")
    text = text.replace(r"$\hat{X} \in [0.0, 1.0]$", "X̂ ∈ [0.0, 1.0]")
    text = text.replace(r"$\ge 0.90$", "≥ 0.90")
    return text


def parse_markdown_blocks(md_text: str) -> List[Dict]:
    """Parses research_paper.md into structured semantic blocks."""
    lines = md_text.splitlines()
    blocks: List[Dict] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            blocks.append({"type": "hr"})
            i += 1
            continue

        # Display math block $$...$$
        if stripped.startswith("$$") and stripped.endswith("$$"):
            eq = clean_math_tokens(stripped[2:-2].strip())
            blocks.append({"type": "equation", "text": eq})
            i += 1
            continue

        # Headings
        if stripped.startswith("# "):
            blocks.append({"type": "title", "text": stripped[2:].strip()})
            i += 1
            continue
        if stripped.startswith("## "):
            blocks.append({"type": "h2", "text": stripped[3:].strip()})
            i += 1
            continue
        if stripped.startswith("### "):
            blocks.append({"type": "h3", "text": stripped[4:].strip()})
            i += 1
            continue

        # Standalone image ![alt](path)
        m_img = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if m_img:
            alt_text, rel_path = m_img.group(1), m_img.group(2)
            caption = ""
            # Peek ahead past blank line for *Fig. ...* caption
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n and lines[j].strip().startswith("*Fig."):
                caption = lines[j].strip()
                i = j + 1
            else:
                i += 1
            blocks.append({"type": "figure", "alt": alt_text, "path": rel_path, "caption": caption})
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-\|]+\|$", lines[i + 1].strip()):
            header_cells = [c.strip() for c in stripped.strip("|").split("|")]
            aligns = []
            for sep_cell in lines[i + 1].strip().strip("|").split("|"):
                s = sep_cell.strip()
                if s.startswith(":") and s.endswith(":"):
                    aligns.append("center")
                elif s.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            rows = []
            j = i + 2
            while j < n and lines[j].strip().startswith("|"):
                row_cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                while len(row_cells) < len(header_cells):
                    row_cells.append("")
                rows.append(row_cells[:len(header_cells)])
                j += 1

            # Check if previous block was a **Table N: ...** caption
            table_title = None
            if blocks and blocks[-1]["type"] == "paragraph" and blocks[-1]["text"].startswith("**Table "):
                table_title = blocks.pop()["text"]

            blocks.append({
                "type": "table",
                "title": table_title,
                "headers": header_cells,
                "aligns": aligns,
                "rows": rows,
            })
            i = j
            continue

        # Bullet list or numbered list
        if re.match(r"^[-*]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
            is_ordered = bool(re.match(r"^\d+\.\s+", stripped))
            items = []
            while i < n:
                s = lines[i].strip()
                if is_ordered:
                    m = re.match(r"^(\d+)\.\s+(.*)$", s)
                    if not m:
                        break
                    items.append((m.group(1) + ".", m.group(2)))
                else:
                    m = re.match(r"^[-*]\s+(.*)$", s)
                    if not m:
                        break
                    items.append(("•", m.group(1)))
                i += 1
            blocks.append({"type": "list", "ordered": is_ordered, "items": items})
            continue

        # Plain paragraph (merge consecutive non-empty non-special lines)
        para_lines = [stripped]
        j = i + 1
        while j < n:
            nxt = lines[j].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("|")
                or nxt.startswith("![")
                or nxt.startswith("$$")
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            j += 1
        blocks.append({"type": "paragraph", "text": " ".join(para_lines)})
        i = j

    return blocks


TOKEN_RE = re.compile(r"(\*\*.*?\*\*|\*[^*]+?\*|`[^`]+?`|\[[^\]]+?\]\([^)]+?\))")


def tokenize_inline(text: str) -> List[Tuple[str, str, str]]:
    """Splits text into (kind, content, extra) tuples for bold, italic, code, link, text."""
    text = clean_math_tokens(text)
    tokens: List[Tuple[str, str, str]] = []
    pos = 0
    for m in TOKEN_RE.finditer(text):
        if m.start() > pos:
            tokens.append(("text", text[pos:m.start()], ""))
        raw = m.group(0)
        if raw.startswith("**") and raw.endswith("**"):
            tokens.append(("bold", raw[2:-2], ""))
        elif raw.startswith("*") and raw.endswith("*"):
            tokens.append(("italic", raw[1:-1], ""))
        elif raw.startswith("`") and raw.endswith("`"):
            tokens.append(("code", raw[1:-1], ""))
        elif raw.startswith("["):
            lm = re.match(r"^\[(.*?)\]\((.*?)\)$", raw)
            if lm:
                tokens.append(("link", lm.group(1), lm.group(2)))
            else:
                tokens.append(("text", raw, ""))
        pos = m.end()
    if pos < len(text):
        tokens.append(("text", text[pos:], ""))
    return tokens


def strip_markdown_plain(text: str) -> str:
    """Returns plain unformatted text for width estimation."""
    return "".join(tok[1] for tok in tokenize_inline(text))


# ---------------------------------------------------------------------------
# ReportLab PDF Builder
# ---------------------------------------------------------------------------

def register_dejavu_fonts() -> None:
    ttf_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    pdfmetrics.registerFont(TTFont("DVSerif", os.path.join(ttf_dir, "DejaVuSerif.ttf")))
    pdfmetrics.registerFont(TTFont("DVSerif-Bold", os.path.join(ttf_dir, "DejaVuSerif-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DVSerif-Italic", os.path.join(ttf_dir, "DejaVuSerif-Italic.ttf")))
    pdfmetrics.registerFont(TTFont("DVSans", os.path.join(ttf_dir, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DVSans-Bold", os.path.join(ttf_dir, "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DVSans-Italic", os.path.join(ttf_dir, "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFont(TTFont("DVSans-BoldItalic", os.path.join(ttf_dir, "DejaVuSans-BoldOblique.ttf")))
    pdfmetrics.registerFont(TTFont("DVMono", os.path.join(ttf_dir, "DejaVuSansMono.ttf")))
    pdfmetrics.registerFont(TTFont("DVMono-Bold", os.path.join(ttf_dir, "DejaVuSansMono-Bold.ttf")))

    pdfmetrics.registerFontFamily(
        "DVSans",
        normal="DVSans",
        bold="DVSans-Bold",
        italic="DVSans-Italic",
        boldItalic="DVSans-BoldItalic",
    )
    pdfmetrics.registerFontFamily(
        "DVSerif",
        normal="DVSerif",
        bold="DVSerif-Bold",
        italic="DVSerif-Italic",
        boldItalic="DVSerif-Bold",
    )


def inline_to_rl_xml(text: str, code_size: float = 8.5, in_table: bool = False) -> str:
    """Safely converts inline markdown tokens into ReportLab XML markup."""
    parts = []
    for kind, content, extra in tokenize_inline(text):
        esc = html.escape(content, quote=False)
        if kind == "bold":
            parts.append(f"<b>{esc}</b>")
        elif kind == "italic":
            parts.append(f"<i>{esc}</i>")
        elif kind == "code":
            if in_table:
                parts.append(f"<font name='DVMono' size='{code_size}'>{esc}</font>")
            else:
                parts.append(f"<font name='DVMono' size='{code_size}' color='#1E3A8A'>{esc}</font>")
        elif kind == "link":
            if extra.startswith("http"):
                esc_url = html.escape(extra, quote=True)
                parts.append(f"<font color='#1D4ED8'><u><a href='{esc_url}'>{esc}</a></u></font>")
            else:
                parts.append(f"<font color='#1D4ED8'>{esc}</font>")
        else:
            parts.append(esc)
    return "".join(parts)


def compute_col_widths(headers: List[str], rows: List[List[str]], total_width_pt: float) -> List[float]:
    """Allocates proportional column widths cleanly so multi-column tables never clip."""
    ncols = len(headers)
    scores = []
    for c in range(ncols):
        hdr_w = max([len(w) for w in strip_markdown_plain(headers[c]).split()] + [4])
        # Use longest single whitespace-separated token in body + 35% of mean string length
        cell_lens = [len(strip_markdown_plain(r[c])) for r in rows] if rows else [8]
        max_token = max(
            [len(w) for r in rows for w in strip_markdown_plain(r[c]).split()] + [hdr_w]
        )
        p75_len = sorted(cell_lens)[int(0.75 * (len(cell_lens) - 1))] if cell_lens else 8
        score = max(hdr_w * 1.15, max_token * 0.95, 0.52 * p75_len)
        scores.append(max(score, 4.5))
    s_sum = sum(scores)
    widths = [total_width_pt * (sc / s_sum) for sc in scores]
    return widths


def build_pdf(blocks: List[Dict], output_pdf: str) -> None:
    register_dejavu_fonts()

    margin = 0.60 * inch
    page_w, page_h = letter
    usable_w = page_w - 2 * margin  # ~525.6 pt

    doc = SimpleDocTemplate(
        output_pdf,
        pagesize=letter,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=0.68 * inch,
        bottomMargin=0.65 * inch,
        title="Automated Pneumonia Detection from Chest Radiographs Using Deep CNNs with Batch-Normalized Spatial Regularization",
        author="Pneumonia Detection CAD Research Project",
    )

    styles = getSampleStyleSheet()
    st_title = ParagraphStyle(
        "PaperTitle",
        fontName="DVSans-Bold",
        fontSize=15.0,
        leading=19.5,
        textColor=colors.HexColor("#0F172A"),
        alignment=TA_CENTER,
        spaceAfter=10,
    )
    st_h2 = ParagraphStyle(
        "PaperH2",
        fontName="DVSans-Bold",
        fontSize=11.5,
        leading=15.0,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=12,
        spaceAfter=5,
        keepWithNext=True,
    )
    st_h3 = ParagraphStyle(
        "PaperH3",
        fontName="DVSans-Bold",
        fontSize=10.0,
        leading=13.5,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True,
    )
    st_body = ParagraphStyle(
        "PaperBody",
        fontName="DVSerif",
        fontSize=9.3,
        leading=13.4,
        textColor=colors.HexColor("#1E293B"),
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    )
    st_list = ParagraphStyle(
        "PaperList",
        parent=st_body,
        leftIndent=16,
        firstLineIndent=-10,
        spaceAfter=4,
    )
    st_eq = ParagraphStyle(
        "PaperEq",
        fontName="DVSerif-Italic",
        fontSize=10.0,
        leading=14.0,
        textColor=colors.HexColor("#0F172A"),
        alignment=TA_CENTER,
        spaceBefore=6,
        spaceAfter=6,
    )
    st_fig_cap = ParagraphStyle(
        "FigCap",
        fontName="DVSans-Italic",
        fontSize=8.3,
        leading=11.2,
        textColor=colors.HexColor("#334155"),
        alignment=TA_CENTER,
        spaceBefore=3,
        spaceAfter=10,
    )
    st_tbl_title = ParagraphStyle(
        "TblTitle",
        fontName="DVSans-Bold",
        fontSize=8.8,
        leading=11.8,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True,
    )

    story = []
    for idx, blk in enumerate(blocks):
        btype = blk["type"]
        if btype == "title":
            story.append(Paragraph(inline_to_rl_xml(blk["text"]), st_title))
        elif btype == "hr":
            story.append(Spacer(1, 3))
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#CBD5E1")))
            story.append(Spacer(1, 5))
        elif btype == "h2":
            story.append(Paragraph(inline_to_rl_xml(blk["text"]), st_h2))
        elif btype == "h3":
            story.append(Paragraph(inline_to_rl_xml(blk["text"]), st_h3))
        elif btype == "equation":
            story.append(Paragraph(html.escape(blk["text"]), st_eq))
        elif btype == "paragraph":
            story.append(Paragraph(inline_to_rl_xml(blk["text"], code_size=8.3), st_body))
        elif btype == "list":
            for marker, item_txt in blk["items"]:
                xml = f"<b>{html.escape(marker)}</b> {inline_to_rl_xml(item_txt, code_size=8.3)}"
                story.append(Paragraph(xml, st_list))
        elif btype == "figure":
            img_abs = os.path.join(BASE_DIR, blk["path"].replace("/", os.sep))
            if os.path.exists(img_abs):
                with PILImage.open(img_abs) as im:
                    pw, ph = im.size
                max_w = usable_w * 0.96
                max_h = 4.25 * inch
                scale = min(max_w / pw, max_h / ph)
                rl_img = RLImage(img_abs, width=pw * scale, height=ph * scale)
                rl_img.hAlign = "CENTER"
                cap_txt = blk["caption"].strip("*") if blk["caption"] else blk["alt"]
                cap_p = Paragraph(inline_to_rl_xml("*" + cap_txt + "*", code_size=7.8), st_fig_cap)
                story.append(KeepTogether([Spacer(1, 4), rl_img, cap_p]))
        elif btype == "table":
            ncols = len(blk["headers"])
            font_sz = 6.2 if ncols >= 9 else (6.9 if ncols >= 7 else 7.6)
            lead_sz = font_sz + 2.2
            hdr_style = ParagraphStyle(
                f"TH_{idx}", fontName="DVSans-Bold", fontSize=font_sz, leading=lead_sz,
                textColor=colors.white, alignment=TA_CENTER,
            )
            cell_styles = {
                "left": ParagraphStyle(f"TDL_{idx}", fontName="DVSans", fontSize=font_sz, leading=lead_sz, textColor=colors.HexColor("#0F172A"), alignment=TA_LEFT),
                "center": ParagraphStyle(f"TDC_{idx}", fontName="DVSans", fontSize=font_sz, leading=lead_sz, textColor=colors.HexColor("#0F172A"), alignment=TA_CENTER),
                "right": ParagraphStyle(f"TDR_{idx}", fontName="DVSans", fontSize=font_sz, leading=lead_sz, textColor=colors.HexColor("#0F172A"), alignment=TA_CENTER),
            }
            tbl_data = [[Paragraph(inline_to_rl_xml(h, code_size=font_sz, in_table=True), hdr_style) for h in blk["headers"]]]
            for r in blk["rows"]:
                row_p = []
                for c_idx, cell_val in enumerate(r):
                    al = blk["aligns"][c_idx] if c_idx < len(blk["aligns"]) else "left"
                    row_p.append(Paragraph(inline_to_rl_xml(cell_val, code_size=font_sz, in_table=True), cell_styles[al]))
                tbl_data.append(row_p)

            col_widths = compute_col_widths(blk["headers"], blk["rows"], usable_w)
            tbl = Table(tbl_data, colWidths=col_widths, repeatRows=1)
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
                ("LEFTPADDING", (0, 0), (-1, -1), 3.0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3.0),
            ]))
            group = []
            if blk["title"]:
                group.append(Paragraph(inline_to_rl_xml(blk["title"], code_size=8.2), st_tbl_title))
            group.append(tbl)
            group.append(Spacer(1, 8))
            story.append(KeepTogether(group[:2]) if len(blk["rows"]) <= 12 else group[0])
            if len(blk["rows"]) > 12:
                story.append(tbl)
                story.append(Spacer(1, 8))
            else:
                story.pop()
                story.append(KeepTogether(group))

    def draw_header_footer(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont("DVSans", 7.5)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(margin, page_h - 0.42 * inch, "Automated Pneumonia Detection Using Deep CNNs & Domain Generalization (Research Manuscript)")
        canvas.drawRightString(page_w - margin, 0.40 * inch, f"Page {doc_obj.page}")
        canvas.drawString(margin, 0.40 * inch, "Research Prototype — Not Clinically Validated")
        canvas.restoreState()

    doc.build(story, onFirstPage=draw_header_footer, onLaterPages=draw_header_footer)


# ---------------------------------------------------------------------------
# Word (.docx) Builder
# ---------------------------------------------------------------------------

def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=55, bottom=55, left=75, right=75) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for edge, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_inline_runs(paragraph, text: str, base_pt: float = 10.5, base_color: RGBColor = RGBColor(0x1E, 0x29, 0x3B), font_name: str = "Calibri") -> None:
    for kind, content, _ in tokenize_inline(text):
        run = paragraph.add_run(content)
        run.font.name = "Consolas" if kind == "code" else font_name
        run.font.size = Pt(max(7.0, base_pt - 0.8)) if kind == "code" else Pt(base_pt)
        if kind == "bold":
            run.bold = True
            run.font.color.rgb = base_color
        elif kind == "italic":
            run.italic = True
            run.font.color.rgb = base_color
        elif kind == "code":
            run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
        elif kind == "link":
            run.underline = True
            run.font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)
        else:
            run.font.color.rgb = base_color


def build_docx(blocks: List[Dict], output_docx: str) -> None:
    document = docx.Document()
    sec = document.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.70)
    sec.bottom_margin = Inches(0.70)
    sec.left_margin = Inches(0.65)
    sec.right_margin = Inches(0.65)

    # Header & Footer
    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hdr.add_run("Automated Pneumonia Detection Using Deep CNNs & Domain Generalization")
    hr.font.name = "Calibri"
    hr.font.size = Pt(8.5)
    hr.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    ftr = sec.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.LEFT
    fr = ftr.add_run("Research Prototype Notice: Academic Research Manuscript — Verified Empirical Results Only (Not Clinically Validated)")
    fr.font.name = "Calibri"
    fr.font.size = Pt(8.5)
    fr.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    usable_inches = 7.20

    for blk in blocks:
        btype = blk["type"]
        if btype == "title":
            p = document.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(8)
            r = p.add_run(strip_markdown_plain(blk["text"]))
            r.bold = True
            r.font.name = "Calibri"
            r.font.size = Pt(16.0)
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        elif btype == "hr":
            p = document.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(4)
            pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="1" w:color="CBD5E1"/></w:pBdr>')
            p._p.get_or_add_pPr().append(pBdr)
        elif btype == "h2":
            p = document.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            add_inline_runs(p, "**" + blk["text"] + "**", base_pt=12.5, base_color=RGBColor(0x1E, 0x3A, 0x8A))
        elif btype == "h3":
            p = document.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            add_inline_runs(p, "**" + blk["text"] + "**", base_pt=11.0, base_color=RGBColor(0x0F, 0x17, 0x2A))
        elif btype == "equation":
            p = document.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(blk["text"])
            r.italic = True
            r.font.name = "Cambria Math"
            r.font.size = Pt(10.5)
        elif btype == "paragraph":
            p = document.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.line_spacing = 1.15
            add_inline_runs(p, blk["text"], base_pt=10.0)
        elif btype == "list":
            for marker, item_txt in blk["items"]:
                p = document.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.left_indent = Inches(0.25)
                p.paragraph_format.first_line_indent = Inches(-0.15)
                p.paragraph_format.space_after = Pt(3)
                mr = p.add_run(marker + " ")
                mr.bold = True
                mr.font.name = "Calibri"
                mr.font.size = Pt(10.0)
                add_inline_runs(p, item_txt, base_pt=10.0)
        elif btype == "figure":
            img_abs = os.path.join(BASE_DIR, blk["path"].replace("/", os.sep))
            if os.path.exists(img_abs):
                with PILImage.open(img_abs) as im:
                    pw, ph = im.size
                max_w_in = 6.80
                max_h_in = 4.50
                scale = min(max_w_in / pw, max_h_in / ph)
                p_img = document.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(2)
                p_img.paragraph_format.keep_with_next = True
                p_img.add_run().add_picture(img_abs, width=Inches(pw * scale), height=Inches(ph * scale))

                p_cap = document.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_after = Pt(8)
                cap_txt = blk["caption"] if blk["caption"] else f"*{blk['alt']}*"
                add_inline_runs(p_cap, cap_txt, base_pt=8.8, base_color=RGBColor(0x33, 0x41, 0x55))
        elif btype == "table":
            if blk["title"]:
                p_t = document.add_paragraph()
                p_t.paragraph_format.space_before = Pt(8)
                p_t.paragraph_format.space_after = Pt(3)
                p_t.paragraph_format.keep_with_next = True
                add_inline_runs(p_t, blk["title"], base_pt=9.5, base_color=RGBColor(0x0F, 0x17, 0x2A))

            ncols = len(blk["headers"])
            table = document.add_table(rows=1 + len(blk["rows"]), cols=ncols)
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = False

            # Borders XML
            tblPr = table._tbl.tblPr
            borders = parse_xml(
                f'<w:tblBorders {nsdecls("w")}>'
                '<w:top w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>'
                '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>'
                '<w:left w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
                '<w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
                '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
                '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
                '</w:tblBorders>'
            )
            tblPr.append(borders)

            col_widths_pt = compute_col_widths(blk["headers"], blk["rows"], usable_inches * 72.0)
            cell_pt = 7.5 if ncols >= 9 else (8.0 if ncols >= 7 else 8.8)

            # Header row
            hdr_row = table.rows[0]
            trPr = hdr_row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:tblHeader"))
            for c_idx, h_txt in enumerate(blk["headers"]):
                cell = hdr_row.cells[c_idx]
                cell.width = Inches(col_widths_pt[c_idx] / 72.0)
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_shading(cell, "1E3A8A")
                set_cell_margins(cell)
                cp = cell.paragraphs[0]
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cp.paragraph_format.space_before = Pt(0)
                cp.paragraph_format.space_after = Pt(0)
                add_inline_runs(cp, "**" + strip_markdown_plain(h_txt) + "**", base_pt=cell_pt, base_color=RGBColor(0xFF, 0xFF, 0xFF))

            for r_idx, row_vals in enumerate(blk["rows"]):
                row_obj = table.rows[r_idx + 1]
                r_trPr = row_obj._tr.get_or_add_trPr()
                r_trPr.append(OxmlElement("w:cantSplit"))
                fill = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
                for c_idx, c_val in enumerate(row_vals):
                    cell = row_obj.cells[c_idx]
                    cell.width = Inches(col_widths_pt[c_idx] / 72.0)
                    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                    set_cell_shading(cell, fill)
                    set_cell_margins(cell)
                    cp = cell.paragraphs[0]
                    al = blk["aligns"][c_idx] if c_idx < len(blk["aligns"]) else "left"
                    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER if al in ("center", "right") else WD_ALIGN_PARAGRAPH.LEFT
                    cp.paragraph_format.space_before = Pt(0)
                    cp.paragraph_format.space_after = Pt(0)
                    add_inline_runs(cp, c_val, base_pt=cell_pt)

            sp = document.add_paragraph()
            sp.paragraph_format.space_before = Pt(0)
            sp.paragraph_format.space_after = Pt(4)

    document.save(output_docx)


def main():
    with open(MD_PATH, "r", encoding="utf-8") as f:
        md_text = f.read()
    blocks = parse_markdown_blocks(md_text)
    n_tables = sum(1 for b in blocks if b["type"] == "table")
    n_figs = sum(1 for b in blocks if b["type"] == "figure")
    n_h2 = sum(1 for b in blocks if b["type"] == "h2")
    print(f"Parsed {len(blocks)} blocks | Sections (H2): {n_h2} | Tables: {n_tables} | Figures: {n_figs}")

    build_docx(blocks, DOCX_PATH)
    print(f"Generated DOCX: {DOCX_PATH} ({os.path.getsize(DOCX_PATH):,} bytes)")

    build_pdf(blocks, PDF_PATH)
    print(f"Generated PDF:  {PDF_PATH} ({os.path.getsize(PDF_PATH):,} bytes)")


if __name__ == "__main__":
    main()
