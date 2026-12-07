"""
Build final submission-ready 6-page IEEE-formatted ICICF-2027 Camera-Ready Word (.docx)
from PAPER_CAMERA_READY_FINAL_6PAGES.md and figures/*.png.
"""
import os
import re
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

MD_PATH = r"e:\international\PAPER_CAMERA_READY_FINAL_6PAGES.md"
OUT_DOCX = r"e:\international\ICICF2027_Paper953_CameraReady_Final_6Pages.docx"
FIG_DIR = r"e:\international\figures"

WIDE_TABLES = {"TABLE I.", "TABLE III.", "TABLE V.", "TABLE VII.", "TABLE VIII."}


def clean_latex_and_unicode(text: str) -> str:
    replacements = [
        (r"\\text\{–\}", "–"),
        (r"\\text–", "–"),
        (r"\\Delta\s*G", "ΔG"),
        (r"\\Delta\s*MAE", "ΔMAE"),
        (r"\\hat\{y\}_\{p,j\}", "ŷ_{p,j}"),
        (r"\\hat\{y\}", "ŷ"),
        (r"\\bar\{y\}_\{p,<m\}", "ȳ_{p,<m}"),
        (r"\\bar\{r\}_\{p,<m\}", "r̄_{p,<m}"),
        (r"\\frac\{1\}\{m-1\}\\sum_\{j<m\}", "(1/(m−1)) Σ_{j<m}"),
        (r"\\frac\{m-1\}\{\(m-1\)\+\\lambda\}", "(m−1)/((m−1)+λ)"),
        (r"\\frac\{2\\min\(c_\{\\le 0\}, c_\{\\ge 0\}\) \+ 1\}\{1001\}", "(2·min(c_{≤0}, c_{≥0}) + 1)/1001"),
        (r"\\chi\^2", "χ²"),
        (r"\\alpha", "α"),
        (r"\\lambda", "λ"),
        (r"\\cdot", "·"),
        (r"\\times", "×"),
        (r"\\approx", "≈"),
        (r"\\ge", "≥"),
        (r"\\le", "≤"),
        (r"\\pm", "±"),
        (r"\\in", "∈"),
        (r"\\to", "→"),
        (r"\\dots", "…"),
        (r"\\\%", "%"),
        (r"\\\{", "{"),
        (r"\\\}", "}"),
        (r"G_0", "G₀"),
        (r"L_2", "L₂"),
        (r"R\^2", "R²"),
        (r"10\^\{-56\}", "10⁻⁵⁶"),
        (r"10\^\{-23\}", "10⁻²³"),
        (r"10\^\{-16\}", "10⁻¹⁶"),
        (r"10\^\{-11\}", "10⁻¹¹"),
        (r"10\^\{-7\}", "10⁻⁷"),
        (r"10\^\{-5\}", "10⁻⁵"),
        (r"10\^\{-3\}", "10⁻³"),
        (r"p_\{\\text\{boot\}\}", "p_boot"),
        (r"\\,", " "),
        (r"\\ ", " "),
    ]
    s = text.replace("$$", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)
    s = s.replace("\\max_", "max_").replace("\\max", "max")
    s = s.replace("$", "")
    s = re.sub(r"_\{([^}]{1,24})\}", r"_\1", s)
    s = s.replace("--", "—")
    return s


def add_formatted_runs(p, text: str, base_size: float = 9.0, base_bold: bool = False,
                       base_italic: bool = False, font_name: str = "Times New Roman"):
    text = clean_latex_and_unicode(text)
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos:m.start()])
            r.font.name = font_name
            r.font.size = Pt(base_size)
            r.bold = base_bold
            r.italic = base_italic
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2].replace("`", ""))
            r.font.name = font_name
            r.font.size = Pt(base_size)
            r.bold = True
            r.italic = base_italic
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1].replace("`", ""))
            r.font.name = font_name
            r.font.size = Pt(base_size)
            r.bold = base_bold
            r.italic = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = font_name
            r.font.size = Pt(base_size)
            r.bold = base_bold
            r.italic = base_italic
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        r.font.name = font_name
        r.font.size = Pt(base_size)
        r.bold = base_bold
        r.italic = base_italic


def set_section_columns(section, num_cols: int, space_twips: int = 280):
    sectPr = section._sectPr
    for existing in sectPr.findall(qn("w:cols")):
        sectPr.remove(existing)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), str(num_cols))
    cols.set(qn("w:space"), str(space_twips))
    sectPr.append(cols)


def configure_page(section):
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.72)
    section.left_margin = Inches(0.625)
    section.right_margin = Inches(0.625)


def set_table_ieee_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(f"""
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>
            <w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>
            <w:insideH w:val="none"/>
            <w:insideV w:val="none"/>
            <w:left w:val="none"/>
            <w:right w:val="none"/>
        </w:tblBorders>
    """)
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    tblPr.append(borders)


def set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    if not trPr.findall(qn("w:cantSplit")):
        trPr.append(OxmlElement("w:cantSplit"))


def set_row_bottom_border(row, sz: int = 6):
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = parse_xml(f"""
            <w:tcBorders {nsdecls("w")}>
                <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>
            </w:tcBorders>
        """)
        for old in tcPr.findall(qn("w:tcBorders")):
            tcPr.remove(old)
        tcPr.append(tcBorders)


def set_cell_padding(cell, top=14, bottom=14, left=24, right=24):
    tcPr = cell._tc.get_or_add_tcPr()
    mar = parse_xml(f"""
        <w:tcMar {nsdecls("w")}>
            <w:top w:w="{top}" w:type="dxa"/>
            <w:bottom w:w="{bottom}" w:type="dxa"/>
            <w:left w:w="{left}" w:type="dxa"/>
            <w:right w:w="{right}" w:type="dxa"/>
        </w:tcMar>
    """)
    for old in tcPr.findall(qn("w:tcMar")):
        tcPr.remove(old)
    tcPr.append(mar)


def remove_all_cell_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(f"""
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="none"/>
            <w:bottom w:val="none"/>
            <w:left w:val="none"/>
            <w:right w:val="none"/>
            <w:insideH w:val="none"/>
            <w:insideV w:val="none"/>
        </w:tblBorders>
    """)
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    tblPr.append(borders)


def add_figure(doc: Document, filename: str, caption: str, width_in: float = 3.25):
    path = os.path.join(FIG_DIR, filename)
    if not os.path.exists(path):
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(3)
    p_img.paragraph_format.space_after = Pt(1)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(path, width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.line_spacing = 0.98
    add_formatted_runs(p_cap, caption, base_size=7.6)


def render_table(doc: Document, caption: str, rows: list[list[str]], full_width: bool = False):
    if full_width:
        sec = doc.add_section(WD_SECTION.CONTINUOUS)
        configure_page(sec)
        set_section_columns(sec, 1)

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(3)
    p_cap.paragraph_format.space_after = Pt(1.5)
    p_cap.paragraph_format.keep_with_next = True
    add_formatted_runs(p_cap, caption, base_size=7.8, base_bold=True)

    ncols = len(rows[0])
    tbl = doc.add_table(rows=len(rows), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = True
    set_table_ieee_borders(tbl)
    font_sz = 7.3 if full_width else 6.8

    for r_idx, row_data in enumerate(rows):
        row = tbl.rows[r_idx]
        set_row_cant_split(row)
        for c_idx, val in enumerate(row_data):
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_padding(cell, top=14, bottom=14, left=24 if full_width else 18, right=24 if full_width else 18)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 0.96
            if r_idx < len(rows) - 1:
                p.paragraph_format.keep_with_next = True
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            add_formatted_runs(p, val.strip(), base_size=font_sz, base_bold=(r_idx == 0))
        if r_idx == 0:
            set_row_bottom_border(row, sz=6)

    if full_width:
        sec2 = doc.add_section(WD_SECTION.CONTINUOUS)
        configure_page(sec2)
        set_section_columns(sec2, 2)


def main():
    with open(MD_PATH, encoding="utf-8") as f:
        lines = [line.rstrip("\r\n") for line in f]

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(9.0)

    sec0 = doc.sections[0]
    configure_page(sec0)
    set_section_columns(sec0, 1)

    title = lines[0].lstrip("# ").strip()
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(5)
    p_title.paragraph_format.line_spacing = 1.03
    r_title = p_title.add_run(clean_latex_and_unicode(title))
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(20.0)

    auth_tbl = doc.add_table(rows=1, cols=3)
    auth_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_all_cell_borders(auth_tbl)
    authors = [
        ("Dr. V. Devisurya", "Assistant Professor (SLG)\nDepartment of Information Technology\nKongu Engineering College\nPerundurai, Tamil Nadu, India\ndevisurya.it@kongu.edu"),
        ("Mythili M", "Department of Information Technology\nKongu Engineering College\nPerundurai, Tamil Nadu, India\nmythilim.23it@kongu.edu"),
        ("Priyanka K", "Department of Information Technology\nKongu Engineering College\nPerundurai, Tamil Nadu, India\npriyankak.23it@kongu.edu"),
    ]
    for idx, (name, affil) in enumerate(authors):
        cell = auth_tbl.rows[0].cells[idx]
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.01
        rn = p.add_run(name + "\n")
        rn.font.name = "Times New Roman"
        rn.font.size = Pt(9.8)
        ra = p.add_run(affil)
        ra.font.name = "Times New Roman"
        ra.font.size = Pt(8.2)
        ra.italic = True

    sec_body = doc.add_section(WD_SECTION.CONTINUOUS)
    configure_page(sec_body)
    set_section_columns(sec_body, 2)

    i = 7
    in_refs = False
    pending_table_cap = None
    fig1_done = fig2_done = fig3_done = fig4_done = False

    while i < len(lines):
        line = lines[i].strip()
        if not line or line == "---":
            i += 1
            continue

        if line.startswith("## "):
            heading = line[3:].strip()
            if heading.lower() == "abstract":
                i += 1
                while i < len(lines) and not lines[i].strip():
                    i += 1
                abs_parts = []
                while i < len(lines) and lines[i].strip() and not lines[i].startswith("**Index Terms"):
                    abs_parts.append(lines[i].strip())
                    i += 1
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.space_before = Pt(1.5)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.line_spacing = 1.02
                r_lbl = p.add_run("Abstract—")
                r_lbl.font.name = "Times New Roman"
                r_lbl.font.size = Pt(9.0)
                r_lbl.bold = True
                r_lbl.italic = True
                add_formatted_runs(p, " ".join(abs_parts), base_size=9.0, base_bold=True)
                continue

            if heading.lower() == "references":
                in_refs = True
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(clean_latex_and_unicode(heading.upper()))
            r.font.name = "Times New Roman"
            r.font.size = Pt(9.5)
            r.bold = True
            i += 1
            continue

        if line.startswith("**Index Terms—**"):
            terms = line.replace("**Index Terms—**", "").strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.02
            r_lbl = p.add_run("Index Terms—")
            r_lbl.font.name = "Times New Roman"
            r_lbl.font.size = Pt(9.0)
            r_lbl.bold = True
            r_lbl.italic = True
            add_formatted_runs(p, terms, base_size=9.0, base_bold=True, base_italic=True)
            i += 1
            continue

        if line.startswith("### "):
            sub = line[4:].strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(clean_latex_and_unicode(sub))
            r.font.name = "Times New Roman"
            r.font.size = Pt(9.0)
            r.italic = True
            r.bold = True
            i += 1
            continue

        if line.startswith("#### TABLE "):
            pending_table_cap = line[5:].strip()
            i += 1
            continue

        if line.startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows = []
            for tl in tbl_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells):
                    continue
                rows.append(cells)
            cap = pending_table_cap or "TABLE"
            pending_table_cap = None
            is_wide = any(cap.startswith(wt) for wt in WIDE_TABLES)
            render_table(doc, cap, rows, full_width=is_wide)

            if cap.startswith("TABLE I.") and not fig2_done:
                add_figure(
                    doc,
                    "fig2_mae_benchmark.png",
                    "Fig. 2. 5-fold CV MAE (mg/dL) with 1,000-resample participant-cluster 95% CIs.",
                    width_in=3.15,
                )
                fig2_done = True
            continue

        if line.startswith("$$") and line.endswith("$$"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            r1 = p.add_run("ΔG = max")
            r1.font.name = "Times New Roman"
            r1.font.size = Pt(9.0)
            r_sub = p.add_run("0 < t ≤ 120 min")
            r_sub.font.name = "Times New Roman"
            r_sub.font.size = Pt(7.0)
            r_sub.font.subscript = True
            r2 = p.add_run(" G(t) − G₀   (1)")
            r2.font.name = "Times New Roman"
            r2.font.size = Pt(9.0)
            i += 1
            continue

        if line.startswith("* ") and not line.startswith("*\\*"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.13)
            p.paragraph_format.first_line_indent = Inches(-0.08)
            p.paragraph_format.space_before = Pt(0.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.02
            add_formatted_runs(p, "• " + line[2:], base_size=9.2)
            i += 1
            continue

        if re.match(r"^\d+\.\s+", line) or (in_refs and re.match(r"^\[\d+\]\s+", line)):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.16 if in_refs else 0.13)
            p.paragraph_format.first_line_indent = Inches(-0.16 if in_refs else -0.13)
            p.paragraph_format.space_before = Pt(0.5)
            p.paragraph_format.space_after = Pt(1.0)
            p.paragraph_format.line_spacing = 0.99 if in_refs else 1.02
            add_formatted_runs(p, line, base_size=7.9 if in_refs else 9.2)
            i += 1
            continue

        if line.startswith("*") and line.endswith("*") and len(line) > 4:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0.5)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 0.98
            add_formatted_runs(p, line.replace("\\*", "*"), base_size=7.3, base_italic=True)
            i += 1
            continue

        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(0.5)
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.line_spacing = 1.02
        add_formatted_runs(p, line, base_size=9.5)

        if not fig1_done and "(Fig. 1)" in line:
            add_figure(
                doc,
                "fig1_pipeline.png",
                "Fig. 1. Zero-leakage deployable photo-to-guidance pipeline.",
                width_in=3.20,
            )
            fig1_done = True
        elif not fig3_done and "(means 15.0" in line:
            add_figure(
                doc,
                "fig3_paired_diffs_and_variability.png",
                "Fig. 3. Left: Bootstrap ΔMAE (Holm-significant highlighted). Right: Identical-meal ΔG spread (87 meals) and personalization.",
                width_in=3.25,
            )
            fig3_done = True
        elif not fig4_done and "Table V and Fig. 4" in line:
            add_figure(
                doc,
                "fig4_spike_and_iauc.png",
                "Fig. 4. Left: Spike alert operating-point trade-offs. Right: Replication on 2-h positive iAUC/120 (r = 0.9513).",
                width_in=3.25,
            )
            fig4_done = True

        i += 1

    doc.save(OUT_DOCX)
    print(f"Saved {OUT_DOCX} ({os.path.getsize(OUT_DOCX)} bytes)")
    print(f"Embedded figures: fig1={fig1_done}, fig2={fig2_done}, fig3={fig3_done}, fig4={fig4_done}")


if __name__ == "__main__":
    main()
