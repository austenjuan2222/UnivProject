import re
import sys
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

md, fig, out = sys.argv[1:4]
EA, LATIN = "標楷體", "Times New Roman"

doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Cm(2.54))


def set_font(run, size=12, bold=None):
    run.font.name = LATIN
    run.font.size = Pt(size)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(k), EA if k == "w:eastAsia" else LATIN)
    if bold is not None:
        run.bold = bold


st = doc.styles["Normal"]
st.font.name = LATIN
st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), EA)
st.paragraph_format.line_spacing = 1.5
st.paragraph_format.space_after = Pt(6)


def add_inline(p, text, size=12, bold=False):
    for part in re.split(r"(\*\*[^*]+\*\*)", text):
        if not part:
            continue
        b = bold
        if part.startswith("**") and part.endswith("**"):
            part, b = part[2:-2], True
        part = part.replace("`", "")
        set_font(p.add_run(part), size, b)


def para(text, size=12, bold=False, align=None, indent=True, space_after=6):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    if indent:
        p.paragraph_format.first_line_indent = Pt(24)
    p.paragraph_format.space_after = Pt(space_after)
    add_inline(p, text, size, bold)
    return p


def table(rows):
    rows = [r for r in rows if not re.fullmatch(r"\|?\s*(-+\s*\|\s*)*-+\s*\|?", r.strip())]
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    t = doc.add_table(rows=len(cells), cols=len(cells[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    import math
    w = [max(math.sqrt(len(r[j])) for r in cells) + 1.5 for j in range(len(cells[0]))]
    tot = sum(w)
    t.autofit = False
    for j in range(len(w)):
        t.columns[j].width = Cm(16 * w[j] / tot)
        for r_ in t.rows:
            r_.cells[j].width = Cm(16 * w[j] / tot)
    for i, row in enumerate(cells):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.text = ""
            p = c.paragraphs[0]
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_after = Pt(0)
            add_inline(p, val, 10.5, bold=(i == 0))
            if i == 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                tcPr = c._element.get_or_add_tcPr()
                shd = tcPr.makeelement(qn("w:shd"), {qn("w:val"): "clear", qn("w:color"): "auto", qn("w:fill"): "D9E2F3"})
                tcPr.append(shd)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


lines = open(md, encoding="utf-8").read().splitlines()
i = 0
in_refs = False
while i < len(lines):
    ln = lines[i]
    s = ln.strip()
    if not s:
        i += 1
        continue
    if s.startswith("# "):
        para(s[2:], 16, True, WD_ALIGN_PARAGRAPH.LEFT, indent=False, space_after=12)
    elif s.startswith("## "):
        in_refs = "參考文獻" in s
        para(s[3:], 14, True, indent=False, space_after=6)
    elif s.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            rows.append(lines[i]); i += 1
        table(rows)
        continue
    elif re.match(r"^表 3\.\d　", s):
        para(s, 12, True, WD_ALIGN_PARAGRAPH.CENTER, indent=False, space_after=3)
    elif s.startswith("（圖 3.1"):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(fig, width=Cm(16))
        para("圖 3.1　VD 經 5G 與 MEC 兩層聚合的部署架構", 12, True, WD_ALIGN_PARAGRAPH.CENTER, indent=False)
    elif s.startswith("- "):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Pt(24)
        p.paragraph_format.first_line_indent = Pt(-12)
        add_inline(p, "• " + s[2:])
    elif re.match(r"^\d+\. ", s):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Pt(24)
        p.paragraph_format.first_line_indent = Pt(-18)
        add_inline(p, s)
    elif re.fullmatch(r"\*\*[^*]+\*\*", s):
        para(s, 12, True, indent=False, space_after=2)
    elif in_refs and s.startswith("["):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Pt(30)
        p.paragraph_format.first_line_indent = Pt(-30)
        p.paragraph_format.line_spacing = 1.15
        add_inline(p, s, 11)
    else:
        para(s, indent=not in_refs)
    i += 1

doc.save(out)
print("saved", out)
