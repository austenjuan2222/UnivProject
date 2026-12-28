"""組出期末書面報告（第 1～4 節）的 Markdown 與 Word 檔。

python scripts/build_final_report.py <輸出 .docx> [<輸出 .md>]

- 第 1、2 節：docs/final_report_s12.md（引用寫成 {key}）
- 第 3 節：docs/report_section3_5g.md（原本用 docs/references.md 的編號，這裡換成 key）
- 參考文獻依全文第一次引用的順序重新編號，未引用的不列。
"""
import os
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = sys.argv[1]
OUT_MD = sys.argv[2] if len(sys.argv) > 2 else None
EA, LATIN = "標楷體", "Times New Roman"
# 姓名、學號不放進公開 repo：產生 Word 時用環境變數帶入
NAME = os.environ.get("REPORT_NAME", "（姓名）")
SID = os.environ.get("REPORT_ID", "（學號）")

COVER = [
    ("115 學年度第 1 學期", 16, False),
    ("智慧物聯網實務　期末專題書面報告", 20, True),
    ("", 12, False),
    ("智慧交通可信任聯邦式學習：", 22, True),
    ("國道 VD 車速預測、資安防護與 5G MEC 部署", 22, True),
    ("", 12, False),
    ("", 12, False),
    ("系　　級：資訊工程學系", 16, False),
    (f"姓　　名：{NAME}", 16, False),
    (f"學　　號：{SID}", 16, False),
    ("繳交日期：2026 年 12 月", 16, False),
]

# 第 3 節原本的編號（docs/references.md）→ key
S3_NUM = {1: "vd", 9: "krum", 12: "secagg", 14: "hmac", 15: "eddsa", 19: "m2410", 20: "lorawan",
          21: "mec", 22: "lecture", 25: "m2083", 26: "m2134", 27: "ts23501", 28: "ts33501"}

REFS = {
    "vd": "交通部高速公路局（2024）。交通資料庫：車輛偵測器 VD 動態資訊歷史資料（MOTC v2.0 VDLive）。政府資料開放授權條款－第 1 版。https://tisvcloud.freeway.gov.tw/history/motc20/VD/",
    "vdstd": "交通部（2020）。即時路況資料標準 v2.0（車輛偵測器 VD 資料格式）。",
    "lecture": "大同大學智慧物聯網實務課程講義：Lecture 3 物聯網安全簡介、Lecture 4 應用架構與 SSL/TLS、Lecture 6 RFID 系統安全、Lecture 7 行動通訊、智慧交通（115 學年度第 1 學期，TronClass）。",
    "pytorch": "Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. Advances in Neural Information Processing Systems 32 (NeurIPS 2019).",
    "flower": "Beutel, D. J., et al. (2020). Flower: A friendly federated learning framework. arXiv:2007.14390.",
    "fedavg": "McMahan, B., Moore, E., Ramage, D., Hampson, S., & Agüera y Arcas, B. (2017). Communication-efficient learning of deep networks from decentralized data. Proceedings of AISTATS 2017.",
    "dpsgd": "Abadi, M., et al. (2016). Deep learning with differential privacy. Proceedings of ACM CCS 2016.",
    "opacus": "Yousefpour, A., et al. (2021). Opacus: User-friendly differential privacy library in PyTorch. arXiv:2109.12298.",
    "rdp": "Mironov, I. (2017). Rényi differential privacy. IEEE 30th Computer Security Foundations Symposium (CSF 2017).",
    "hmac": "Krawczyk, H., Bellare, M., & Canetti, R. (1997). HMAC: Keyed-hashing for message authentication (RFC 2104). IETF.",
    "eddsa": "Josefsson, S., & Liusvaara, I. (2017). Edwards-curve digital signature algorithm (EdDSA) (RFC 8032). IETF.",
    "yin": "Yin, D., Chen, Y., Ramchandran, K., & Bartlett, P. (2018). Byzantine-robust distributed learning: Towards optimal statistical rates. Proceedings of ICML 2018.",
    "krum": "Blanchard, P., El Mhamdi, E. M., Guerraoui, R., & Stainer, J. (2017). Machine learning with adversaries: Byzantine tolerant gradient descent. Advances in Neural Information Processing Systems 30 (NeurIPS 2017).",
    "secagg": "Bonawitz, K., et al. (2017). Practical secure aggregation for privacy-preserving machine learning. Proceedings of ACM CCS 2017.",
    "x25519": "Langley, A., Hamburg, M., & Turner, S. (2016). Elliptic curves for security (RFC 7748). IETF.",
    "shamir": "Shamir, A. (1979). How to share a secret. Communications of the ACM, 22(11), 612–613.",
    "hkdf": "Krawczyk, H., & Eronen, P. (2010). HMAC-based extract-and-expand key derivation function (HKDF) (RFC 5869). IETF.",
    "chacha": "Nir, Y., & Langley, A. (2018). ChaCha20 and Poly1305 for IETF protocols (RFC 8439). IETF.",
    "code": f"{NAME}（2026）。UnivProject：智慧交通可信任聯邦式學習程式碼。GitHub：austenjuan2222/UnivProject。",
    "mec": "ETSI (2016). Mobile Edge Computing (MEC); Framework and Reference Architecture (ETSI GS MEC 003).",
    "m2083": "ITU-R (2015, September). IMT Vision – Framework and overall objectives of the future development of IMT for 2020 and beyond (Recommendation ITU-R M.2083-0).",
    "ts23501": "3GPP (2020). System architecture for the 5G System (5GS) (3GPP TS 23.501 V15.11.0, Release 15; ETSI TS 123 501 V15.11.0, 2020-10).",
    "m2410": "ITU-R (2017, November). Minimum requirements related to technical performance for IMT-2020 radio interface(s) (Report ITU-R M.2410-0).",
    "lorawan": "LoRa Alliance (2017). LoRaWAN 1.1 Specification.",
    "m2134": "ITU-R (2008). Requirements related to technical performance for IMT-Advanced radio interface(s) (Report ITU-R M.2134).",
    "ts33501": "3GPP (2020). Security architecture and procedures for 5G System (3GPP TS 33.501 V15.9.0, Release 15; ETSI TS 133 501 V15.9.0, 2020-08).",
}

FIG_NOTE = ("圖表來源：圖 2.1、2.3、2.4、3.1 由本專題程式（scripts/plot_report_data_split.py、plot_privacy_tradeoff.py、"
            "plot_horizon_summary.py、draw_5g_architecture.py）依實驗結果繪製；圖 2.5～2.8 為本人執行程式的畫面與輸出，"
            "皆非引用他人圖表。")


def section3() -> str:
    s = (ROOT / "docs/report_section3_5g.md").read_text(encoding="utf-8")
    s = s.split("## 本節引用的參考文獻")[0].rstrip() + "\n"
    s = re.sub(r"\[(\d+)\]", lambda m: "{" + S3_NUM[int(m.group(1))] + "}", s)
    s = s.replace("（圖 3.1　VD → 5G 基地台／MEC → 交控中心的部署架構）",
                  "![圖 3.1　VD 經 5G 與 MEC 兩層聚合的部署架構](docs/figures/fig3_1_5g_architecture.png)")
    return s


body = (ROOT / "docs/final_report_s12.md").read_text(encoding="utf-8").rstrip() + "\n\n" + section3()
order = []
for k in re.findall(r"\{([a-z0-9]+)\}", body):
    if k not in REFS:
        raise SystemExit(f"沒有定義的文獻 key：{k}")
    if k not in order:
        order.append(k)
num = {k: i + 1 for i, k in enumerate(order)}
body = re.sub(r"\{([a-z0-9]+)\}", lambda m: f"[{num[m.group(1)]}]", body)
refs_md = "# 4　參考文獻\n\n" + "\n\n".join(f"[{num[k]}] {REFS[k]}" for k in order) + "\n\n" + FIG_NOTE + "\n"
full = body.rstrip() + "\n\n" + refs_md
if OUT_MD:
    Path(OUT_MD).write_text("<!-- 由 scripts/build_final_report.py 產生，請改 docs/final_report_s12.md 或 docs/report_section3_5g.md -->\n\n" + full, encoding="utf-8")

# ---------------- Word ----------------
doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Cm(2.54))

st = doc.styles["Normal"]
st.font.name = LATIN
st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), EA)
st.paragraph_format.line_spacing = 1.5
st.paragraph_format.space_after = Pt(6)


def set_font(run, size=12, bold=None, color=None):
    run.font.name = LATIN
    run.font.size = Pt(size)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.insert(0, rfonts)
    for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(k), EA if k == "w:eastAsia" else LATIN)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def add_inline(p, text, size=12, bold=False, color=None):
    for part in re.split(r"(\*\*[^*]+\*\*)", text):
        if not part:
            continue
        b = bold
        if part.startswith("**") and part.endswith("**"):
            part, b = part[2:-2], True
        set_font(p.add_run(part.replace("`", "")), size, b, color)


def para(text, size=12, bold=False, align=None, indent=True, space_after=6, space_before=0, keep_next=False):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    if indent:
        p.paragraph_format.first_line_indent = Pt(24)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.keep_with_next = keep_next
    add_inline(p, text, size, bold)
    return p


def shade(cell, fill):
    tcPr = cell._element.get_or_add_tcPr()
    tcPr.append(tcPr.makeelement(qn("w:shd"), {qn("w:val"): "clear", qn("w:color"): "auto", qn("w:fill"): fill}))


def table(rows):
    import math
    rows = [r for r in rows if not re.fullmatch(r"\|?\s*(:?-+:?\s*\|\s*)*:?-+:?\s*\|?", r.strip())]
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    t = doc.add_table(rows=len(cells), cols=len(cells[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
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
                shade(c, "D9E2F3")
    for k, r_ in enumerate(t.rows):  # 列不跨頁拆開；表頭在換頁時重複
        trPr = r_._tr.get_or_add_trPr()
        trPr.append(trPr.makeelement(qn("w:cantSplit"), {}))
        if k == 0:
            trPr.append(trPr.makeelement(qn("w:tblHeader"), {}))
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def picture(path, caption):
    from PIL import Image
    w, h = Image.open(ROOT / path).size
    width = 15.5
    if h / w * width > 17:  # 太長的圖限制高度
        width = 17 * w / h
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(ROOT / path), width=Cm(width))
    head, _, rest = caption.partition("。")
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER if not rest else WD_ALIGN_PARAGRAPH.JUSTIFY
    cp.paragraph_format.line_spacing = 1.2
    cp.paragraph_format.space_after = Pt(10)
    set_font(cp.add_run(head + ("。" if rest else "")), 11, True)
    if rest:
        set_font(cp.add_run(rest), 11, False)


def placeholder(text):
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = t.cell(0, 0)
    c.width = Cm(16)
    shade(c, "FFF2CC")
    p = c.paragraphs[0]
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_before = Pt(30)
    p.paragraph_format.space_after = Pt(30)
    add_inline(p, text, 11.5, False, RGBColor(0xC0, 0x00, 0x00))
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def page_number_footer(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    for tag, attr in (("w:fldChar", {"w:fldCharType": "begin"}), ("w:instrText", None), ("w:fldChar", {"w:fldCharType": "end"})):
        el = r._element.makeelement(qn(tag), {qn(k): v for k, v in (attr or {}).items()})
        if tag == "w:instrText":
            el.set(qn("xml:space"), "preserve")
            el.text = "PAGE"
        r._element.append(el)
    set_font(r, 10)


# 封面
for _ in range(5):
    doc.add_paragraph()
for text, size, bold in COVER:
    para(text, size, bold, WD_ALIGN_PARAGRAPH.CENTER, indent=False, space_after=8)

# 目錄（第二節起才有頁碼）
new = doc.add_section(WD_SECTION.NEW_PAGE)
new.footer.is_linked_to_previous = False
page_number_footer(new)
para("目　錄", 16, True, WD_ALIGN_PARAGRAPH.CENTER, indent=False, space_after=12)
for ln in full.splitlines():
    if ln.startswith("# "):
        para(ln[2:], 12, True, indent=False, space_after=2, space_before=6)
    elif ln.startswith("## "):
        q = para(ln[3:], 12, False, indent=False, space_after=0)
        q.paragraph_format.left_indent = Pt(24)
page_break()

lines = full.splitlines()
i, in_refs, first_h1 = 0, False, True
while i < len(lines):
    s = lines[i].strip()
    if not s:
        i += 1
        continue
    if s.startswith("# "):
        if not first_h1:
            page_break()
        first_h1 = False
        in_refs = "參考文獻" in s
        para(s[2:], 16, True, indent=False, space_after=12, keep_next=True)
    elif s.startswith("## "):
        para(s[3:], 14, True, indent=False, space_after=6, space_before=6, keep_next=True)
    elif s.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            rows.append(lines[i])
            i += 1
        table(rows)
        continue
    elif m := re.fullmatch(r"!\[(.+)\]\((.+)\)", s):
        picture(m.group(2), m.group(1))
    elif s.startswith("【截圖待補"):
        placeholder(s)
    elif re.match(r"^表 \d\.\d+　", s):
        para(s, 12, True, WD_ALIGN_PARAGRAPH.CENTER, indent=False, space_after=3, keep_next=True)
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
        para(s, 12, True, indent=False, space_after=2, keep_next=True)
    elif in_refs and s.startswith("["):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Pt(30)
        p.paragraph_format.first_line_indent = Pt(-30)
        p.paragraph_format.line_spacing = 1.15
        add_inline(p, s, 11)
    else:
        para(s, indent=not in_refs)
    i += 1

doc.core_properties.author = NAME
doc.core_properties.title = "智慧物聯網實務期末專題書面報告"
doc.save(OUT)
print("saved", OUT, "；文獻", len(order), "條")
