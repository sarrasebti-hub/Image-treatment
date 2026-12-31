"""Export docs/Phase2_Technical_Report.md to clean Phase 1-style PDF (via Chrome headless) and DOCX."""

import html
import re
import shutil
import subprocess
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BASE_DIR = Path(__file__).resolve().parent.parent
MD_PATH = BASE_DIR / "docs" / "Phase2_Technical_Report.md"
HTML_PATH = BASE_DIR / "docs" / "_report_render.html"
PDF_PATH = BASE_DIR / "docs" / "Phase2_Technical_Report.pdf"
DOCX_PATH = BASE_DIR / "docs" / "Phase2_Technical_Report.docx"
EDA_DIR = BASE_DIR / "dataset" / "visualizations" / "phase2_eda"
P2_FIG_DIR = BASE_DIR / "evaluation" / "results_phase2" / "figures"

CSS = """
@page {
  size: A4;
  margin: 18mm 16mm 18mm 16mm;
}
* { box-sizing: border-box; }
body {
  font-family: "Liberation Sans", Arial, Helvetica, sans-serif;
  font-size: 10pt;
  line-height: 1.48;
  color: #111827;
  margin: 0;
  padding: 0;
}
h1 {
  font-size: 17.5pt;
  font-weight: 700;
  color: #111827;
  margin: 0 0 6px 0;
  padding-bottom: 6px;
  border-bottom: 1.5px solid #111827;
}
h2 {
  font-size: 13pt;
  font-weight: 700;
  color: #111827;
  margin: 18px 0 8px 0;
  page-break-after: avoid;
  break-after: avoid;
}
h3 {
  font-size: 11pt;
  font-weight: 700;
  color: #1f2937;
  margin: 12px 0 6px 0;
  page-break-after: avoid;
  break-after: avoid;
}
p {
  margin: 5px 0 7px 0;
  text-align: left;
}
ul, ol {
  margin: 5px 0 8px 20px;
  padding: 0;
}
li {
  margin: 3px 0;
}
hr {
  border: none;
  border-top: 1px solid #d1d5db;
  margin: 12px 0;
}
code {
  font-family: "Consolas", "Liberation Mono", "Courier New", monospace;
  font-size: 8.8pt;
  color: #0f766e;
  background: #f3f4f6;
  padding: 1px 3px;
  border-radius: 2px;
}
pre {
  font-family: "Consolas", "Liberation Mono", "Courier New", monospace;
  font-size: 8.2pt;
  line-height: 1.35;
  color: #1f2937;
  background: #f9fafb;
  border: 1px solid #d1d5db;
  padding: 8px 10px;
  white-space: pre-wrap;
  break-inside: avoid;
  margin: 8px 0;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 10px 0 12px 0;
  font-size: 7.7pt;
  table-layout: auto;
}
thead {
  display: table-header-group;
}
tr {
  break-inside: avoid;
  page-break-inside: avoid;
}
th {
  background: #f9fafb;
  color: #111827;
  font-weight: 700;
  text-align: left;
  padding: 4px 4.5px;
  border: 1px solid #111827;
  vertical-align: top;
}
td {
  padding: 3.5px 4.5px;
  border: 1px solid #111827;
  vertical-align: top;
  word-break: normal;
  overflow-wrap: break-word;
}
.fig-box {
  margin: 12px 0 14px 0;
  text-align: center;
  break-inside: avoid;
  page-break-inside: avoid;
}
.fig-box img {
  max-width: 92%;
  max-height: 440px;
  border: 1px solid #e5e7eb;
}
.fig-cap {
  font-style: italic;
  font-size: 9pt;
  color: #374151;
  margin-top: 4px;
}
"""


def clean_math(text: str) -> str:
    """Convert simple LaTeX inline/display math tokens into clean Unicode for HTML/Word."""
    replacements = [
        (r"$$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{dense}}(d)} + \frac{1}{k + \text{rank}_{\text{sparse}}(d)}, \quad k = 60$$",
         "RRF(d) = 1 / (k + rank_dense(d)) + 1 / (k + rank_sparse(d)),  k = 60"),
        (r"\Delta\text{CIDEr}", "ΔCIDEr"),
        (r"\Delta", "Δ"),
        (r"\mu \pm \sigma", "μ ± σ"),
        (r"\alpha", "α"),
        (r"\rho", "ρ"),
        (r"\ge", "≥"),
        (r"\le", "≤"),
        (r"\in", "∈"),
        (r"\hat{y}", "ŷ"),
        (r"10^{-6}", "10⁻⁶"),
    ]
    for src, dst in replacements:
        text = text.replace(src, dst)
    text = text.replace("$", "")
    return text


def inline_fmt(text: str) -> str:
    text = clean_math(text)
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    return text


def parse_blocks(md_text: str):
    """Parse markdown into structured blocks for both HTML and DOCX."""
    lines = md_text.splitlines()
    blocks = []
    i = 0
    in_code = False
    code_buf = []

    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                blocks.append(("code", "\n".join(code_buf)))
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped == "---":
            blocks.append(("hr", ""))
            i += 1
            continue
        if stripped.startswith("# "):
            blocks.append(("h1", stripped[2:]))
            i += 1
            continue
        if stripped.startswith("## "):
            blocks.append(("h2", stripped[3:]))
            i += 1
            continue
        if stripped.startswith("### "):
            blocks.append(("h3", stripped[4:]))
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            blocks.append(("table", (headers, rows)))
            continue

        if stripped.startswith("- ") or re.match(r"^\d+\.\s", stripped):
            is_ol = bool(re.match(r"^\d+\.\s", stripped))
            items = []
            while i < len(lines):
                s = lines[i].strip()
                if is_ol and re.match(r"^\d+\.\s", s):
                    items.append(re.sub(r"^\d+\.\s", "", s))
                elif not is_ol and s.startswith("- "):
                    items.append(s[2:])
                else:
                    break
                i += 1
            blocks.append(("list", (is_ol, items)))
            continue

        blocks.append(("p", stripped))
        i += 1
    return blocks


FIGS = [
    (P2_FIG_DIR / "phase2_retrieval_noncircular.png", "Figure 1 - Non-Circular Retrieval Comparison (COCO GT Jaccard vs. SBERT Cosine)."),
    (P2_FIG_DIR / "phase2_caption_quality.png", "Figure 2 - Caption Quality Across Baselines, Pure Hybrid RAG (100 vs. 1,000), and Oracle."),
    (P2_FIG_DIR / "phase2_hallucinations.png", "Figure 3 - Three-Category Hallucination Rates (CHAIR_s, CHAIR_i, Attribute, Relation)."),
    (P2_FIG_DIR / "phase2_calibration_ece.png", "Figure 4 - Uncertainty Reliability Diagram (test1000, ECE = 0.2075)."),
    (EDA_DIR / "top50_coco_objects.png", "Figure 5 - Top 50 COCO Object Categories in the 10,000-image Knowledge Base."),
    (EDA_DIR / "before_after_caption_length.png", "Figure 6 - Caption Token Length Distribution Before vs. After Preprocessing."),
    (EDA_DIR / "object_cooccurrence_heatmap.png", "Figure 7 - Top-15 Object Co-occurrence Matrix (Train KB)."),
    (EDA_DIR / "pos_distribution.png", "Figure 8 - Part-of-Speech (POS) Distribution across 5,000 Train Captions."),
    (EDA_DIR / "diversity_attributes_context.png", "Figure 9 - Color Attribute and Scene Context Diversity."),
]


def render_html(blocks) -> str:
    out = []
    for kind, val in blocks:
        if kind == "h1":
            out.append(f"<h1>{inline_fmt(val)}</h1>")
        elif kind == "h2":
            out.append(f"<h2>{inline_fmt(val)}</h2>")
        elif kind == "h3":
            out.append(f"<h3>{inline_fmt(val)}</h3>")
        elif kind == "hr":
            out.append("<hr/>")
        elif kind == "code":
            out.append(f"<pre>{html.escape(val)}</pre>")
        elif kind == "p":
            out.append(f"<p>{inline_fmt(val)}</p>")
        elif kind == "list":
            is_ol, items = val
            tag = "ol" if is_ol else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{inline_fmt(it)}</li>" for it in items) + f"</{tag}>")
        elif kind == "table":
            headers, rows = val
            t = ["<table><thead><tr>" + "".join(f"<th>{inline_fmt(h)}</th>" for h in headers) + "</tr></thead><tbody>"]
            for r in rows:
                t.append("<tr>" + "".join(f"<td>{inline_fmt(c)}</td>" for c in r) + "</tr>")
            t.append("</tbody></table>")
            out.append("".join(t))

    out.append("<h2>Appendix: Phase 2 Analytical & Exploratory Visualizations</h2>")
    for fpath, cap in FIGS:
        if fpath.exists():
            uri = fpath.resolve().as_uri()
            out.append(f'<div class="fig-box"><img src="{uri}"/><div class="fig-cap">{html.escape(cap)}</div></div>')

    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'/>"
        f"<style>{CSS}</style></head><body>{''.join(out)}</body></html>"
    )


def set_cell_borders(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "6")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "111827")
        tcBorders.append(el)
    tcPr.append(tcBorders)


def add_formatted_runs(p, text: str):
    text = clean_math(text)
    parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = p.add_run(part[2:-2])
            r.bold = True
        elif part.startswith("`") and part.endswith("`"):
            r = p.add_run(part[1:-1])
            r.font.name = "Consolas"
            r.font.color.rgb = RGBColor(0x0F, 0x76, 0x6E)
        else:
            p.add_run(part.replace("*", ""))


def export_docx(blocks):
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(10)

    for sec in doc.sections:
        sec.top_margin = Inches(0.7)
        sec.bottom_margin = Inches(0.7)
        sec.left_margin = Inches(0.65)
        sec.right_margin = Inches(0.65)

    for kind, val in blocks:
        if kind == "h1":
            h = doc.add_heading(clean_math(val), level=0)
            h.runs[0].font.size = Pt(18)
        elif kind == "h2":
            h = doc.add_heading(clean_math(val), level=1)
            h.runs[0].font.size = Pt(13)
        elif kind == "h3":
            h = doc.add_heading(clean_math(val), level=2)
            h.runs[0].font.size = Pt(11)
        elif kind == "code":
            p = doc.add_paragraph()
            r = p.add_run(val)
            r.font.name = "Consolas"
            r.font.size = Pt(8.5)
        elif kind == "p":
            p = doc.add_paragraph()
            add_formatted_runs(p, val)
        elif kind == "list":
            is_ol, items = val
            for it in items:
                p = doc.add_paragraph(style="List Number" if is_ol else "List Bullet")
                add_formatted_runs(p, it)
        elif kind == "table":
            headers, rows = val
            tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
            for j, h_txt in enumerate(headers):
                cell = tbl.rows[0].cells[j]
                set_cell_borders(cell)
                p = cell.paragraphs[0]
                r = p.add_run(clean_math(h_txt).replace("**", ""))
                r.bold = True
                r.font.size = Pt(8.5)
            for ri, row in enumerate(rows, start=1):
                for j in range(min(len(headers), len(row))):
                    cell = tbl.rows[ri].cells[j]
                    set_cell_borders(cell)
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_after = Pt(1)
                    add_formatted_runs(p, row[j])
                    for run in p.runs:
                        run.font.size = Pt(8.2)

    doc.add_heading("Appendix: Phase 2 Analytical & Exploratory Visualizations", level=1)
    for fpath, cap in FIGS:
        if fpath.exists():
            doc.add_picture(str(fpath), width=Inches(5.8))
            cp = doc.add_paragraph()
            r = cp.add_run(cap)
            r.italic = True
            r.font.size = Pt(9)

    doc.save(str(DOCX_PATH))
    print(f"Exported DOCX: {DOCX_PATH} ({DOCX_PATH.stat().st_size / 1024:.1f} KB)")


def find_browser() -> str:
    for candidate in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome") or "",
        shutil.which("msedge") or "",
    ):
        if candidate and Path(candidate).exists():
            return candidate
    raise FileNotFoundError("Chrome or Edge executable not found.")


def main():
    md_text = MD_PATH.read_text(encoding="utf-8")
    blocks = parse_blocks(md_text)

    html_str = render_html(blocks)
    HTML_PATH.write_text(html_str, encoding="utf-8")

    browser = find_browser()
    subprocess.run(
        [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_PATH}",
            HTML_PATH.resolve().as_uri(),
        ],
        check=True,
    )
    HTML_PATH.unlink(missing_ok=True)
    print(f"Exported PDF:  {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")

    export_docx(blocks)


if __name__ == "__main__":
    main()
