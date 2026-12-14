"""
Document loaders: turn HTML, PDF, TXT, DOCX or JSON into clean text.

Design choice: financial tables carry the key numbers, so tables are kept
as one line per row ("Total revenues | 22,496 | 25,500") instead of being
flattened into one long string. This keeps the label and its numbers together.
"""
import json
import re
from pathlib import Path

from bs4 import BeautifulSoup

BLOCK_TAGS = ["p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr"]


def _row_cells(tr):
    """Cells of one table row, with '$', ')' and '%' merged into the numbers."""
    cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
    cells = [re.sub(r"\s+", " ", c) for c in cells if c and c.strip()]
    merged = []
    for c in cells:
        if merged and c in {")", "%", ")%"}:
            merged[-1] += c
        elif merged and merged[-1] in {"$", "("}:
            merged[-1] += c
        else:
            merged.append(c)
    return [m.replace("$", "").strip() for m in merged if m not in {"$"}]


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style", "head"]):
        t.decompose()
    # hidden inline-XBRL blocks (machine data, not readable text)
    for t in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        t.decompose()
    for t in soup.find_all(re.compile(r"^ix:header$")):
        t.decompose()
    for table in soup.find_all("table"):
        lines = [" | ".join(r) for r in (_row_cells(tr) for tr in table.find_all("tr")) if r]
        table.replace_with("\n" + "\n".join(lines) + "\n")
    for t in soup.find_all(BLOCK_TAGS):
        t.append("\n")
    text = soup.get_text("")
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def write_pdf(text: str, path: Path):
    """Save text as a simple PDF (used to create the PDF part of the corpus)."""
    from fpdf import FPDF
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf.set_font("Helvetica", size=9)
    safe = text.encode("latin-1", "replace").decode("latin-1")
    for line in safe.split("\n"):
        pdf.multi_cell(0, 4.5, line if line.strip() else " ",
                       new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR")
    pdf.output(str(path))


def pdf_to_text(path: Path) -> str:
    from pypdf import PdfReader
    pages = [p.extract_text() or "" for p in PdfReader(str(path)).pages]
    return "\n".join(pages)


def docx_to_text(path: Path) -> str:
    import docx
    d = docx.Document(str(path))
    lines = [p.text for p in d.paragraphs]
    for table in d.tables:
        for row in table.rows:
            lines.append(" | ".join(c.text.strip() for c in row.cells if c.text.strip()))
    return "\n".join(lines)


def json_to_text(path: Path) -> str:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []

    def walk(x, key=""):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        else:
            out.append(f"{key}: {x}" if key else str(x))
    walk(data)
    return "\n".join(out)


SUPPORTED = {".html", ".htm", ".pdf", ".txt", ".md", ".docx", ".json"}


def load_document(path) -> str:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in {".html", ".htm"}:
        return html_to_text(path.read_text(encoding="utf-8", errors="ignore"))
    if ext == ".pdf":
        return pdf_to_text(path)
    if ext in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if ext == ".docx":
        return docx_to_text(path)
    if ext == ".json":
        return json_to_text(path)
    raise ValueError(f"Unsupported format {ext}. Supported: {sorted(SUPPORTED)}")
