"""
Chunking.

Design choices (explain these in the exam):
* Chunks are ~CHUNK_WORDS words with overlap, built from whole lines/paragraphs,
  so a table row or sentence is never cut in half.
* Every chunk gets a short header "[TSLA | quarterly_report | period 2025-06-30]".
  Filings repeat the same wording every quarter, so without this header the
  retriever cannot tell Q1 from Q2. The header is indexed with the text.
"""
import config


def chunk_text(text: str, size: int = None, overlap: int = None):
    size = size or config.CHUNK_WORDS
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    units = []
    for para in text.split("\n"):
        words = para.split()
        if not words:
            continue
        # very long paragraphs are split into size-word pieces
        for i in range(0, len(words), size):
            units.append(words[i:i + size])

    chunks, cur = [], []
    for u in units:
        if cur and len(cur) + len(u) > size:
            chunks.append(_join(cur))
            cur = cur[-overlap:] if overlap else []
        cur = cur + ["\n"] + u if cur else list(u)
    if cur:
        chunks.append(_join(cur))
    return [c for c in chunks if len(c.split()) >= 15]


def _join(tokens):
    return " ".join(tokens).replace(" \n ", "\n").replace("\n ", "\n").strip()


def chunk_header(meta: dict) -> str:
    parts = [str(meta.get("company", "?")), str(meta.get("doc_type", "?"))]
    if meta.get("period_end"):
        parts.append(f"period {meta['period_end']}")
    fy, fp = meta.get("fiscal_year"), meta.get("fiscal_period")
    if fy and str(fy) != "nan":
        parts.append(f"fiscal {str(fy).split('.')[0]} {fp or ''}".strip())
    return "[" + " | ".join(parts) + "]"
