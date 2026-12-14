"""
Financial claim extraction = relation extraction for numbers.

Turns text like
   "Total revenues | 28,095 | 25,182 | 69,926 | 71,983"   (10-Q table row, in millions)
   "Total revenues were $28.1 billion"                     (prose)
into structured claims:
   {company, metric, value (USD), period_end, period_type, basis, scope, source_kind, ...}

Rules (each one fixes an error seen in the evaluation):
* Table rows: the row LABEL must be exactly a metric name, optionally with "total" and a
  segment ("Total automotive revenues"). Rows like "Cost of revenues", "Net income
  attributable to noncontrolling interests" or "Gross margin percentage" are rejected.
* 10-Q / 10-K column layout is standard: [current, prior year] or
  [3M current, 3M prior year, YTD current, YTD prior year]. Every column becomes a claim
  with its own period (prior-year columns -> period end minus one year). This lets the
  system answer questions about older quarters from newer filings.
* Press releases have no standard layout (Tesla lists 5 quarters oldest -> newest), so only
  the current-period value is taken: the LAST column if the header lists quarters
  ("Q3-2024 ... Q3-2025"), otherwise the first.
* Prose: only "metric was/were/of/totaled $X" with no change word in between, so
  "revenue increased $440 million" is NOT read as revenue = $440 million.
* EPS: a row called "Diluted" counts only under a "per share" heading (not share counts).
"""
import re
from datetime import date

from .textutils import METRICS, NUM_RE, SCALE, parse_numbers, split_sentences

SEGMENTS = (r"automotive|energy generation and storage|energy|services and other|services|data center|"
            r"gaming|professional visualization|automotive and robotics|iphone|mac|ipad|"
            r"wearables home and accessories|wearables|products|regulatory credits|leasing|compute|networking")
REJECT = re.compile(r"\b(cost|costs|per|percent|percentage|change|growth|shares|weighted|expenses?|tax|"
                    r"noncontrolling|redeemable|comprehensive|before|deferred|unearned|other income|"
                    r"interest|adjustments?|reconciliation)\b")
LABELS = {
    "revenue": rf"(?:total )?(?:(?P<seg>{SEGMENTS}) )?(?:net )?(?:revenues?|net sales|sales)",
    "net_income": r"net (?:income|earnings|loss)(?: loss)?(?: attributable to common stockholders)?",
    "gross_profit": rf"(?:total )?(?:(?P<seg>{SEGMENTS}) )?gross (?:profit|margin)",
    "operating_income": rf"(?:total )?(?:(?P<seg>{SEGMENTS}) )?(?:operating (?:income|profit)(?: loss)?|"
                        r"(?:income|loss)(?: loss)? from operations)",
}
CHANGE_WORDS = re.compile(r"\b(increas|decreas|grew|grow|declin|chang|up|down|by|compar|higher|lower|"
                          r"rose|fell|offset|due|impact|primarily)\w*", re.I)
LEVEL_WORDS = re.compile(r"\b(was|were|of|totaled|totalled|reached|amounted to|came in at)\b|:", re.I)
PERIOD_TYPE_RE = [(re.compile(r"three months|quarter|q[1-4]\b", re.I), "3M"),
                  (re.compile(r"six months", re.I), "6M"),
                  (re.compile(r"nine months", re.I), "9M"),
                  (re.compile(r"twelve months|year ended|fiscal year|full year|annual", re.I), "12M")]
PROSE_TERMS = sorted([(m, t) for m, ts in METRICS.items() for t in ts if t not in ("diluted", "eps")],
                     key=lambda x: -len(x[1]))


def _period_type(context, doc_type):
    for rx, label in PERIOD_TYPE_RE:
        if rx.search(context):
            return label
    return {"annual_report": "12M", "quarterly_report": "3M", "press_release": "3M"}.get(doc_type, "?")


def _scale_of(text):
    """SEC statements are in millions. 'thousands' only counts if it is a table unit
    like '(in thousands' and is not about share counts (Apple: shares in thousands)."""
    low = text.lower()
    if "in billions" in low:
        return 1e9
    if re.search(r"\(\s*in thousands", low) and not re.search(r"shares.{0,60}thousands", low):
        return 1e3
    return 1e6


def _minus_year(iso):
    """Same period one year earlier (prior-year comparative column)."""
    try:
        d = date.fromisoformat(str(iso)[:10])
    except ValueError:
        return None
    return date(d.year - 1, d.month, min(d.day, 28) if d.month == 2 else d.day).isoformat()


def _label_metric(label):
    l = re.sub(r"\(\d+\)|\(loss\)|[^a-z ]", " ", label.lower())
    l = re.sub(r"\s+", " ", l).strip()
    if not l or REJECT.search(l):
        return None, None
    for metric, pat in LABELS.items():
        m = re.fullmatch(pat, l)
        if m:
            seg = m.groupdict().get("seg")
            return metric, (seg or "total")
    return None, None


def _row_values(line):
    cells = line.split(" | ")
    vals = []
    for c in cells[1:]:
        n = [x for x in parse_numbers(c) if not x[3]]
        if n:
            vals.append(n[0][0])
    return cells[0], vals


def _claim(chunk, metric, value, term, basis, scope, period_type, unit, kind,
           period_end=None, fy_shift=0, column="current"):
    fy = chunk.get("fiscal_year")
    try:
        fy = int(float(fy)) - fy_shift if fy not in (None, "") and str(fy) != "nan" else None
    except ValueError:
        fy = None
    return {"company": chunk.get("company"), "metric": metric, "value": float(value),
            "term": term, "basis": basis, "scope": scope, "period_type": period_type,
            "period_end": period_end or chunk.get("period_end"),
            "fiscal_year": fy, "fiscal_period": chunk.get("fiscal_period"),
            "doc_id": chunk.get("doc_id"), "chunk_id": chunk.get("chunk_id"),
            "doc_type": chunk.get("doc_type"), "source_url": chunk.get("source_url"),
            "source_kind": kind, "column": column, "sentence": unit.strip()[:300]}


def _table_claims(chunk, line, lines_before, scale):
    text = chunk["text"]
    doc_type = chunk.get("doc_type", "")
    label, vals = _row_values(line)
    if not vals:
        return []
    low_label = label.lower().strip()
    # EPS row
    if re.match(r"^diluted\b", low_label):
        ctx = " ".join(lines_before[-4:]).lower()
        if "per share" not in ctx or re.search(r"shares used|weighted|number of shares", ctx + low_label):
            return []
        metric, scope, mult = "eps_diluted", "total", 1.0
        if any(abs(v) >= 100 for v in vals[:1]):
            return []
    else:
        metric, scope = _label_metric(label)
        if metric is None:
            return []
        mult = scale
    basis = "non-GAAP" if re.search(r"non-gaap|adjusted", text[:400].lower() + low_label) else "GAAP"
    out = []
    if doc_type in ("quarterly_report", "annual_report"):
        ytd = re.search(r"(six|nine) months ended", text, re.I)
        ptype = "12M" if doc_type == "annual_report" else "3M"
        pe = chunk.get("period_end")
        prior = _minus_year(pe) if pe else None
        cols = [(0, ptype, pe, 0, "current"), (1, ptype, prior, 1, "prior year")]
        if ytd and doc_type == "quarterly_report" and len(vals) >= 4:
            yt = "6M" if ytd.group(1).lower() == "six" else "9M"
            cols += [(2, yt, pe, 0, "YTD current"), (3, yt, prior, 1, "YTD prior year")]
        for i, pt, end, shift, col in cols:
            if i < len(vals) and end:
                out.append(_claim(chunk, metric, vals[i] * mult, label.strip().lower(), basis, scope,
                                  pt, line, "table", end, shift, col))
    else:  # press release: take only the current period
        quarters_listed = len(re.findall(r"\bQ[1-4][- ]?'?20\d\d\b", text)) >= 3
        v = vals[-1] if quarters_listed else vals[0]
        out.append(_claim(chunk, metric, v * mult, label.strip().lower(), basis, scope,
                          "3M", line, "table"))
    return out


def _prose_claims(chunk, sentence):
    out = []
    for metric, term in PROSE_TERMS:
        m = re.search(rf"\b{re.escape(term)}\b", sentence, re.I)
        if not m:
            continue
        after = sentence[m.end():m.end() + 80]
        for nm in NUM_RE.finditer(after):
            raw, unit = nm.group(1), (nm.group(2) or "").strip().lower()
            if unit == "%":
                continue
            if not (unit in SCALE or "$" in raw or metric == "eps_diluted"):
                continue
            gap = after[:nm.start()]
            if len(gap) > 40 or CHANGE_WORDS.search(gap) or not LEVEL_WORDS.search(gap):
                break
            vals = parse_numbers(nm.group(0))
            if not vals:
                break
            value = vals[0][0]
            if metric == "eps_diluted" and abs(value) >= 100:
                break
            before = sentence[max(0, m.start() - 40):m.start()].lower()
            seg = re.search(rf"\b({SEGMENTS})\b", before)
            out.append(_claim(chunk, metric, value, term,
                              "non-GAAP" if re.search(r"non-gaap|adjusted", sentence, re.I) else "GAAP",
                              seg.group(1) if seg else "total",
                              _period_type(sentence, chunk.get("doc_type", "")), sentence, "prose"))
            break
        break  # longest matching term only
    return out


def extract_claims(chunk: dict):
    text = chunk["text"]
    scale = _scale_of(text)
    lines = text.split("\n")
    claims = []
    for i, line in enumerate(lines):
        if " | " in line:
            claims += _table_claims(chunk, line, lines[max(0, i - 6):i], scale)
        else:
            for s in split_sentences(line):
                claims += _prose_claims(chunk, s)
    return claims
