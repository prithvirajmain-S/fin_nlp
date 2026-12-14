"""
Shared helpers: tokenising, number parsing, company / metric / period detection.
"""
import re
from datetime import date

import config

STOPWORDS = set("""a an the of in on at to for from by with and or is are was were be been
what which who whom how why when did do does has have had its it this that these those as
than then their there about into over under per vs versus between during s""".split())

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokenize(text: str):
    """Lowercase word tokens; numbers like 22,496 become 22496."""
    toks = TOKEN_RE.findall(text.lower())
    return [t.replace(",", "") for t in toks if t not in STOPWORDS]


# ---------------- companies ----------------
def find_companies(text: str):
    """Known companies in order of first appearance."""
    low = text.lower()
    pos = {}
    for tick, aliases in config.COMPANY_ALIASES.items():
        for a in aliases:
            m = re.search(rf"\b{re.escape(a)}\b", low)
            if m:
                pos[tick] = min(pos.get(tick, 10**9), m.start())
    return sorted(pos, key=pos.get)


KNOWN_WORDS = {a for al in config.COMPANY_ALIASES.values() for a in al} | set(
    "the what which who how why when did does is was were report reported company companies "
    "q1 q2 q3 q4 fiscal january february march april may june july august september october "
    "november december".split())


def find_unknown_companies(text: str):
    """Possessive or 'company X' names that are not in our corpus (e.g. "Microsoft's")."""
    names = re.findall(r"\b([A-Z][A-Za-z&.]+)'s\b", text)
    names += re.findall(r"\b(?:did|does|for|of|by)\s+([A-Z][A-Za-z&.]{2,})\b(?!\s+\d)", text)
    return sorted({n for n in names if n.lower() not in KNOWN_WORDS})


# ---------------- metrics (terminology normalisation) ----------------
# Different documents use different words for the same thing.
METRICS = {
    "revenue": ["total revenues", "total revenue", "total net sales", "net sales",
                "revenues", "revenue"],
    "net_income": ["net income attributable to common stockholders", "net income",
                   "net earnings", "net loss"],
    "gross_profit": ["gross profit", "gross margin"],
    "operating_income": ["income from operations", "operating income", "operating profit"],
    "eps_diluted": ["diluted net income per share", "diluted earnings per share",
                    "diluted eps", "earnings per share", "eps", "diluted"],
}
METRIC_DISPLAY = {"revenue": "revenue", "net_income": "net income",
                  "gross_profit": "gross profit", "operating_income": "operating income",
                  "eps_diluted": "diluted EPS"}
XBRL_TO_METRIC = {"Revenues": "revenue",
                  "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
                  "NetIncomeLoss": "net_income", "GrossProfit": "gross_profit",
                  "OperatingIncomeLoss": "operating_income",
                  "EarningsPerShareDiluted": "eps_diluted"}


def find_metrics(text: str):
    low = text.lower()
    found = []
    for m, terms in METRICS.items():
        if m == "eps_diluted":
            terms = [t for t in terms if t != "diluted"]
        if any(re.search(rf"\b{re.escape(t)}\b", low) for t in terms):
            found.append(m)
    # "gross margin" as % is not gross profit in dollars; keep simple
    return found


# ---------------- numbers ----------------
NUM_RE = re.compile(
    r"(\(?-?\$?\s?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?|\(?-?\$?\s?\d+(?:\.\d+)?\)?)"
    r"(\s*(?:billion|million|thousand|bn|mn|b\b|m\b|%))?", re.I)
SCALE = {"billion": 1e9, "bn": 1e9, "b": 1e9, "million": 1e6, "mn": 1e6, "m": 1e6,
         "thousand": 1e3}


def parse_numbers(text: str):
    """Return list of (value, raw_string, has_explicit_scale, is_percent)."""
    out = []
    for m in NUM_RE.finditer(text):
        raw, unit = m.group(1), (m.group(2) or "").strip().lower()
        neg = raw.startswith("(") and raw.endswith(")") or raw.startswith("-")
        digits = re.sub(r"[^\d.]", "", raw)
        if not digits or digits == ".":
            continue
        try:
            v = float(digits)
        except ValueError:
            continue
        if 1990 <= v <= 2035 and "," not in raw and "." not in raw and not unit:
            continue  # looks like a year
        if neg:
            v = -v
        if unit in SCALE:
            v *= SCALE[unit]
        out.append((v, m.group(0).strip(), unit in SCALE, unit == "%"))
    return out


def same_number(a: float, b: float, tol=None) -> bool:
    tol = config.NUMBER_TOLERANCE if tol is None else tol
    if a == b:
        return True
    if a == 0 or b == 0:
        return False
    return abs(a - b) / max(abs(a), abs(b)) <= tol


def number_in_text(value: float, text: str) -> bool:
    """Is `value` (in full units) written in text, at any common scale?"""
    for v, _, explicit, pct in parse_numbers(text):
        if pct:
            continue
        candidates = [v] if explicit else [v, v * 1e3, v * 1e6, v * 1e9]
        if any(same_number(value, c) for c in candidates):
            return True
    return False


def fmt_money(v: float, metric: str = "") -> str:
    if metric == "eps_diluted":
        return f"${v:,.2f} per share"
    a = abs(v)
    sign = "-" if v < 0 else ""
    if a >= 1e9:
        return f"{sign}${a / 1e9:,.2f} billion"
    if a >= 1e6:
        return f"{sign}${a / 1e6:,.1f} million"
    return f"{sign}${a:,.0f}"


# ---------------- periods ----------------
MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], 1)}
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
DATE_RE = re.compile(r"\b(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})", re.I)


def find_periods(text: str):
    """Find period mentions. Returns dicts with keys: kind, year, quarter, date.
    kinds: date | quarter | year | latest | after | before"""
    low = text.lower()
    out, used = [], []
    if re.search(r"\b(latest|most recent|last reported|newest)\b", low):
        out.append({"kind": "latest", "year": None, "quarter": None, "date": None,
                    "annual": bool(re.search(r"\b(year|annual|10-k)\b", low))})
    for m in re.finditer(r"\b(after|since|before|prior to)\s+(" + "|".join(MONTHS) +
                         r")\s+(\d{1,2}),?\s+(\d{4})", low):
        d = date(int(m.group(4)), MONTHS[m.group(2)], int(m.group(3)))
        kind = "after" if m.group(1) in ("after", "since") else "before"
        out.append({"kind": kind, "date": d.isoformat(), "year": d.year, "quarter": None})
        used.append(m.span())
    for m in DATE_RE.finditer(low):
        if any(a <= m.start() < b for a, b in used):
            continue
        d = date(int(m.group(3)), MONTHS[m.group(1)], int(m.group(2)))
        out.append({"kind": "date", "date": d.isoformat(), "year": d.year, "quarter": None})
    for m in re.finditer(r"\bq([1-4])\s*(?:of\s*)?(?:fy|fiscal(?:\s+year)?)?\s*'?(\d{4}|\d{2})\b", low):
        y = int(m.group(2)); y = y + 2000 if y < 100 else y
        out.append({"kind": "quarter", "year": y, "quarter": int(m.group(1)), "date": None,
                    "fiscal": "fy" in m.group(0) or "fiscal" in m.group(0)})
    for m in re.finditer(r"\b(first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter\s+(?:of\s+)?"
                         r"(fiscal\s+(?:year\s+)?)?(\d{4})", low):
        out.append({"kind": "quarter", "year": int(m.group(3)), "quarter": ORD[m.group(1)],
                    "date": None, "fiscal": bool(m.group(2))})
    if not out:
        for m in re.finditer(r"\b(?:fiscal\s+(?:year\s+)?|fy\s?)(\d{4})\b", low):
            out.append({"kind": "year", "year": int(m.group(1)), "quarter": None,
                        "date": None, "fiscal": True})
    if not out:
        for m in re.finditer(r"\b(20[12]\d)\b", low):
            out.append({"kind": "year", "year": int(m.group(1)), "quarter": None,
                        "date": None, "fiscal": False})
    return out


def calendar_quarter(iso: str):
    y, mth = int(iso[:4]), int(iso[5:7])
    return y, (mth - 1) // 3 + 1


def period_matches(period: dict, meta: dict) -> bool:
    """Does a chunk / doc (meta) match a period mentioned in a query?"""
    pe = str(meta.get("period_end") or "")
    if not pe or pe == "nan":
        return False
    fy, fp = meta.get("fiscal_year"), str(meta.get("fiscal_period") or "")
    if period["kind"] == "latest":
        return True  # resolved to a concrete date by the pipeline
    if period["kind"] in ("after", "before"):
        return pe[:10] > period["date"] if period["kind"] == "after" else pe[:10] < period["date"]
    if period["kind"] == "date":
        # allow a few days difference (e.g. 52/53-week fiscal calendars)
        try:
            diff = abs((date.fromisoformat(pe[:10]) - date.fromisoformat(period["date"])).days)
        except ValueError:
            return False
        return diff <= 7
    if period["kind"] == "quarter":
        fiscal_hit = (str(fy).split(".")[0] == str(period["year"]) and fp == f"Q{period['quarter']}")
        cal_hit = calendar_quarter(pe) == (period["year"], period["quarter"])
        return fiscal_hit or (cal_hit and not period.get("fiscal"))
    if period["kind"] == "year":
        return str(fy).split(".")[0] == str(period["year"]) or pe[:4] == str(period["year"])
    return False


def split_sentences(text: str):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(])|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 3]
