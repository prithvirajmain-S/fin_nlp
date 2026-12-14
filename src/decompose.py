"""
Multi-step retrieval: break a complex question into sub-questions.

"How did Tesla's revenue change between Q1 2025 and Q2 2025?"
   -> sub-query 1: "Tesla revenue Q1 2025"   -> evidence A -> value v1
   -> sub-query 2: "Tesla revenue Q2 2025"   -> evidence B -> value v2
   -> combine: change = v2 - v1, % change      (needs BOTH documents)

"Which had higher net income, Apple (quarter ended June 28, 2025) or NVIDIA
(quarter ended July 27, 2025)?"
   -> one sub-query per (company, period) pair, then compare.
"""
from itertools import product

import config
from .textutils import METRIC_DISPLAY


def period_text(p):
    if p is None:
        return ""
    if p["kind"] == "date":
        return p["date"]
    if p["kind"] == "quarter":
        return f"{'fiscal ' if p.get('fiscal') else ''}Q{p['quarter']} {p['year']}"
    return str(p["year"])


def plan(info):
    """Returns list of sub-query dicts, or [] if no decomposition is needed."""
    if not info["route"].get("decompose"):
        return []
    comps = info["companies"] or [None]
    periods = info["periods"] or [None]
    metric = info["metrics"][0] if info["metrics"] else None
    if len(comps) * len(periods) < 2 or metric is None:
        return []
    subs = []
    # comparison with one period per company: pair them in order
    if len(comps) >= 2 and len(periods) == len(comps):
        pairs = list(zip(comps, periods))
    else:
        pairs = list(product(comps, periods))
    for c, p in pairs[:4]:
        name = config.COMPANY_DISPLAY.get(c, "") if c else ""
        q = f"{name} {METRIC_DISPLAY[metric]} {period_text(p)}".strip()
        subs.append({"query": q, "company": c, "period": p, "metric": metric})
    return subs


def combine(info, sub_results):
    """sub_results: list of (sub, best_claim or None). Returns inference text list."""
    got = [(s, c) for s, c in sub_results if c is not None]
    missing = [s["query"] for s, c in sub_results if c is None]
    inf = []
    if len(got) < 2:
        return inf, missing
    metric = got[0][0]["metric"]
    if info["intent"] == "comparison" or len({s["company"] for s, _ in got}) > 1:
        best = max(got, key=lambda x: x[1]["value"])
        name = config.COMPANY_DISPLAY.get(best[1]["company"], best[1]["company"])
        inf.append(f"Inference: {name} has the higher {METRIC_DISPLAY[metric]} "
                   f"(computed by comparing {len(got)} retrieved values).")
    else:
        ordered = sorted(got, key=lambda x: str(x[1]["period_end"]))
        (s1, c1), (s2, c2) = ordered[0], ordered[-1]
        diff = c2["value"] - c1["value"]
        pct = diff / abs(c1["value"]) * 100 if c1["value"] else float("nan")
        from .textutils import fmt_money
        inf.append(f"Inference: {METRIC_DISPLAY[metric]} changed by {fmt_money(diff, metric)} "
                   f"({pct:+.1f}%) from the period ended {c1['period_end']} to the period ended "
                   f"{c2['period_end']} (computed from [{c1['doc_id']}] and [{c2['doc_id']}]).")
    return inf, missing
