"""
Contradiction and evidence intelligence.

Two numbers for the same company and metric that differ are NOT automatically
a contradiction. We check, in this order, whether the difference is explained by:
  0. entity           (the numbers belong to different companies)
  1. reporting period (different period end, or quarter vs year-to-date)
  2. scope            (segment such as "automotive" vs company total)
  3. accounting basis (GAAP vs non-GAAP / adjusted)
Only if none applies is it a GENUINE CONTRADICTION (e.g. a restatement or error).
Same value under different words ("net sales" vs "revenue") = terminology
difference, consistent.

For text statements (not numbers), the fine-tuned NLI model flags sentence
pairs from different documents with high P(contradiction); they are then
checked for a period difference the same way.
"""
from datetime import date
from itertools import combinations

import config
from . import nli
from .textutils import METRIC_DISPLAY, fmt_money, same_number, split_sentences


def same_period(a, b, days=7):
    """52/53-week fiscal calendars: Mar 29, 2025 and Mar 28, 2025 are the same quarter."""
    try:
        return abs((date.fromisoformat(str(a)[:10]) - date.fromisoformat(str(b)[:10])).days) <= days
    except ValueError:
        return str(a) == str(b)


def compare_claims(claims, max_pairs=200):
    out, seen = [], set()
    uniq = {}
    for c in claims:  # same row can appear in two overlapping chunks
        uniq.setdefault((c["company"], c["metric"], round(c["value"], 2), c["period_end"],
                         c["period_type"], c["basis"], c["scope"], c["doc_id"], c["term"]), c)
    claims = list(uniq.values())
    groups = {}
    for c in claims:
        groups.setdefault(c["metric"], []).append(c)
    for metric, cs in groups.items():
        for a, b in combinations(cs, 2):
            company = a["company"] if a["company"] == b["company"] else f"{a['company']} vs {b['company']}"
            if a["doc_id"] == b["doc_id"] and a["sentence"] == b["sentence"]:
                continue
            same_val = same_number(a["value"], b["value"])
            if same_val and a["term"] == b["term"]:
                continue
            key = (company, metric) + tuple(sorted([
                (round(a["value"]), str(a["period_end"]), a["period_type"], a["scope"], a["basis"]),
                (round(b["value"]), str(b["period_end"]), b["period_type"], b["scope"], b["basis"])]))
            if key in seen:
                continue
            seen.add(key)
            if a["company"] != b["company"]:
                try:
                    gap = abs((date.fromisoformat(str(a["period_end"])[:10]) -
                               date.fromisoformat(str(b["period_end"])[:10])).days)
                except ValueError:
                    continue
                if gap > 7 or a["scope"] != "total" or b["scope"] != "total" or a["period_type"] != b["period_type"]:
                    continue  # only report the clean same-period entity case
                label, why = "entity_difference", (f"different entities ({a['company']} vs {b['company']}) "
                                                   f"- values describe different companies, not a contradiction")
            elif same_val:
                label, why = "terminology", (f"same value, different wording "
                                             f"('{a['term']}' vs '{b['term']}') - consistent")
            elif not same_period(a["period_end"], b["period_end"]) or (
                    a["period_type"] != b["period_type"] and "?" not in (a["period_type"], b["period_type"])):
                label = "period_difference"
                why = (f"different reporting periods ({a['period_type']} to {a['period_end']} vs "
                       f"{b['period_type']} to {b['period_end']}) - not a contradiction")
            elif a["scope"] != b["scope"]:
                label, why = "scope_difference", f"different scope ({a['scope']} vs {b['scope']})"
            elif a["basis"] != b["basis"]:
                label, why = "basis_difference", f"different accounting basis ({a['basis']} vs {b['basis']})"
            elif "prose" in (a.get("source_kind"), b.get("source_kind")):
                label = "unconfirmed_difference"
                why = ("values differ, but one comes from free text (may be rounded or describe something "
                       "else) - check the sentences")
            else:
                label = "genuine_contradiction"
                why = ("same company, metric, period, scope and basis in two financial tables but different "
                       "values (e.g. a restatement)")
            out.append({"company": company, "metric": METRIC_DISPLAY.get(metric, metric),
                        "label": label, "explanation": why,
                        "a": {"value": fmt_money(a["value"], metric), "doc_id": a["doc_id"],
                              "chunk_id": a["chunk_id"], "sentence": a["sentence"]},
                        "b": {"value": fmt_money(b["value"], metric), "doc_id": b["doc_id"],
                              "chunk_id": b["chunk_id"], "sentence": b["sentence"]}})
            if len(out) >= max_pairs:
                break
    order = {"genuine_contradiction": 0, "basis_difference": 1, "scope_difference": 2,
             "unconfirmed_difference": 3, "period_difference": 4, "entity_difference": 5, "terminology": 6}
    return sorted(out, key=lambda x: order[x["label"]])


def text_contradictions(hits, top_sentences=6, threshold=0.8):
    """NLI over sentence pairs from DIFFERENT documents among the retrieved chunks."""
    if not nli.available():
        return []
    sents = []
    for h in hits:
        for s in split_sentences(h["text"]):
            if " | " not in s and 8 <= len(s.split()) <= 60:
                sents.append((s, h))
    sents = sents[: top_sentences * 4]
    pairs = [(a, b) for a, b in combinations(sents, 2) if a[1]["doc_id"] != b[1]["doc_id"]][:60]
    if not pairs:
        return []
    probs = nli.predict([a[0] for a, _ in pairs], [b[0] for _, b in pairs])
    out = []
    for (a, b), p in zip(pairs, probs):
        if p[2] >= threshold:
            diff_period = a[1]["period_end"] != b[1]["period_end"]
            out.append({"label": "period_difference" if diff_period else "possible_contradiction",
                        "p_contradiction": round(float(p[2]), 3),
                        "explanation": ("statements come from different reporting periods"
                                        if diff_period else "NLI model: statements conflict"),
                        "a": {"doc_id": a[1]["doc_id"], "sentence": a[0]},
                        "b": {"doc_id": b[1]["doc_id"], "sentence": b[0]}})
    return out
