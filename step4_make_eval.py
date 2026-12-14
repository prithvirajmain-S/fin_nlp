"""
STEP 4 - Build the evaluation queries with reference answers.

Reference answers come from SEC XBRL data (data/ground_truth), i.e. the
companies' official machine-readable numbers. These are NOT in the search
corpus, so the answers are independent of the system being tested.
Relevant evidence = the filings (accession numbers) that report the number,
plus the earnings press release for the same quarter.

Two separate sets (no shared queries; dev and test lookups use different facts):
  eval/dev_queries.jsonl   ~25  -> only for tuning in step 6
  eval/test_queries.jsonl  ~55  -> only for the final evaluation in step 5
Plus eval/test_review.csv: YOU check >= 15 answers by hand against the filing
(open source_url) and write "yes" in verified_by_me. Mention this in the report.

Optional: eval/manual_queries.jsonl (your own hand-written, verified queries,
e.g. relationship questions) is appended to the test set.

Run:  python step4_make_eval.py
"""
import json
import random
from datetime import date

import pandas as pd

import config
from src.textutils import METRIC_DISPLAY, XBRL_TO_METRIC, fmt_money

random.seed(7)
TERMS = {"revenue": ["revenue", "total revenues", "net sales"],
         "net_income": ["net income", "net earnings"],
         "gross_profit": ["gross profit"],
         "operating_income": ["operating income", "income from operations"],
         "eps_diluted": ["diluted EPS", "diluted earnings per share"]}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def nice_date(iso):
    d = date.fromisoformat(iso)
    return f"{MONTHS[d.month - 1]} {d.day}, {d.year}"


def load_facts(manifest):
    acc2doc = dict(zip(manifest["accession"], manifest["doc_id"]))
    rows = []
    for t in config.COMPANIES:
        p = config.GROUND_TRUTH / f"{t}_facts.csv"
        if p.exists():
            rows.append(pd.read_csv(p))
    f = pd.concat(rows)
    f["metric"] = f["tag"].map(XBRL_TO_METRIC)
    f["days"] = (pd.to_datetime(f["end"]) - pd.to_datetime(f["start"])).dt.days
    f["ptype"] = pd.cut(f["days"], [0, 100, 200, 290, 380], labels=["3M", "6M", "9M", "12M"])
    f = f[f["ptype"].notna() & (f["end"] >= "2024-12-01")]
    # Two revenue tags exist; "RevenueFromContractWithCustomer..." can exclude e.g.
    # leasing, so use it only when the company has no total "Revenues" for that period.
    has_total = set(f.loc[f["tag"] == "Revenues", ["company", "start", "end"]]
                    .itertuples(index=False, name=None))
    covered = pd.Series([(c, s, e) in has_total for c, s, e in zip(f["company"], f["start"], f["end"])],
                        index=f.index)
    f = f[~((f["tag"] == "RevenueFromContractWithCustomerExcludingAssessedTax") & covered)]
    facts, restated = [], []
    for (comp, metric, start, end), g in f.groupby(["company", "metric", "start", "end"]):
        g = g.sort_values("filed")
        val = float(g.iloc[0]["value"])
        if (abs(g["value"] - val) > abs(val) * 0.001).any():
            restated.append({"company": comp, "metric": metric, "end": end,
                             "values": sorted(set(g["value"].tolist()))})
        docs = sorted({acc2doc[a] for a in g["accession"] if a in acc2doc})
        # press release for the same quarter
        pr = manifest[(manifest["company"] == comp) & (manifest["doc_type"] == "press_release")
                      & (manifest["period_end"] == end)]["doc_id"].tolist()
        rel = sorted(set(docs + pr))
        if not rel:
            continue
        first = g.iloc[0]
        facts.append({"company": comp, "metric": metric, "start": start, "end": end,
                      "ptype": str(g.iloc[0]["ptype"]), "value": val, "relevant": rel,
                      "fy": first["fy"], "fp": first["fp"],
                      "source_url": manifest.set_index("doc_id").loc[rel[0], "source_url"]})
    return pd.DataFrame(facts), restated


def q_lookup(fct):
    name = config.COMPANY_DISPLAY[fct.company]
    term = random.choice(TERMS[fct.metric])
    if fct.ptype == "12M":
        period = random.choice([f"the fiscal year ended {nice_date(fct.end)}",
                                f"fiscal year {int(fct.fy)}"])
    else:
        opts = [f"the quarter ended {nice_date(fct.end)}", f"the three months ended {nice_date(fct.end)}"]
        if str(fct.fp) in ("Q1", "Q2", "Q3"):
            opts.append(f"{fct.fp} of fiscal {int(fct.fy)}")
        period = random.choice(opts)
    tmpl = random.choice(["What was {n}'s {t} for {p}?", "How much {t} did {n} report for {p}?",
                          "Report {n}'s {t} in {p}."])
    return {"type": "lookup", "intent": "lookup", "query": tmpl.format(n=name, t=term, p=period),
            "gold_value": fct.value, "gold_answer": fmt_money(fct.value, fct.metric),
            "relevant_docs": fct.relevant, "company": fct.company, "metric": fct.metric,
            "period_end": fct.end, "source_url": fct.source_url}


def q_change(a, b):
    name = config.COMPANY_DISPLAY[a.company]
    term = random.choice(TERMS[a.metric])
    diff = b.value - a.value
    return {"type": "change", "intent": "temporal",
            "query": f"How did {name}'s {term} change from the quarter ended {nice_date(a.end)} "
                     f"to the quarter ended {nice_date(b.end)}?",
            "gold_value": diff, "gold_parts": [a.value, b.value],
            "gold_answer": f"{fmt_money(diff, a.metric)} ({fmt_money(a.value, a.metric)} -> {fmt_money(b.value, b.metric)})",
            "relevant_docs": sorted(set(a.relevant + b.relevant)), "company": a.company,
            "metric": a.metric, "source_url": a.source_url}


def q_compare(a, b):
    na, nb = config.COMPANY_DISPLAY[a.company], config.COMPANY_DISPLAY[b.company]
    term = random.choice(TERMS[a.metric])
    win = na if a.value > b.value else nb
    return {"type": "compare", "intent": "comparison",
            "query": f"Which company reported higher {term}: {na} for the quarter ended "
                     f"{nice_date(a.end)} or {nb} for the quarter ended {nice_date(b.end)}?",
            "gold_answer": win, "gold_parts": [a.value, b.value],
            "relevant_docs": sorted(set(a.relevant + b.relevant)), "metric": a.metric,
            "source_url": a.source_url}


def q_conflict(q3, ytd):
    name = config.COMPANY_DISPLAY[q3.company]
    term = random.choice(TERMS[q3.metric])
    return {"type": "conflict", "intent": "conflict",
            "query": f"Why do {name}'s filings report different {term} figures for the period ending "
                     f"{nice_date(q3.end)}?",
            "gold_label": "period_difference", "gold_parts": [q3.value, ytd.value],
            "gold_answer": f"{fmt_money(q3.value, q3.metric)} is the quarter (3 months); "
                           f"{fmt_money(ytd.value, q3.metric)} is year-to-date ({ytd.ptype}) - not a contradiction",
            "relevant_docs": sorted(set(q3.relevant + ytd.relevant)), "company": q3.company,
            "metric": q3.metric, "source_url": q3.source_url}


UNANSWERABLE = [
    "What was Tesla's revenue for the quarter ended March 31, 2019?",
    "What was Apple's net income for the fiscal year ended September 30, 2017?",
    "How much gross profit did NVIDIA report for the quarter ended April 30, 2018?",
    "What was Microsoft's revenue for the quarter ended June 30, 2025?",
    "What was Amazon's net income for the quarter ended September 30, 2025?",
]


def main():
    manifest = pd.read_csv(config.DATA / "manifest.csv")
    facts, restated = load_facts(manifest)
    print(f"{len(facts)} reference facts, {len(restated)} restated values")
    q3 = facts[facts["ptype"] == "3M"]
    yr = facts[facts["ptype"] == "12M"]
    ytd = facts[facts["ptype"].isin(["6M", "9M"])]

    lookups = [q_lookup(r) for r in pd.concat([q3, yr]).itertuples()]
    random.shuffle(lookups)

    changes = []
    for (c, m), g in q3.groupby(["company", "metric"]):
        g = g.sort_values("end").reset_index(drop=True)
        for i in range(len(g) - 1):
            changes.append(q_change(g.iloc[i], g.iloc[i + 1]))
    random.shuffle(changes)

    compares = []
    latest = q3.sort_values("end").groupby(["company", "metric"]).tail(2)
    for m, g in latest.groupby("metric"):
        rows = list(g.itertuples())
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                if rows[i].company != rows[j].company:
                    compares.append(q_compare(rows[i], rows[j]))
    random.shuffle(compares)

    conflicts = []
    for r in ytd.itertuples():
        match = q3[(q3.company == r.company) & (q3.metric == r.metric) & (q3.end == r.end)]
        if len(match):
            conflicts.append(q_conflict(match.iloc[0], r))
    random.shuffle(conflicts)

    unans = [{"type": "unanswerable", "intent": "lookup", "query": q, "gold_answer": "ABSTAIN",
              "relevant_docs": []} for q in UNANSWERABLE]

    # disjoint dev / test split (different facts)
    dev = lookups[:20] + changes[:4]
    test = lookups[20:52] + changes[4:12] + compares[:6] + conflicts[:6] + unans
    manual = config.EVAL_DIR / "manual_queries.jsonl"
    if manual.exists():
        test += [json.loads(l) for l in manual.read_text().splitlines() if l.strip()]
    for i, q in enumerate(dev):
        q["id"] = f"dev{i:03d}"
    for i, q in enumerate(test):
        q["id"] = f"test{i:03d}"

    for name, qs in [("dev_queries", dev), ("test_queries", test)]:
        with open(config.EVAL_DIR / f"{name}.jsonl", "w") as f:
            for q in qs:
                f.write(json.dumps(q, default=str) + "\n")
    pd.DataFrame([{"id": q["id"], "type": q["type"], "query": q["query"],
                   "gold_answer": q["gold_answer"], "relevant_docs": ";".join(q["relevant_docs"]),
                   "source_url": q.get("source_url", ""), "verified_by_me": ""} for q in test]
                 ).to_csv(config.EVAL_DIR / "test_review.csv", index=False)
    (config.EVAL_DIR / "restated_values.json").write_text(json.dumps(restated, indent=2))
    counts = pd.Series([q["type"] for q in test]).value_counts().to_dict()
    print(f"dev: {len(dev)} queries | test: {len(test)} queries {counts}")
    if len(test) < 50:
        print("WARNING: fewer than 50 test queries - add hand-written ones to eval/manual_queries.jsonl")


if __name__ == "__main__":
    main()
