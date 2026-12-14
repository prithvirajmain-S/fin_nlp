"""
STEP 5 - Final evaluation on the TEST queries (never used for tuning).

Produces in results/:
  retrieval_comparison.csv   5 retrieval strategies (Hit@k, Recall@k, MRR, nDCG)
  answer_quality.csv         full system vs baseline vs ablations
  verification_eval.csv      verifier tested on its own (true vs perturbed claims)
  intent_eval.json           rule vs embedding intent classifier
  failures.csv               every wrong answer, for the failure analysis
  summary.md                 all tables in one file for the report

Run:  python step5_evaluate.py
"""
import json
import time

import numpy as np
import pandas as pd

import config
from src.metrics import answer_correct, retrieval_metrics
from src.pipeline import QA
from src.retrieval import STRATEGIES
from src.router import analyse, intent_scores
from src.store import DocumentStore
from src.textutils import METRIC_DISPLAY, fmt_money, number_in_text
from src.verify import verify


def load_queries(name):
    return [json.loads(l) for l in (config.EVAL_DIR / f"{name}.jsonl").read_text().splitlines() if l.strip()]


def eval_retrieval(qa, queries, k=10):
    rows = []
    for strat in STRATEGIES:
        for q in queries:
            if not q.get("relevant_docs"):
                continue
            res = qa.retriever.search(q["query"], strat, k=k)
            m5 = retrieval_metrics(res["hits"], q["relevant_docs"], 5)
            m10 = retrieval_metrics(res["hits"], q["relevant_docs"], 10)
            rows.append({"strategy": strat, "type": q["type"], **m5,
                         "hit@10": m10["hit@10"], "recall@10": m10["recall@10"],
                         "latency_s": res["latency_s"]})
    df = pd.DataFrame(rows)
    overall = df.groupby("strategy").mean(numeric_only=True).round(3)
    by_type = df.groupby(["type", "strategy"])[["hit@5", "mrr"]].mean().round(3)
    return overall, by_type


SYSTEMS = {
    "FULL (adaptive + decomposition + filters + verification)": {},
    "BASELINE: dense top-k, no router/decomposition/verification":
        {"strategy": "dense", "use_decomposition": False, "use_verification": False},
    "ABLATION - verification": {"use_verification": False},
    "ABLATION - decomposition": {"use_decomposition": False},
    "ABLATION - company/period filters": {"use_filters": False},
    "ABLATION - intent model (keyword rules instead)": {"use_intent_model": False},
    "ABLATION - router (fixed hybrid fusion)": {"strategy": "hybrid"},
}


def failure_category(q, out, r):
    """Automatic first guess of WHY an answer failed (check and refine by hand)."""
    t = q["type"]
    if t == "unanswerable":
        return "should have abstained (answered a question the corpus cannot answer)"
    if out["abstained"]:
        return "wrongly abstained (verification too strict or evidence not retrieved)"
    if r and r.get("hit@5") == 0:
        return "retrieval miss (relevant document not in top 5)"
    if t in ("change", "compare") and any(not s["found"] for s in out["sub_queries"]):
        return "multi-step: a sub-question found no value"
    if t in ("change", "compare") and not out["sub_queries"]:
        return "multi-step: question was not decomposed"
    if t == "conflict":
        labels = {c["label"] for c in out["conflicts"]}
        return ("false genuine contradiction flagged" if "genuine_contradiction" in labels
                else "conflict not explained as period difference")
    return "wrong value extracted (table column / period / metric mix-up)"


def eval_answers(qa, queries):
    rows, failures, latencies, deps = [], [], [], []
    for name, kw in SYSTEMS.items():
        for q in queries:
            t = time.time()
            out = qa.answer(q["query"], **kw)
            dt = time.time() - t
            ok = answer_correct(q, out)
            rows.append({"system": name, "type": q["type"], "correct": ok,
                         "abstained": out["abstained"], "latency_s": dt,
                         "wrong_answer": (not ok) and (not out["abstained"])})
            if name.startswith("FULL"):
                latencies.append(dt)
                if q["type"] in ("change", "compare") and out.get("evidence_dependency"):
                    d = out["evidence_dependency"]
                    deps.append({"id": q["id"], "type": q["type"], "correct": ok,
                                 "documents_used": len(d["documents_used"]),
                                 "single_passage_sufficient": d["single_passage_sufficient"]})
                if not ok:
                    r = retrieval_metrics(out["evidence"], q.get("relevant_docs", []), 5) or {}
                    failures.append({"id": q["id"], "type": q["type"], "query": q["query"],
                                     "gold": q.get("gold_answer"), "system_answer": out["answer"],
                                     "intent_predicted": out["intent"], "abstained": out["abstained"],
                                     "relevant_doc_in_top5": r.get("hit@5"),
                                     "top_docs": ";".join(e["doc_id"] for e in out["evidence"][:3]),
                                     "sub_queries": json.dumps(out["sub_queries"]),
                                     "conflict_labels": ";".join(sorted({c["label"] for c in out["conflicts"]})),
                                     "auto_category": failure_category(q, out, r),
                                     "your_notes": ""})
    df = pd.DataFrame(rows)
    summary = df.groupby("system").agg(accuracy=("correct", "mean"), abstain_rate=("abstained", "mean"),
                                       wrong_answer_rate=("wrong_answer", "mean"),
                                       mean_latency_s=("latency_s", "mean")).round(3)
    summary = summary.reindex(list(SYSTEMS))
    by_type = df.pivot_table(index="system", columns="type", values="correct", aggfunc="mean").round(3)
    by_type = by_type.reindex(list(SYSTEMS))
    lat = np.array(latencies)
    runtime = {"mean_s": float(lat.mean()), "p50_s": float(np.percentile(lat, 50)),
               "p95_s": float(np.percentile(lat, 95)), "max_s": float(lat.max())}
    cols = ["id", "type", "query", "gold", "system_answer", "intent_predicted", "abstained",
            "relevant_doc_in_top5", "top_docs", "sub_queries", "conflict_labels", "auto_category", "your_notes"]
    return summary, by_type, pd.DataFrame(failures, columns=cols), runtime, pd.DataFrame(deps)


def eval_verifier(store, queries):
    """Independent test of the verifier: true claims vs. corrupted claims."""
    cases = []
    for q in queries:
        if q["type"] != "lookup":
            continue
        ev = next((c["text"] for c in store.chunks if c["doc_id"] in q["relevant_docs"]
                   and number_in_text(q["gold_value"], c["text"])), None)
        if ev is None:
            continue
        name, m = config.COMPANY_DISPLAY[q["company"]], q["metric"]
        other = next(x for x in METRIC_DISPLAY if x != m and x != "eps_diluted") if m != "eps_diluted" else "revenue"
        true = f"{name} reported {METRIC_DISPLAY[m]} of {fmt_money(q['gold_value'], m)}."
        cases.append((true, ev, True, "true"))
        for f in (1.13, 0.87):
            cases.append((f"{name} reported {METRIC_DISPLAY[m]} of {fmt_money(q['gold_value'] * f, m)}.",
                          ev, False, "wrong number"))
        if m != "eps_diluted":
            cases.append((f"{name} reported {METRIC_DISPLAY[other]} of {fmt_money(q['gold_value'], m)}.",
                          ev, False, "wrong metric"))
    rows = []
    for mode, kw in {"numbers only": {"use_nli": False},
                     "NLI only": {"use_numbers": False},
                     "numbers + NLI (used)": {}}.items():
        tp = fp = tn = fn = 0
        for claim, ev, label, kind in cases:
            v = verify(claim, [ev], {"companies": []}, **kw)
            pred = bool(v["claims"]) and v["claims"][0]["status"] == "supported"
            tp += pred and label; fp += pred and not label
            tn += (not pred) and (not label); fn += (not pred) and label
        prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
        rows.append({"verifier": mode, "cases": len(cases), "accuracy": round((tp + tn) / max(1, len(cases)), 3),
                     "precision_supported": round(prec, 3), "recall_supported": round(rec, 3),
                     "f1": round(2 * prec * rec / max(1e-9, prec + rec), 3),
                     "false_accepts": fp})
    return pd.DataFrame(rows)


def main():
    store = DocumentStore.load()
    qa = QA(store)
    test = load_queries("test_queries")
    print(f"{len(test)} test queries")

    print("1/4 retrieval strategies ...")
    retr, retr_type = eval_retrieval(qa, test)
    retr.to_csv(config.RESULTS / "retrieval_comparison.csv")
    print(retr)

    print("2/4 answer quality, baseline and ablations ...")
    ans, ans_type, failures, runtime, deps = eval_answers(qa, test)
    deps.to_csv(config.RESULTS / "multistep_evidence.csv", index=False)
    ans.to_csv(config.RESULTS / "answer_quality.csv")
    ans_type.to_csv(config.RESULTS / "answer_quality_by_type.csv")
    failures.to_csv(config.RESULTS / "failures.csv", index=False)
    print(ans)

    print("3/4 verifier (independent test) ...")
    ver = eval_verifier(store, test)
    ver.to_csv(config.RESULTS / "verification_eval.csv", index=False)
    print(ver)

    print("4/4 intent classifier ...")
    iq = [q for q in test if q.get("intent")]
    intent = intent_scores([q["query"] for q in iq], [q["intent"] for q in iq])
    (config.RESULTS / "intent_eval.json").write_text(json.dumps(intent, indent=2))
    print(intent)

    nli_files = sorted(config.RESULTS.glob("nli_*.json"))
    nli_rows = []
    for f in nli_files:
        r = json.loads(f.read_text())
        nli_rows.append({"model": r["model"], "params_M": r["params_millions"], "accuracy": r["accuracy"],
                         "macro_f1": r["macro_f1"], "tfidf_baseline_acc": r["baselines"]["tfidf_lr_accuracy"],
                         "majority_acc": r["baselines"]["majority_accuracy"],
                         "train_s": r["train_seconds"], "ms_per_pair": r["inference_ms_per_pair"]})
    stats = json.loads((config.RESULTS / "index_stats.json").read_text())

    md = ["# Evaluation summary (test set)", "",
          f"Test queries: {len(test)}  |  documents: {stats['documents']}  |  chunks: {stats['chunks']}", "",
          "## Retrieval strategies (document level, k=5/10)", retr.to_markdown(), "",
          "### Hit@5 / MRR by query type", retr_type.unstack().to_markdown(), "",
          "## Answer quality: full system, baseline, ablations", ans.to_markdown(), "",
          "### Accuracy by query type", ans_type.to_markdown(), "",
          "## Verification mechanism (evaluated independently)", ver.to_markdown(index=False), "",
          "## NLI model vs baselines (MultiNLI mismatched test)",
          pd.DataFrame(nli_rows).to_markdown(index=False) if nli_rows else "(run step 3)", "",
          "## Intent classifier", json.dumps(intent), "",
          "## Document classifier (leave-one-out)", json.dumps(stats["doc_classifier"]), "",
          "## Runtime (full system, per query)", json.dumps({k: round(v, 3) for k, v in runtime.items()}), "",
          "## Multi-step: does the answer need combined evidence?",
          (f"{len(deps)} change/compare answers; used >1 document: "
           f"{int((deps['documents_used'] > 1).sum()) if len(deps) else 0}; "
           f"a single passage contained all values: "
           f"{int(deps['single_passage_sufficient'].sum()) if len(deps) else 0}. "
           "Compare with the 'ABLATION - decomposition' row above." if len(deps) else "(none)"), "",
          f"## Failures: {len(failures)} (see failures.csv)",
          failures["auto_category"].value_counts().to_frame("count").to_markdown() if len(failures) else "none"]
    (config.RESULTS / "summary.md").write_text("\n".join(md))
    print("\nWrote results/summary.md")


if __name__ == "__main__":
    main()
