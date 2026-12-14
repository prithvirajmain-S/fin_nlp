"""Retrieval and answer metrics."""
import math

from .textutils import parse_numbers, same_number


def unique_docs(hits):
    seen, out = set(), []
    for h in hits:
        if h["doc_id"] not in seen:
            seen.add(h["doc_id"])
            out.append(h["doc_id"])
    return out


def retrieval_metrics(hits, relevant, k):
    """Document-level: Hit@k, Recall@k, MRR, nDCG@k (binary relevance)."""
    docs = unique_docs(hits)[:k]
    rel = set(relevant)
    if not rel:
        return None
    hit = float(any(d in rel for d in docs))
    recall = len(rel & set(docs)) / len(rel)
    rr = next((1 / (i + 1) for i, d in enumerate(docs) if d in rel), 0.0)
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(docs) if d in rel)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return {f"hit@{k}": hit, f"recall@{k}": recall, "mrr": rr, f"ndcg@{k}": dcg / idcg}


def answer_numbers(text):
    return [v for v, raw, explicit, pct in parse_numbers(text) if not pct]


def answer_correct(q, out, tol=0.01):
    t = q["type"]
    ans = out["answer"]
    if t == "unanswerable":
        return out["abstained"]
    if out["abstained"]:
        return False
    if t == "lookup":
        return any(same_number(v, q["gold_value"], tol) for v in answer_numbers(ans))
    if t == "change":
        inf = " ".join(out.get("inferences", []))
        return any(same_number(v, q["gold_value"], tol) for v in answer_numbers(inf))
    if t == "compare":
        inf = " ".join(out.get("inferences", []))
        return q["gold_answer"].lower() in inf.lower()
    if t == "conflict":
        labels = {c["label"] for c in out.get("conflicts", [])}
        return "period_difference" in labels and "genuine_contradiction" not in labels
    if "gold_answer" in q:  # manual queries: gold text must appear in the answer
        return q["gold_answer"].lower() in ans.lower()
    return False
