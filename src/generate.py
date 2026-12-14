"""
Answer generation.

* extractive (default): picks the best structured claim (company, metric,
  period) from the retrieved chunks, or the most relevant evidence sentences.
  Every statement carries its source [doc_id]. Fast and fully traceable.
* llm: a small instruction model (Qwen2.5 0.5B / 1.5B) writes the answer from
  numbered evidence. Used in step 6 to measure model size / context / latency.
"""
import numpy as np

import config
from .dense import embed
from .textutils import METRIC_DISPLAY, fmt_money, period_matches, split_sentences

PTYPE_TEXT = {"3M": "quarter", "6M": "six months", "9M": "nine months", "12M": "fiscal year", "?": "period"}


def _display(t):
    return config.COMPANY_DISPLAY.get(t, t)


def rank_claims(claims, info, hit_rank, corroboration=None):
    """Score candidate claims for a lookup question.
    corroboration(c) = number of OTHER documents reporting the same value for the same
    company / metric / period (cross-document agreement makes a value trustworthy)."""
    want_type = info.get("want_type")
    if want_type is None and info["periods"]:
        p0 = info["periods"][0]
        if p0["kind"] == "year" or (p0["kind"] == "latest" and p0.get("annual")):
            want_type = "12M"
    scored = []
    for c in claims:
        if info["companies"] and c["company"] not in info["companies"]:
            continue
        if info["metrics"] and c["metric"] not in info["metrics"]:
            continue
        if want_type and c["period_type"] in ("3M", "6M", "9M", "12M") and c["period_type"] != want_type:
            continue  # a quarter question must not be answered with a yearly / YTD figure
        s = 0.0
        if info["periods"]:
            if any(period_matches(p, c) for p in info["periods"]):
                s += 3
                # contextual ambiguity: "Q1 2025" -> prefer the company's own fiscal quarter
                if any(p["kind"] == "quarter" and str(c.get("fiscal_period")) == f"Q{p['quarter']}"
                       for p in info["periods"]):
                    s += 0.5
            else:
                continue
        s += 1.0 if c["scope"] == "total" else 0
        s += 1.0 if c["basis"] == "GAAP" else 0
        s += 0.5 if c.get("source_kind") == "table" and c.get("doc_type") in ("quarterly_report", "annual_report") else 0
        s += 0.3 if c.get("column", "current") == "current" else 0
        if want_type is None:  # no exact period asked: prefer quarter/year figures, not year-to-date
            s += 0.5 if c["period_type"] in ("3M", "12M") else 0
            s += 0.001 * int(str(c["period_end"] or "0").replace("-", "")[:8] or 0) / 1e4
        if corroboration:
            s += 1.5 * min(corroboration(c), 2)
        s -= 0.05 * hit_rank.get(c["idx"], 50)
        scored.append((s, c))
    scored.sort(key=lambda x: -x[0])
    return scored


def claim_sentence(c):
    col = "" if c.get("column", "current") == "current" else f", {c['column']} column"
    return (f"{_display(c['company'])} reported {METRIC_DISPLAY.get(c['metric'], c['metric'])} of "
            f"{fmt_money(c['value'], c['metric'])} ({c['basis']}, {c['scope']}{col}) for the "
            f"{PTYPE_TEXT.get(c['period_type'], 'period')} ended {c['period_end']} [{c['doc_id']}].")


def best_sentences(query, hits, n=2, min_sim=0.30):
    cands = []
    for h in hits:
        for s in split_sentences(h["text"]):
            if 6 <= len(s.split()) <= 80:
                cands.append((s, h))
    if not cands:
        return []
    q = embed([query])[0]
    sims = embed([c[0] for c in cands]) @ q
    order = np.argsort(-sims)[:n]
    return [(cands[i][0], cands[i][1], float(sims[i])) for i in order if sims[i] >= min_sim]


def relation_answer(info, hits, store):
    q = info["query"].lower()
    roles = [r for r in ["chief executive officer", "chief financial officer", "chief accounting officer",
                         "chief operating officer", "president", "chairman", "director"] if r in q]
    if "ceo" in q.split():
        roles.append("chief executive officer")
    if "cfo" in q.split():
        roles.append("chief financial officer")
    found = {}
    for h in hits:
        for a, r, b in [tuple(x) for x in store.chunks[h["idx"]].get("relations", [])]:
            if r in roles and (not info["companies"] or b in info["companies"]):
                found.setdefault((a, r, b), []).append(h["doc_id"])
    return [f"{a} is listed as {r} of {_display(b)} [{'; '.join(dict.fromkeys(d))}]."
            for (a, r, b), d in list(found.items())[:3]]


# ---------------- LLM generation ----------------
_llm = {}


def llm_answer(query, hits, model_name=None, n_ctx=None):
    model_name = model_name or config.LLM_MODEL
    n_ctx = n_ctx or config.LLM_CONTEXT_CHUNKS
    if model_name not in _llm:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name).eval()
        _llm[model_name] = (tok, model)
    tok, model = _llm[model_name]
    ctx = "\n\n".join(f"[{h['doc_id']}] {h['text'][:1500]}" for h in hits[:n_ctx])
    msgs = [{"role": "system", "content":
             "Answer ONLY from the evidence. Tables are in millions of USD unless stated. "
             "Give the number with its unit and cite the source in square brackets like [doc_id]. "
             "If the evidence does not contain the answer, reply exactly: INSUFFICIENT EVIDENCE."},
            {"role": "user", "content": f"Evidence:\n{ctx}\n\nQuestion: {query}\nAnswer in 1-2 sentences."}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt")
    import torch
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=config.LLM_MAX_NEW_TOKENS, do_sample=False)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
