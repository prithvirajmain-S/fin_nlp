"""
End-to-end question answering:

query -> analyse (intent, companies, periods, metrics)
      -> [decompose into sub-queries if multi-step]
      -> retrieve (chosen strategy) -> extract claims -> generate answer
      -> verify -> (retrieve more | abstain) -> contradiction analysis
      -> structured output: supported facts / conflicting evidence /
         inferences / missing information / uncertainty, each with sources.
"""
import time

import config
from . import generate as G
from .contradiction import compare_claims, text_contradictions
from .decompose import combine, plan
from .retrieval import Retriever
from .router import analyse
from .contradiction import same_period
from .textutils import number_in_text, same_number
from .verify import verify

NON_CALENDAR_FY = {"NVDA": "late January", "AAPL": "late September"}


class QA:
    def __init__(self, store):
        self.store = store
        self.retriever = Retriever(store)
        self._claims_by_idx = {}
        self._by_key = {}
        for c in store.claims:
            self._claims_by_idx.setdefault(c["idx"], []).append(c)
            self._by_key.setdefault((c["company"], c["metric"], c["period_type"], c["scope"], c["basis"]),
                                    []).append(c)

    def corroboration(self, c):
        """How many OTHER documents report the same value for the same period (+-7 days, 1 %)."""
        docs = set()
        for o in self._by_key.get((c["company"], c["metric"], c["period_type"], c["scope"], c["basis"]), []):
            if o["doc_id"] == c["doc_id"] or o["doc_id"] in docs:
                continue
            if same_period(o["period_end"], c["period_end"]) and same_number(o["value"], c["value"], 0.01):
                docs.add(o["doc_id"])
        return len(docs)

    def refresh(self):
        self.__init__(self.store)

    def resolve_periods(self, info):
        """Temporal reasoning: turn 'latest' into the newest period end in the corpus
        (per company), and flag ambiguous quarter names (fiscal vs calendar)."""
        notes, periods = [], []
        comps = info["companies"] or sorted({c.get("company") for c in self.store.chunks if c.get("company")})
        for p in info["periods"]:
            if p["kind"] != "latest":
                periods.append(p)
                continue
            types = ("annual_report",) if p.get("annual") else ("quarterly_report", "press_release", "annual_report")
            for comp in comps:
                ends = [str(c["period_end"]) for c in self.store.chunks
                        if c.get("company") == comp and c.get("doc_type") in types and c.get("period_end")
                        and str(c["period_end"]) != "nan"]
                if ends:
                    periods.append({"kind": "date", "date": max(ends)[:10], "year": int(max(ends)[:4]),
                                    "quarter": None})
                    notes.append(f"'latest' resolved to the period ended {max(ends)[:10]} for {comp}")
        for p in periods:
            if p["kind"] == "quarter" and not p.get("fiscal"):
                for comp in info["companies"]:
                    if comp in NON_CALENDAR_FY:
                        notes.append(f"Ambiguity: Q{p['quarter']} {p['year']} for {comp} could mean the fiscal "
                                     f"quarter (fiscal year ends {NON_CALENDAR_FY[comp]}) or the calendar quarter; "
                                     f"fiscal quarter preferred - check the period end date in the answer")
        info["periods"] = periods
        return notes

    def claims_for(self, hits):
        out = []
        for h in hits:
            out.extend(self._claims_by_idx.get(h["idx"], []))
        return out

    def _lookup(self, info, strategy, k, use_filters):
        res = self.retriever.search(info["query"], strategy, k, info, use_filters)
        hits = res["hits"]
        rank = {h["idx"]: i for i, h in enumerate(hits)}
        ranked = G.rank_claims(self.claims_for(hits), info, rank, self.corroboration)
        return res, hits, ranked

    def answer(self, query, strategy="adaptive", k=None, use_decomposition=True,
               use_verification=True, use_filters=True, generator=None, llm_model=None,
               use_intent_model=True):
        t0 = time.time()
        k = k or config.TOP_K
        generator = generator or config.GENERATOR
        info = analyse(query, use_model=use_intent_model)
        notes = self.resolve_periods(info)
        out = {"notes": notes, "query": query, "intent": info["intent"], "strategy": strategy,
               "companies": info["companies"], "metrics": info["metrics"],
               "periods": info["periods"], "sub_queries": [], "facts": [], "inferences": [],
               "missing": [], "conflicts": [], "evidence": [], "uncertainty": "",
               "verification": None, "answer": "", "abstained": False}

        if info.get("unknown_companies") and use_verification:
            # missing-information check before retrieval: entity not in the corpus
            out.update({"abstained": True, "attempts": 0, "latency_s": round(time.time() - t0, 3),
                        "missing": [f"'{n}' is not a company in the corpus" for n in info["unknown_companies"]],
                        "answer": "INSUFFICIENT EVIDENCE: the question is about a company that is not in "
                                  "the document collection.",
                        "uncertainty": "high: answer withheld (entity not covered)"})
            return out
        subs = plan(info) if (use_decomposition and strategy == "adaptive") else []
        all_hits, used_claims = [], []
        attempt = 0
        while True:
            out["sub_queries"] = []
            all_hits, facts, used_claims, out["inferences"], out["missing"] = [], [], [], [], []
            kk = k * (2 ** attempt)
            if subs:  # ---------- multi-step ----------
                results = []
                for s in subs:
                    sinfo = analyse(s["query"], use_model=use_intent_model)
                    sinfo.update({"companies": [s["company"]] if s["company"] else [],
                                  "periods": [s["period"]] if s["period"] else [],
                                  "metrics": [s["metric"]], "intent": "lookup",
                                  "want_type": info.get("want_type") or sinfo.get("want_type")})
                    sinfo["route"] = dict(sinfo["route"], period_filter=attempt == 0)
                    res, hits, ranked = self._lookup(sinfo, strategy, kk, use_filters)
                    best = ranked[0][1] if ranked else None
                    results.append((s, best))
                    all_hits.extend(hits)
                    out["sub_queries"].append({"query": s["query"], "found": best is not None,
                                               "top_docs": [h["doc_id"] for h in hits[:3]]})
                    if best:
                        facts.append(G.claim_sentence(best))
                        used_claims.append(best)
                out["inferences"], out["missing"] = combine(info, results)
                # proof that the answer needs COMBINED evidence: no single passage holds all values
                vals = [c["value"] for _, c in results if c is not None]
                docs = sorted({c["doc_id"] for _, c in results if c is not None})
                single = [h["chunk_id"] for h in all_hits
                          if vals and all(number_in_text(v, h["text"]) for v in vals)]
                out["evidence_dependency"] = {
                    "documents_used": docs, "values_combined": len(vals),
                    "single_passage_sufficient": bool(single), "passages_with_all_values": single[:3]}
                out["missing"] = [f"no evidence found for: {m}" for m in out["missing"]]
            else:          # ---------- single step ----------
                res, hits, ranked = self._lookup(info, strategy, kk, use_filters and attempt == 0)
                all_hits = hits
                if generator == "llm":
                    txt = G.llm_answer(query, hits, llm_model)
                    if "INSUFFICIENT" not in txt.upper():
                        facts.append(txt)
                elif info["intent"] == "relationship":
                    facts.extend(G.relation_answer(info, hits, self.store))
                if not facts and generator != "llm":
                    if info["metrics"] and ranked:
                        best = ranked[0][1]
                        facts.append(G.claim_sentence(best))
                        used_claims.append(best)
                        # other values for the same thing = possible uncertainty
                    elif not info["metrics"] or info["intent"] in ("explanation", "relationship"):
                        for s, h, sim in G.best_sentences(query, hits):
                            facts.append(f"{s} [{h['doc_id']}]")
                out["retrieval"] = {k_: res[k_] for k_ in ["weights", "filters", "latency_s"]}

            out["facts"] = [{"claim": f, "status": "unverified"} for f in facts]
            if not facts:
                if attempt < config.MAX_RETRIES and use_verification:
                    attempt += 1
                    continue
                break
            if not use_verification:
                break
            v = verify(" ".join(facts), [h["text"] for h in all_hits], info)
            out["verification"] = v
            out["facts"] = v["claims"]
            if v["decision"] == "accept" or attempt >= config.MAX_RETRIES:
                break
            attempt += 1  # self-correction: retrieve more and try again

        # ---------- decision ----------
        supported = [f for f in out["facts"] if f["status"] in ("supported", "unverified")]
        if use_verification:
            out["abstained"] = not any(f["status"] == "supported" for f in out["facts"])
        else:
            out["abstained"] = not out["facts"]
        if out["abstained"]:
            out["answer"] = "INSUFFICIENT EVIDENCE: no claim could be verified against the documents."
        else:
            out["answer"] = " ".join(f["claim"] for f in supported) + \
                            ("" if not out["inferences"] else " " + " ".join(out["inferences"]))

        # ---------- contradiction / evidence intelligence ----------
        rel = [c for c in self.claims_for(all_hits)
               if (not info["companies"] or c["company"] in info["companies"])
               and (not info["metrics"] or c["metric"] in info["metrics"])]
        out["conflicts"] = compare_claims(rel)[:15]
        if info["intent"] in ("conflict", "explanation"):
            out["conflicts"] += text_contradictions(all_hits)[:5]
        if info["intent"] == "conflict" and out["conflicts"]:
            from collections import Counter
            cnt = Counter(c["label"] for c in out["conflicts"])
            out["inferences"].append(
                "Inference: differing values found - " +
                ", ".join(f"{n} x {lab.replace('_', ' ')}" for lab, n in cnt.most_common()) +
                ". Only 'genuine contradiction' means the sources truly disagree; the others are "
                "explained by period, scope, accounting basis or wording.")
            if not out["abstained"]:
                out["answer"] += " " + out["inferences"][-1]
        if out["verification"]:
            out["missing"] += out["verification"]["missing"]
        n_genuine = sum(c["label"] in ("genuine_contradiction", "possible_contradiction")
                        for c in out["conflicts"])
        if out["abstained"]:
            out["uncertainty"] = "high: answer withheld (no verified evidence)"
        elif n_genuine:
            out["uncertainty"] = f"medium: {n_genuine} unexplained conflicting value(s) in the evidence"
        elif out["missing"]:
            out["uncertainty"] = "medium: some requested information is missing"
        else:
            out["uncertainty"] = "low: all claims verified, differences explained"
        out["evidence"] = [{k_: h[k_] for k_ in ["doc_id", "chunk_id", "company", "period_end",
                                                  "doc_type", "score", "source_url", "text"]}
                           for h in all_hits]
        out["evidence_dependency"] = out.get("evidence_dependency")
        out["attempts"] = attempt + 1
        out["latency_s"] = round(time.time() - t0, 3)
        return out
