"""
Retrieval strategies:
  bm25     - lexical (from scratch), best for exact terms and numbers
  dense    - semantic (MiniLM embeddings), best for paraphrased questions
  graph    - entity/relationship graph built from NER + relation extraction
  hybrid   - BM25 + dense fused with Reciprocal Rank Fusion (equal weights)
  adaptive - router picks weights + metadata filters (company, time period)

Reciprocal Rank Fusion: score(d) = sum_s  w_s / (60 + rank_s(d))
It uses ranks, not raw scores, so BM25 scores and cosine similarities
(different scales) can be combined safely.
"""
import time

import config
from .dense import embed
from .router import analyse
from .textutils import period_matches

STRATEGIES = ["bm25", "dense", "graph", "hybrid", "adaptive"]

COMPANY_VARIANTS = {
    "TSLA": ["tesla", "tesla, inc.", "tesla inc", "tesla inc."],
    "NVDA": ["nvidia", "nvidia corporation", "nvidia corp"],
    "AAPL": ["apple", "apple inc.", "apple inc"],
}


class Retriever:
    def __init__(self, store):
        self.store = store

    # ---------- single methods ----------
    def _bm25(self, q, k, allowed):
        return self.store.bm25.search(q, k, allowed)

    def _dense(self, q, k, allowed):
        qv = embed([q], self.store.embed_model)[0]
        return self.store.dense.search(qv, k, allowed)

    def _graph(self, q, k, allowed, info):
        ents = set()
        for c in info["companies"]:
            ents.update(COMPANY_VARIANTS.get(c, [c.lower()]))
        low = q.lower()
        # any multi-word entity from the graph that appears in the query
        for e in self.store.graph:
            if len(e) > 3 and " " in e and e in low:
                ents.add(e)
        scores = {}
        roles = [r for r in ["chief executive officer", "chief financial officer", "ceo", "cfo",
                             "director", "chairman", "president"] if r in low]
        for e in ents:
            for idx in self.store.graph.get(e, ()):
                if allowed is not None and idx not in allowed:
                    continue
                scores[idx] = scores.get(idx, 0) + 1
                rels = self.store.chunks[idx].get("relations", [])
                for a, r, b in rels:
                    if any(x in r for x in roles) or any(x in str(b).lower() for x in roles):
                        scores[idx] += 2
        return sorted(scores.items(), key=lambda x: -x[1])[:k]

    # ---------- filters ----------
    def _allowed(self, info, use_period):
        chunks = self.store.chunks
        allowed, note = None, []
        if info["companies"]:
            allowed = {c["idx"] for c in chunks if c.get("company") in info["companies"]}
            note.append(f"company in {info['companies']}")
        if use_period and info["periods"]:
            base = allowed if allowed is not None else range(len(chunks))
            timed = {i for i in base if any(period_matches(p, chunks[i]) for p in info["periods"])}
            if timed:
                allowed = timed
                note.append("period filter")
            else:
                note.append("period filter found nothing -> relaxed")
        return allowed, note

    # ---------- main entry ----------
    def search(self, query, strategy="adaptive", k=None, info=None, use_filters=True):
        k = k or config.TOP_K
        t0 = time.time()
        info = info or analyse(query)
        route = info["route"]
        pool = max(50, k * 5)
        if strategy == "bm25":
            runs, weights, allowed, note = {"bm25": self._bm25(query, pool, None)}, {"bm25": 1}, None, []
        elif strategy == "dense":
            runs, weights, allowed, note = {"dense": self._dense(query, pool, None)}, {"dense": 1}, None, []
        elif strategy == "graph":
            runs, weights, allowed, note = {"graph": self._graph(query, pool, None, info)}, {"graph": 1}, None, []
        elif strategy == "hybrid":
            runs = {"bm25": self._bm25(query, pool, None), "dense": self._dense(query, pool, None)}
            weights, allowed, note = {"bm25": 1, "dense": 1}, None, []
        else:  # adaptive
            allowed, note = self._allowed(info, route["period_filter"]) if use_filters else (None, [])
            weights = {m: route[m] for m in ["bm25", "dense", "graph"] if route[m] > 0}
            runs = {}
            if "bm25" in weights:
                runs["bm25"] = self._bm25(query, pool, allowed)
            if "dense" in weights:
                runs["dense"] = self._dense(query, pool, allowed)
            if "graph" in weights:
                runs["graph"] = self._graph(query, pool, allowed, info)
            k = k * route.get("k_mult", 1)

        fused = {}
        for m, res in runs.items():
            for rank, (idx, _s) in enumerate(res):
                fused[idx] = fused.get(idx, 0) + weights[m] / (config.RRF_K + rank + 1)
        order = sorted(fused.items(), key=lambda x: -x[1])[:k]
        hits = []
        for idx, s in order:
            c = self.store.chunks[idx]
            hits.append({"idx": idx, "score": round(s, 5), "chunk_id": c["chunk_id"],
                         "doc_id": c["doc_id"], "company": c.get("company"),
                         "period_end": c.get("period_end"), "doc_type": c.get("doc_type"),
                         "source_url": c.get("source_url"), "text": c["text"]})
        return {"hits": hits, "strategy": strategy, "weights": weights, "filters": note,
                "intent": info["intent"], "latency_s": round(time.time() - t0, 4)}
