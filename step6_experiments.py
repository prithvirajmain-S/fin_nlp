"""
STEP 6 - Resource-constrained optimisation experiments (Section G).
Uses ONLY the dev queries (the test set stays untouched).

  A chunk size        150 / 250 / 500 words   -> retrieval quality, #chunks, build time
  B embedding model   MiniLM-L6 / bge-small / mpnet-base -> quality vs. speed
  C retrieval depth   k = 1, 3, 5, 10, 20      -> hit rate, answer accuracy, latency
  D exact vs approx   FAISS Flat vs HNSW       -> latency and recall (also at 200k vectors)
  E generation: model size + context length + latency
                      extractive vs Qwen2.5-0.5B vs Qwen2.5-1.5B, with 2 / 4 / 8 context chunks
  F NLI model size    read from step 3 results (distilroberta vs electra-small)
At the end it picks the final configuration FROM THE MEASUREMENTS and writes
results/experiments/recommended_config.json (+ the reasons).

Run:  python step6_experiments.py            (about 20-40 min on CPU)
      python step6_experiments.py --quick    (skips mpnet + 200k test, fewer LLM questions)
      python step6_experiments.py --apply    (also writes the chosen values into config.py)
      python step6_experiments.py --no_llm   (skip E if you really have no time)
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src.dense import DenseIndex
from src.metrics import answer_correct, retrieval_metrics
from src.pipeline import QA
from src.store import DocumentStore

OUT = config.RESULTS / "experiments"
OUT.mkdir(parents=True, exist_ok=True)


def dev_queries():
    return [json.loads(l) for l in (config.EVAL_DIR / "dev_queries.jsonl").read_text().splitlines() if l.strip()]


def retrieval_quality(qa, qs, strategy="adaptive", k=5):
    m, lat = [], []
    for q in qs:
        res = qa.retriever.search(q["query"], strategy, k=k)
        lat.append(res["latency_s"])
        m.append(retrieval_metrics(res["hits"], q["relevant_docs"], k))
    df = pd.DataFrame(m).mean()
    return {f"hit@{k}": round(float(df[f"hit@{k}"]), 3), "mrr": round(float(df["mrr"]), 3),
            "query_ms": round(float(1000 * np.mean(lat)), 1)}


def answer_accuracy(qa, qs, **kw):
    t = time.time()
    acc = np.mean([answer_correct(q, qa.answer(q["query"], **kw)) for q in qs])
    return round(float(acc), 3), round((time.time() - t) / len(qs), 3)


def build(items, **kw):
    t = time.time()
    st = DocumentStore(use_ner=False, **kw)
    st.add_documents(items, verbose=False)
    return st, round(time.time() - t, 1)


def plot(df, x, ys, name, title):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for y in ys:
        ax.plot(df[x].astype(str), df[y], marker="o", label=y)
    ax.set_xlabel(x); ax.set_title(title); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=150); plt.close(fig)


def _best(df, score_cols, cost_col=None, tol=0.01):
    """Highest score; among results within `tol` of the best, take the cheapest."""
    df = df.copy()
    df["_s"] = df[score_cols].sum(axis=1)
    near = df[df["_s"] >= df["_s"].max() - tol * len(score_cols)]
    return near.sort_values(cost_col).iloc[0] if cost_col else near.iloc[0]


def recommend():
    rec = {}
    f = OUT / "A_chunk_size.csv"
    if f.exists():
        b = _best(pd.read_csv(f), ["answer_acc", "hit@5"], "build_s")
        rec["CHUNK_WORDS"] = {"value": int(b.chunk_words),
                              "why": f"best answer accuracy + hit@5 ({b.answer_acc}, {b['hit@5']}); ties -> faster build"}
    f = OUT / "B_embedding_model.csv"
    if f.exists():
        d = pd.read_csv(f)
        b = _best(d, ["adaptive_hit@5", "adaptive_mrr"], "build_s")
        full = {"all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
                "bge-small-en-v1.5": "BAAI/bge-small-en-v1.5",
                "all-mpnet-base-v2": "sentence-transformers/all-mpnet-base-v2"}
        rec["EMBED_MODEL"] = {"value": full.get(b.embed_model, b.embed_model),
                              "why": f"best adaptive hit@5/MRR ({b['adaptive_hit@5']}/{b['adaptive_mrr']}); "
                                     f"ties -> faster to embed ({b.build_s}s)"}
    f = OUT / "C_retrieval_depth.csv"
    if f.exists():
        d = pd.read_csv(f)
        d = d[d["k"] >= 3]  # contradiction checks need evidence from several documents
        b = _best(d, ["answer_acc", "hit@k"], "answer_latency_s")
        rec["TOP_K"] = {"value": int(b.k), "why": f"answer accuracy {b.answer_acc} + hit@k {b['hit@k']}; "
                                                  "ties -> lower latency (k >= 3 so conflicts across documents stay visible)"}
    f = OUT / "D_exact_vs_approx.csv"
    if f.exists():
        d = pd.read_csv(f)
        small = d[d["vectors"] < 200_000]
        n = int(small["vectors"].max()) if len(small) else 0
        rec["INDEX_TYPE"] = {"value": "exact" if n < 100_000 else "hnsw",
                             "why": f"{n} vectors: exact search is fast enough and loses no neighbours; "
                                    "HNSW only pays off at larger scale (see 200k test)"}
    f = OUT / "E_llm_size_context.csv"
    if f.exists():
        d = pd.read_csv(f)
        b = _best(d.dropna(subset=["answer_acc"]), ["answer_acc"], "latency_s")
        gen = "extractive" if b.llm.startswith("extractive") else "llm"
        rec["GENERATOR"] = {"value": gen, "why": f"{b.llm} ({b.context_chunks} chunks): accuracy {b.answer_acc} at "
                                                 f"{b.latency_s}s/answer; best accuracy, ties -> fastest"}
        if gen == "llm":
            rec["LLM_MODEL"] = {"value": f"Qwen/{b.llm}", "why": "best LLM in E"}
            rec["LLM_CONTEXT_CHUNKS"] = {"value": int(b.context_chunks), "why": "best context length in E"}
    return rec


def apply_config(rec):
    import re
    p = config.ROOT / "config.py"
    s = p.read_text()
    for k, v in rec.items():
        val = repr(v["value"]) if isinstance(v["value"], str) else str(v["value"])
        s = re.sub(rf"^{k} = .*?(\s*#.*)?$", lambda m: f"{k} = {val}" + (m.group(1) or ""), s, flags=re.M)
    p.write_text(s)
    print("config.py updated:", {k: v["value"] for k, v in rec.items()},
          "\n-> if CHUNK_WORDS or EMBED_MODEL changed, run step2_build_index.py again")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no_llm", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--llm_queries", type=int, default=8)
    a = ap.parse_args()
    qs = dev_queries()
    items = pd.read_csv(config.DATA / "manifest.csv").to_dict("records")

    # A chunk size
    print("A chunk size ...")
    rows = []
    for size in [150, 250, 500]:
        st, secs = build(items, chunk_words=size)
        qa = QA(st)
        acc, _ = answer_accuracy(qa, qs)
        rows.append({"chunk_words": size, "chunks": len(st.chunks), "build_s": secs,
                     **retrieval_quality(qa, qs), "answer_acc": acc})
        print(rows[-1])
    df = pd.DataFrame(rows); df.to_csv(OUT / "A_chunk_size.csv", index=False)
    plot(df, "chunk_words", ["hit@5", "mrr", "answer_acc"], "A_chunk_size", "Chunk size")

    # B embedding model
    print("B embedding model ...")
    models = ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]
    if not a.quick:
        models.append("sentence-transformers/all-mpnet-base-v2")
    rows = []
    for m in models:
        st, secs = build(items, embed_model=m)
        qa = QA(st)
        rows.append({"embed_model": m.split("/")[-1], "dim": st.vectors.shape[1], "build_s": secs,
                     **{f"dense_{k}": v for k, v in retrieval_quality(qa, qs, "dense").items()},
                     **{f"adaptive_{k}": v for k, v in retrieval_quality(qa, qs, "adaptive").items()}})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(OUT / "B_embedding_model.csv", index=False)

    # C retrieval depth (main index)
    print("C retrieval depth ...")
    main_store = DocumentStore.load()
    qa = QA(main_store)
    rows = []
    for k in [1, 3, 5, 10, 20]:
        r = retrieval_quality(qa, qs, k=k)
        acc, lat = answer_accuracy(qa, qs, k=k)
        rows.append({"k": k, "hit@k": r[f"hit@{k}"], "mrr": r["mrr"], "answer_acc": acc,
                     "answer_latency_s": lat})
        print(rows[-1])
    df = pd.DataFrame(rows); df.to_csv(OUT / "C_retrieval_depth.csv", index=False)
    plot(df, "k", ["hit@k", "answer_acc"], "C_retrieval_depth", "Retrieval depth k")

    # D exact vs approximate index
    print("D exact vs HNSW ...")
    rows = []
    exact_res = {}
    for itype in ["exact", "hnsw"]:
        main_store.rebuild_dense(itype)
        qa = QA(main_store)
        lat, overlap = [], []
        for q in qs:
            t = time.time()
            res = qa.retriever.search(q["query"], "dense", k=10)
            lat.append(time.time() - t)
            ids = [h["idx"] for h in res["hits"]]
            if itype == "exact":
                exact_res[q["query"]] = ids
            else:
                overlap.append(len(set(ids) & set(exact_res[q["query"]])) / 10)
        rows.append({"index": itype, "vectors": len(main_store.vectors),
                     "query_ms": round(1000 * np.mean(lat), 2),
                     "recall@10_vs_exact": 1.0 if itype == "exact" else round(float(np.mean(overlap)), 3),
                     **{f"dense_{k}": v for k, v in retrieval_quality(qa, qs, "dense").items()}})
    main_store.rebuild_dense(config.INDEX_TYPE)
    if not a.quick:  # scale test: 200k random unit vectors
        rng = np.random.default_rng(0)
        X = rng.standard_normal((200_000, 384)).astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q = X[rng.choice(len(X), 200)] + 0.05 * rng.standard_normal((200, 384)).astype(np.float32)
        truth = {}
        for itype in ["exact", "hnsw"]:
            idx = DenseIndex(384, itype)
            t = time.time(); idx.add(X); build_s = time.time() - t
            t = time.time()
            res = [idx.search(q, 10) for q in Q]
            ms = (time.time() - t) / len(Q) * 1000
            ids = [[i for i, _ in r] for r in res]
            if itype == "exact":
                truth = ids
                rec = 1.0
            else:
                rec = float(np.mean([len(set(a_) & set(b_)) / 10 for a_, b_ in zip(ids, truth)]))
            rows.append({"index": f"{itype} (200k synthetic)", "vectors": 200_000,
                         "query_ms": round(ms, 2), "recall@10_vs_exact": round(rec, 3),
                         "build_s": round(build_s, 1)})
    pd.DataFrame(rows).to_csv(OUT / "D_exact_vs_approx.csv", index=False)
    print(pd.DataFrame(rows))

    # E LLM size and context length
    if not a.no_llm:
        print("E generation: model size x context length x latency ...")
        n_llm = 5 if a.quick else a.llm_queries
        sub = [q for q in qs if q["type"] == "lookup"][:n_llm]
        qa = QA(main_store)
        rows = []
        for model in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]:
            for n_ctx in [2, 4, 8]:
                config.LLM_CONTEXT_CHUNKS = n_ctx
                try:
                    acc, lat = answer_accuracy(qa, sub, generator="llm", llm_model=model, k=max(5, n_ctx))
                except (RuntimeError, MemoryError, OSError) as e:  # e.g. not enough RAM
                    print(f"  {model} failed: {e}")
                    rows.append({"llm": model.split("/")[-1], "context_chunks": n_ctx,
                                 "answer_acc": None, "latency_s": None, "note": f"failed: {type(e).__name__}"})
                    break
                rows.append({"llm": model.split("/")[-1], "context_chunks": n_ctx,
                             "answer_acc": acc, "latency_s": lat})
                print(rows[-1])
            from src import generate as _g
            _g._llm.clear()  # free memory before the next model
        ext_acc, ext_lat = answer_accuracy(qa, sub)
        rows.append({"llm": "extractive (no LLM)", "context_chunks": config.TOP_K,
                     "answer_acc": ext_acc, "latency_s": ext_lat})
        pd.DataFrame(rows).to_csv(OUT / "E_llm_size_context.csv", index=False)

    # F NLI model size (from step 3)
    rows = []
    for f in config.RESULTS.glob("nli_*.json"):
        r = json.loads(f.read_text())
        rows.append({"model": r["model"], "params_M": r["params_millions"], "accuracy": r["accuracy"],
                     "train_s": r["train_seconds"], "ms_per_pair": r["inference_ms_per_pair"]})
    if rows:
        pd.DataFrame(rows).to_csv(OUT / "F_nli_model_size.csv", index=False)

    rec = recommend()
    (OUT / "recommended_config.json").write_text(json.dumps(rec, indent=2))
    if a.apply:
        apply_config(rec)

    md = ["# Experiments (dev set only)", "", "## Chosen configuration (from measurements)"]
    md += [f"- **{k}** = `{v['value']}`: {v['why']}" for k, v in rec.items()]
    for f in sorted(OUT.glob("*.csv")):
        md += ["", f"## {f.stem}", pd.read_csv(f).to_markdown(index=False)]
    (OUT / "experiments.md").write_text("\n".join(md))
    print("\nWrote results/experiments/ (CSV, PNG, experiments.md)")


if __name__ == "__main__":
    main()
