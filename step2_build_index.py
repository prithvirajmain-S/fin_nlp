"""
STEP 2 - Build the index from data/manifest.csv.

Does: load 3 formats -> duplicate check -> chunk -> BM25 + embeddings ->
NER + relations + financial claims -> entity graph -> save index/store.pkl.
Also trains + evaluates the document classifier and the intent classifier,
and demonstrates incremental adding (last 2 documents are added afterwards).

Run:  python step2_build_index.py
"""
import json
import time

import pandas as pd

import config
from src.doc_classifier import leave_one_out_accuracy
from src.router import train_intent_classifier
from src.store import DocumentStore


def main():
    manifest = pd.read_csv(config.DATA / "manifest.csv")
    items = manifest.to_dict("records")
    store = DocumentStore()

    print(f"Building index from {len(items)} documents ...")
    t = time.time()
    first = store.add_documents(items[:-2])
    t_first = time.time() - t

    print("\nIncremental add of the last 2 documents (no rebuild):")
    t = time.time()
    second = store.add_documents(items[-2:])
    t_incr = time.time() - t

    store.retrain_classifier()
    heads = store.__dict__.get("_heads", {})
    ids = list(heads)
    cls_eval = leave_one_out_accuracy([heads[d] for d in ids], [store.docs[d]["doc_type"] for d in ids])

    print("\nTraining intent classifier (MiniLM embeddings + logistic regression) ...")
    train_intent_classifier()

    store.save()
    entities = sum(len(c.get("entities", [])) for c in store.chunks)
    relations = sum(len(c.get("relations", [])) for c in store.chunks)
    stats = {
        "documents": len(store.docs), "chunks": len(store.chunks), "claims": len(store.claims),
        "entities": entities, "relations": relations, "graph_nodes": len(store.graph),
        "formats": manifest["format"].value_counts().to_dict(),
        "doc_types": manifest["doc_type"].value_counts().to_dict(),
        "build_seconds": round(t_first, 1), "incremental_2_docs_seconds": round(t_incr, 1),
        "add_report": first + second, "doc_classifier": cls_eval,
        "near_duplicate_scores": {d: m["most_similar_jaccard"] for d, m in store.docs.items()},
        "timings_last_batch": store.timings,
    }
    (config.RESULTS / "index_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps({k: v for k, v in stats.items()
                      if k not in ("add_report", "near_duplicate_scores")}, indent=2, default=str))
    print("\nSaved index/store.pkl and results/index_stats.json")


if __name__ == "__main__":
    main()
