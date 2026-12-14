"""
DocumentStore = the whole index: documents, chunks, metadata, BM25, dense
vectors, entity graph and extracted claims.

add_documents() is incremental: new documents are checked for (near-)duplicates,
chunked, analysed and appended to every index. Nothing is rebuilt.
"""
import pickle
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import config
from . import dedup
from .bm25 import BM25
from .claims import extract_claims
from .dense import DenseIndex, embed
from .doc_classifier import TfidfClassifier
from .loaders import load_document
from .preprocess import chunk_header, chunk_text
from .textutils import DATE_RE, MONTHS, find_companies

PERIOD_END_RE = re.compile(r"(?:period|quarter|year|months)\s+ended\s+([A-Za-z]+\s+\d{1,2},?\s+\d{4})", re.I)


def guess_meta(text: str, filename: str):
    """Metadata for uploaded documents that come without a manifest row."""
    head = text[:6000]
    comps = Counter(find_companies(head) + find_companies(filename))
    company = comps.most_common(1)[0][0] if comps else "UNKNOWN"
    period_end = None
    m = PERIOD_END_RE.search(head)
    if m:
        dm = DATE_RE.search(m.group(1).lower())
        if dm:
            period_end = f"{dm.group(3)}-{MONTHS[dm.group(1)]:02d}-{int(dm.group(2)):02d}"
    return {"company": company, "period_end": period_end}


class DocumentStore:
    def __init__(self, embed_model=None, chunk_words=None, index_type=None, use_ner=True):
        self.embed_model = embed_model or config.EMBED_MODEL
        self.chunk_words = chunk_words or config.CHUNK_WORDS
        self.index_type = index_type or config.INDEX_TYPE
        self.use_ner = use_ner
        self.docs = {}            # doc_id -> metadata
        self.chunks = []          # list of chunk dicts
        self.claims = []          # list of claim dicts (with chunk index)
        self.graph = defaultdict(set)  # entity (lowercase) -> chunk indices
        self.bm25 = BM25()
        self.vectors = None
        self.dense = None
        self.classifier = TfidfClassifier()
        self.timings = {}

    # ---------------- adding documents ----------------
    def add_documents(self, items, force=False, verbose=True):
        """items: list of dicts with at least 'path' (+ optional metadata)."""
        report, new_chunks = [], []
        t0 = time.time()
        for it in items:
            path = Path(it["path"])
            meta = {k: (None if str(v) == "nan" else v) for k, v in it.items()}
            meta.setdefault("doc_id", path.stem)
            try:
                text = load_document(path if path.is_absolute() else config.ROOT / path)
            except Exception as e:  # noqa: BLE001
                report.append({"doc_id": meta["doc_id"], "status": f"error: {e}"})
                continue
            if len(text.split()) < 30:
                report.append({"doc_id": meta["doc_id"], "status": "skipped: empty"})
                continue
            if not meta.get("company") or not meta.get("period_end"):
                g = guess_meta(text, path.name)
                meta["company"] = meta.get("company") or g["company"]
                meta["period_end"] = meta.get("period_end") or g["period_end"]
            if not meta.get("doc_type"):
                meta["doc_type"] = str(self.classifier.predict([text])[0])
                meta["doc_type_auto"] = True

            # ---- duplicate checks ----
            h = dedup.exact_hash(text)
            dup = next((d for d, m in self.docs.items() if m["sha1"] == h), None)
            if dup and not force:
                report.append({"doc_id": meta["doc_id"], "status": f"exact duplicate of {dup}"})
                continue
            sig = dedup.minhash(text)
            best, best_j = None, 0.0
            for d, m in self.docs.items():
                j = dedup.jaccard_estimate(sig, m["minhash"])
                if j > best_j:
                    best, best_j = d, j
            if best_j >= config.NEAR_DUP_THRESHOLD and not force:
                report.append({"doc_id": meta["doc_id"],
                               "status": f"near-duplicate of {best} (Jaccard~{best_j:.2f})"})
                continue

            meta.update({"sha1": h, "minhash": sig, "n_words": len(text.split()),
                         "most_similar": best, "most_similar_jaccard": round(best_j, 3)})
            self.docs[meta["doc_id"]] = meta
            self._doc_texts_for_classifier(meta["doc_id"], text)
            header = chunk_header(meta)
            for i, c in enumerate(chunk_text(text, self.chunk_words)):
                new_chunks.append({
                    "chunk_id": f"{meta['doc_id']}#{i}", "doc_id": meta["doc_id"],
                    "text": c, "header": header,
                    **{k: meta.get(k) for k in ["company", "doc_type", "period_end",
                                                 "fiscal_year", "fiscal_period", "filing_date",
                                                 "source_url", "format"]},
                })
            report.append({"doc_id": meta["doc_id"], "status": "added",
                           "doc_type": meta["doc_type"], "company": meta["company"],
                           "near_dup_score": round(best_j, 3)})
            if verbose:
                print(f"  + {meta['doc_id']}  ({meta['doc_type']}, {meta['company']})")
        self.timings["load_dedup_s"] = time.time() - t0
        if new_chunks:
            self._index_chunks(new_chunks, verbose)
        return report

    def _doc_texts_for_classifier(self, doc_id, text):
        self.__dict__.setdefault("_heads", {})[doc_id] = " ".join(text.split()[:4000])

    def retrain_classifier(self):
        heads = self.__dict__.get("_heads", {})
        ids = [d for d in heads if not self.docs[d].get("doc_type_auto")]
        self.classifier.fit([heads[d] for d in ids], [self.docs[d]["doc_type"] for d in ids])

    def _index_chunks(self, new_chunks, verbose):
        start = len(self.chunks)
        texts = [c["header"] + "\n" + c["text"] for c in new_chunks]

        t = time.time()
        self.bm25.add(texts)
        self.timings["bm25_s"] = time.time() - t

        t = time.time()
        vecs = embed(texts, self.embed_model, show=verbose)
        if self.dense is None:
            self.dense = DenseIndex(vecs.shape[1], self.index_type)
            self.vectors = np.zeros((0, vecs.shape[1]), dtype=np.float32)
        self.dense.add(vecs)
        self.vectors = np.vstack([self.vectors, vecs])
        self.timings["embed_s"] = time.time() - t

        t = time.time()
        if self.use_ner:
            from .ner_relations import extract
            ner = extract([c["text"] for c in new_chunks], [c["company"] for c in new_chunks])
        else:
            ner = [([], [])] * len(new_chunks)
        for k, (c, (ents, rels)) in enumerate(zip(new_chunks, ner)):
            idx = start + k
            c["idx"] = idx
            c["entities"], c["relations"] = ents, rels
            for e, _label in ents:
                self.graph[e.lower()].add(idx)
            for a, _r, b in rels:
                self.graph[str(a).lower()].add(idx)
                self.graph[str(b).lower()].add(idx)
            if c.get("company"):
                self.graph[c["company"].lower()].add(idx)
            for cl in extract_claims(c):
                cl["idx"] = idx
                self.claims.append(cl)
        self.timings["ner_claims_s"] = time.time() - t
        self.chunks.extend(new_chunks)

    # ---------------- persistence ----------------
    def save(self, path=None):
        path = Path(path or config.INDEX_DIR / "store.pkl")
        dense, self.dense = self.dense, None
        with open(path, "wb") as f:
            pickle.dump(self, f)
        self.dense = dense

    @staticmethod
    def load(path=None, index_type=None):
        path = Path(path or config.INDEX_DIR / "store.pkl")
        with open(path, "rb") as f:
            st = pickle.load(f)
        st.index_type = index_type or st.index_type
        st.rebuild_dense(st.index_type)
        return st

    def rebuild_dense(self, index_type):
        self.dense = DenseIndex(self.vectors.shape[1], index_type)
        self.dense.add(self.vectors)
        self.index_type = index_type
