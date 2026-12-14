"""
Semantic (dense) retrieval: sentence-transformer embeddings + vector index.

* Embeddings are L2-normalised, so inner product = cosine similarity.
* "exact"  : FAISS IndexFlatIP, compares the query with every chunk (exact).
* "hnsw"   : FAISS IndexHNSWFlat, a graph-based approximate nearest-neighbour
             index: faster on large collections, may miss some neighbours.
Both support adding vectors without rebuilding (incremental).
If FAISS is not installed, a NumPy exact search is used.
"""
import numpy as np

import config

_models = {}


def get_encoder(name=None):
    name = name or config.EMBED_MODEL
    if name not in _models:
        from sentence_transformers import SentenceTransformer
        _models[name] = SentenceTransformer(name, device="cpu")
    return _models[name]


def embed(texts, model_name=None, batch_size=64, show=False):
    enc = get_encoder(model_name)
    return enc.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                      show_progress_bar=show, convert_to_numpy=True).astype(np.float32)


class DenseIndex:
    def __init__(self, dim, index_type=None):
        self.index_type = index_type or config.INDEX_TYPE
        self.dim = dim
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.faiss = None
        try:
            import faiss
            if self.index_type == "hnsw":
                self.faiss = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
                self.faiss.hnsw.efSearch = 64
            else:
                self.faiss = faiss.IndexFlatIP(dim)
        except ImportError:
            self.index_type = "numpy-exact"

    def add(self, vecs):
        vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        self.vectors = np.vstack([self.vectors, vecs])
        if self.faiss is not None:
            self.faiss.add(vecs)

    def search(self, qvec, k=10, allowed=None):
        qvec = np.ascontiguousarray(qvec.reshape(1, -1), dtype=np.float32)
        if allowed is not None:
            # filtered search: exact scoring over the allowed subset
            idx = np.fromiter(allowed, dtype=np.int64)
            if len(idx) == 0:
                return []
            s = self.vectors[idx] @ qvec[0]
            order = np.argsort(-s)[:k]
            return [(int(idx[i]), float(s[i])) for i in order]
        if self.faiss is not None:
            D, I = self.faiss.search(qvec, k)
            return [(int(i), float(d)) for i, d in zip(I[0], D[0]) if i >= 0]
        s = self.vectors @ qvec[0]
        order = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in order]
