"""
BM25 implemented from scratch (no library), with incremental adding.

Score(q, d) = sum over query terms t of
      IDF(t) * tf(t,d) * (k1 + 1) / ( tf(t,d) + k1 * (1 - b + b * |d| / avgdl) )
IDF(t) = ln( (N - df(t) + 0.5) / (df(t) + 0.5) + 1 )

* tf(t,d): how often term t occurs in chunk d
* df(t)  : in how many chunks t occurs; rare terms get a high IDF
* k1     : term-frequency saturation (the 10th mention adds less than the 2nd)
* b      : length normalisation (long chunks are not favoured just for being long)
Statistics (N, df, avgdl) are computed at query time, so new chunks can be
added without rebuilding the index.
"""
import math
from collections import Counter, defaultdict

import numpy as np

import config
from .textutils import tokenize


class BM25:
    def __init__(self, k1=None, b=None):
        self.k1 = config.BM25_K1 if k1 is None else k1
        self.b = config.BM25_B if b is None else b
        self.postings = defaultdict(dict)  # term -> {chunk_idx: tf}
        self.doc_len = []

    def add(self, texts):
        for text in texts:
            idx = len(self.doc_len)
            tf = Counter(tokenize(text))
            for term, c in tf.items():
                self.postings[term][idx] = c
            self.doc_len.append(sum(tf.values()))

    def idf(self, term):
        n, df = len(self.doc_len), len(self.postings.get(term, {}))
        return math.log((n - df + 0.5) / (df + 0.5) + 1)

    def scores(self, query: str) -> np.ndarray:
        n = len(self.doc_len)
        scores = np.zeros(n, dtype=np.float32)
        if n == 0:
            return scores
        dl = np.asarray(self.doc_len, dtype=np.float32)
        avgdl = dl.mean()
        for term in set(tokenize(query)):
            post = self.postings.get(term)
            if not post:
                continue
            idx = np.fromiter(post.keys(), dtype=np.int64)
            tf = np.fromiter(post.values(), dtype=np.float32)
            denom = tf + self.k1 * (1 - self.b + self.b * dl[idx] / avgdl)
            scores[idx] += self.idf(term) * tf * (self.k1 + 1) / denom
        return scores

    def search(self, query, k=10, allowed=None):
        s = self.scores(query)
        if allowed is not None:
            mask = np.full(len(s), -np.inf, dtype=np.float32)
            mask[list(allowed)] = 0
            s = s + mask
        order = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in order if s[i] > 0]
