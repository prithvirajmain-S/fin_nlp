"""
Duplicate and near-duplicate detection (implemented from scratch).

1. Exact duplicates: SHA-1 hash of the normalised text.
2. Near duplicates: MinHash over word 5-shingles.
   Jaccard(A, B) = |A n B| / |A u B|.
   For a random hash function h, P[min h(A) = min h(B)] = Jaccard(A, B),
   so with 128 hash functions the share of equal minimums estimates Jaccard.
"""
import hashlib
import re
import zlib

import numpy as np

import config

_PRIME = np.uint64((1 << 31) - 1)   # small prime: a*x stays below 2^64
_rng = np.random.default_rng(42)
_A = _rng.integers(1, (1 << 31) - 1, size=config.MINHASH_PERM).astype(np.uint64)
_B = _rng.integers(0, (1 << 31) - 1, size=config.MINHASH_PERM).astype(np.uint64)


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def exact_hash(text: str) -> str:
    return hashlib.sha1(normalise(text).encode()).hexdigest()


def shingles(text: str, k: int = 5):
    w = normalise(text).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def minhash(text: str) -> np.ndarray:
    """Signature = for each of 128 hash functions h_i(x) = (a_i*x + b_i) mod p,
    the minimum over all shingles of the document."""
    x = np.array([zlib.crc32(s.encode()) for s in shingles(text)], dtype=np.uint64) % _PRIME
    sig = np.full(config.MINHASH_PERM, np.iinfo(np.uint64).max, dtype=np.uint64)
    for start in range(0, len(x), 20000):
        block = x[start:start + 20000]
        h = (_A[:, None] * block[None, :] + _B[:, None]) % _PRIME
        sig = np.minimum(sig, h.min(axis=1))
    return sig


def jaccard_estimate(sig1, sig2) -> float:
    return float(np.mean(np.asarray(sig1) == np.asarray(sig2)))


def true_jaccard(t1: str, t2: str) -> float:
    a, b = shingles(t1), shingles(t2)
    return len(a & b) / max(1, len(a | b))
