"""Context selection strategies. Each scores every unit; `select` fills a token budget by score."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    """Dense similarities, computed once per episode and reused across the whole grid."""

    def __init__(self, name="BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)
        self.sims = {}

    def fit(self, episodes):
        texts = [f"{u.title}. {u.text}" for ep in episodes for u in ep.units]
        d = self.model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        q = self.model.encode([QUERY_PREFIX + ep.query for ep in episodes], batch_size=128,
                              normalize_embeddings=True, show_progress_bar=False)
        pos = 0
        for ep, qe in zip(episodes, q):
            n = len(ep.units)
            self.sims[ep.id] = d[pos:pos + n] @ qe
            pos += n

    def __call__(self, ep):
        return self.sims[ep.id]


def bm25_scores(ep):
    tok = lambda s: re.findall(r"\w+", s.lower())
    return BM25Okapi([tok(f"{u.title} {u.text}") for u in ep.units]).get_scores(tok(ep.query))


def minmax(x):
    x = np.asarray(x, dtype=float)
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else np.zeros_like(x)


def adjacency(edges, n, undirected=True):
    A = np.zeros((n, n))
    for u, v in edges:
        A[u, v] = 1
        if undirected:
            A[v, u] = 1
    return A


def spread_activation(sim, edges, seeds=3, depth=2, decay=0.7, alpha=0.5, undirected=True):
    """ConPath: activate the top-`seeds` units by similarity, propagate along edges for
    `depth` hops with multiplicative `decay`, then mix activation with similarity."""
    s = minmax(sim)
    A = adjacency(edges, len(s), undirected)
    act = np.zeros_like(s)
    top = np.argsort(-s)[:seeds]
    act[top] = s[top]
    for _ in range(depth):
        act = np.maximum(act, decay * (A * act[:, None]).max(axis=0))
    return alpha * s + (1 - alpha) * act


def ppr(sim, edges, seeds=3, damping=0.5, undirected=True, iters=50):
    """HippoRAG-style personalized PageRank seeded by the top-`seeds` similarities."""
    s = minmax(sim)
    A = adjacency(edges, len(s), undirected)
    out = A.sum(axis=1, keepdims=True)
    P = np.divide(A, out, out=np.zeros_like(A), where=out > 0)
    p = np.zeros_like(s)
    top = np.argsort(-s)[:seeds]
    p[top] = s[top] + 1e-9
    p /= p.sum()
    r = p.copy()
    for _ in range(iters):
        r = (1 - damping) * p + damping * (r @ P)
    return r + 1e-6 * s  # break ties (isolated nodes) by similarity


def select(ep, scores, budget):
    """Greedy fill: take units in score order, skipping any that would overflow the budget."""
    chosen, used = [], 0
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        t = ep.units[i].tokens
        if used + t <= budget:
            chosen.append(int(i))
            used += t
    return chosen, used
