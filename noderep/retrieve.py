"""Flat retrieval (held fixed across granularities) and token-budget selection."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_tok = lambda s: re.findall(r"\w+", s.lower())


def load_embedder(name=EMBED_MODEL):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


def encode_queries(model, queries):
    return model.encode([QUERY_PREFIX + q for q in queries], normalize_embeddings=True)


def dense_scores(model, units, q_emb):
    u_emb = model.encode([u.text for u in units], batch_size=128, normalize_embeddings=True)
    return u_emb @ q_emb


def bm25_scores(units, query):
    return BM25Okapi([_tok(u.text) or ["_"] for u in units]).get_scores(_tok(query))


def select(units, scores, budget):
    """Greedy fill by descending score; units that don't fit are skipped."""
    chosen, used = [], 0
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        if used + units[i].tokens <= budget:
            chosen.append(int(i))
            used += units[i].tokens
    return chosen, used
