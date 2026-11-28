"""Flat retrieval (held fixed across granularities) and token-budget selection.

Dense scoring embeds each node's `key`. Keys longer than the encoder window are
split into CHUNK-token pieces and scored by max-sim, so coarse nodes (round,
session) are not penalised by truncation.

Selection variants (all greedy by descending score, budget in tokens of the
context actually handed to the model):
  plain     the selected nodes themselves                             (G1-G5)
  expand    small-to-big: score small nodes, hand over their parent
            round instead (deduplicated)                              (G6)
  pin       reserve a share of the budget for the best-scoring
            constraint nodes, then fill normally                      (N2)
  deps      after a node is selected, also add its prerequisite
            parents (from inferred edges) if they fit                 (N3)
"""
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .data import ENC

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHUNK = 400

_tok = lambda s: re.findall(r"\w+", s.lower())


def load_embedder(name=EMBED_MODEL):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


def encode_queries(model, queries):
    return model.encode([QUERY_PREFIX + q for q in queries], normalize_embeddings=True)


def chunks(text):
    ids = ENC.encode(text)
    if len(ids) <= CHUNK + 50:
        return [text]
    return [ENC.decode(ids[i:i + CHUNK]) for i in range(0, len(ids), CHUNK)]


def embed_units(model, units):
    """-> list of (n_chunks, dim) arrays, one per unit."""
    pieces, owner = [], []
    for i, u in enumerate(units):
        for c in chunks(u.key):
            pieces.append(c)
            owner.append(i)
    E = model.encode(pieces, batch_size=128, normalize_embeddings=True)
    out = [[] for _ in units]
    for i, e in zip(owner, E):
        out[i].append(e)
    return [np.stack(x) for x in out]


def dense_scores(model, units, q_emb, unit_emb=None):
    unit_emb = unit_emb if unit_emb is not None else embed_units(model, units)
    return np.array([float((e @ q_emb).max()) for e in unit_emb])


def bm25_scores(units, query):
    return BM25Okapi([_tok(u.key) or ["_"] for u in units]).get_scores(_tok(query))


# ------------------------------------------------------------------ selection

class Selector:
    """Greedy budgeted selection. Items handed to the model are `Unit`s; `chosen`
    tracks them by identity so a parent round is never added twice."""

    def __init__(self, budget):
        self.budget, self.used, self.out, self.seen = budget, 0, [], set()

    def add(self, unit):
        k = id(unit)
        if k in self.seen:
            return True
        if self.used + unit.tokens > self.budget:
            return False
        self.seen.add(k)
        self.out.append(unit)
        self.used += unit.tokens
        return True


def select(units, scores, budget, mode="plain", parents=None, pin_share=0.25, deps=None):
    """Returns (selected units, tokens used).
    parents: for mode="expand", list mapping unit index -> parent Unit (its round).
    deps:    for mode="deps", dict unit index -> list of prerequisite unit indices."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    sel = Selector(budget)
    if mode == "pin":
        quota = Selector(int(budget * pin_share))
        for i in order:
            if units[i].role == "constraint" and quota.add(units[i]):
                sel.add(units[i])
    for i in order:
        if mode == "expand":
            if not sel.add(parents[i]):
                sel.add(units[i])  # parent does not fit: fall back to the small node
        elif mode == "deps":
            if sel.add(units[i]):
                for j in deps.get(int(i), []):
                    sel.add(units[j])
        else:
            sel.add(units[i])
    return sel.out, sel.used


def round_parents(h, units):
    """For small-to-big: map each unit to a Unit covering its whole round."""
    from .data import ntok
    from .segment import _unit, rounds
    rs, cache, out = rounds(h), {}, []
    for u in units:
        if u.round not in cache:
            p = _unit(h, [(i, 0, len(h.turns[i].text)) for i in rs[u.round]])
            p.tokens, p.key = ntok(p.text), p.text
            cache[u.round] = p
        out.append(cache[u.round])
    return out
