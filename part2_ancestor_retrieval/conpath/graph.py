"""Memory graphs over an episode's units. Every graph is a set of directed edges (u, v) over unit indices.

  mention: u -> v if v's title is mentioned in u's text (no LLM; HippoRAG-lite).
  oracle:  mention edges plus the gold dependency chain (upper bound on edge quality).
  llm:     u -> v if the LLM lists v's title among the entities u mentions (one call per unit).
"""
import json
import random
import re

from .data import Episode


def title_core(title):
    """'Green (Steve Hillage album)' -> 'Green'."""
    return re.sub(r"\s*\(.*?\)\s*", " ", title).strip()


def mention_graph(ep: Episode):
    edges = set()
    for v in ep.units:
        core = title_core(v.title)
        if len(core) < 3:
            continue
        pat = re.compile(r"\b" + re.escape(core) + r"\b")
        for u in ep.units:
            if u.idx != v.idx and pat.search(u.text):
                edges.add((u.idx, v.idx))
    return edges


def oracle_graph(ep: Episode):
    return mention_graph(ep) | set(ep.chain_edges)


ENTITY_PROMPT = """List every named entity (people, places, organisations, works, events) that \
the paragraph below mentions. Return a JSON list of strings and nothing else.

Title: {title}
Paragraph: {text}"""
ENTITY_MAX_TOKENS = 256


def entity_jobs(ep: Episode):
    return [(ENTITY_PROMPT.format(title=u.title, text=u.text), ENTITY_MAX_TOKENS) for u in ep.units]


def parse_entities(out):
    try:
        items = json.loads(out[out.index("["):out.rindex("]") + 1])
    except ValueError:
        return set()
    return {str(e).lower() for e in items if isinstance(e, (str, int, float))}


def llm_graph(ep: Episode, llm):
    mentioned = {u.idx: parse_entities(llm.complete(p, mt, tag="graph"))
                 for u, (p, mt) in zip(ep.units, entity_jobs(ep))}
    edges = set()
    for v in ep.units:
        core = title_core(v.title).lower()
        if len(core) < 3:
            continue
        for u in ep.units:
            if u.idx != v.idx and any(core == e or core in e for e in mentioned[u.idx]):
                edges.add((u.idx, v.idx))
    return edges


def build_graph(ep: Episode, kind, llm=None):
    if kind == "mention":
        return mention_graph(ep)
    if kind == "oracle":
        return oracle_graph(ep)
    if kind == "llm":
        return llm_graph(ep, llm)
    raise ValueError(kind)


def perturb(edges, ep: Episode, drop=0.0, add=0.0, seed=0):
    """E3 edge noise: drop a fraction of edges, add a fraction of random wrong ones."""
    rng = random.Random(f"{seed}-{ep.id}")
    kept = {e for e in sorted(edges) if rng.random() >= drop}
    idx = [u.idx for u in ep.units]
    n_add = round(add * len(edges))
    candidates = [(u, v) for u in idx for v in idx if u != v and (u, v) not in edges]
    return kept | set(rng.sample(candidates, min(n_add, len(candidates))))


def edge_quality(ep: Episode, edges):
    """Share of gold dependency edges the graph contains (either direction), and its size."""
    und = edges | {(v, u) for u, v in edges}
    gold = [e for e in ep.chain_edges if e[0] is not None and e[1] is not None and e[0] != e[1]]
    hit = sum(e in und for e in gold)
    return {"gold_edges": len(gold), "gold_hit": hit, "edges": len(edges), "units": len(ep.units)}
