"""N3: prerequisite edges between memory nodes, inferred separately from topical similarity.

Incremental construction, as the memory would grow: when node j arrives, its
candidate parents are the K earlier nodes most similar to it (similarity is used
only to shortlist), and the LLM decides which candidates are genuine
prerequisites. Parents always precede children in time, so the graph is acyclic
by construction; `check_dag` verifies it (needed once graphs are merged, e.g.
multi-agent exchange).

Baseline `similarity_edges`: link each node to its most similar earlier node(s),
i.e. topical similarity alone.

Gold (MuSiQue-mix): hop j depends on hop i when its sub-question uses "#i"; the
hop-i paragraph introduces the bridge entity hop j is about. This is a proxy for
interaction-level prerequisites (decision -> action that uses it).
"""
import json
import re

import numpy as np

EDGE_PROMPT = """You are building the dependency graph of an AI assistant's memory.

A record DEPENDS ON an earlier record if the earlier record introduces or establishes something the current record is about or builds on: an entity, value, decision, or constraint that the current record uses. Two records that are merely about a similar topic do NOT depend on each other.

Earlier records:
{candidates}

Current record:
{current}

Which earlier records does the current record depend on? Return only a JSON list of record numbers, e.g. [2] or []."""

MAX_CHARS = 700
K = 6


def chrono(units):
    return sorted(range(len(units)), key=lambda i: min(units[i].spans))


def unit_vectors(unit_emb):
    v = np.stack([e.mean(0) for e in unit_emb])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def shortlist(units, vecs, k=K):
    """-> {j: [candidate earlier node indices, most similar first]}"""
    order = chrono(units)
    out = {}
    for p, j in enumerate(order[1:], 1):
        earlier = np.array(order[:p])
        sims = vecs[earlier] @ vecs[j]
        out[j] = [int(earlier[x]) for x in np.argsort(-sims)[:k]]
    return out


def _clip(t):
    t = " ".join(t.split())
    return t if len(t) <= MAX_CHARS else t[:MAX_CHARS] + " ..."


def edge_prompt(units, j, cands):
    cands = sorted(cands, key=lambda i: min(units[i].spans))  # chronological, not by similarity
    lines = "\n".join(f"[{n}] {_clip(units[i].text)}" for n, i in enumerate(cands, 1))
    return EDGE_PROMPT.format(candidates=lines, current=_clip(units[j].text)), cands


def parse_ids(out, n):
    m = re.search(r"\[[^\]]*\]", out)
    if not m:
        return []
    try:
        xs = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return sorted({int(x) - 1 for x in xs if isinstance(x, (int, float)) and 1 <= int(x) <= n})


def llm_edges(units, vecs, llm, k=K):
    """-> list of (parent, child) node indices."""
    sl = shortlist(units, vecs, k)
    jobs = {j: edge_prompt(units, j, c) for j, c in sl.items()}
    llm.prefetch([(p, 24) for p, _ in jobs.values()])
    edges = []
    for j, (prompt, cands) in jobs.items():
        for x in parse_ids(llm.complete(prompt, max_tokens=24, tag="edges"), len(cands)):
            edges.append((cands[x], j))
    check_dag(edges, len(units))
    return edges, sl


def similarity_edges(units, vecs, top=1, k=K):
    sl = shortlist(units, vecs, k)
    return [(i, j) for j, c in sl.items() for i in c[:top]], sl


def check_dag(edges, n):
    """Kahn's algorithm; raises if the edge set has a cycle."""
    indeg, kids = [0] * n, [[] for _ in range(n)]
    for a, b in edges:
        kids[a].append(b)
        indeg[b] += 1
    stack, seen = [i for i in range(n) if indeg[i] == 0], 0
    while stack:
        a = stack.pop()
        seen += 1
        for b in kids[a]:
            indeg[b] -= 1
            if indeg[b] == 0:
                stack.append(b)
    if seen != n:
        raise ValueError("dependency graph has a cycle")


def parents_of(edges):
    out = {}
    for a, b in edges:
        out.setdefault(b, []).append(a)
    return out


# ------------------------------------------------------------------ evaluation vs gold

def _nodes_over(units, block, frac=0.3):
    t, s, e = block
    out = set()
    for i, u in enumerate(units):
        ov = sum(max(0, min(e, ue) - max(s, us)) for ut, us, ue in u.spans if ut == t)
        if ov >= frac * (e - s) or (ov and ov >= frac * sum(ue - us for _, us, ue in u.spans)):
            out.add(i)
    return out


def edge_quality(h, units, edges, sl):
    """recall: gold edges recovered (some predicted edge from a node holding the
    prerequisite paragraph to a node holding the dependent paragraph).
    shortlist_recall: the prerequisite node was among the candidates at all.
    precision: of predicted parents of dependent nodes, the share holding the
    prerequisite paragraph."""
    E = set(edges)
    par = parents_of(edges)
    rec, srec, prec_num, prec_den = [], [], 0, 0
    for pre, dep in h.gold_edges:
        A, B = _nodes_over(units, pre), _nodes_over(units, dep)
        if not A or not B or A & B:      # same node holds both: no edge needed
            continue
        rec.append(any((a, b) in E for a in A for b in B))
        srec.append(any(a in sl.get(b, []) for a in A for b in B))
        for b in B:
            ps = par.get(b, [])
            prec_den += len(ps)
            prec_num += sum(p in A for p in ps)
    return {"n_gold": len(rec), "recall": rec, "shortlist_recall": srec,
            "prec_num": prec_num, "prec_den": prec_den}
