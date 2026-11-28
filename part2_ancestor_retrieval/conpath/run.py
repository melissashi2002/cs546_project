"""Shared evaluation loop: method x budget x graph -> per-episode metrics -> grouped means.

A method is a dict: {"kind": "full" | "bm25" | "dense" | "traverse" | "full_ancestry" | "ppr" | "conpath",
"graph": "mention" | "oracle" | "llm", "params": {...}, "drop"/"add": edge noise}.
"""
import json
from collections import defaultdict

import numpy as np

from . import metrics
from .data import RESULTS
from .graph import build_graph, edge_quality, entity_jobs, perturb
from .llm import answer_job
from .retrieve import bm25_scores, ppr, reachable, select, spread_activation, traverse


class Context:
    """Per-run caches (dense sims, graphs) so a grid does not recompute them."""

    def __init__(self, episodes, embedder, llm=None):
        self.episodes = episodes
        self.embed = embedder
        self.llm = llm
        self.graphs = {}
        embedder.fit(episodes)

    def prefetch_llm_graphs(self):
        """Send every entity-extraction call in parallel before building LLM graphs."""
        self.llm.prefetch([j for ep in self.episodes for j in entity_jobs(ep)])

    def graph(self, ep, kind, drop=0.0, add=0.0):
        key = (ep.id, kind)
        if key not in self.graphs:
            self.graphs[key] = build_graph(ep, kind, self.llm)
        g = self.graphs[key]
        return perturb(g, ep, drop, add) if drop or add else g


def scores(ctx, ep, m):
    kind = m["kind"]
    if kind == "bm25":
        return bm25_scores(ep)
    if kind == "dense":
        return ctx.embed(ep)
    edges = ctx.graph(ep, m["graph"], m.get("drop", 0.0), m.get("add", 0.0))
    p = m.get("params", {})
    if kind == "traverse":
        return traverse(ctx.embed(ep), edges, **p)
    if kind == "conpath":
        return spread_activation(ctx.embed(ep), edges, **p)
    if kind == "ppr":
        return ppr(ctx.embed(ep), edges, **p)
    raise ValueError(kind)


def choose(ctx, ep, method, budget):
    if method["kind"] == "full":                       # whole history, no budget
        return list(range(len(ep.units)))
    if method["kind"] == "full_ancestry":              # seeds + everything reachable, no budget
        edges = ctx.graph(ep, method["graph"])
        return sorted(reachable(ctx.embed(ep), edges, depth=None, **method.get("params", {})))
    return select(ep, scores(ctx, ep, method), budget)[0]


def evaluate(ctx, method, budget, qa=False):
    chosen = [choose(ctx, ep, method, budget) for ep in ctx.episodes]
    rows = [{"n_hops": ep.n_hops, "context_tokens": sum(ep.units[i].tokens for i in c), **metrics.evidence(ep, c)}
            for ep, c in zip(ctx.episodes, chosen)]
    if qa:
        jobs = [answer_job(ep, c) for ep, c in zip(ctx.episodes, chosen)]
        ctx.llm.prefetch(jobs)
        for row, ep, (p, mt) in zip(rows, ctx.episodes, jobs):
            row.update(metrics.qa(ctx.llm.complete(p, mt, tag="qa").strip(), ep))
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[f"{r['n_hops']}hop"].append(r)
    keys = [k for k in rows[0] if k != "n_hops"]
    return {g: {k: round(float(np.mean([r[k] for r in rs])), 3) for k in keys} | {"n": len(rs)}
            for g, rs in groups.items()}


def graph_report(ctx, kinds):
    """Edge quality of each graph: share of gold dependency edges it contains, edges per unit."""
    out = {}
    for kind in kinds:
        qs = [edge_quality(ep, ctx.graph(ep, kind)) for ep in ctx.episodes]
        gold = sum(q["gold_edges"] for q in qs)
        out[kind] = {"gold_edge_recall": round(sum(q["gold_hit"] for q in qs) / max(gold, 1), 3),
                     "edges_per_unit": round(sum(q["edges"] for q in qs) / sum(q["units"] for q in qs), 3),
                     "gold_edges": gold}
        log(f"graph {kind:<8} gold-edge recall {out[kind]['gold_edge_recall']:.3f}  "
            f"edges/unit {out[kind]['edges_per_unit']:.2f}  (gold edges {gold})")
    return out


LOG = []


def log(line=""):
    print(line, flush=True)
    LOG.append(line)


def run_grid(ctx, grid, out_name, qa=False, qa_budgets=None, extra=None):
    """grid: list of (label, method, budget). QA runs only for budgets in `qa_budgets` (None = all).
    Writes results/<out_name>.json and prints a table."""
    results = []
    for label, method, budget in grid:
        do_qa = qa and (qa_budgets is None or budget in qa_budgets or method["kind"] in ("full", "full_ancestry"))
        summary = aggregate(evaluate(ctx, method, budget, do_qa))
        results.append({"label": label, "budget": budget, "method": method, "summary": summary})
        a = summary["all"]
        cols = "  ".join(f"{h}:{summary[h]['evidence_recall']:.2f}" for h in ("2hop", "3hop", "4hop") if h in summary)
        qa_txt = f"  EM {a['em']:.3f} F1 {a['f1']:.3f}" if do_qa else ""
        b = "-" if method["kind"] in ("full", "full_ancestry") else budget
        log(f"{label:<34} B={b:<5} recall {a['evidence_recall']:.3f}  chain {a['full_chain']:.3f}"
            f"  tok {a['context_tokens']:>6.0f}  [{cols}]{qa_txt}")
    out = {"results": results} | (extra or {})
    if ctx.llm is not None:
        out["llm"] = {"model": ctx.llm.model, "usage": ctx.llm.usage}
    path = RESULTS / f"{out_name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    path.with_suffix(".log").write_text("\n".join(LOG) + "\n")
    return results
