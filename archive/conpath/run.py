"""Shared evaluation loop: method x budget x graph -> per-episode metrics -> grouped means."""
import json
from collections import defaultdict

import numpy as np

from . import metrics
from .data import ROOT
from .graph import build_graph, perturb
from .llm import answer
from .retrieve import bm25_scores, ppr, select, spread_activation


class Context:
    """Per-run caches (dense sims, graphs) so a grid does not recompute them."""

    def __init__(self, episodes, embedder, llm=None):
        self.episodes = episodes
        self.embed = embedder
        self.llm = llm
        self.graphs = {}
        embedder.fit(episodes)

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
    if kind == "conpath":
        return spread_activation(ctx.embed(ep), edges, **m.get("params", {}))
    if kind == "ppr":
        return ppr(ctx.embed(ep), edges, **m.get("params", {}))
    raise ValueError(kind)


def evaluate(ctx, method, budget, qa=False):
    rows = []
    for ep in ctx.episodes:
        if method["kind"] == "full":
            chosen, used = list(range(len(ep.units))), sum(u.tokens for u in ep.units)
        else:
            chosen, used = select(ep, scores(ctx, ep, method), budget)
        row = {"n_hops": ep.n_hops, "context_tokens": used, **metrics.evidence(ep, chosen)}
        if qa:
            row.update(metrics.qa(answer(ctx.llm, ep, chosen), ep))
        rows.append(row)
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[f"{r['n_hops']}hop"].append(r)
    keys = [k for k in rows[0] if k != "n_hops"]
    return {g: {k: round(float(np.mean([r[k] for r in rs])), 3) for k in keys} | {"n": len(rs)}
            for g, rs in groups.items()}


def run_grid(ctx, grid, out_name, qa=False):
    """grid: list of (label, method, budget). Writes results/<out_name>.json and prints a table."""
    results = []
    for label, method, budget in grid:
        summary = aggregate(evaluate(ctx, method, budget, qa))
        results.append({"label": label, "budget": budget, "method": method, "summary": summary})
        a = summary["all"]
        cols = "  ".join(f"{h}:{summary[h]['evidence_recall']:.2f}" for h in ("2hop", "3hop", "4hop") if h in summary)
        extra = f"  EM {a['em']:.3f} F1 {a['f1']:.3f}" if qa else ""
        print(f"{label:<34} B={budget:<5} recall {a['evidence_recall']:.3f}  chain {a['full_chain']:.3f}"
              f"  tok {a['context_tokens']:>6.0f}  [{cols}]{extra}", flush=True)
    out = ROOT / "results" / f"{out_name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    return results
