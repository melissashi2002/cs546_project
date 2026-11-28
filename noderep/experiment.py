"""Shared runner: node construction x selection method x budget -> coverage (+ QA).

Method names:
  <segmenter>            plain selection over that segmentation (G1-G5, texttile, oracle)
  <segmenter>>round      small-to-big: score small nodes, hand over their round (G6)
  <segmenter>+pin        reserve 25% of the budget for constraint-role nodes (N2)
"""
from collections import defaultdict

import numpy as np

from .data import ntok
from .metrics import coverage
from .retrieve import bm25_scores, dense_scores, embed_units, encode_queries, round_parents, select
from .segment import LLM_SEGMENTERS, Ctx, llm_jobs, segment


def parse_method(m):
    seg, mode = m, "plain"
    if m.endswith(">round"):
        seg, mode = m[:-6], "expand"
    elif m.endswith("+pin"):
        seg, mode = m[:-4], "pin"
    return seg, mode


class NodeCache:
    """Segment + embed once per (turn list, segmenter); MuSiQue-mix questions in the
    same group share one history."""

    def __init__(self, ctx: Ctx):
        self.ctx, self.store = ctx, {}
        self.cost = defaultdict(lambda: {"histories": 0, "nodes": 0, "history_tokens": 0,
                                         "llm_calls": 0, "llm_tokens": 0})

    def _seg_usage(self):
        u = (self.ctx.llm.usage.get("segment") if self.ctx.llm is not None else None) or {}
        return u.get("calls", 0), u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)

    def get(self, h, seg):
        key = (id(h.turns), seg)
        if key not in self.store:
            c0, t0 = self._seg_usage()
            units = segment(h, seg, self.ctx)
            c1, t1 = self._seg_usage()
            c = self.cost[seg]
            c["histories"] += 1
            c["nodes"] += len(units)
            c["history_tokens"] += sum(ntok(t.text) for t in h.turns)
            c["llm_calls"] += c1 - c0
            c["llm_tokens"] += t1 - t0
            self.store[key] = (units, embed_units(self.ctx.embedder, units) if units else [],
                               round_parents(h, units))
        return self.store[key]

    def seg_cost(self, seg):
        c = dict(self.cost[seg])
        n = max(c["histories"], 1)
        c["nodes_per_history"] = c["nodes"] / n
        c["llm_tokens_per_1k_history"] = 1000 * c["llm_tokens"] / max(c["history_tokens"], 1)
        return c


def prefetch_segmentation(histories, ctx: Ctx, methods):
    if ctx.llm is None or not any(parse_method(m)[0] in LLM_SEGMENTERS for m in methods):
        return
    seen, jobs = set(), []
    for h in histories:
        if id(h.turns) not in seen:
            seen.add(id(h.turns))
            jobs += llm_jobs(h)
    ctx.llm.prefetch(jobs)


def run(name, histories, methods, budgets, ctx: Ctx, retrievers=("dense", "bm25"), qa_llm=None,
        qa_budgets=None, log=print):
    """Returns {"summary": {method|retriever|budget: means}, "by_type": ..., "cost": ...}."""
    prefetch_segmentation(histories, ctx, methods)
    q_emb = encode_queries(ctx.embedder, [h.query for h in histories])
    cache = NodeCache(ctx)
    rows = defaultdict(list)
    cost, pending = {}, []
    qa_budgets = qa_budgets or budgets
    for m in methods:
        seg, mode = parse_method(m)
        for h, qe in zip(histories, q_emb):
            units, emb, parents = cache.get(h, seg)
            if not units:
                continue
            scores = {"dense": dense_scores(ctx.embedder, units, qe, emb)}
            if "bm25" in retrievers:
                scores["bm25"] = bm25_scores(units, h.query)
            for r, s in scores.items():
                for b in budgets:
                    sel, used = select(units, s, b, mode=mode, parents=parents)
                    row = coverage(h, sel) | {"tokens": used, "type": h.meta.get("type", "")}
                    if qa_llm is not None and r == "dense" and b in qa_budgets:
                        pending.append((row, h, sel))
                    rows[(m, r, b)].append(row)
        cost[m] = cache.seg_cost(seg)
        if pending:
            from .qa import score_many
            for (row, _, _), sc in zip(pending, score_many(qa_llm, [(h, sel) for _, h, sel in pending])):
                row |= {k: v for k, v in sc.items() if k != "pred"}
            pending.clear()
        log(f"  {name}: {m} done (nodes/history {cost[m]['nodes_per_history']:.0f})")

    summary, by_type = {}, defaultdict(dict)
    for (m, r, b), rs in rows.items():
        keys = [k for k in rs[0] if k != "type"]
        summary[f"{m}|{r}|{b}"] = {k: round(float(np.mean([x[k] for x in rs])), 3) for k in keys} | {"n": len(rs)}
        for t in sorted({x["type"] for x in rs if x["type"]}):
            sub = [x for x in rs if x["type"] == t]
            by_type[t][f"{m}|{r}|{b}"] = {k: round(float(np.mean([x[k] for x in sub])), 3) for k in keys} | {"n": len(sub)}
    return {"summary": summary, "by_type": dict(by_type), "cost": cost}


def table(title, res, methods, budgets, retriever, metrics=("evidence_recall", "precision"), log=print):
    s = res["summary"]
    log(f"\n== {title} [{retriever}]  " + " / ".join(metrics))
    log(f"{'method':<16}{'nodes':>7}" + "".join(f"{'B=' + str(b):>{8 * len(metrics) + 2}}" for b in budgets))
    for m in methods:
        cells = [s.get(f"{m}|{retriever}|{b}") for b in budgets]
        if cells[0] is None:
            continue
        nodes = res["cost"].get(m, {}).get("nodes_per_history", 0)
        log(f"{m:<16}{nodes:>7.0f}" + "".join(
            "  " + " / ".join(f"{c.get(k, float('nan')):5.2f}" for k in metrics).rjust(8 * len(metrics)) for c in cells))
