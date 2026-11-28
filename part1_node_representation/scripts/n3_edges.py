"""N3: prerequisite edges x node granularity (MuSiQue-mix, gold = decomposition bridges).

For each node construction (round = G1, llm = G4, oracle = upper bound):
  edge quality   LLM edges vs similarity-only edges: recall of gold prerequisite
                 links, precision among parents of dependent nodes, and how often
                 the true parent was in the K-candidate shortlist at all
  downstream     dense retrieval, then add each selected node's parents ("deps"),
                 vs plain dense: all-hop coverage at matched budgets

  .venv/bin/python scripts/n3_edges.py --m 2 --groups 8 --nodes round,oracle,llm
"""
import argparse
import json
from collections import defaultdict

import numpy as np
import _path  # noqa: F401

from noderep.data import RESULTS, load_musique_mix
from noderep.edges import edge_quality, llm_edges, parents_of, similarity_edges, unit_vectors
from noderep.experiment import NodeCache, prefetch_segmentation
from noderep.llm import LLM
from noderep.metrics import coverage
from noderep.retrieve import dense_scores, encode_queries, load_embedder, select
from noderep.segment import Ctx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--groups", type=int, default=8)
    ap.add_argument("--nodes", default="round,oracle,llm")
    ap.add_argument("--tag", default="", help="suffix for the result files, e.g. full -> n3_edges_m2_full")
    ap.add_argument("--budgets", type=int, nargs="+", default=[256, 512, 1024])
    args = ap.parse_args()

    llm = LLM()
    ctx = Ctx(embedder=load_embedder(), llm=llm)
    hs = load_musique_mix(args.m, n_groups=args.groups)
    q_emb = encode_queries(ctx.embedder, [h.query for h in hs])
    cache = NodeCache(ctx)
    res, lines = {}, []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    prefetch_segmentation(hs, ctx, args.nodes.split(","))
    for seg in args.nodes.split(","):
        graphs = {}
        q = defaultdict(lambda: {"recall": [], "shortlist_recall": [], "prec_num": 0, "prec_den": 0, "edges": 0, "nodes": 0})
        cov = defaultdict(list)
        llm.reset_usage()
        for h, qe in zip(hs, q_emb):
            units, emb, _ = cache.get(h, seg)
            if id(h.turns) not in graphs:
                vecs = unit_vectors(emb)
                graphs[id(h.turns)] = {"sim": similarity_edges(units, vecs), "llm": llm_edges(units, vecs, llm)}
                for kind, (E, _) in graphs[id(h.turns)].items():
                    q[kind]["edges"] += len(E)
                    q[kind]["nodes"] += len(units)
            for kind, (E, sl) in graphs[id(h.turns)].items():
                eq = edge_quality(h, units, E, sl)
                for k in ("recall", "shortlist_recall"):
                    q[kind][k] += eq[k]
                for k in ("prec_num", "prec_den"):
                    q[kind][k] += eq[k]
            s = dense_scores(ctx.embedder, units, qe, emb)
            for b in args.budgets:
                sel, _ = select(units, s, b)
                cov[("plain", b)].append(coverage(h, sel))
                for kind, (E, _) in graphs[id(h.turns)].items():
                    sel, _ = select(units, s, b, mode="deps", deps=parents_of(E))
                    cov[(f"deps:{kind}", b)].append(coverage(h, sel))
        edge_cost = llm.usage.get("edges", {})
        res[seg] = {
            "edges": {k: {"gold_edges": len(v["recall"]),
                          "recall": float(np.mean(v["recall"])) if v["recall"] else None,
                          "shortlist_recall": float(np.mean(v["shortlist_recall"])) if v["shortlist_recall"] else None,
                          "precision": v["prec_num"] / v["prec_den"] if v["prec_den"] else None,
                          "edges_per_node": v["edges"] / max(v["nodes"], 1)} for k, v in q.items()},
            "retrieval": {f"{k}|{b}": {m: round(float(np.mean([x[m] for x in rs])), 3) for m in ("evidence_recall", "all_hit", "precision")}
                          for (k, b), rs in cov.items()},
            "llm_edge_tokens": edge_cost.get("prompt_tokens", 0) + edge_cost.get("completion_tokens", 0),
            "llm_edge_calls": edge_cost.get("calls", 0),
        }
        log(f"\n== nodes={seg}  (MuSiQue-mix m={args.m}, {len(hs)} questions, nodes/history {cache.seg_cost(seg)['nodes_per_history']:.0f})")
        log(f"{'edges':<6}{'gold':>6}{'recall':>8}{'prec':>7}{'shortlist':>11}{'edges/node':>12}")
        for k, v in res[seg]["edges"].items():
            f = lambda x: f"{x:.2f}" if x is not None else "  -"
            log(f"{k:<6}{v['gold_edges']:>6}{f(v['recall']):>8}{f(v['precision']):>7}{f(v['shortlist_recall']):>11}{v['edges_per_node']:>12.2f}")
        log(f"{'selection':<12}" + "".join(f"{'B=' + str(b):>16}" for b in args.budgets) + "   (all-hop hit / evidence recall)")
        for k in ("plain", "deps:sim", "deps:llm"):
            r = [res[seg]["retrieval"][f"{k}|{b}"] for b in args.budgets]
            log(f"{k:<12}" + "".join(f"{x['all_hit']:>9.2f} / {x['evidence_recall']:.2f}" for x in r))

    res["config"] = vars(args) | {"model": llm.model}
    name = f"n3_edges_m{args.m}" + (f"_{args.tag}" if args.tag else "")
    (RESULTS / f"{name}.json").write_text(json.dumps(res, indent=2))
    (RESULTS / f"{name}.log").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
