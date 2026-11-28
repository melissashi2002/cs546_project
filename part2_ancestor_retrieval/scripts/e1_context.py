"""E1: context strategies at matched token budgets, on gold (oracle), cheap (mention) and LLM-built graphs.

  semantic-only      flat bm25, flat dense
  graph traversal    bounded (seed + neighbours up to 2 hops, within budget), full ancestry (everything
                     reachable from the seeds, no budget: an unconstrained reference)
  graph scoring      ppr (HippoRAG-style), conpath (spreading activation)
  reference          full history (all 20 paragraphs, no budget)
"""
from common import out_name, setup

from conpath.run import graph_report, run_grid

BUDGETS = [256, 512, 1024]


def main():
    args, ctx = setup(__doc__)
    graphs = ["mention", "oracle"] + (["llm"] if args.llm_graph else [])
    report = graph_report(ctx, graphs)
    grid = [("full history (no budget)", {"kind": "full"}, 0)]
    grid += [(f"full ancestry [{g}] (no budget)", {"kind": "full_ancestry", "graph": g}, 0) for g in graphs]
    for b in BUDGETS:
        grid += [("flat bm25", {"kind": "bm25"}, b), ("flat dense", {"kind": "dense"}, b)]
        for g in graphs:
            grid += [
                (f"bounded traversal [{g}]", {"kind": "traverse", "graph": g, "params": {"depth": 2}}, b),
                (f"ppr [{g}]", {"kind": "ppr", "graph": g}, b),
                (f"conpath [{g}]", {"kind": "conpath", "graph": g}, b),
            ]
    run_grid(ctx, grid, out_name("e1_context", args), qa=args.qa, qa_budgets=args.qa_budget,
             extra={"graphs": report, "config": vars(args)})


if __name__ == "__main__":
    main()
