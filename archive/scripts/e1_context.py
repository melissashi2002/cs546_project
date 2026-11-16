"""E1: context strategies at matched token budgets, with oracle vs constructed graphs."""
from common import setup

from conpath.run import run_grid

BUDGETS = [256, 512, 1024]


def main():
    args, ctx = setup(__doc__)
    graphs = ["mention", "oracle"] + (["llm"] if args.llm_graph else [])
    grid = [("full history (no budget)", {"kind": "full"}, 0)]
    for b in BUDGETS:
        grid += [
            ("flat bm25", {"kind": "bm25"}, b),
            ("flat dense", {"kind": "dense"}, b),
        ]
        for g in graphs:
            grid += [
                (f"ppr [{g}]", {"kind": "ppr", "graph": g}, b),
                (f"conpath [{g}]", {"kind": "conpath", "graph": g}, b),
            ]
    run_grid(ctx, grid, "e1_context", qa=args.qa)


if __name__ == "__main__":
    main()
