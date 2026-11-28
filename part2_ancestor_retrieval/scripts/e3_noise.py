"""E3: robustness of graph retrieval to dropped and spurious edges in the oracle graph."""
from common import out_name, setup

from conpath.run import run_grid

BUDGET = 512
LEVELS = [0.0, 0.1, 0.3, 0.5]


def main():
    args, ctx = setup(__doc__)
    grid = [("flat dense (reference)", {"kind": "dense"}, BUDGET)]
    for kind in ["conpath", "ppr"]:
        for p in LEVELS:
            grid.append((f"{kind} drop={p}", {"kind": kind, "graph": "oracle", "drop": p}, BUDGET))
        for p in LEVELS[1:]:
            grid.append((f"{kind} add={p}", {"kind": kind, "graph": "oracle", "add": p}, BUDGET))
    run_grid(ctx, grid, out_name("e3_noise", args), qa=args.qa, qa_budgets=args.qa_budget,
             extra={"config": vars(args)})


if __name__ == "__main__":
    main()
