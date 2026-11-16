"""E2: path-activation design choices (depth, seeds, mixing, decay, direction) at one budget."""
from common import setup

from conpath.run import run_grid

BUDGET = 512
DEFAULT = {"seeds": 3, "depth": 2, "decay": 0.7, "alpha": 0.5, "undirected": True}
SWEEPS = {
    "depth": [0, 1, 2, 3],
    "seeds": [1, 3, 5],
    "alpha": [0.3, 0.5, 0.7],
    "decay": [0.5, 0.7, 0.9],
    "undirected": [True, False],
}


def main():
    args, ctx = setup(__doc__)
    grid = []
    for g in ["mention", "oracle"]:
        for name, values in SWEEPS.items():
            for v in values:
                params = DEFAULT | {name: v}
                grid.append((f"[{g}] {name}={v}", {"kind": "conpath", "graph": g, "params": params}, BUDGET))
        for seeds in [1, 3, 5]:
            grid.append((f"[{g}] ppr seeds={seeds}", {"kind": "ppr", "graph": g, "params": {"seeds": seeds}}, BUDGET))
    run_grid(ctx, grid, "e2_ablation", qa=args.qa)


if __name__ == "__main__":
    main()
