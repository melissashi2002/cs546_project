"""N1b: how good is each topical segmentation, measured against the gold topical
blocks of MuSiQue-mix? (boundary P/R/F1, fragmentation, purity, cost)

TextTiling's depth threshold is tuned on dev groups (questions 400+ of the shuffled
order) and evaluated on the test groups (the first questions) used everywhere else."""
import argparse
import json

import numpy as np
import _path  # noqa: F401

from noderep.data import RESULTS, load_musique_mix
from noderep.experiment import NodeCache, prefetch_segmentation
from noderep.retrieve import load_embedder
from noderep.segment import Ctx, LLM_SEGMENTERS, boundary_quality


def evaluate(histories, seg, ctx):
    prefetch_segmentation(histories, ctx, [seg])
    cache, rows, seen = NodeCache(ctx), [], set()
    for h in histories:
        if id(h.turns) in seen:
            continue
        seen.add(id(h.turns))
        units, _, _ = cache.get(h, seg)
        rows.append(boundary_quality(h, units))
    out = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}
    return out | {k: round(v, 2) if isinstance(v, float) else v for k, v in cache.seg_cost(seg).items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--groups", type=int, default=20, help="test groups per m")
    ap.add_argument("--dev-groups", type=int, default=20)
    ap.add_argument("--llm", action="store_true", help="also evaluate LLM segmentation (G4)")
    ap.add_argument("--ms", default="1,2,4")
    args = ap.parse_args()
    ms = [int(x) for x in args.ms.split(",")]
    ctx = Ctx(embedder=load_embedder())
    if args.llm:
        from noderep.llm import LLM
        ctx.llm = LLM()

    # tune TextTiling depth on dev
    dev = [h for m in (2, 4) for h in load_musique_mix(m, n_groups=args.dev_groups, offset=400)[::m]]
    grid = {}
    for d in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
        ctx.texttile_depth = d
        grid[d] = evaluate(dev, "texttile", ctx)["boundary_f1"]
    best = max(grid, key=grid.get)
    ctx.texttile_depth = best
    print(f"texttile dev boundary F1 by depth: {grid} -> {best}")

    res = {"texttile_depth": best, "texttile_dev_grid": grid}
    segs = ["round", "fixed128", "sentence", "texttile"] + (["llm"] if args.llm else [])
    for m in ms:
        hs = load_musique_mix(m, n_groups=args.groups, seed=0)
        res[f"m{m}"] = {s: evaluate(hs, s, ctx) for s in segs}
        print(f"\n== MuSiQue-mix m={m} ({args.groups} histories)")
        print(f"{'segmenter':<10}{'nodes':>7}{'bF1':>7}{'bP':>7}{'bR':>7}{'frag':>7}{'purity':>8}{'LLM tok/1k':>12}")
        for s in segs:
            r = res[f"m{m}"][s]
            print(f"{s:<10}{r['nodes_per_history']:>7.0f}{r['boundary_f1']:>7.2f}{r['boundary_p']:>7.2f}"
                  f"{r['boundary_r']:>7.2f}{r['fragmentation']:>7.2f}{r['purity']:>8.2f}{r['llm_tokens_per_1k_history']:>12.0f}")
    name = "n1b_segmentation" + ("_llm" if args.llm else "") + ".json"
    (RESULTS / name).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
