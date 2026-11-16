"""N1: node granularity at matched token budgets, retrieval held fixed (no LLM)."""
import argparse
import json
from collections import defaultdict

import numpy as np
import _path  # noqa: F401  (puts repo root on sys.path)

from noderep.data import RESULTS, load_longmemeval, load_musique_mix
from noderep.metrics import coverage
from noderep.retrieve import bm25_scores, dense_scores, encode_queries, load_embedder, select
from noderep.segment import segment


def run(name, histories, granularities, budgets, model):
    q_emb = encode_queries(model, [h.query for h in histories])
    rows = defaultdict(list)
    for g in granularities:
        for h, qe in zip(histories, q_emb):
            units = segment(h, g)
            if not units:
                continue
            scores = {"dense": dense_scores(model, units, qe), "bm25": bm25_scores(units, h.query)}
            for r, s in scores.items():
                for b in budgets:
                    chosen, used = select(units, s, b)
                    rows[(g, r, b)].append(coverage(h, units, chosen) | {"tokens": used, "n_units": len(units)})
        print(f"  {name}: {g} done", flush=True)
    summary = {}
    for (g, r, b), rs in rows.items():
        summary[f"{g}|{r}|{b}"] = {k: round(float(np.mean([x[k] for x in rs])), 3) for k in rs[0]}
    return summary


def print_table(name, summary, granularities, budgets, retriever):
    print(f"\n== {name} [{retriever}]  evidence recall / precision")
    print(f"{'granularity':<12}{'units':>7}" + "".join(f"{'B=' + str(b):>16}" for b in budgets))
    for g in granularities:
        cells = [summary.get(f"{g}|{retriever}|{b}") for b in budgets]
        if cells[0] is None:
            continue
        print(f"{g:<12}{cells[0]['n_units']:>7.0f}" +
              "".join(f"{c['evidence_recall']:>9.2f} / {c['precision']:.2f}" for c in cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-lme", type=int, default=40, help="LongMemEval questions (subset)")
    ap.add_argument("--groups", type=int, default=50, help="MuSiQue-mix groups per m (subset)")
    args = ap.parse_args()
    model = load_embedder()

    results = {}
    lme, _ = load_longmemeval(args.n_lme)
    lme_g = ["session", "round", "turn", "fixed128", "sentence"]
    lme_b = [512, 1024, 2048]
    results["longmemeval"] = run("longmemeval", lme, lme_g, lme_b, model)

    mix_g = ["round", "fixed128", "sentence", "oracle"]
    mix_b = [256, 512, 1024]
    for m in (1, 2, 4):
        hs = load_musique_mix(m, n_groups=max(1, args.groups // m))  # ~same number of targets per m
        results[f"musique_mix_m{m}"] = run(f"mix m={m}", hs, mix_g, mix_b, model)

    (RESULTS / "n1_granularity.json").write_text(json.dumps(results, indent=2))
    for r in ("dense", "bm25"):
        print_table(f"LongMemEval (n={len(lme)})", results["longmemeval"], lme_g, lme_b, r)
        for m in (1, 2, 4):
            print_table(f"MuSiQue-mix m={m}", results[f"musique_mix_m{m}"], mix_g, mix_b, r)


if __name__ == "__main__":
    main()
