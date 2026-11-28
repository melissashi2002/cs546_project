"""N1/N2: node construction at matched token budgets, retrieval held fixed.

Rule-based methods run without an LLM. --llm adds G4 (llm), G5 (llm_role),
G6 (llm>round) and N2 (llm_role+pin). --qa adds downstream QA with the acting
model (same endpoint) at --qa-budget.

  .venv/bin/python scripts/n1_granularity.py --n-lme 40 --lme-gold turn
  .venv/bin/python scripts/n1_granularity.py --skip-lme --ms 2,4 --groups 10 --llm --qa
"""
import argparse
import json

import _path  # noqa: F401

from noderep.data import RESULTS, load_longmemeval, load_musique_mix
from noderep.experiment import run, table
from noderep.retrieve import load_embedder
from noderep.segment import Ctx

RULE_LME = ["session", "round", "turn", "fixed128", "sentence", "texttile", "sentence>round"]
RULE_MIX = ["round", "fixed128", "sentence", "texttile", "oracle", "sentence>round"]
LLM_METHODS = ["llm", "llm_role", "llm>round", "llm_role+pin"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-lme", type=int, default=40)
    ap.add_argument("--lme-gold", choices=["sentence", "turn"], default="turn")
    ap.add_argument("--skip-lme", action="store_true")
    ap.add_argument("--skip-mix", action="store_true")
    ap.add_argument("--groups", type=int, default=50, help="MuSiQue-mix target questions per m (approx.)")
    ap.add_argument("--ms", default="1,2,4")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--qa", action="store_true")
    ap.add_argument("--qa-budget", type=int, nargs="+", default=None)
    ap.add_argument("--no-bm25", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the results file")
    args = ap.parse_args()

    ctx = Ctx(embedder=load_embedder())
    # TextTiling threshold tuned on the dev split by n1b_segmentation.py (with or without --llm)
    for seg_cfg in (RESULTS / "n1b_segmentation.json", RESULTS / "n1b_segmentation_llm.json"):
        if seg_cfg.exists():
            ctx.texttile_depth = json.loads(seg_cfg.read_text())["texttile_depth"]
            break
    else:
        print("WARNING: no n1b_segmentation*.json found; TextTiling uses the untuned default depth",
              ctx.texttile_depth)
    llm = None
    if args.llm or args.qa:
        from noderep.llm import LLM
        llm = LLM()
        ctx.llm = llm if args.llm else None
    retrievers = ("dense",) if args.no_bm25 else ("dense", "bm25")
    log_lines = []

    def log(s=""):
        print(s, flush=True)
        log_lines.append(s)

    results = {"config": vars(args) | {"texttile_depth": ctx.texttile_depth,
                                       "model": llm.model if llm else None}}
    rec_metric = "evidence_recall" if args.lme_gold == "sentence" else "token_recall"

    if not args.skip_lme:
        lme, _ = load_longmemeval(args.n_lme, gold=args.lme_gold)
        methods = RULE_LME + (LLM_METHODS if args.llm else [])
        budgets = [512, 1024, 2048]
        res = run("longmemeval", lme, methods, budgets, ctx, retrievers,
                  qa_llm=llm if args.qa else None, qa_budgets=args.qa_budget or [1024], log=log)
        results["longmemeval"] = res
        for r in retrievers:
            table(f"LongMemEval n={len(lme)} gold={args.lme_gold}", res, methods, budgets, r,
                  (rec_metric, "precision"), log)
        if args.qa:
            table(f"LongMemEval QA (judge)", res, methods, args.qa_budget or [1024], "dense", ("judge",), log)

    if not args.skip_mix:
        methods = RULE_MIX + (LLM_METHODS[:3] if args.llm else [])
        budgets = [256, 512, 1024]
        for m in [int(x) for x in args.ms.split(",")]:
            hs = load_musique_mix(m, n_groups=max(1, args.groups // m))
            res = run(f"mix m={m}", hs, methods, budgets, ctx, retrievers,
                      qa_llm=llm if args.qa else None, qa_budgets=args.qa_budget or [512], log=log)
            results[f"musique_mix_m{m}"] = res
            for r in retrievers:
                table(f"MuSiQue-mix m={m} ({len(hs)} q)", res, methods, budgets, r,
                      ("evidence_recall", "precision"), log)
            if args.qa:
                table(f"MuSiQue-mix m={m} QA", res, methods, args.qa_budget or [512], "dense", ("em", "f1"), log)

    if llm is not None:
        results["llm_usage"] = llm.usage
    name = f"n1_granularity{'_' + args.tag if args.tag else ''}"
    (RESULTS / f"{name}.json").write_text(json.dumps(results, indent=2))
    (RESULTS / f"{name}.log").write_text("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
