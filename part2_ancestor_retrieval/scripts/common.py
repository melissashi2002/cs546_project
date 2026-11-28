"""Shared setup for the experiment scripts: paths, arguments, episodes, embedder, optional LLM."""
import argparse
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG))

from conpath.data import load_split  # noqa: E402
from conpath.retrieve import Embedder  # noqa: E402
from conpath.run import Context  # noqa: E402


def setup(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--n", type=int, default=200, help="stratified MuSiQue sample size (2/3/4 hops equally)")
    ap.add_argument("--qa", action="store_true", help="also answer with the LLM (needs an LLM endpoint)")
    ap.add_argument("--qa-budget", type=int, nargs="+", default=[512],
                    help="budgets at which QA runs (QA always runs for the unbudgeted references)")
    ap.add_argument("--llm-graph", action="store_true", help="add the LLM-built graph (needs an LLM endpoint)")
    ap.add_argument("--tag", default="", help="suffix for the results file")
    args = ap.parse_args()
    llm = None
    if args.qa or args.llm_graph:
        from conpath.llm import LLM
        llm = LLM()
    episodes = load_split(f"musique_dev{args.n}", n=args.n)
    ctx = Context(episodes, Embedder(), llm)
    if args.llm_graph:
        ctx.prefetch_llm_graphs()
    return args, ctx


def out_name(base, args):
    return base + (f"_{args.tag}" if args.tag else "")
