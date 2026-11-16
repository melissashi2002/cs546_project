import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from conpath.data import load_split  # noqa: E402
from conpath.retrieve import Embedder  # noqa: E402
from conpath.run import Context  # noqa: E402


def setup(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--n", type=int, default=200, help="stratified MuSiQue sample size")
    ap.add_argument("--qa", action="store_true", help="also answer with the LLM (needs CONPATH_* env)")
    ap.add_argument("--llm-graph", action="store_true", help="add LLM-built graphs (needs CONPATH_* env)")
    args = ap.parse_args()
    llm = None
    if args.qa or args.llm_graph:
        from conpath.llm import LLM
        llm = LLM()
    episodes = load_split(f"musique_dev{args.n}", n=args.n)
    return args, Context(episodes, Embedder(), llm)
