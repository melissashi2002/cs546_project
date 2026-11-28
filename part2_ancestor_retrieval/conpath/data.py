"""Episodes: a query, a pool of memory units, and the gold evidence it depends on.

MuSiQue: memory = the question's 20 paragraphs; gold = the supporting paragraph of each hop;
gold dependency edges come from the decomposition ("#1 >> spouse": hop 2 depends on hop 1).
"""
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import tiktoken

PKG = Path(__file__).resolve().parent.parent          # ancestor_retrieval/
REPO = PKG.parent                                      # repo root
DATA = REPO / "data"                                   # shared with part 1 (scripts/download_data.py)
SPLITS = PKG / "splits"
RESULTS = PKG / "results"
ENC = tiktoken.get_encoding("cl100k_base")


def ntok(text):
    return len(ENC.encode(text))


@dataclass
class Unit:
    idx: int
    title: str
    text: str
    tokens: int


@dataclass
class Episode:
    id: str
    query: str
    units: list[Unit]
    gold: list[int]                      # unit indices the answer depends on
    chain_edges: list[tuple[int, int]]   # gold dependency edges (support -> dependent)
    answer: str = ""
    aliases: list[str] = field(default_factory=list)
    n_hops: int = 0
    hop_answers: list[str] = field(default_factory=list)  # aligned with gold


def musique_episode(row):
    units = [Unit(p["idx"], p["title"], p["paragraph_text"], ntok(f"{p['title']}. {p['paragraph_text']}"))
             for p in row["paragraphs"]]
    decomp = row["question_decomposition"]
    support = [s["paragraph_support_idx"] for s in decomp]
    edges = []
    for k, step in enumerate(decomp):
        for j in re.findall(r"#(\d+)", step["question"]):
            edges.append((support[int(j) - 1], support[k]))
    return Episode(
        id=row["id"], query=row["question"], units=units,
        gold=[s for s in support if s is not None], chain_edges=edges,
        answer=row["answer"], aliases=row.get("answer_aliases", []), n_hops=len(decomp),
        hop_answers=[s["answer"] for s in decomp if s["paragraph_support_idx"] is not None],
    )


def load_musique(split="validation", ids=None):
    rows = (json.loads(l) for l in open(DATA / "musique" / f"{split}.jsonl"))
    if ids is not None:
        wanted = set(ids)
        rows = (r for r in rows if r["id"] in wanted)
    return [musique_episode(r) for r in rows]


def stratified_ids(n=200, seed=0, split="validation"):
    """Equal allocation across 2/3/4 hops so every group has enough samples."""
    rows = [json.loads(l) for l in open(DATA / "musique" / f"{split}.jsonl")]
    by_hops = {}
    for r in rows:
        by_hops.setdefault(len(r["question_decomposition"]), []).append(r["id"])
    rng = random.Random(seed)
    per = n // len(by_hops)
    ids = []
    for h in sorted(by_hops):
        ids += rng.sample(sorted(by_hops[h]), per)
    return ids


def load_split(name="musique_dev200", n=200, seed=0):
    """Load (creating on first use) a fixed sample, so every experiment sees the same questions."""
    path = SPLITS / f"{name}.json"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(stratified_ids(n, seed), indent=0))
    return load_musique(ids=json.loads(path.read_text()))
