"""Histories for node-granularity experiments.

A History is a list of turns (session, round, text). Gold evidence is a list of
character spans inside turns (the answer-bearing sentences), so coverage can be
measured identically for any segmentation.
"""
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
ENC = tiktoken.get_encoding("cl100k_base")

Span = tuple[int, int, int]  # (turn index, start char, end char)


def ntok(text):
    return len(ENC.encode(text))


@dataclass
class Turn:
    session: int
    round: int
    text: str


@dataclass
class History:
    id: str
    query: str
    turns: list[Turn]
    gold: list[Span]
    oracle_blocks: list[list[Span]] = field(default_factory=list)  # gold topical segmentation
    meta: dict = field(default_factory=dict)


# ------------------------------------------------------------------ LongMemEval

def load_longmemeval(n=40, seed=0):
    """LongMemEval-S, restricted to questions whose answer string appears verbatim
    in a has_answer turn, so the gold sentence can be located."""
    from .segment import answer_sentences

    raw = json.load(open(DATA / "longmemeval" / "longmemeval_s_cleaned.json"))
    hist = []
    for q in raw:
        turns, gold = [], []
        for si, sess in enumerate(q["haystack_sessions"]):
            r = -1
            for t in sess:
                if t["role"] == "user":
                    r += 1
                turns.append(Turn(si, max(r, 0), t["content"]))
                if t.get("has_answer"):
                    gold += [(len(turns) - 1, s, e) for s, e in answer_sentences(t["content"], str(q["answer"]))]
        if gold:
            hist.append(History(q["question_id"], q["question"], turns, gold,
                                meta={"type": q["question_type"]}))
    return random.Random(seed).sample(hist, min(n, len(hist))), len(raw)


# ------------------------------------------------------------------ MuSiQue-mix

def _musique_rows(split="validation"):
    return [json.loads(l) for l in open(DATA / "musique" / f"{split}.jsonl")]


def load_musique_mix(m, n_groups=25, seed=0):
    """Controlled topic mixing: m MuSiQue questions share one history whose round k
    concatenates paragraph k of each question (m topics per round). Every question
    in the group is evaluated as a target; gold = answer-bearing sentences of its
    supporting paragraphs. Oracle units = one paragraph each."""
    from .segment import answer_sentences

    rows = [r for r in _musique_rows() if len(r["paragraphs"]) == 20]
    rng = random.Random(seed)
    rng.shuffle(rows)
    out = []
    for g in range(n_groups):
        group = rows[g * m:(g + 1) * m]
        turns, blocks, where = [], [], {}
        for k in range(20):
            parts, pos, text_blocks = [], 0, []
            for qi, row in enumerate(group):
                p = row["paragraphs"][k]
                para = f"{p['title']}. {p['paragraph_text']}"
                parts.append(para)
                text_blocks.append((qi, p["idx"], pos, pos + len(para)))
                pos += len(para) + 1
            ti = len(turns)
            turns.append(Turn(0, k, " ".join(parts)))
            for qi, idx, s, e in text_blocks:
                blocks.append([(ti, s, e)])
                where[(qi, idx)] = (ti, s, e)
        for qi, row in enumerate(group):
            gold = []
            for step in row["question_decomposition"]:
                idx = step["paragraph_support_idx"]
                if idx is None:
                    continue
                ti, s, e = where[(qi, idx)]
                found = [(ti, s + a, s + b) for a, b in answer_sentences(turns[ti].text[s:e], step["answer"])]
                gold += found or [(ti, s, e)]  # fall back to the whole paragraph
            out.append(History(f"{row['id']}@m{m}", row["question"], turns, gold, blocks,
                               meta={"m": m, "n_hops": len(row["question_decomposition"])}))
    return out
