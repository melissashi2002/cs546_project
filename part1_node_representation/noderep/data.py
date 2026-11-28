"""Histories for node-granularity experiments.

A History is a list of turns (session, round, speaker, text). Gold evidence is a
list of character spans inside turns, so coverage can be measured identically for
any segmentation.

Two gold definitions for LongMemEval:
  sentence  the sentence(s) of a has_answer turn that contain the answer string
            verbatim. Precise, but only defined for extractive questions and it
            favours sentence-sized nodes.
  turn      every has_answer turn, whole. Defined for all non-abstention
            questions (incl. multi-session / temporal / preference) and neutral
            w.r.t. granularity; scored with token recall.
"""
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parent.parent          # part1_node_representation/
DATA = ROOT.parent / "data"                            # shared by all parts (download_data.py)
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
    speaker: str = "user"      # user / assistant / doc  (agent identifier)
    date: str = ""


@dataclass
class History:
    id: str
    query: str
    turns: list[Turn]
    gold: list[Span]
    oracle_blocks: list[list[Span]] = field(default_factory=list)  # gold topical segmentation
    answer: str = ""
    aliases: list[str] = field(default_factory=list)
    gold_edges: list[tuple[Span, Span]] = field(default_factory=list)  # (prerequisite block, dependent block)
    meta: dict = field(default_factory=dict)


# ------------------------------------------------------------------ LongMemEval

def load_longmemeval(n=40, seed=0, gold="sentence", offset=0):
    """LongMemEval-S. gold="sentence" keeps only questions whose answer string appears
    verbatim in a has_answer turn; gold="turn" keeps every non-abstention question
    that has a has_answer turn. `offset` skips the first samples (dev/test split)."""
    from .segment import answer_sentences

    raw = json.load(open(DATA / "longmemeval" / "longmemeval_s_cleaned.json"))
    hist = []
    for q in raw:
        if q["question_id"].endswith("_abs"):
            continue
        turns, g = [], []
        for si, (sess, date) in enumerate(zip(q["haystack_sessions"], q["haystack_dates"])):
            r = -1
            for t in sess:
                if t["role"] == "user":
                    r += 1
                turns.append(Turn(si, max(r, 0), t["content"], t["role"], date))
                if t.get("has_answer"):
                    ti = len(turns) - 1
                    if gold == "turn":
                        g.append((ti, 0, len(t["content"])))
                    else:
                        g += [(ti, s, e) for s, e in answer_sentences(t["content"], str(q["answer"]))]
        if g:
            hist.append(History(q["question_id"], q["question"], turns, g, answer=str(q["answer"]),
                                meta={"type": q["question_type"], "question_date": q["question_date"]}))
    rng = random.Random(seed)
    rng.shuffle(hist)
    return hist[offset:offset + n], len(raw)


# ------------------------------------------------------------------ MuSiQue-mix

def _musique_rows(split="validation"):
    return [json.loads(l) for l in open(DATA / "musique" / f"{split}.jsonl")]


def _hop_order(row):
    """Permute paragraphs so supporting paragraphs appear in hop order (hop 1 earliest),
    keeping the set of positions they occupy. Dependencies then point backwards in time,
    as they would in a real interaction history."""
    paras = list(row["paragraphs"])
    hop_idx = [s["paragraph_support_idx"] for s in row["question_decomposition"]
               if s["paragraph_support_idx"] is not None]
    pos = sorted(i for i, p in enumerate(paras) if p["idx"] in hop_idx)
    by_idx = {p["idx"]: p for p in row["paragraphs"]}
    for slot, idx in zip(pos, dict.fromkeys(hop_idx)):
        paras[slot] = by_idx[idx]
    return paras


def load_musique_mix(m, n_groups=25, seed=0, offset=0):
    """Controlled topic mixing: m MuSiQue questions share one history whose round k
    concatenates paragraph k of each question (m topics per round). Every question
    in the group is evaluated as a target; gold = answer-bearing sentences of its
    supporting paragraphs. Oracle units = one paragraph each. Gold prerequisite
    edges come from the decomposition: hop j depends on hop i if its sub-question
    contains "#i" (the bridge entity is introduced in hop i's paragraph).
    `offset` skips questions in the shuffled order (dev split: offset=400; test uses
    the first <= 50 questions)."""
    from .segment import answer_sentences

    rows = [r for r in _musique_rows() if len(r["paragraphs"]) == 20]
    rng = random.Random(seed)
    rng.shuffle(rows)
    out = []
    for g in range(n_groups):
        group = rows[offset + g * m:offset + (g + 1) * m]
        ordered = [_hop_order(row) for row in group]
        turns, blocks, where = [], [], {}
        for k in range(20):
            parts, pos, text_blocks = [], 0, []
            for qi, paras in enumerate(ordered):
                p = paras[k]
                para = f"{p['title']}. {p['paragraph_text']}"
                parts.append(para)
                text_blocks.append((qi, p["idx"], pos, pos + len(para)))
                pos += len(para) + 1
            ti = len(turns)
            turns.append(Turn(0, k, " ".join(parts), "doc"))
            for qi, idx, s, e in text_blocks:
                blocks.append([(ti, s, e)])
                where[(qi, idx)] = (ti, s, e)
        for qi, row in enumerate(group):
            gold, hop_block = [], {}
            steps = row["question_decomposition"]
            for j, step in enumerate(steps, 1):
                idx = step["paragraph_support_idx"]
                if idx is None:
                    continue
                ti, s, e = where[(qi, idx)]
                hop_block[j] = (ti, s, e)
                found = [(ti, s + a, s + b) for a, b in answer_sentences(turns[ti].text[s:e], step["answer"])]
                gold += found or [(ti, s, e)]  # fall back to the whole paragraph
            edges = [(hop_block[i], hop_block[j]) for j, step in enumerate(steps, 1)
                     for i in range(1, j) if f"#{i}" in step["question"]
                     and i in hop_block and j in hop_block and hop_block[i] != hop_block[j]]
            out.append(History(f"{row['id']}@m{m}", row["question"], turns, gold, blocks,
                               answer=row["answer"], aliases=row.get("answer_aliases", []),
                               gold_edges=edges, meta={"m": m, "n_hops": len(steps)}))
    return out
