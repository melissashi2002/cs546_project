"""Node-granularity experiments: one history, segmented into units of different sizes.

A History is a list of turns (session, round, text). Gold evidence is a list of
character spans inside turns (the answer-bearing sentences). Every segmenter
returns units that carry their own spans, so coverage of the gold spans can be
measured identically for any granularity.
"""
import json
import random
import re
from dataclasses import dataclass, field

from .data import DATA, load_musique, ntok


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
    gold: list[tuple[int, int, int]]                      # (turn, start, end)
    oracle_blocks: list[list[tuple[int, int, int]]] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass
class Unit:
    text: str
    spans: list[tuple[int, int, int]]
    tokens: int = 0


# ------------------------------------------------------------------ sentences

SENT_RE = re.compile(r"[^\n.!?]*(?:[.!?]+|\n|$)")


def sentence_spans(text):
    spans = []
    for m in SENT_RE.finditer(text):
        s, e = m.start(), m.end()
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e - s >= 3:
            spans.append((s, e))
    return spans


def answer_sentences(text, answer):
    """Spans of sentences in `text` that contain `answer` (case-insensitive)."""
    a = answer.lower().strip()
    return [(s, e) for s, e in sentence_spans(text) if a and a in text[s:e].lower()]


# ------------------------------------------------------------------ segmenters

def _unit(h, spans):
    return Unit(" ".join(h.turns[t].text[s:e] for t, s, e in spans), spans)


def by_group(h, key):
    groups = {}
    for i, t in enumerate(h.turns):
        groups.setdefault(key(t, i), []).append((i, 0, len(t.text)))
    return [_unit(h, spans) for spans in groups.values()]


def fixed(h, words=96):
    """~128-token windows (96 words), never crossing a turn boundary."""
    units = []
    for i, t in enumerate(h.turns):
        ws = [m.span() for m in re.finditer(r"\S+", t.text)]
        for k in range(0, len(ws), words):
            chunk = ws[k:k + words]
            units.append(_unit(h, [(i, chunk[0][0], chunk[-1][1])]))
    return units


def sentences(h):
    return [_unit(h, [(i, s, e)]) for i, t in enumerate(h.turns) for s, e in sentence_spans(t.text)]


def oracle(h):
    return [_unit(h, block) for block in h.oracle_blocks]


SEGMENTERS = {
    "session": lambda h: by_group(h, lambda t, i: t.session),
    "round": lambda h: by_group(h, lambda t, i: (t.session, t.round)),
    "turn": lambda h: by_group(h, lambda t, i: i),
    "fixed128": fixed,
    "sentence": sentences,
    "oracle": oracle,
}


def segment(h, name):
    units = [u for u in SEGMENTERS[name](h) if u.text.strip()]
    for u in units:
        u.tokens = ntok(u.text)
    return units


# ------------------------------------------------------------------ metrics

def coverage(h, units, chosen, hit_frac=0.8):
    """Gold-sentence recall / all-hit / context precision over character spans."""
    by_turn = {}
    for i in chosen:
        for t, s, e in units[i].spans:
            by_turn.setdefault(t, []).append((s, e))

    def covered(t, s, e):
        marks = bytearray(e - s)
        for a, b in by_turn.get(t, []):
            for x in range(max(a, s), min(b, e)):
                marks[x - s] = 1
        return sum(marks)

    hits = [covered(t, s, e) >= hit_frac * (e - s) for t, s, e in h.gold]
    gold_chars = sum(covered(t, s, e) for t, s, e in h.gold)
    ctx_chars = sum(e - s for i in chosen for _, s, e in units[i].spans)
    return {
        "evidence_recall": sum(hits) / len(hits),
        "all_hit": float(all(hits)),
        "precision": gold_chars / ctx_chars if ctx_chars else 0.0,
    }


# ------------------------------------------------------------------ datasets

def load_longmemeval(n=40, seed=0):
    """LongMemEval-S, restricted to questions whose answer string appears verbatim
    in a has_answer turn, so the gold sentence can be located."""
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


def load_musique_mix(m, n_groups=25, seed=0):
    """Controlled topic mixing: m MuSiQue questions share one history whose round k
    concatenates paragraph k of each question (m topics per round). Every question
    in the group is evaluated as a target; gold = answer-bearing sentences of its
    supporting paragraphs. Oracle units = one paragraph each."""
    eps = load_musique()
    rng = random.Random(seed)
    eps = [e for e in eps if len(e.units) == 20]
    rng.shuffle(eps)
    out = []
    for g in range(n_groups):
        group = eps[g * m:(g + 1) * m]
        turns, blocks, where = [], [], {}
        for k in range(20):
            parts, pos = [], 0
            text_blocks = []
            for qi, ep in enumerate(group):
                u = ep.units[k]
                para = f"{u.title}. {u.text}"
                parts.append(para)
                text_blocks.append((qi, u.idx, pos, pos + len(para)))
                pos += len(para) + 1
            ti = len(turns)
            turns.append(Turn(0, k, " ".join(parts)))
            for qi, idx, s, e in text_blocks:
                blocks.append([(ti, s, e)])
                where[(qi, idx)] = (ti, s, e)
        for qi, ep in enumerate(group):
            gold = []
            for idx, ans in zip(ep.gold, ep.hop_answers):
                ti, s, e = where[(qi, idx)]
                sub = turns[ti].text[s:e]
                found = [(ti, s + a, s + b) for a, b in answer_sentences(sub, ans)]
                gold += found or [(ti, s, e)]  # fall back to the whole paragraph
            out.append(History(f"{ep.id}@m{m}", ep.query, turns, gold, blocks,
                               meta={"m": m, "n_hops": ep.n_hops}))
    return out
