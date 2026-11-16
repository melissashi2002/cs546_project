"""Segmenters: History -> list of Units. Each unit carries its character spans.

Rule-based granularities (G1–G3, oracle) live here. LLM topical spans (G4),
roles (G5) and small-to-big (G6) are still TODO.
"""
import re
from dataclasses import dataclass

from .data import History, Span, ntok


@dataclass
class Unit:
    text: str
    spans: list[Span]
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

def _unit(h: History, spans):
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
