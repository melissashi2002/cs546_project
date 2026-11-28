"""Segmenters: History -> list of memory nodes (Units).

Every node keeps exact provenance: the character spans of the source turns it was
cut from, so coverage, context assembly and verification work for any granularity.

  G1  round       one node per interaction round (ContextWeaver-style)
  G2  fixed128    ~128-token windows inside a turn
  G3  sentence    one node per sentence
  T   texttile    non-LLM topical segmentation: cut a round where adjacent-sentence
                  embedding similarity has a deep valley (TextTiling, Hearst 1997)
  G4  llm         LLM prompting: the round is pre-split into numbered sentences and the
                  LLM only chooses where topical segments start, plus a role and topic
                  label per segment. Choosing boundaries over given sentences (instead of
                  rewriting text) guarantees nodes are an exact partition of the source.
  G5  llm_role    = G4 nodes, but the retrieval key is "role | topic | text"
  G6              small-to-big: not a segmenter, see retrieve.select(expand=...)
  oracle          gold topical blocks (MuSiQue-mix only)
"""
import json
import re
from dataclasses import dataclass, field

import numpy as np

from .data import History, Span, ntok

ROLES = ("constraint", "decision", "evidence", "action", "outcome", "other")


@dataclass
class Unit:
    text: str
    spans: list[Span]
    tokens: int = 0
    key: str = ""                 # text used for indexing (defaults to `text`)
    round: tuple = ()             # (session, round) of the first span
    speakers: tuple = ()          # agent identifiers
    role: str = ""
    topic: str = ""
    valid: bool = True            # reserved for supersession / error consolidation


@dataclass
class Ctx:
    """What non-rule segmenters need."""
    embedder: object = None
    llm: object = None
    texttile_depth: float = 0.12
    stats: dict = field(default_factory=lambda: {"llm_calls": 0, "llm_parse_fail": 0})
    sent_emb: dict = field(default_factory=dict)  # id(turns) -> sentence embeddings (TextTiling)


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


# ------------------------------------------------------------------ helpers

def _unit(h: History, spans, **kw):
    t0 = h.turns[spans[0][0]]
    speakers = tuple(dict.fromkeys(h.turns[t].speaker for t, _, _ in spans))
    return Unit(" ".join(h.turns[t].text[s:e] for t, s, e in spans), spans,
                round=(t0.session, t0.round), speakers=speakers, **kw)


def rounds(h):
    """{(session, round): [turn indices]} in order."""
    out = {}
    for i, t in enumerate(h.turns):
        out.setdefault((t.session, t.round), []).append(i)
    return out


def round_sentences(h, turn_ids):
    """Sentences of a round as (turn, start, end), in order."""
    return [(i, s, e) for i in turn_ids for s, e in sentence_spans(h.turns[i].text)]


def group_spans(sents):
    """Consecutive sentences -> one span per turn (from first start to last end)."""
    by_turn = {}
    for t, s, e in sents:
        a, b = by_turn.get(t, (s, e))
        by_turn[t] = (min(a, s), max(b, e))
    return [(t, a, b) for t, (a, b) in by_turn.items()]


def cut(sents, starts):
    """Partition a sentence list at the given start indices (0-based)."""
    starts = sorted({0, *[s for s in starts if 0 < s < len(sents)]})
    return [sents[a:b] for a, b in zip(starts, starts[1:] + [len(sents)])]


# ------------------------------------------------------------------ rule-based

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


# ------------------------------------------------------------------ TextTiling (no LLM)

def depth_scores(sims):
    """TextTiling depth of each gap: how far the similarity dips below the
    highest peaks to its left and right."""
    d = []
    for i, s in enumerate(sims):
        d.append(max(sims[:i + 1]) - s + max(sims[i:]) - s)
    return d


def texttile(h, ctx: Ctx):
    units = []
    all_sents = [round_sentences(h, ids) for ids in rounds(h).values()]
    if id(h.turns) not in ctx.sent_emb:
        flat = [h.turns[t].text[s:e] for sents in all_sents for t, s, e in sents]
        ctx.sent_emb[id(h.turns)] = ctx.embedder.encode(flat, batch_size=128, normalize_embeddings=True) if flat else []
    emb = ctx.sent_emb[id(h.turns)]
    k = 0
    for sents in all_sents:
        if not sents:
            continue
        E = emb[k:k + len(sents)]
        k += len(sents)
        sims = [float(E[i] @ E[i + 1]) for i in range(len(sents) - 1)]
        d = depth_scores(sims) if sims else []
        starts = [i + 1 for i, x in enumerate(d) if x >= ctx.texttile_depth]
        units += [_unit(h, group_spans(seg)) for seg in cut(sents, starts)]
    return units


# ------------------------------------------------------------------ LLM topical spans (G4/G5)

SEG_PROMPT = """You are organizing the long-term memory of an AI assistant. Below is one round of an interaction, split into numbered sentences.

Group consecutive sentences into topical segments. A segment covers one topic or subject and usually contains several sentences; start a new segment only where the topic changes. Never separate a sentence from the sentence it needs to be understood (e.g. the antecedent of "it" or "this").

Give each segment a role:
- constraint: a requirement, preference, budget, rule, or personal fact that should limit future choices
- decision: a choice or plan that was made
- evidence: factual information, observations, descriptions
- action: a request, instruction, or step being taken
- outcome: a result, answer, or feedback on an earlier action
- other: greetings or filler
and a short topic label (at most 8 words).

Example
[1] (user) I'm planning a trip to Kyoto next month.
[2] (user) My budget is $2,000 and I don't eat meat.
[3] (user) Also, which laptop is good for photo editing?
[4] (assistant) For Kyoto, consider staying near Gion.
[5] (assistant) It is close to many temples and has vegetarian restaurants.
[6] (assistant) For photo editing, a laptop with a color-accurate screen matters most.
[7] (assistant) The MacBook Pro 14 is a strong choice.
Output
[{{"sentences": [1, 1], "role": "action", "topic": "planning a Kyoto trip next month"}}, {{"sentences": [2, 2], "role": "constraint", "topic": "trip budget and vegetarian diet"}}, {{"sentences": [3, 3], "role": "action", "topic": "asking for photo editing laptop"}}, {{"sentences": [4, 5], "role": "outcome", "topic": "where to stay in Kyoto"}}, {{"sentences": [6, 7], "role": "outcome", "topic": "laptop recommendation for photo editing"}}]

Sentences
{sentences}

Return only the JSON list for these sentences, one object per segment in order. "sentences" is [first, last] sentence number of the segment; segments must cover all sentences without gaps.
Output
"""

MAX_SENTS = 60          # sentences per LLM call; longer rounds are processed in windows
MAX_SENT_CHARS = 400    # very long "sentences" (code, tables) are truncated in the prompt only


def seg_prompt(h, sents):
    lines = []
    for n, (t, s, e) in enumerate(sents, 1):
        txt = h.turns[t].text[s:e].replace("\n", " ")
        if len(txt) > MAX_SENT_CHARS:
            txt = txt[:MAX_SENT_CHARS] + " ..."
        lines.append(f"[{n}] ({h.turns[t].speaker}) {txt}")
    return SEG_PROMPT.format(sentences="\n".join(lines))


def parse_segments(out, n):
    """LLM output -> sorted list of (start0, role, topic). Robust to code fences,
    trailing text, out-of-range or duplicate starts. None if unparseable."""
    items = []
    for m in re.finditer(r"\{[^{}]*\}", out):  # object by object: survives truncated output
        try:
            items.append(json.loads(m.group(0)))
        except json.JSONDecodeError:
            continue
    segs = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        try:
            rng = it.get("sentences", it.get("start"))
            s = int(rng[0] if isinstance(rng, list) else rng) - 1
        except (TypeError, ValueError, IndexError):
            continue
        if 0 <= s < n and s not in segs:
            role = str(it.get("role", "other")).lower().strip()
            segs[s] = (role if role in ROLES else "other", str(it.get("topic", ""))[:80])
    if not segs:
        return None
    if 0 not in segs:  # first segment always starts at sentence 1
        first = min(segs)
        segs[0] = segs.pop(first)
    return sorted((s, r, t) for s, (r, t) in segs.items())


def llm_segment_round(h, sents, ctx: Ctx):
    """-> list of (sentences, role, topic)."""
    out = []
    for w in range(0, len(sents), MAX_SENTS):
        win = sents[w:w + MAX_SENTS]
        ctx.stats["llm_calls"] += 1
        out_text = ctx.llm.complete(seg_prompt(h, win), max_tokens=seg_max_tokens(win), tag="segment")
        segs = parse_segments(out_text, len(win))
        if segs is None:
            ctx.stats["llm_parse_fail"] += 1
            segs = [(0, "other", "")]
        parts = cut(win, [s for s, _, _ in segs])
        out += [(p, r, t) for p, (_, r, t) in zip(parts, segs)]
    return out


def seg_max_tokens(win):
    return 80 + 45 * len(win)


def llm_jobs(h):
    """All (prompt, max_tokens) segmentation jobs for a history, for parallel prefetch."""
    jobs = []
    for ids in rounds(h).values():
        sents = round_sentences(h, ids)
        for w in range(0, len(sents), MAX_SENTS):
            win = sents[w:w + MAX_SENTS]
            jobs.append((seg_prompt(h, win), seg_max_tokens(win)))
    return jobs


def llm_topical(h, ctx: Ctx, with_role=False):
    units = []
    for ids in rounds(h).values():
        sents = round_sentences(h, ids)
        if not sents:
            continue
        for part, role, topic in llm_segment_round(h, sents, ctx):
            u = _unit(h, group_spans(part), role=role, topic=topic)
            if with_role:
                u.key = f"{role} | {topic} | {u.text}"
            units.append(u)
    return units


# ------------------------------------------------------------------ registry

SEGMENTERS = {
    "session": lambda h, ctx: by_group(h, lambda t, i: t.session),
    "round": lambda h, ctx: by_group(h, lambda t, i: (t.session, t.round)),
    "turn": lambda h, ctx: by_group(h, lambda t, i: i),
    "fixed128": lambda h, ctx: fixed(h),
    "sentence": lambda h, ctx: sentences(h),
    "oracle": lambda h, ctx: oracle(h),
    "texttile": texttile,
    "llm": llm_topical,
    "llm_role": lambda h, ctx: llm_topical(h, ctx, with_role=True),
}
LLM_SEGMENTERS = {"llm", "llm_role"}


def segment(h, name, ctx: Ctx | None = None):
    units = [u for u in SEGMENTERS[name](h, ctx) if u.text.strip()]
    for u in units:
        u.tokens = ntok(u.text)
        u.key = u.key or u.text
    return units


# ------------------------------------------------------------------ segmentation quality vs oracle

def boundary_quality(h, units):
    """Compare a segmentation with the oracle blocks, inside rounds only.
    boundary P/R/F1: boundaries = char offsets where a new node starts within a turn
    (turn starts excluded, they are free). fragmentation: share of oracle blocks
    split over >1 node. purity: token-weighted share of each node that lies in its
    majority oracle block."""
    def starts(spans_list):
        b = set()
        for spans in spans_list:
            t, s, _ = min(spans)
            if s > 0:
                b.add((t, s))
        return b

    gold_b = starts(h.oracle_blocks)
    pred_b = starts([u.spans for u in units])
    tol = lambda x, S: any(t == x[0] and abs(s - x[1]) <= 12 for t, s in S)  # slack: whitespace, stray fragments
    tp_p = sum(tol(x, gold_b) for x in pred_b)
    tp_r = sum(tol(x, pred_b) for x in gold_b)
    P = tp_p / len(pred_b) if pred_b else 1.0
    R = tp_r / len(gold_b) if gold_b else 1.0
    F = 2 * P * R / (P + R) if P + R else 0.0

    def overlap(a, b):
        return sum(max(0, min(e1, e2) - max(s1, s2))
                   for t1, s1, e1 in a for t2, s2, e2 in b if t1 == t2)

    size = lambda spans: sum(e - s for _, s, e in spans)
    ov = np.array([[overlap(u.spans, blk) for blk in h.oracle_blocks] for u in units], dtype=float)
    block_size = np.array([size(b) for b in h.oracle_blocks], dtype=float)
    unit_size = np.array([size(u.spans) for u in units], dtype=float)
    # a block is fragmented if no single node holds >= 90% of it
    fragmentation = float(np.mean(ov.max(0) / np.maximum(block_size, 1) < 0.9))
    purity = float(ov.max(1).sum() / max(unit_size.sum(), 1))
    return {"boundary_p": P, "boundary_r": R, "boundary_f1": F,
            "fragmentation": fragmentation, "purity": purity}
