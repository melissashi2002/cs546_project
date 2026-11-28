"""Span-level coverage of gold evidence by the selected context, and QA scores."""
import re
import string
from collections import Counter


def coverage(h, selected, hit_frac=0.8):
    """selected: list of Units handed to the model.
    evidence_recall  share of gold spans >= hit_frac covered (sentence gold)
    token_recall     share of gold characters covered (turn gold)
    all_hit          every gold span covered
    precision        share of context characters that are gold"""
    by_turn = {}
    for u in selected:
        for t, s, e in u.spans:
            by_turn.setdefault(t, []).append((s, e))

    def covered(t, s, e):
        marks = bytearray(e - s)
        for a, b in by_turn.get(t, []):
            for x in range(max(a, s), min(b, e)):
                marks[x - s] = 1
        return sum(marks)

    cov = [covered(t, s, e) for t, s, e in h.gold]
    hits = [c >= hit_frac * (e - s) for c, (t, s, e) in zip(cov, h.gold)]
    gold_chars = sum(e - s for _, s, e in h.gold)
    ctx_chars = sum(e - s for u in selected for _, s, e in u.spans)
    return {
        "evidence_recall": sum(hits) / len(hits),
        "token_recall": sum(cov) / gold_chars if gold_chars else 0.0,
        "all_hit": float(all(hits)),
        "precision": sum(cov) / ctx_chars if ctx_chars else 0.0,
    }


# ------------------------------------------------------------------ QA (SQuAD-style)

def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return 0.0
    P, R = common / len(p), common / len(g)
    return 2 * P * R / (P + R)


def qa_scores(pred, answers):
    return {"em": max(float(normalize(pred) == normalize(a)) for a in answers),
            "f1": max(f1(pred, a) for a in answers)}
