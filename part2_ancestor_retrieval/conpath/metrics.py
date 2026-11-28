"""Evidence coverage (unit level) and QA scores (SQuAD-style EM / F1 against answer + aliases)."""
import re
import string
from collections import Counter


def evidence(ep, chosen):
    hit = set(ep.gold) & set(chosen)
    return {"evidence_recall": len(hit) / len(ep.gold), "full_chain": float(hit == set(ep.gold))}


def normalize(s):
    s = s.lower()
    s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def qa(pred, ep):
    golds = [ep.answer] + list(ep.aliases)
    return {"em": float(max(normalize(pred) == normalize(g) for g in golds)),
            "f1": max(f1(pred, g) for g in golds)}
