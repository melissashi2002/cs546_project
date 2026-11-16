"""Span-level coverage of gold evidence by a selected set of units."""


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
