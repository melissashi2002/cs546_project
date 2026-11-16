"""N0: how much of a round/turn/session is actually evidence? (no LLM, no retrieval)"""
import argparse
import json

import numpy as np
import _path  # noqa: F401  (puts repo root on sys.path)

from noderep.data import RESULTS, load_longmemeval, load_musique_mix, ntok


def density(histories):
    rows = []
    for h in histories:
        session_tok, round_tok = {}, {}
        for t in h.turns:
            n = ntok(t.text)
            session_tok[t.session] = session_tok.get(t.session, 0) + n
            round_tok[(t.session, t.round)] = round_tok.get((t.session, t.round), 0) + n
        for ti, s, e in h.gold:
            turn = h.turns[ti]
            g = ntok(turn.text[s:e])
            rows.append({
                "gold_tokens": g,
                "of_turn": g / ntok(turn.text),
                "of_round": g / round_tok[(turn.session, turn.round)],
                "of_session": g / session_tok[turn.session],
            })
    total = [sum(ntok(t.text) for t in h.turns) for h in histories]
    med = lambda k: round(float(np.median([r[k] for r in rows])), 3)
    return {
        "n_histories": len(histories), "n_gold_sentences": len(rows),
        "history_tokens_mean": round(float(np.mean(total))),
        "gold_sentence_tokens_median": med("gold_tokens"),
        "median_share_of_turn": med("of_turn"),
        "median_share_of_round": med("of_round"),
        "median_share_of_session": med("of_session"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100, help="LongMemEval questions (subset)")
    args = ap.parse_args()
    lme, n_total = load_longmemeval(args.n)
    out = {"longmemeval": density(lme) | {"pool_size": n_total}}
    for m in (1, 2, 4):
        out[f"musique_mix_m{m}"] = density(load_musique_mix(m, n_groups=max(1, 50 // m)))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "n0_density.json").write_text(json.dumps(out, indent=2))
    print(f"{'dataset':<18}{'hist tok':>9}{'gold tok':>9}{'%turn':>8}{'%round':>8}{'%session':>9}")
    for k, v in out.items():
        print(f"{k:<18}{v['history_tokens_mean']:>9}{v['gold_sentence_tokens_median']:>9.0f}"
              f"{v['median_share_of_turn']:>8.2f}{v['median_share_of_round']:>8.2f}{v['median_share_of_session']:>9.3f}")


if __name__ == "__main__":
    main()
