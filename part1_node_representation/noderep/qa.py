"""Downstream QA: does the selected memory let the (fixed) acting model answer?

Context = selected nodes in chronological order, each with its provenance header.
MuSiQue-mix is scored with EM/F1 against answer + aliases. LongMemEval answers are
free-form, so they are scored with an LLM judge following the per-type judging
rules of the LongMemEval paper (simplified prompts)."""
import re

from .metrics import qa_scores

ANSWER_PROMPT = """Below are excerpts from the memory of an AI assistant, in chronological order.

{context}

{date}Question: {question}
Answer the question using the memory. Reply with the answer only (a few words or one short sentence). If the memory does not contain the answer, give your best guess."""

JUDGE = {
    "default": "Does the response contain the correct answer? Answer yes if it is equivalent to or contains all the information of the correct answer. A response with only a subset of the information is not correct.",
    "temporal-reasoning": "Does the response contain the correct answer? Answer yes if it is equivalent to or contains the correct answer. Do not penalise off-by-one errors in the number of days, weeks or months.",
    "knowledge-update": "Does the response contain the correct answer? The response may also mention earlier, outdated information; answer yes as long as the updated answer is given as the answer.",
    "single-session-preference": "The 'correct answer' is a rubric describing the desired personalised response. Answer yes if the response satisfies the rubric, i.e. it correctly uses the user's personal information.",
}
JUDGE_PROMPT = """{rule}

Question: {question}
Correct answer: {answer}
Response: {response}

Answer yes or no only."""


def render(h, selected):
    """Chronological context with provenance headers; overlapping nodes merged."""
    spans = sorted({sp for u in selected for sp in u.spans})
    merged = []
    for t, s, e in spans:
        if merged and merged[-1][0] == t and s <= merged[-1][2]:
            merged[-1][2] = max(merged[-1][2], e)
        else:
            merged.append([t, s, e])
    lines, last = [], None
    for t, s, e in merged:
        turn = h.turns[t]
        head = f"[{turn.date + ', ' if turn.date else ''}session {turn.session}, round {turn.round}, {turn.speaker}]"
        text = turn.text[s:e].strip()
        if head == last:
            lines[-1] += " ... " + text
        else:
            lines.append(f"{head} {text}")
            last = head
    return "\n".join(lines)


def answer_job(h, selected):
    date = f"Current date: {h.meta['question_date']}\n" if h.meta.get("question_date") else ""
    return ANSWER_PROMPT.format(context=render(h, selected) or "(empty)", date=date, question=h.query), 64


def judge_job(h, response):
    rule = JUDGE.get(h.meta.get("type"), JUDGE["default"])
    return JUDGE_PROMPT.format(rule=rule, question=h.query, answer=h.answer, response=response), 4


def is_extractive(h):
    return bool(h.meta.get("m"))  # MuSiQue-mix


def score_many(llm, items):
    """items: list of (History, selected units) -> list of score dicts. All answer
    calls are sent in parallel, then all judge calls."""
    jobs = [answer_job(h, sel) for h, sel in items]
    llm.prefetch(jobs)
    preds = [llm.complete(p, mt, tag="qa").strip() for p, mt in jobs]
    out = [None] * len(items)
    judge = [(i, judge_job(h, preds[i])) for i, (h, _) in enumerate(items) if not is_extractive(h)]
    llm.prefetch([j for _, j in judge])
    for i, (p, mt) in judge:
        out[i] = {"pred": preds[i], "judge": float(bool(re.match(r"\s*yes", llm.complete(p, mt, tag="judge"), re.I)))}
    for i, (h, _) in enumerate(items):
        if is_extractive(h):
            out[i] = {"pred": preds[i], **qa_scores(preds[i], [h.answer, *h.aliases])}
    return out


def score(llm, h, selected):
    return score_many(llm, [(h, selected)])[0]
