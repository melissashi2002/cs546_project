"""Recompute report results from recorded model decisions, or run the controlled tasks live."""
import argparse
from collections import Counter, deque
from contextlib import ExitStack, closing
import hashlib
import json
from pathlib import Path

from prototypes import correction, reuse
from prototypes.files import write_json
from prototypes.gpt import GPTClient
from prototypes.qwen_client import DEFAULT_BASE_URL, QwenClient
from prototypes.reuse_scores import ARMS

DATA = Path(__file__).resolve().parent / "data"
GPT = "gpt-5.4-mini-2026-03-17"
BUDGETS = (1024, 2048)
TARGETS = (14, 16, 18)


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class OrderReplay:
    """Return recorded worker outputs only when the rebuilt memory matches the run."""
    usage = {}

    def __init__(self, task, plans):
        log = read("order_responses.json")
        self.model = log["model"]
        by_turn = {t["turn"]: t for t in task["turns"]}
        index = {(r["turn"], r["budget"], r["arm"]): r for r in log["responses"]}
        self.calls = deque()
        expected = [(p.target, b, a) for p in plans for b in BUDGETS for a in ARMS]
        check(set(index) == set(expected) and len(log["responses"]) == len(expected),
              "Missing or duplicate archived follow-up")
        self.calls.append((reuse.request_text(by_turn[12]), log["source_memory_sha256"],
                           json.dumps(log["source_response"])))
        for key in expected:
            row = index[key]
            self.calls.append((reuse.request_text(by_turn[key[0]]), row["memory_sha256"], row["response"]))

    def complete(self, system, user):
        request, memory_hash, response = self.calls.popleft()
        payload = json.loads(user)
        check(request == payload["current_request"] and sha(payload["prior_memory"]) == memory_hash,
              "A rebuilt order handoff differs from the recorded run")
        return response


def orders(client=None, concurrency=1):
    task = read("orders.json")
    plans = reuse.plan([task], pairs=[(12, t) for t in TARGETS], live=True)
    replay = None if client is not None else OrderReplay(task, plans)
    result = reuse.run([task], plans, budgets=BUDGETS, source_budget=2048, client=client or replay,
                       concurrency=concurrency if client is not None else 1)
    if replay is not None:
        check(not replay.calls, "Unused archived follow-up")
    return result


class Actions:
    def __init__(self, actions):
        self.remaining = deque(actions)

    def complete(self, system, user):
        return self.remaining.popleft()


def parcels(tag, client=None, concurrency=1):
    if client is not None:
        result = correction.experiment(client, replicates=2, budget=512, step_limit=4, concurrency=concurrency)
        result.update(model=client.model, actor=tag)
        return result
    log = read(f"parcel_{tag}.json")
    expected = {(c, i, h) for c in correction.CONDITIONS for i in range(2) for h in correction.COHORTS}
    check(len(log["trials"]) == len(expected) and
          {(r["condition"], r["world"], r["cohort"]) for r in log["trials"]} == expected,
          "Expected all 24 paired parcel trials")
    conditions = {c: {"runs": []} for c in correction.CONDITIONS}
    for row in log["trials"]:
        c, world, cohort = row["condition"], row["world"], row["cohort"]
        codes = correction.WORLDS[world]
        view = correction.active_view(*correction.source_history(codes), c)
        actor = Actions(row["actions"])
        trial = correction.run_trial(view, world, cohort, 512, 4, actor, codes)
        ids = json.dumps(trial["retrieved_ids"], separators=(",", ":"), ensure_ascii=False)
        check(not actor.remaining and sha(ids) == row["retrieval_sha256"],
              f"Parcel trajectory differs from the archive: {tag}, {c}, {world}, {cohort}")
        conditions[c]["runs"].append(trial)
    return {"model": log["model"], "conditions": conditions}


def print_orders(result):
    print("Part 3 | GPT order follow-ups")
    for b in BUDGETS:
        grouped = result["summary"]["by_budget"][str(b)]["arms"]
        counts = [f"{arm} {grouped[arm]['correct_answers']}/{grouped[arm]['graded_answers']}" for arm in ARMS]
        print(f"  {b} tokens | " + " | ".join(counts))


def print_parcels(tag, result):
    print(f"Part 4 | {tag} parcel checkpoints")
    for condition, arm in result["conditions"].items():
        rows = arm["runs"]
        counts = Counter(r["cohort"] for r in rows if r["success"])
        totals = Counter(r["cohort"] for r in rows)
        groups = ", ".join(f"{h} {counts[h]}/{totals[h]}" for h in correction.COHORTS)
        actions = sum(len(r["actions"]) for r in rows)
        print(f"  {condition:14s} {sum(counts.values())}/{len(rows)} success, {actions} actions | {groups}")


def rankings():
    print("Part 4 | recorded LongDS rankings diagnostics")
    rows = []
    for group in read("rankings_events.json"):
        events = group["events"]
        failed = sum(e["exit"] != 0 for e in events)
        printed = sum(e["exit"] == 0 and e["printed"] for e in events)
        print(f"  {group['run']} | {failed}/{len(events)} Python calls failed, "
              f"{printed} successful calls printed output, {group['verified_repairs']} verified repairs")
        rows.append(dict(run=group["run"], calls=len(events), failed=failed, success_with_output=printed,
                         recorded_verified_repairs=group["verified_repairs"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true", help="Request fresh model decisions for a controlled task")
    ap.add_argument("--task", choices=["all", "orders", "parcels", "rankings"], default="all")
    ap.add_argument("--model", choices=["gpt", "qwen"], help="Select a parcel model or the GPT order worker")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Local Qwen vLLM URL")
    ap.add_argument("--concurrency", type=int, help="Fresh run only. Defaults to 10 for GPT and 4 for Qwen")
    ap.add_argument("--output", type=Path, help="Also write detailed results to JSON")
    a = ap.parse_args()
    if a.live and (a.task not in ("orders", "parcels") or not a.model):
        ap.error("--live requires --task orders or parcels and --model gpt or qwen")
    if a.model == "qwen" and a.task == "orders":
        ap.error("Only GPT was evaluated on the order follow-ups")
    if a.concurrency is not None and (not a.live or a.concurrency < 1):
        ap.error("--concurrency requires --live and a positive limit")
    result = {"mode": "fresh_inference" if a.live else "archived_decisions"}
    concurrency = a.concurrency or (4 if a.model == "qwen" else 10)
    with ExitStack() as stack:
        actor = None
        if a.live:
            if a.model == "gpt":
                actor = GPTClient(GPT)
            else:
                actor = stack.enter_context(closing(QwenClient(base_url=a.base_url)))
                actor.check_model()
        if a.task in ("all", "orders") and a.model != "qwen":
            result["orders"] = orders(actor, concurrency)
            print_orders(result["orders"])
        if a.task in ("all", "parcels"):
            for tag in ([a.model] if a.model else ["gpt", "qwen"]):
                result["parcel_" + tag] = parcels(tag, actor, concurrency)
                print_parcels(tag, result["parcel_" + tag])
        if a.task in ("all", "rankings"):
            result["rankings"] = rankings()
    if a.output:
        write_json(a.output, result, indent=2)


if __name__ == "__main__":
    main()
