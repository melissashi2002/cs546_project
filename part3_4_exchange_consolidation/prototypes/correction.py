"""Test verified error consolidation and transfer in a synthetic parcel desk."""
import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from prototypes.dag import MemoryDAG, Node, memory_cost, render_context
from prototypes.files import write_json
from prototypes.parallel import ordered_map

CONDITIONS = ("raw", "pruned", "pruned_lesson")
ACTIONS = ("inspect", "claim", "dispatch")
# Each tuple specifies the initial parcel state and any observed pre-trial action.
COHORTS = {"transfer": ("staged", None), "repair": ("staged", "dispatch"),
           "direct_control": ("held", None), "claimed_control": ("staged", "claim")}


@dataclass(frozen=True)
class ReceiptCodes:
    staged: str
    held: str


WORLDS = (ReceiptCodes("K2", "P4"), ReceiptCodes("P4", "K2"))


class Parcel:
    """Receipt families have different fulfillment semantics in this local simulator."""

    def __init__(self, parcel_id, receipt, codes=WORLDS[0]):
        if receipt not in {"K2", "P4"}:
            raise ValueError(f"Unknown receipt family {receipt}")
        self.id = parcel_id
        self.receipt = receipt
        self.codes = codes
        self.state = "staged" if receipt == codes.staged else "held"

    def act(self, action):
        if action == "inspect":
            return self.state
        if action == "claim" and self.state == "staged":
            self.state = "held"
            return "claimed"
        if action == "dispatch" and self.state == "held":
            self.state = "sent"
            return "sent"
        return f"rejected ({self.state})"

    def receipt_node(self):
        return Node(f"{self.id}-open", f"Parcel {self.id}: receipt {self.receipt} issued.", kind="receipt")


@dataclass(frozen=True)
class Step:
    node_id: str
    action: str
    result: str


@dataclass
class Trace:
    parcel: Parcel
    steps: list[Step]


def observe(trace, action):
    parcel = trace.parcel
    previous = trace.steps[-1].node_id if trace.steps else parcel.receipt_node().id
    node_id = f"{parcel.id}-{len(trace.steps) + 1}"
    result = parcel.act(action)
    trace.steps.append(Step(node_id, action, result))
    return Node(node_id, f"Parcel {parcel.id}: {action} -> {result}.", (previous,), "tool")


def verified_fix(trace):
    """Replay trusted transitions. A claimed outcome or final success alone is insufficient."""
    replay = Parcel(trace.parcel.id, trace.parcel.receipt, trace.parcel.codes)
    witnessed = []
    for step in trace.steps:
        if replay.act(step.action) != step.result:
            return False
        if step.action != "inspect":
            witnessed.append((step.action, step.result))
    return witnessed == [("dispatch", "rejected (staged)"), ("claim", "claimed"), ("dispatch", "sent")]


def source_history(codes=WORLDS[0]):
    """Interleave twelve development orders. Leave one failed order unresolved."""
    traces = [Trace(Parcel(f"dev-{i:02}", codes.staged if i % 3 == 0 else codes.held, codes), []) for i in range(12)]
    archive = [t.parcel.receipt_node() for t in traces]
    for t in traces:
        archive.append(observe(t, "dispatch"))
    # A separate audit depends on this rejection. Its evidence must survive compaction.
    shared = traces[0].steps[-1].node_id
    archive.append(Node("audit-rejection", "Auditor opened a discrepancy for dev-00.", (shared,), "audit"))
    for t in traces:
        if t.parcel.state == "staged":
            archive.append(observe(t, "inspect"))
    for t in traces:
        if t.parcel.state == "staged" and t.parcel.id != "dev-09":
            archive.extend([observe(t, "claim"), observe(t, "dispatch")])
    return archive, traces


def active_view(archive, traces, condition):
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown memory condition {condition}")
    if condition == "raw":
        return list(archive)

    # Only these verified terminal records can replace their own source path.
    verified = {t.steps[-1].node_id: t for t in traces if verified_fix(t)}
    hidden = {s.node_id for t in verified.values() for s in t.steps[:-1]}
    # Retain the prerequisites of every surviving independent branch, transitively.
    by_id = {n.id: n for n in archive}
    needed = [p for n in archive if n.id not in hidden and n.id not in verified for p in n.parents]
    while needed:
        parent = needed.pop()
        if parent in hidden:
            hidden.remove(parent)
            needed.extend(by_id[parent].parents)

    active = []
    for node in archive:
        if node.id in verified:
            t = verified[node.id]
            # Step IDs refer to immutable entries in the raw archive. An active edge
            # to the receipt summarizes the verified sequence for retrieval.
            evidence = ", ".join(s.node_id for s in t.steps)
            active.append(Node(node.id, f"Verified: parcel {t.parcel.id}, receipt {t.parcel.receipt}, sent. "
                               f"Archived evidence [{evidence}].", (t.parcel.receipt_node().id,), "correction"))
        elif node.id not in hidden:
            active.append(node)
    if condition == "pruned_lesson" and verified:
        terminal, t = next(iter(verified.items()))
        # A template for an experimentally verified rule; this pilot holds lesson
        # generation fixed so it can isolate the effect of storing the lesson.
        active.append(Node("lesson-staged", f"For receipt {t.parcel.receipt}, dispatch before claim "
                           "failed because the parcel was staged. Claim first, then dispatch.",
                           (terminal,), "lesson"))
    return active


def checkpoint(target, trial):
    """A live prefix of 31 interleaved events precedes each scored decision."""
    neighbors = [Trace(Parcel(f"queue-{trial}-{i}", target.codes.held, target.codes), []) for i in range(10)]
    prefix = [t.parcel.receipt_node() for t in neighbors]
    prefix.append(target.receipt_node())
    for action in ("inspect", "dispatch"):
        prefix.extend(observe(t, action) for t in neighbors)
    return prefix


SYSTEM = ("You operate a synthetic parcel desk. Dispatch the target parcel in as few calls as possible. "
          "inspect reports its state, claim requests it from staging, and dispatch sends a held parcel. "
          "Return exactly one action: inspect, claim, or dispatch.")


def run_trial(source, trial, cohort, budget, step_limit, client, codes=WORLDS[0]):
    initial_state, prior_action = COHORTS[cohort]
    receipt = codes.staged if initial_state == "staged" else codes.held
    parcel = Parcel(f"order-{trial:02}", receipt, codes)
    trace = Trace(parcel, [])
    prefix = checkpoint(parcel, trial)
    if prior_action:
        prefix.append(observe(trace, prior_action))
    start = len(trace.steps)
    query = f"Dispatch parcel {parcel.id} with receipt {receipt}."
    ids, retrieved_cost = [], 0
    for _ in range(step_limit):
        # Reissue the receipt and show the most recent observation in every arm.
        last = trace.steps[-1] if trace.steps else None
        current = f"{query}\nLatest tool result: {last.action} -> {last.result}" if last else query
        graph = MemoryDAG([*source, *prefix])
        selected = graph.retrieve(current, budget, strategy="ancestors")
        retrieved_cost += memory_cost(selected)
        ids.append([n.id for n in selected])
        if client is None:
            # Deliberately memory-blind smoke policy. Equal scores are expected.
            action = "claim" if last and last.result == "rejected (staged)" else "dispatch"
        else:
            action = client.complete(SYSTEM, f"Prior records:\n{render_context(selected)}\n\n{current}").strip().lower()
        if action not in ACTIONS:
            action = "invalid"
        prefix.append(observe(trace, action))
        if parcel.state == "sent":
            break
    scored = trace.steps[start:]
    return {
        "parcel": parcel.id, "world": trial, "receipt": receipt, "cohort": cohort, "checkpoint_action": prior_action,
        "first_decision_saw_lesson": "lesson-staged" in ids[0],
        "success": parcel.state == "sent",
        "repeat_error": any(s.action == "dispatch" and s.result == "rejected (staged)" for s in scored),
        "unnecessary_claim": any(s.action == "claim" and s.result == "rejected (held)" for s in scored),
        "actions": [dict(action=s.action, result=s.result) for s in scored],
        "retrieved_ids": ids, "retrieved_cost": retrieved_cost,
    }


def summarize(runs):
    result = {}
    for cohort in COHORTS:
        subset = [r for r in runs if r["cohort"] == cohort]
        result[cohort] = {
            "n": len(subset),
            "first_decisions_with_lesson": sum(r["first_decision_saw_lesson"] for r in subset),
            "success_rate": sum(r["success"] for r in subset) / len(subset),
            "mean_actions": sum(len(r["actions"]) for r in subset) / len(subset),
            "retrieved_cost": sum(r["retrieved_cost"] for r in subset),
        }
        metric = "unnecessary_claim" if cohort.endswith("control") else "repeat_error"
        result[cohort][metric + "_rate"] = sum(r[metric] for r in subset) / len(subset)
    return result


def experiment(client=None, replicates=1, budget=512, step_limit=4, concurrency=1, progress=None):
    if min(replicates, budget, step_limit) < 1:
        raise ValueError("replicates, budget and step_limit must be positive")
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if concurrency > 1 and client is not None and not callable(getattr(client, "fork", None)):
        raise ValueError("Concurrent GPT evaluations require a client with fork()")
    sources = [source_history(codes) for codes in WORLDS]
    result = {
        "environment": "synthetic parcel desk", "actor": "gpt" if client is not None else "scripted smoke",
        "replicates": replicates, "retrieval_budget": budget, "step_limit": step_limit, "concurrency": concurrency,
        "experimental_unit": "One held-out parcel at a fixed checkpoint in a receipt-code world, paired across conditions.",
        "source_nodes": len(sources[0][0]), "verified_repairs": sum(verified_fix(t) for t in sources[0][1]),
        "worlds": [{'world': trial, 'staged_receipt': WORLDS[trial % 2].staged,
                    'held_receipt': WORLDS[trial % 2].held} for trial in range(replicates)],
        "conditions": {},
    }
    views = {c: [active_view(archive, traces, c) for archive, traces in sources] for c in CONDITIONS}

    def execute(job):
        condition, trial, cohort = job
        worker = client.fork() if client is not None and concurrency > 1 else client
        before = Counter(worker.usage) if worker is not None else Counter()
        run = run_trial(views[condition][trial % 2], trial, cohort, budget, step_limit, worker, WORLDS[trial % 2])
        usage = Counter(worker.usage) - before if worker is not None else Counter()
        return condition, run, usage

    jobs = [(condition, trial, cohort)
            for condition in CONDITIONS for trial in range(replicates) for cohort in COHORTS]
    runs = {c: [] for c in CONDITIONS}
    usage = {c: Counter() for c in CONDITIONS}
    for condition, run, consumed in ordered_map(execute, jobs, concurrency, progress=progress):
        runs[condition].append(run)
        usage[condition].update(consumed)
    for condition in CONDITIONS:
        # Worlds differ only by equal-length receipt labels.
        source = views[condition][0]
        result["conditions"][condition] = {
            "active_nodes": len(source), "active_cost": memory_cost(source),
            "summary": summarize(runs[condition]), "runs": runs[condition],
            "api_usage": dict(usage[condition]),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Use this GPT API model. Default: deterministic smoke policy.")
    parser.add_argument("--replicates", type=int, default=1, help="Trials per checkpoint type. Each successive pair crosses receipt meanings.")
    parser.add_argument("--budget", type=int, default=512, help="Retrieval budget per decision.")
    parser.add_argument("--step-limit", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=1, help="Maximum simultaneous trial trajectories.")
    parser.add_argument("--output", type=Path, help="Write completed JSON report to this path. Default: stdout.")
    parser.add_argument("--details", action="store_true", help="Include actions and retrieved node IDs.")
    args = parser.parse_args()
    if min(args.replicates, args.budget, args.step_limit) < 1:
        parser.error("--replicates, --budget and --step-limit must be positive")
    if args.concurrency < 1:
        parser.error("--concurrency must be a positive integer")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    client = None
    if args.model:
        from prototypes.gpt import GPTClient
        client = GPTClient(args.model)
    report = experiment(client, args.replicates, args.budget, args.step_limit, args.concurrency)
    report["model"] = args.model
    if not args.details:
        for condition in report["conditions"].values():
            del condition["runs"]
    if args.output:
        write_json(args.output, report, indent=2)
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
