"""Replay a source worker once and evaluate later queries under four memory policies."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json

from prototypes.dag import MemoryDAG, Node, build_dag
from prototypes.handoff import request_text, usage_since, visible_node
from prototypes.parallel import ordered_map
from prototypes.reuse_checkpoints import Checkpoints, digest, protocol_id
from prototypes.reuse_scores import ARMS, aggregate, answer_followup
from prototypes.subgraph import flat_handoff, merge_subgraph, select_paths
from prototypes.worker_artifacts import WorkerArtifact, WorkerStep, make_artifact


@dataclass(frozen=True)
class Probe:
    task_id: str
    source: int
    target: int


def require_scoring_inputs(task_id, source, target):
    observed, reference = source.get("observation"), target.get("answer")
    if not isinstance(observed, str) or not observed.strip():
        raise ValueError(f"{task_id} T{source['turn']} lacks a logged source observation. "
                         "Supply a task prepared with a rollout or use reuse_orders.")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError(f"{task_id} T{target['turn']} lacks an evaluation reference")
    if target.get("score_mode", "judge") not in ("exact", "judge"):
        raise ValueError(f"Unknown scoring mode at {task_id} T{target['turn']}")


def plan(tasks, *, checkpoints=None, from_turn=None, pairs=None, live=False):
    """Choose one source per target by default. Prerequisite labels select probes only."""
    if not tasks or len({task["task_id"] for task in tasks}) != len(tasks):
        raise ValueError("Supply one or more tasks with distinct task IDs")
    if sum(x is not None for x in (pairs, checkpoints, from_turn)) > 1:
        raise ValueError("Choose one of explicit source-target pairs, checkpoints or from_turn")
    if pairs is not None and len(tasks) != 1:
        raise ValueError("Explicit source-target pairs require one task")
    if from_turn is not None and (type(from_turn) is not int or from_turn < 1):
        raise ValueError("from_turn must be positive")
    plans = []
    for task in tasks:
        task_id = task["task_id"]
        by_id = {turn["turn"]: turn for turn in task["turns"]}
        ids = list(by_id)
        if (not ids or len(by_id) != len(task["turns"]) or ids != sorted(ids)
                or any(type(i) is not int or i < 1 for i in ids)):
            raise ValueError(f"{task_id} needs distinct positive turns in chronological order")
        for turn in by_id.values():
            if any(p not in by_id or p >= turn["turn"] for p in turn["parents"]):
                raise ValueError(f"Invalid prerequisite at {task_id} T{turn['turn']}")
        chosen = []
        if pairs is not None:
            chosen = list(pairs)
        else:
            targets = (list(checkpoints) if checkpoints is not None
                       else [i for i in ids if i >= (from_turn or 11)])
            for target in targets:
                if target not in by_id:
                    raise ValueError(f"Missing {task_id} T{target}")
                # The initial setup has no prior path to hand off. Exclude that
                # source from automatic selection, with explicit pairs as an override.
                candidates = set(by_id[target]["parents"]) - {ids[0]}
                if candidates:
                    chosen.append((max(candidates), target))
                elif checkpoints is not None:
                    raise ValueError(f"No noninitial labeled source for {task_id} T{target}")
        if not chosen or len(set(chosen)) != len(chosen):
            raise ValueError(f"Expected distinct, nonempty source-target pairs in {task_id}")
        for source, target in chosen:
            if source not in by_id or target not in by_id or source >= target:
                raise ValueError(f"Invalid source or target in {task_id}: {source} -> {target}")
            if live:
                require_scoring_inputs(task_id, by_id[source], by_id[target])
            plans.append(Probe(task_id, source, target))
    return plans


def public_turn(turn, hidden_source):
    if turn["turn"] == hidden_source:
        return Node(f"T{hidden_source}", request_text(turn), kind="turn")
    return visible_node(turn)


def dispatch_root(nodes, source):
    """Use the turn in the main conversation as the worker's entry, exactly once."""
    old, new = nodes[0].id, f"T{source}"
    return (replace(nodes[0], id=new),
            *(replace(n, parents=tuple(new if p == old else p for p in n.parents)) for n in nodes[1:]))


class _WorkerFailure(Exception):
    def __init__(self, original):
        self.details = {"error_type": type(original).__name__}
        status = getattr(original, "status_code", None)
        if type(status) is int and 100 <= status <= 599:
            self.details["http_status"] = status


def _worker_call(isolate, fn, *args, **kwargs):
    if not isolate:
        return fn(*args, **kwargs)
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        # A failed model invocation belongs to this job. Checkpoint validation,
        # storage failures and programming errors outside model calls still propagate.
        raise _WorkerFailure(exc) from None


def freeze(task, source, last_target, budget, client, checkpoints=None, isolate=False):
    # Build common history with the source observation masked *before* any edge inference.
    # build_dag only reads each node's prefix. Later records never enter the source handoff.
    history = [t for t in task["turns"] if t["turn"] < last_target]
    idx = next(i for i, t in enumerate(history) if t["turn"] == source)
    base = build_dag(public_turn(t, source) for t in history)
    prefix = MemoryDAG(base.nodes[:idx])
    turn = history[idx]
    request = request_text(turn)
    handoff = select_paths(prefix, request, budget)
    observation = turn.get("observation")
    # A standard LongDS rollout only records the public solution, not a tool trace.
    # In that case even the flat-final arm gets the entire recorded solution verbatim.
    published = turn.get("published_result", observation)
    key = ("sources", task["task_id"], source)
    inputs = (request, handoff.text, budget, observation, published)
    stored = checkpoints.get(key, inputs) if checkpoints else None
    if stored is None:
        artifact = _worker_call(isolate, make_artifact, request, handoff.text, observation,
                                final_result=published, client=client)
    else:
        artifact = WorkerArtifact(tuple(WorkerStep(s["key"], s["text"], tuple(s["parents"]))
                                        for s in stored["steps"]), stored["answer"],
                                  tuple(stored["answer_parents"]), stored["mode"])
    worker_nodes = dispatch_root(artifact.nodes(source, request), source)
    linked = merge_subgraph(prefix, handoff, worker_nodes)
    returned = linked.nodes[idx:]
    record = {
        "task_id": task["task_id"], "source_turn": source, "mode": artifact.mode,
        "evidence": ("no_observation" if not observation else
                     "separate_observation_and_final" if "published_result" in turn else
                     "logged_solution_only"),
        "source_memory_budget": budget, "source_memory_cost": handoff.cost,
        "source_handoff": handoff.text, "source_paths": handoff.paths,
        "source_endpoints": handoff.endpoints, "worker_nodes": [asdict(n) for n in returned],
    }
    record["artifact_sha256"] = hashlib.sha256(json.dumps(
        record, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    suffix = tuple((t["turn"], n) for t, n in zip(history[idx+1:], base.nodes[idx+1:]))
    if checkpoints and stored is None:
        checkpoints.save(key, inputs, asdict(artifact))
    return record, prefix.nodes, returned, suffix


def run(tasks, plans, *, budgets, source_budget, client=None, concurrency=1,
        progress=None, save_sources=None, checkpoint_dir=None, checkpoint_store=None,
        on_job_error=None):
    """Report model usage for this invocation. Completed disk checkpoints avoid replay.

    A request already sent to the provider can be repeated if interrupted before
    the completed source or graded row was written. The caller owns the run lock.
    """
    if (not plans or not budgets or len(set(budgets)) != len(budgets)
            or any(type(b) is not int or b < 1 for b in (*budgets, source_budget))):
        raise ValueError("Use nonempty plans and distinct positive downstream budgets and a positive source budget")
    by_task = {task["task_id"]: task for task in tasks}
    turns = {k: {t["turn"]: t for t in task["turns"]} for k, task in by_task.items()}
    latest = {}
    for probe in plans:
        if client is not None:
            by_id = turns[probe.task_id]
            require_scoring_inputs(probe.task_id, by_id[probe.source], by_id[probe.target])
        key = probe.task_id, probe.source
        latest[key] = max(probe.target, latest.get(key, 0))
    jobs = [(p, b, arm) for p in plans for b in budgets for arm in ARMS]
    checkpoints = checkpoint_store
    if checkpoints is not None and checkpoint_dir is not None:
        raise ValueError("Provide either a checkpoint store or a checkpoint directory")
    if checkpoint_dir is not None:
        if len(set(plans)) != len(plans):
            raise ValueError("Checkpointed reuse requires distinct probes")
        if client is not None and not getattr(client, "model", None):
            raise ValueError("Checkpointed model runs require an explicit model ID")
        identity = {"model": getattr(client, "model", None), "protocol": protocol_id(),
                    "tasks_sha256": digest(tasks), "probes": [asdict(p) for p in plans],
                    "budgets": list(budgets), "source_budget": source_budget, "arms": list(ARMS)}
        keys = [("sources", *key) for key in latest]
        keys += [("rows", p.task_id, p.source, p.target, b, arm) for p, b, arm in jobs]
        checkpoints = Checkpoints(checkpoint_dir, identity, keys)
    initial_usage = dict(client.usage) if client else {}

    def make(key):
        task_id, source = key
        try:
            return freeze(by_task[task_id], source, latest[key], source_budget, client, checkpoints,
                          isolate=on_job_error is not None)
        except _WorkerFailure as exc:
            on_job_error({"phase": "source", "task_id": task_id, "source_turn": source, **exc.details})
            return None

    frozen = {key: result for key, result in zip(latest, ordered_map(make, latest, concurrency))
              if result is not None}
    records = [parts[0] for parts in frozen.values()]
    if save_sources is not None:
        save_sources(records)
    source_usage = usage_since(client, initial_usage)

    def evaluate(job):
        probe, budget, arm = job
        key = (probe.task_id, probe.source)
        if key not in frozen:
            return None
        record, prefix, nodes, suffix = frozen[key]
        entry, final = nodes[0], nodes[-1]
        tail = [n for number, n in suffix if number < probe.target]
        visible = {"no_return": (entry,), "flat_final": (entry, final)}.get(arm, nodes)
        timeline = (*prefix, *visible, *tail)
        target = turns[probe.task_id][probe.target]
        query = request_text(target)
        if arm == "dag_all":
            handoff = select_paths(MemoryDAG(timeline), query, budget)
        else:
            handoff = flat_handoff(MemoryDAG(replace(n, parents=()) for n in timeline), query, budget)
        delivered = [n.id for n in handoff.nodes]
        intermediate = [n.id for n in nodes[1:-1] if n.id in delivered]
        row = {
            "task_id": probe.task_id, "source_turn": probe.source, "target_turn": probe.target,
            "arm": arm, "budget": budget, "artifact_sha256": record["artifact_sha256"],
            "available_ids": [n.id for n in timeline], "selected_ids": delivered,
            "paths": handoff.paths, "handoff_text": handoff.text, "handoff_cost": handoff.cost,
            "delivered_intermediate_ids": intermediate, "delivered_final": final.id in delivered,
        }
        key = ("rows", probe.task_id, probe.source, probe.target, budget, arm)
        inputs = (row.copy(), query, target.get("answer"), target.get("score_mode", "judge"))
        cached = checkpoints.get(key, inputs) if checkpoints else None
        if cached is not None:
            # JSON arrays in the persisted path descriptions correspond to tuples in memory.
            cached = dict(cached, paths=tuple(tuple(path) for path in cached["paths"]))
            return cached
        if client:
            try:
                row["worker"] = _worker_call(on_job_error is not None, answer_followup,
                                             client, query, handoff, target["answer"],
                                             score_mode=target.get("score_mode", "judge"))
            except _WorkerFailure as exc:
                on_job_error({"phase": "answer_or_grade", "task_id": probe.task_id,
                              "source_turn": probe.source, "target_turn": probe.target,
                              "budget": budget, "arm": arm, **exc.details})
                return None
        if checkpoints:
            checkpoints.save(key, inputs, row)
        return row

    if on_job_error is None:
        rows = ordered_map(evaluate, jobs, concurrency, progress)
    else:
        def evaluate_isolated(job):
            row = evaluate(job)
            if row is not None and progress is not None:
                progress()
            return row
        rows = [r for r in ordered_map(evaluate_isolated, jobs, concurrency) if r is not None]
    extra = {"checkpoint_resume": {"restored_sources": checkpoints.restored("sources"),
                                   "restored_rows": checkpoints.restored("rows"),
                                   "api_usage_scope": "this invocation"}} if checkpoints else {}
    return {**extra, "experiment": "subagent_memory_reuse", "model": getattr(client, "model", None),
            "mode": "answer_replay" if client else "offline_delivery",
            "source_count": len(records), "probe_count": len(plans),
            "source_memory_budget": source_budget, "downstream_budgets": list(budgets),
            "source_api_usage": source_usage, "api_usage": usage_since(client, initial_usage),
            "summary": aggregate(rows), "checkpoints": rows}
