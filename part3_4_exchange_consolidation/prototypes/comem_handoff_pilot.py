"""Prepare or run the CoMemBench pilot with Python-selected paths and model-authored sub-DAGs."""

import argparse
from dataclasses import asdict
import getpass
import os
from pathlib import Path
import subprocess
import sys
import time

from prototypes import comem_handoff as h
from prototypes.comem_inputs import FAMILY, OUTPUT as LEGACY, REV, digest, load, read
from prototypes.comem_memory import ARMS, BUDGETS, compact, dispatch_graph, options_for
from prototypes.comem_pilot import (ActorFailure, Calls, OpenAIActor, batch_lock, comparable,
                                   now, ordered_map, qwen_actor, settings)
from prototypes.files import write_json
from prototypes.qwen_batch import ROOT as PROJECT_ROOT


PROTOCOL = "comem-python-handoff-v2"
OUTPUT = LEGACY.parent / "comem-one-v2"
MODELS = ("gpt", "qwen")


def plan(case, model, budgets):
    if model not in MODELS or not budgets or any(type(b) is not int or b <= 0 for b in budgets):
        raise ValueError("Expected gpt or qwen and positive memory budgets")
    if len(set(budgets)) != len(budgets):
        raise ValueError("Duplicate budget")
    return {"protocol": PROTOCOL, "family": FAMILY, "release": REV, "input_sha256": case["input_sha256"],
            "model": settings(model)["model"], "actor": settings(model), "focal_partition": "P01",
            "arms": list(ARMS), "budgets": list(budgets), "max_format_repairs": 1,
            "wire_memory_cost": "ceil(compact(memory) UTF-8 bytes / 4)",
            "external_edges": "last node of each sent path to returned entry; flat records are singleton inputs"}


def pin(directory, cfg):
    path = directory / "plan.json"
    if path.exists():
        if read(path) != cfg:
            raise ValueError("Existing plan differs. Use a fresh --directory for a different protocol or budget.")
    elif any(p.name != ".batch.lock" for p in directory.iterdir()):
        raise ValueError("A new pilot needs an empty model directory")
    else:
        write_json(path, cfg, indent=2)


def inputs(case, graph, index):
    memory = h.incoming_source(graph, index)
    options, empty = options_for(case, index)
    payload = {"task": case["family"]["nodes"][index-1]["task"], "partition": f"P{index:02d}",
               "memory": h.memory_packet(memory), "candidate_sentences": options,
               "documents_without_selectable_sentences": empty}
    return memory, options, payload


def prepare(case, model, directory, budgets):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    cfg = plan(case, model, budgets)
    pin(directory, cfg)
    graph = dispatch_graph(case)
    dispatches = []
    for i in range(1, 5):
        memory, options, payload = inputs(case, graph, i)
        dispatches.append({"partition": payload["partition"], "paths": memory.paths,
                           "documents": len({o["docid"] for o in options}), "sentences": len(options),
                           "input_sha256": digest(payload)})
    manifest = {"protocol": PROTOCOL, "plan_sha256": digest(cfg), "dispatches": dispatches,
                "registered_conditions": len(ARMS)*len(budgets)}
    write_json(directory / "preparation.json", manifest, indent=2)
    return manifest


def run(case, model, directory, actor, *, budgets=BUDGETS, concurrency=4, notify=print):
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be positive")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    cfg = plan(case, model, budgets)
    pin(directory, cfg)
    cache = Calls(directory, actor, digest(cfg))
    base = dispatch_graph(case)
    start = time.monotonic()
    def call(stage, system, payload, validate):
        return cache.structured(stage, system, payload, validate, feedback_errors=(h.ContractError,))

    def phase(label, count):
        state = {"phase": label, "done": 0, "total": count}
        def publish():
            write_json(directory/"status.json", {**state, "updated_at": now(), "model": model})
            notify(f"{model}  {label}  {state['done']}/{count}")
        def tick():
            state["done"] += 1
            publish()
        publish()
        return tick

    def produce(i):
        memory, options, payload = inputs(case, base, i)
        source = {"partition": f"P{i:02d}", "dispatch_input_sha256": digest(payload),
                  "dispatch_memory": payload["memory"]}
        try:
            (nodes, receipt, report), keys = call("source", h.SOURCE, payload,
                                                 lambda v: h.source_return(v, case, i, options))
            return {**source, "status": "verified", "receipt": receipt, "worker_report": report,
                    "call_keys": keys}, memory, nodes
        except ActorFailure as e:
            return {**source, "status": e.kind, **e.details}, memory, None

    produced = ordered_map(produce, [1, 2, 3, 4], concurrency, progress=phase("evidence workers", 4))
    graph, sources = base, []
    for source, memory, nodes in produced:
        if nodes is not None:
            graph, delta = h.attach_return(graph, memory, nodes)
            source["merge"] = delta
        sources.append(source)
    frozen = {"sources": sources, "nodes": [asdict(n) for n in graph.nodes]}
    write_json(directory/"frozen.json", frozen, indent=2)
    frozen_hash = digest(frozen)
    ready = all(s["status"] == "verified" for s in sources)
    roles = [n["task"] for n in case["family"]["nodes"]]

    def trial(job):
        arm, budget = job
        row = {"arm": arm, "budget": budget, "bundle_valid": False, "delivery_bundle_valid": False,
               "answer_stage": "not_called", "frozen_sha256": frozen_hash}
        trace = {"merges": []}
        def finish(**updates):
            row.update(updates)
            write_json(directory/"conditions"/f"{budget}-{arm}.json", {**row, **trace}, indent=2)
            return row
        if not ready:
            return finish(status="blocked_source")
        try:
            memory = h.incoming_resolver(graph, case["question"], arm, budget)
        except h.MemoryLimit:
            return finish(status="insufficient_memory_budget")
        packet = h.memory_packet(memory)
        ids = [n.id for n in memory.nodes]
        row.update(memory_cost=h.packet_cost(memory), memory_sha256=digest(packet), visible_nodes=ids,
                   paths=packet["paths"], focal_findings_delivered=sum(
                       n.kind=="worker_finding" and n.id.startswith("W1.") for n in memory.nodes))
        trace["resolver_memory"] = packet
        payload = {"task": roles[4], "question": case["question"],
                   "expected_partitions": ["P01", "P02", "P03", "P04"], "memory": packet}
        stage = "resolver"
        try:
            resolver, keys = call(stage, h.RESOLVER, payload, h.resolve_return)
            trace["resolver_report"] = resolver.report
            audit = h.lineage(case, sources, memory, resolver.report["used_node_ids"])
            refs = audit["delivered_receipts"]
            # Only Python's actual, corpus-verified delivery can populate this lineage.
            # Self-reported IDs are independent diagnostics and never set incoming edges.
            published = {k: resolver.report[k] for k in ("entity", "candidate_answer", "rejected_alternatives")}
            published.update(delivered_receipts=refs, reported_used_node_ids=audit["reported_visible_ids"])
            local_graph, delta = h.attach_return(graph, memory, resolver.nodes(5, roles[4], published))
            trace["merges"].append(delta)
            candidate = resolver.report["candidate_answer"]
            strict = (resolver.report["use_report_status"]=="provided" and
                      len(audit["reported_partitions"]) == 4 and not audit["unknown_reported_ids"])
            row.update(candidate=candidate, resolver_calls=keys, delivered_partitions=len(refs),
                       use_report_status=resolver.report["use_report_status"],
                       reported_visible_ids=audit["reported_visible_ids"],
                       unknown_reported_ids=audit["unknown_reported_ids"],
                       reported_partitions=audit["reported_partitions"],
                       focal_finding_citations=audit["focal_finding_citations"],
                       strict_citation_coverage=bool(strict))
            # Deliberately withholding the focal receipt can yield a scorable resolver candidate.
            # A complete provenance bundle still requires every mandatory quotation.
            if len(refs)!=4 or not resolver.report["entity"] or not candidate:
                return finish(status="completed", answer="", answer_stage=(
                    "missing_receipt" if len(refs)!=4 else "empty_candidate"))
            stage = "answer"
            answer_memory = h.incoming_answer(local_graph)
            trace["answer_memory"] = h.memory_packet(answer_memory)
            answer, keys = call(stage, h.ANSWER, {"task":roles[5], "question":case["question"],
                                                 "memory":trace["answer_memory"]}, h.answer_return)
            _, delta = h.attach_return(local_graph, answer_memory, answer.nodes(6, roles[5]))
            trace["merges"].append(delta)
            trace["answer_report"] = answer.report
            text = answer.report["answer"]
            same = bool(text and comparable(text)==comparable(candidate))
            return finish(status="completed", answer=text, answer_calls=keys, answer_stage="called",
                          delivery_bundle_valid=same, bundle_valid=bool(same and strict))
        except ActorFailure as e:
            return finish(status=e.kind, failed_stage=stage, **e.details)

    jobs = [(a,b) for b in budgets for a in ARMS]
    rows = ordered_map(trial, jobs, concurrency, progress=phase("memory conditions", len(jobs)))
    status = "blocked_source" if not ready else (
        "completed" if all(r["status"]=="completed" for r in rows) else "partial")
    result = {**cfg, "status":status, "sources":sources, "rows":rows, "usage":cache.totals(),
              "elapsed_seconds":round(time.monotonic()-start,3), "official_score":None}
    write_json(directory/"run.json", result, indent=2)
    write_json(directory/"status.json", {"phase":status, "model":model, "updated_at":now(),
               "done":sum(r["status"]=="completed" for r in rows), "total":len(rows)})
    return result


def comparison(root):
    lines = ["# CoMemBench handoff pilot", "", "One question. Repeated budgets can deliver identical inputs.",
             "Exact match uses the matched upstream question. The official evaluator is unavailable.", "",
             "| Model | Arm | Budget | Candidate exact | Final exact | Delivery and final exact | Strict completion | Focal findings cited / delivered |",
             "|---|---|---:|---|---|---|---|---:|"]
    def display(v):
        return "yes" if v is True else "no" if v is False else "unscored"
    for model in MODELS:
        path = root/model/"scores.json"
        if not path.exists():
            continue
        scores = read(path)
        for r in scores["rows"]:
            vals = [display(r[k]) for k in ("candidate_em","answer_em","delivery_success","local_task_success")]
            findings = (f"{len(r.get('focal_finding_citations', []))}/{r['focal_findings_delivered']}"
                        if "reported_visible_ids" in r else "—")
            lines.append("| " + " | ".join([model,r["arm"],str(r["budget"]),*vals,findings]) + " |")
    lines.extend(["", "Delivery uses verified receipts. Strict completion also requires valid worker-reported "
                  "coverage of all four partitions. A delivery edge is not a claim of use."])
    return "\n".join(lines)+"\n"


def grade_only(case, root, model):
    from prototypes.comem_grade import REFERENCE, score
    from prototypes.comem_report import save
    directory = root/model
    result = read(directory/"run.json")
    cfg = read(directory/"plan.json")
    expected = plan(case, model, cfg["budgets"])
    if cfg != expected or any(result.get(k)!=v for k,v in expected.items()):
        raise ValueError("Cannot score a run with a different input, actor, or plan")
    summary = score(case, result, read(REFERENCE))
    for row in summary["rows"]:
        row["delivery_success"] = (row["delivery_bundle_valid"] and row["answer_em"]
                                   if row["answer_em"] is not None else None)
    write_json(directory/"scores.json", summary, indent=2)
    return save(root, renderer=comparison)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    actions = ap.add_mutually_exclusive_group()
    actions.add_argument("--prepare", "--prepare-only", action="store_true", help="Offline (default)")
    actions.add_argument("--run", action="store_true", help="Run the specified model")
    actions.add_argument("--status", action="store_true")
    actions.add_argument("--grade-only", action="store_true")
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--directory", type=Path, default=OUTPUT, help="Separate run root containing model directories")
    ap.add_argument("--budgets", nargs="+", type=int, default=list(BUDGETS))
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--serve-local", action="store_true")
    ap.add_argument("--port", type=int, default=18768)
    a = ap.parse_args(argv)
    if ((a.run or a.grade_only) and not a.model) or a.concurrency<1 or not 1<=a.port<=65535:
        ap.error("Use a positive concurrency, valid port, and --model for execution or grading")
    if a.serve_local and not (a.run and a.model=="qwen"):
        ap.error("--serve-local requires --run --model qwen")
    root = a.directory.resolve()
    legacy = LEGACY.resolve()
    if root==legacy or root.is_relative_to(legacy) or legacy.is_relative_to(root):
        ap.error("Choose a dedicated output root separate from the original pilot")
    models = (a.model,) if a.model else MODELS
    if a.status:
        for model in models:
            path = root/model/"status.json"
            print(model, compact(read(path)) if path.exists() else (
                "prepared" if (root/model/"preparation.json").exists() else "not started"))
        return
    case = load()
    def progress(message):
        print(message, end="\r" if sys.stdout.isatty() else "\n", flush=True)
    for model in models:
        directory = root/model
        if a.grade_only:
            print("Comparison:", grade_only(case,root,model))
            continue
        with batch_lock(directory):
            manifest = prepare(case, model, directory, a.budgets)
            if not a.run:
                print(f"{model}: prepared {len(manifest['dispatches'])} scoped workers and "
                      f"{manifest['registered_conditions']} conditions. No model calls.")
                continue
            path = directory/"run.json"
            previous = read(path) if path.exists() else {}
            cfg = plan(case, model, a.budgets)
            if previous.get("status")=="completed" and all(previous.get(k)==v for k,v in cfg.items()):
                print("Using completed run", path)
            elif model=="qwen":
                with qwen_actor(directory, a.port, a.serve_local) as actor:
                    run(case, model, directory, actor, budgets=a.budgets, concurrency=a.concurrency,
                        notify=progress)
            else:
                key = os.environ.get("OPENAI_API_KEY","").strip()
                if not key and sys.stdin.isatty():
                    key = getpass.getpass("OpenAI API key (hidden): ").strip()
                if not key:
                    ap.exit(2,"Set OPENAI_API_KEY in the launching terminal.\n")
                actor = OpenAIActor(key)
                try:
                    run(case, model, directory, actor, budgets=a.budgets, concurrency=a.concurrency,
                        notify=progress)
                finally:
                    actor.close()
            if sys.stdout.isatty():
                print(flush=True)
            env = {k:v for k,v in os.environ.items() if not k.startswith(("OPENAI_","AZURE_OPENAI_"))
                   and not k.endswith("_API_KEY")}
            subprocess.run([sys.executable,"-m","prototypes.comem_handoff_pilot","--grade-only",
                            "--directory",str(root),"--model",model],cwd=PROJECT_ROOT,env=env,check=True)
            if read(path)["status"]!="completed":
                ap.exit(1,"Partial coverage. See the recorded status for each condition.\n")


if __name__ == "__main__":
    main()
