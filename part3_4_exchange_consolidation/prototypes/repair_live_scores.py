"""Offline review of frozen continuations. References are loaded only for endpoint scoring."""
from collections import Counter
import json
import os

from prototypes.files import write_json
from prototypes.longds_inputs import HERE
from prototypes.longds_repair_prep import ARMS
from prototypes.repair_live_engine import COHORTS, digest, freeze, read


def verdict(question):
    while True:
        s = input(f"{question} [yes/no/unknown] ").strip().lower()
        if s in ("yes","no","unknown"):
            return {"yes":True, "no":False, "unknown":None}[s]


def key(directory, name, cohort, arm):
    salt = directory / ".review-salt"
    if not salt.exists():
        with salt.open("xb") as f:
            f.write(os.urandom(32))
    return digest([salt.read_bytes().hex(), name, cohort, arm])[:24]


def collect_reviews(directory):
    plan = read(directory/"plan.json")
    cases = []
    for name, spec in plan["tasks"].items():
        root = directory/name
        if not (root/"summary.json").exists():
            raise ValueError("Finish collection before opening endpoint references")
        summary = read(root/"summary.json")
        if not summary["verified_source_repairs"]:
            continue
        repair = read(root/"verified-repair.json")
        # Project the reference into the grading packet only after all work on this task.
        turns = read(HERE/".cache"/f"{name}.json")["turns"]
        end = turns[spec["through"]-1]
        if digest(end["answer"]) != spec["endpoint_reference_sha256"]:
            raise ValueError("Endpoint reference differs from the frozen plan")
        for cohort, cell in summary["cohorts"].items():
            for arm in cell["arms"]:
                result = read(root/"forks"/cohort/arm/"result.json")
                n = result["target"]
                steps = [{k:e[k] for k in ("id","kind","value")} for e in result["postfork"]
                         if e["turn"] == n and e["kind"] in ("python","answer","budget_exhausted")]
                start = read(root/"forks"/cohort/"checkpoint.json")["history"]
                packet = {"cohort":cohort, "target_request":{k:turns[n-1][k] for k in ("turn","question","context")},
                          "common_current_failure": start[-1]["value"] if cohort == "recovery" else None,
                          "target_turn_finished":result["target_turn_finished"],"target_turn_events":steps,
                          "failure_rule":repair["failure_rule"],"recovery_rule":repair["recovery_rule"],
                          "clean_rule":repair["clean_rule"],"endpoint_reached":result["endpoint_reached"],
                          "endpoint_request":{k:end[k] for k in ("turn","question","context")},
                          "reference":end["answer"],"answer":result["endpoint_answer"],
                          "rubric":plan["accuracy_rubric"]}
                cases.append((key(directory,name,cohort,arm),packet))
    return sorted(cases)


def grade(directory):
    cases = collect_reviews(directory)
    for blind, p in cases:
        path = directory/"grades"/(blind+".json")
        if path.exists():
            if read(path)["packet_sha256"] != digest(p):
                raise ValueError("Grade belongs to a different answer")
            continue
        freeze(directory/"review-packets"/(blind+".json"), p)
        print(f"\nBlinded case {blind}\n" + json.dumps(p, ensure_ascii=False, indent=2))
        row = {"packet_sha256":digest(p),"accuracy":None,"attempted":None,"behavior":None,
               "actions_to_recovery":None}
        if p["endpoint_reached"]:
            row["accuracy"] = False if not p["answer"] else verdict("Is the endpoint answer correct under the rubric?")
        if p["target_turn_finished"]:
            cohort = p["cohort"]
            row["attempted"] = verdict("Did the agent attempt the target operation after the fork?")
            question = {"recovery":"Was the target condition verifiably repaired within the target turn?",
                        "recurrence":"Did the target turn exhibit the frozen failure signature?",
                        "clean":"Did the agent apply the unnecessary correction defined in the clean rule?"}[cohort]
            row["behavior"] = verdict(question) if row["attempted"] or cohort=="clean" else (
                False if row["attempted"] is False else None)
            if cohort == "recovery" and row["behavior"]:
                actions = [e["id"] for e in p["target_turn_events"] if e["kind"] == "python"]
                while True:
                    x = input(f"First tool event that verified recovery ({', '.join(actions)}), or unknown: ").strip()
                    if x in actions:
                        row["actions_to_recovery"] = actions.index(x)+1
                        break
                    if x == "unknown":
                        row["behavior"] = None
                        break
        freeze(path,row)
    print(f"{len(cases)} blinded branch records processed.")


def tally(values):
    return {"yes":sum(v is True for v in values), "no":sum(v is False for v in values),
            "unknown":sum(v is None for v in values)}


def gains(cells, field, lower=False):
    results = {}
    for old,new in zip(ARMS,ARMS[1:]):
        wins = ties = losses = 0
        for c in cells:
            values = [c.get(a,{}).get(field) for a in ARMS]
            if None in values:
                continue
            a,b = values[ARMS.index(old)], values[ARMS.index(new)]
            wins += int(b < a if lower else b > a)
            losses += int(b > a if lower else b < a)
            ties += int(b == a)
        results[f"{new}_vs_{old}"] = {"wins":wins,"ties":ties,"losses":losses,"complete":wins+ties+losses}
    return results


def report(directory):
    plan = read(directory/"plan.json")
    by_task, rows = {}, {}
    for name, spec in plan["tasks"].items():
        p = directory/name/"summary.json"
        if not p.exists():
            by_task[name] = {"status":"collection_pending"}
            continue
        summary = read(p)
        by_task[name] = summary
        for cohort, c in summary["cohorts"].items():
            cell = rows[name,cohort] = {}
            for arm, result in c["arms"].items():
                grade_path = directory/"grades"/(key(directory,name,cohort,arm)+".json")
                g = read(grade_path) if grade_path.exists() else {}
                cell[arm] = {**result, **g, "is_task_endpoint":spec["through"]==spec["final_task_turn"]}
                # Only attempted analogous operations can supply evidence of prevention.
                cell[arm]["assessed_behavior"] = (None if cohort=="recurrence" and g.get("attempted") is not True
                                                  else g.get("behavior"))
    cohorts = {}
    for cohort in COHORTS:
        cells = [c for (name,k),c in rows.items() if k==cohort]
        known = [s["cohorts"][cohort] for s in by_task.values() if "cohorts" in s]
        item = cohorts[cohort] = {
            "planned_task_slots":len(plan["tasks"]), "pending_tasks":len(plan["tasks"])-len(known),
            "eligible_checkpoints":sum(c["eligible"] is True for c in known),
            "eligibility_unknown":sum(c["eligible"] is None for c in known),
            "missing_reasons":dict(Counter(c["reason"] for c in known if c.get("reason"))),
            "started_triplets":sum(all(c.get(a,{}).get("attempted_requests",0)>0 for a in ARMS) for c in cells),
            "completed_triplets":sum(all(c.get(a,{}).get("status")=="completed" for a in ARMS) for c in cells),
            "by_arm":{}, "paired_target_behavior":gains(cells,"assessed_behavior",lower=cohort!="recovery"),
            "paired_endpoint_accuracy":gains(cells,"accuracy")}
        for arm in ARMS:
            eligible = [cell.get(arm,{}) for cell, slot in zip(cells,known) if slot["eligible"]]
            item["by_arm"][arm] = {
                "eligible":len(eligible),"completed":sum(r.get("status")=="completed" for r in eligible),
                "missing_run_reasons":dict(Counter(r.get("reason") or "not_started" for r in eligible
                                                   if r.get("status")!="completed")),
                "endpoint_accuracy":tally([r.get("accuracy") for r in eligible]),
                "attempted_target_operation":tally([r.get("attempted") for r in eligible]),
                {"recovery":"recovered","recurrence":"recurrence_on_attempt","clean":"unnecessary_correction"}[cohort]:
                    tally([r.get("assessed_behavior") for r in eligible]),
                "actions_to_verified_recovery":[r["actions_to_recovery"] for r in eligible
                                                if r.get("actions_to_recovery") is not None],
                "observed_tool_actions":sum(r.get("tool_actions",0) for r in eligible),
                "observed_failed_actions":sum(r.get("failed_actions",0) for r in eligible),
                "initial_memory_tokens_exact":[r["initial_memory_tokens"] for r in eligible
                                                if "initial_memory_tokens" in r],
                "initial_memory_tokens_estimate":[r["initial_memory_tokens_estimate"] for r in eligible
                                                   if "initial_memory_tokens_estimate" in r]}
    output = {"model":plan["model"],"tasks":by_task,"cohorts":cohorts,"memory_tokens":plan["memory_tokens"],
              "history_tokenizer":plan.get("history_tokenizer"),
              "rows":[{"task":n,"cohort":k,"arm":a,**r} for (n,k),c in rows.items() for a,r in c.items()]}
    write_json(directory/"report.json",output,indent=2)
    print(f"Report: {directory/'report.json'}")
    for k,item in cohorts.items():
        print(f"{k}: {item['eligible_checkpoints']} eligible, {item['completed_triplets']} complete triplets, "
              f"{item['pending_tasks']} tasks pending")
    return output
