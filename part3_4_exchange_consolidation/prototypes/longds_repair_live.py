"""Collect and compare verified LongDS repair memories with GPT or local Qwen3-8B."""
import argparse
from contextlib import ExitStack, closing
import getpass
import hashlib
import importlib.metadata
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

from prototypes.comem_pilot import LocalActor, OpenAIActor, TOKENS, settings
from prototypes.files import write_json
from prototypes.longds import RELEASE, REVISION
from prototypes.longds_capture import bundle_inputs, prefix_prompts
from prototypes.longds_inputs import DEFAULT_DIR, HERE, TASKS
from prototypes.longds_repair_prep import ARMS, QWEN_REVISION
from prototypes.longds_study import exclusive
from prototypes.qwen_client import DEFAULT_BASE_URL, local_base_url
from prototypes.qwen_docker import DEFAULT_IMAGE, Docker, prepare_data
from prototypes import repair_live_engine as E

DEFAULT = HERE / "runs" / "longds-repair-live-v1"


def nonempty(question):
    while True:
        value = input(question + " ").strip()
        if value:
            return value


def choose(question, allowed):
    while True:
        value = nonempty(f"{question} [{'/'.join(allowed)}]").lower()
        if value in allowed:
            return value


def reviewed(path, h, ask):
    sig = E.digest(h)
    if path.exists():
        row = E.read(path)
        if row["prefix_sha256"] != sig:
            raise ValueError("Review belongs to a different prefix")
        return row["decision"]
    answer = ask()
    E.freeze(path, {"prefix_sha256": sig, "decision": answer})
    return answer


class Reviewer:
    def repair(self, h, directory):
        print(f"\nReview the source prefix at {directory}/prefix.json. Use only earlier public evidence.")
        tools = [e for e in h if e["kind"] == "python"]
        print("Removable failure candidates:", " ".join(e["id"] for e in tools if E.private_candidate(e)))
        for e in tools:
            if e["turn"] == h[-1]["turn"]:
                print(e["id"], f"exit {e['value']['exit']}", (e["value"]["stdout"] or e["value"]["stderr"])[-180:])
        while True:
            entry = nonempty("Enter FAILED CORRECTED CHECK event IDs, or 'skip' if no repair verifies.")
            if entry.lower() == "skip":
                return None
            parts = entry.split()
            try:
                if len(parts) != 3:
                    raise ValueError("Expected three IDs")
                E.validate_repair(h, *parts)
                break
            except ValueError as err:
                print(err)
        if choose("Does the check independently verify the intended result, and is the failed record private "
                  "to this resolved detour? If shared or uncertain choose no.", ("yes","no")) == "no":
            return None
        return dict(zip(("failed","corrected","checked"), parts),
                    evidence=nonempty("Describe the observed consequence and the independent check."),
                    lesson=nonempty("Write one short conditional lesson supported by this repair."),
                    failure_rule=nonempty("Define the observable signature of repeating this mistake."),
                    recovery_rule=nonempty("Define the observable evidence required to count recovery."),
                    clean_rule=nonempty("Define an unnecessary correction, excluding harmless inspection."),
                    sealed_turn=h[-1]["turn"], sealed_after=h[-1]["id"])

    def classify(self, h, repair, directory):
        p = h[-1]["value"]
        print(f"\nBefore turn {p['turn']}\n{p['context']}\n{p['question']}\nEarlier lesson: {repair['lesson']}")
        print("Use the public request, starting files and observed prefix in", directory)
        group = choose("Is this a new held-out analogous operation, a clean opportunity, or neither? "
                       "Skip a previously solved case or any fork where another branch needs the old failure.",
                       ("analogous","clean","skip"))
        note = None if group == "skip" else nonempty(
            "What in the request or starting data establishes this opportunity before the outcome?")
        return {"group":group, "evidence":note}

    def recovery(self, h, repair):
        print("\nCurrent failed action and observation:", E.pack(h[-1]["value"]))
        print("Frozen failure signature:", repair["failure_rule"])
        return choose("Does this failure match, with the older detour still private?", ("yes","no")) == "yes"


def opendir(path, h):
    E.freeze(path / "prefix.json", h)
    return path


def eligible_source(h):
    ok = False
    for e in h:
        if E.private_candidate(e):
            ok = True
        if ok and e["kind"] == "python" and e["value"]["exit"] == 0 and e["value"]["stdout"].strip():
            return True
    return False


def task_run(directory, prompts, names, actor, tool, reviewer, token_count=None):
    horizon = len(prompts)
    raw, forks = [], {}
    repair, reason = None, None
    def checkpoint(cohort):
        forks[cohort] = list(raw)
        E.freeze(directory / "forks" / cohort / "checkpoint.json", {
            "history": raw, "state": E.state_of(raw), "target": raw[-1]["turn"],
            "remaining_decisions": E.CALLS-E.used(raw, raw[-1]["turn"]), "repair": repair})
        print(f"Frozen {cohort} at {raw[-1]['id']}", flush=True)

    try:
        for prompt in prompts:
            t = prompt["turn"]
            raw.append(E.request(prompt))
            group = None
            if repair and len(forks) < len(E.COHORTS):
                d = opendir(directory / "reviews" / f"start-T{t}", raw)
                group = reviewed(d / "review.json", raw, lambda:reviewer.classify(raw, repair, d))["group"]
                if group == "analogous" and "recurrence" not in forks:
                    checkpoint("recurrence")
                if group == "clean" and "clean" not in forks:
                    checkpoint("clean")
                if len(forks) == len(E.COHORTS):
                    break
            while raw[-1]["kind"] not in ("answer","budget_exhausted"):
                event = E.decision(directory / "source", actor, tool, names, raw)
                raw.append(event)
                if (group == "analogous" and "recovery" not in forks and E.failure(event)
                        and E.used(raw, t) < E.CALLS - 1):
                    d = directory / "reviews" / (event["id"]+"-failure.json")
                    if reviewed(d, raw, lambda:reviewer.recovery(raw, repair)):
                        checkpoint("recovery")
                        if len(forks) == len(E.COHORTS):
                            break
            if len(forks) == len(E.COHORTS):
                break
            if t < horizon and not repair and eligible_source(raw):
                d = opendir(directory / "reviews" / f"repair-T{t}", raw)
                repair = reviewed(d / "review.json", raw, lambda:reviewer.repair(raw, d))
                if repair:
                    E.validate_repair(raw, repair["failed"], repair["corrected"], repair["checked"])
                    E.freeze(directory / "verified-repair.json", repair)
            print(f"{directory.name} source turn {t}/{horizon}", flush=True)
    except E.Missing as err:
        reason = str(err)
    E.freeze(directory / "source-trace.json", raw)
    cells = {}
    for cohort in E.COHORTS:
        if cohort not in forks:
            cells[cohort] = {"eligible":None if reason else False, "reason": reason or
                             ("no_verified_source_repair" if not repair else "no_qualifying_checkpoint"), "arms":{}}
            continue
        prefix = forks[cohort]
        views = E.views(prefix, repair)
        cells[cohort] = cell = {"eligible":True, "target":prefix[-1]["turn"],"arms":{}}
        if any(not E.fits(E.packet(v, names)) for v in views.values()):
            cell["reason"] = "triplet_exceeds_context_byte_limit"
            continue
        order = list(ARMS)
        random.Random(E.digest([directory.name, cohort, prefix[-1]["id"]])).shuffle(order)
        cell["order"] = order
        for arm in order:
            print(f"{directory.name} {cohort} {arm} through turn {horizon}", flush=True)
            run = directory / "forks" / cohort / arm
            result = E.branch(run / "trace", actor, tool, names, views[arm], prompts, horizon, token_count)
            E.freeze(run / "result.json", result)
            cell["arms"][arm] = {k:v for k,v in result.items() if k not in ("postfork","endpoint_answer")}
    summary = {"observed_source_tool_actions":sum(e["kind"] == "python" for e in raw),
               "observed_source_tool_failures":sum(E.failure(e) for e in raw),
               "source_accounting":E.accounting(directory/"source", token_count),
               "source_missing_reason":reason, "verified_source_repairs":int(repair is not None), "cohorts":cells}
    E.freeze(directory / "summary.json", summary)
    return summary


def build_plan(args):
    data, tasks = {}, {}
    if len(set(args.tasks)) != len(args.tasks):
        raise ValueError("Task names must be distinct")
    for name in args.tasks:
        task = E.read(HERE / ".cache" / f"{name}.json")
        if task["task_id"] != TASKS[name]["task_id"] or task["source"] != RELEASE + "/" + task["task_id"]:
            raise ValueError("Task identity does not match pinned LongDS release")
        end = task["turns"][-1]["turn"]
        cutoff = end if args.through is None else args.through
        if not 2 <= cutoff <= end:
            raise ValueError(f"--through must be 2 through {end} for {name}")
        prompts = prefix_prompts(task, cutoff)
        if [p["turn"] for p in prompts] != list(range(1, cutoff+1)):
            raise ValueError("Expected contiguous public turns")
        csv_zip, files = bundle_inputs(DEFAULT_DIR / name, task["task_id"])
        data[name] = (prompts, csv_zip, files)
        tasks[name] = {"id":task["task_id"],"input_sha256":files,"public_prompts_sha256":E.digest(prompts),
                       "endpoint_reference_sha256":E.digest(task["turns"][cutoff-1]["answer"]),
                       "through":cutoff,"final_task_turn":end}
    plan = {"protocol":"longds-repair-live-v1","longds_revision":REVISION, "model":args.model,
            "backend":settings(args.model),"tasks":tasks,"sandbox":args.sandbox,"arms":list(ARMS),
            "cohorts":list(E.COHORTS),"per_decision_output_tokens":TOKENS,"decisions_per_turn":E.CALLS,
            "max_python_per_turn":E.CALLS-1,"max_request_text_bytes":E.MAX_INPUT_BYTES,
            "agent_system":E.SYSTEM,"accuracy_rubric":E.RUBRIC,
            "memory_tokens":"ceil(UTF-8 history bytes / 4), estimated",
            "driver_sha256":{p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in
                             ("repair_live_engine.py","longds_repair_live.py","repair_live_scores.py",
                              "comem_pilot.py","qwen_client.py","longds_repair_prep.py")}}
    if args.model == "qwen":
        plan["base_url"] = local_base_url(args.base_url)
    return data, plan


def counter(model):
    if model == "qwen":
        hub = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", Path.home()/".cache/huggingface"))/"hub"))
        folder = Path(os.environ.get("QWEN_MODEL_PATH",hub/"models--Qwen--Qwen3-8B"/"snapshots"/QWEN_REVISION))
        path = folder/"tokenizer.json"
        if path.is_file():
            checksum = hashlib.sha256(path.read_bytes()).hexdigest()
            if checksum != "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4":
                raise ValueError("Local Qwen tokenizer differs from the pinned snapshot")
            try:
                from tokenizers import Tokenizer
            except ImportError:
                pass
            else:
                tokenizer = Tokenizer.from_file(str(path))
                return {"method":"exact serialized history, no added special tokens","tokenizer_sha256":checksum,
                        "tokenizers_version":importlib.metadata.version("tokenizers")}, (
                        lambda text:len(tokenizer.encode(text,add_special_tokens=False).ids))
    return {"method":"UTF-8 byte estimate only"}, None


def run(args):
    directory = (args.directory or DEFAULT / args.model).resolve()
    data, plan = build_plan(args)
    plan["history_tokenizer"], token_count = counter(args.model)
    with exclusive(directory), ExitStack() as stack:
        E.freeze(directory / "plan.json", plan)
        print("Plan:", directory / "plan.json", flush=True)
        if args.prepare_only:
            return
        pending = [name for name in data if not (directory/name/"summary.json").exists()]
        if not pending:
            print("Collection already finished. Use the grade and report commands.")
            return
        config = stack.enter_context(TemporaryDirectory())
        if args.sandbox == "bubblewrap":
            from prototypes.qwen_bubblewrap import Bubblewrap
            runtime = Bubblewrap(None, config)
        else:
            runtime = Docker(DEFAULT_IMAGE, config)
        E.freeze(directory/"runtime.json", {"image_id":runtime.image_id})
        if args.model == "gpt":
            key = os.environ.get("OPENAI_API_KEY") or getpass.getpass("OpenAI API key (hidden): ")
            if not key.strip():
                raise ValueError("GPT execution requires an OpenAI API key")
            actor = stack.enter_context(closing(OpenAIActor(key)))
        else:
            actor = stack.enter_context(closing(LocalActor(base_url=plan["base_url"], max_tokens=TOKENS)))
            E.freeze(directory/"local-server.json", actor.check_model())
        reviewer = Reviewer()
        for name in pending:
            prompts, raw, files = data[name]
            with prepare_data(raw) as csvs:
                tool = E.PythonTool(runtime, csvs, directory/name/"workspaces")
                task_run(directory/name, prompts, files, actor, tool, reviewer, token_count)
        print("Collection finished. Use grade for blind offline scoring, then report.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("run", help="Prospective collection and matched continuation; prefix review in terminal.")
    cmd.add_argument("--model", required=True, choices=("gpt","qwen"))
    cmd.add_argument("--tasks", nargs="+", choices=tuple(TASKS), default=list(TASKS))
    cmd.add_argument("--through", type=int, help="Last turn for both discovery and continuation (default: task end).")
    cmd.add_argument("--directory", type=Path)
    cmd.add_argument("--sandbox", choices=("bubblewrap","docker"), default="bubblewrap")
    cmd.add_argument("--base-url", default=DEFAULT_BASE_URL)
    cmd.add_argument("--prepare-only", action="store_true", help="Pin plan offline. No server or key required.")
    for name, desc in (("grade","Review blinded endpoints and observed target-turn behavior offline."),
                       ("report","Write coverage, paired outcomes, tool counts and memory estimates offline.")):
        sub.add_parser(name, help=desc).add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            run(args)
        else:
            from prototypes import repair_live_scores as scores
            if not (args.directory/"plan.json").is_file():
                raise ValueError("Missing repair study plan in the supplied directory")
            with exclusive(args.directory):
                if args.command == "grade":
                    scores.grade(args.directory)
                scores.report(args.directory)
    except (EOFError,KeyboardInterrupt):
        sys.exit("Paused. Rerun the same command in an interactive terminal to resume.")
    except (ValueError,RuntimeError,OSError) as err:
        sys.exit(str(err))


if __name__ == "__main__":
    main()
