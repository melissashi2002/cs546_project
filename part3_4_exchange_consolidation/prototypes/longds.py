"""Prepare turn-level LongDS v1.1 data for the handoff experiment."""

import argparse
import json
from pathlib import Path
import re
from urllib.request import urlopen

from prototypes.files import write_json


REVISION = "6b448459c333ecc050a2e89fcc65c0e044d763ac"
DEFAULT_TASK = "business/netflix_movies_and_tv_shows/task3"
RELEASE = f"https://huggingface.co/datasets/zjunlp/LongDS/resolve/{REVISION}/task/longds_v1.1"


def turn_number(value):
    # Two Lite sports tasks use "task_1" in their lists of prerequisites.
    match = re.fullmatch(r"(?:task_)?([1-9][0-9]*)", str(value))
    if not match:
        raise ValueError(f"Invalid LongDS turn identifier: {value!r}")
    return int(match.group(1))


def index_rows(rows, field):
    result = {}
    for row in rows:
        number = turn_number(row[field])
        if number in result:
            raise ValueError(f"Duplicate turn {number} in {field}")
        result[number] = row
    return result


def format_answer(answer):
    return answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)


def index_work_log(task_id, work_log):
    """Index this prototype's per-turn log of source-visible tool output."""
    if not isinstance(work_log, dict) or set(work_log) != {"task_id", "turns"}:
        raise ValueError("Work log must be an object with task_id and turns")
    if work_log["task_id"] != task_id:
        raise ValueError("Work log task_id does not match the selected task")
    rows = work_log["turns"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Work log turns must be a nonempty array")
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"turn_id", "observation"}:
            raise ValueError("Each work-log row must contain only turn_id and observation")
        if not isinstance(row["observation"], str) or not row["observation"].strip():
            raise ValueError("Work-log observation must be nonempty text")
    return index_rows(rows, "turn_id")


_ABSENT = object()


def prepare(task_id, tasks, metadata, rollout=(), *, work_log=_ABSENT):
    prompts = index_rows(tasks, "turn_id")
    labels = index_rows(metadata, "turn")
    observed = index_rows(rollout, "turn_id")
    work = {} if work_log is _ABSENT else index_work_log(task_id, work_log)
    if not prompts or prompts.keys() != labels.keys() or observed.keys() - prompts.keys():
        raise ValueError("Task, metadata or rollout turn IDs do not match.")
    if work.keys() - observed.keys():
        raise ValueError("Every work-log turn needs a matching rollout result")
    turns = []
    for number, prompt in sorted(prompts.items()):
        gold = labels[number]
        parents = [turn_number(parent) for parent in gold["depends_tasks"]]
        if any(p >= number or p not in prompts for p in parents):
            raise ValueError(f"Invalid prerequisite at turn {number}")
        turn = {
            "turn": number,
            "context": prompt["context"],
            "question": prompt["question"],
            "parents": parents,
            "state_type": gold["state_type"],
            "answer": format_answer(prompt["answer"]),
        }
        if number in observed:
            result = observed[number]
            if any(result[key] != prompt[key] for key in ("question", "context")):
                raise ValueError(f"Rollout prompt differs from the selected task at turn {number}")
            # 'success' describes runner completion. A completed solution can be wrong.
            solution = result.get("solution")
            if (result.get("success") is True and solution not in (None, [], {})
                    and format_answer(solution).strip()):
                turn["observation"] = format_answer(solution)
                if number in work:
                    turn["published_result"] = turn["observation"]
                    turn["observation"] = work[number]["observation"]
            elif number in work:
                raise ValueError(f"Work log at turn {number} requires a successfully completed "
                                 "rollout with a nonempty solution")
        turns.append(turn)
    return {"task_id": task_id, "version": "v1.1", "turns": turns}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default=DEFAULT_TASK, help="domain/dataset/taskN")
    parser.add_argument("--source-dir", type=Path, help="Local task directory with task.json and metadata.json")
    parser.add_argument("--rollout", type=Path, help="Optional results.json from the LongDS Codex runner")
    parser.add_argument("--work-log", type=Path, metavar="WORK.json",
                        help='Optional worker log of tool outputs available during each source turn. '
                             'Requires --rollout for published results. Schema: '
                             '{"task_id":"domain/dataset/taskN","turns":[{"turn_id":27,'
                             '"observation":"recorded tool output"}]}')
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[\w-]+/[\w-]+/task[1-9][0-9]*", args.task):
        parser.error("Expected a task identifier of the form domain/dataset/taskN.")
    if args.work_log and not args.rollout:
        parser.error("--work-log requires --rollout to identify the published result")

    def read(name):
        if args.source_dir:
            return json.loads((args.source_dir / name).read_text())
        with urlopen(f"{RELEASE}/{args.task}/{name}", timeout=40) as stream:
            return json.load(stream)

    try:
        task = prepare(args.task, read("task.json"), read("metadata.json"),
                       json.loads(args.rollout.read_text()) if args.rollout else (),
                       work_log=json.loads(args.work_log.read_text()) if args.work_log else _ABSENT)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    task["source"] = str(args.source_dir) if args.source_dir else f"{RELEASE}/{args.task}"
    write_json(args.output, task)
    print(f"Prepared {len(task['turns'])} turns in {args.output}")


if __name__ == "__main__":
    main()
