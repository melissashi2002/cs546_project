"""Part 3. Replay a LongDS source/target pair under all four memory policies."""
import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path

from prototypes import reuse
from prototypes.files import write_json
from prototypes.gpt import GPTClient
from prototypes.qwen_client import DEFAULT_BASE_URL, QwenClient
from run import DATA, GPT, BUDGETS


def example(task):
    log = json.loads((DATA / "rankings_worker_log.json").read_text())
    if task["task_id"] != log["task_id"]:
        raise ValueError("The included worker log is for the rankings3 task")
    records = {r["turn"]: r for r in log["history"]}
    task = {**task, "turns": [{**t, **records.get(t["turn"], {})} for t in task["turns"]
                              if t["turn"] <= log["target"]]}
    return task, (log["source"], log["target"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", type=Path, help="Normalized LongDS JSON with the public questions and labels")
    ap.add_argument("--pair", type=int, nargs=2, metavar=("SOURCE", "TARGET"),
                    help="Use your own normalized, observed trajectory. Default uses the archived rankings 9 -> 11 log.")
    ap.add_argument("--model", choices=("gpt", "qwen"), help="Omit for a key-free delivery check (no accuracy)")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    task = json.loads(args.task.read_text())
    task, pair = (task, tuple(args.pair)) if args.pair else example(task)
    plans = reuse.plan([task], pairs=[pair], live=True)
    with ExitStack() as stack:
        client = None
        if args.model == "gpt":
            client = GPTClient(GPT)
        if args.model == "qwen":
            client = stack.enter_context(closing(QwenClient(base_url=args.base_url)))
            client.check_model()
        report = reuse.run([task], plans, budgets=BUDGETS, source_budget=2048, client=client)
    write_json(args.output, report, indent=2)
    print(f"{report['mode']}: {len(report['checkpoints'])} follow-up handoffs. Details in {args.output}")


if __name__ == "__main__":
    main()
