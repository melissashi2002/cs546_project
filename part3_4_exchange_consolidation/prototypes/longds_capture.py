"""Verified input bundles and public prompts for LongDS repair."""
import hashlib
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
from prototypes.longds_inputs import TASKS, ensure_inputs


def bundle_inputs(input_dir, task_id):
    """Only package pinned, verified raw CSVs. Other files in that folder never leave the host."""
    if input_dir.name not in TASKS or TASKS[input_dir.name]["task_id"] != task_id:
        raise ValueError("Input directory must identify the matching benchmark task by its alias")
    report = ensure_inputs(input_dir.name, input_dir.parent, download=False)
    stream = BytesIO()
    files = {}
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
        for entry in report["files"]:
            name = entry["name"]
            body = (input_dir / name).read_bytes()
            h = hashlib.sha256(body).hexdigest()
            if h != entry["sha256"] or not name.endswith(".csv"):
                raise ValueError(f"Invalid raw CSV input {name}")
            archive.writestr(name, body)
            files[name] = h
    return stream.getvalue(), files


def prefix_prompts(task, last_turn):
    turns = task["turns"]
    numbers = [t["turn"] for t in turns]
    if (not turns or any(type(n) is not int for n in numbers)
            or numbers != sorted(set(numbers)) or last_turn not in numbers):
        raise ValueError("Expected an existing last turn and a chronological, unique task")
    # Never serialize evaluator fields (gold code, references, labels, target IDs), even for old turns.
    return [{k: t[k] for k in ("turn", "context", "question")} for t in turns if t["turn"] <= last_turn]
