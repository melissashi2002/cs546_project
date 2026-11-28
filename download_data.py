"""Download MuSiQue (validation) and LongMemEval-S (cleaned) into data/, shared by all parts.

    .venv/bin/python download_data.py
"""
import json
import shutil
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def musique():
    from datasets import load_dataset
    ds = load_dataset("dgslibisey/MuSiQue", split="validation")
    path = DATA / "musique" / "validation.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in ds:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{path.relative_to(DATA.parent)}: {len(ds)} rows")


def longmemeval():
    from huggingface_hub import hf_hub_download
    src = hf_hub_download("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json", repo_type="dataset")
    path = DATA / "longmemeval" / "longmemeval_s_cleaned.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, path)
    print(f"{path.relative_to(DATA.parent)}")


if __name__ == "__main__":
    musique()
    longmemeval()
