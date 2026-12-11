"""Fetch and verify only the pinned raw CSV inputs for the three LongDS study tasks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen
from urllib.error import HTTPError, URLError
import time

from prototypes.files import write_json
from prototypes.longds import REVISION

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE / ".cache" / "longds-inputs"
CATALOG = json.loads((HERE / "longds-input-files.json").read_text(encoding="utf-8"))
TASKS = CATALOG["tasks"]
BASE = "https://huggingface.co/datasets/zjunlp/LongDS/resolve"
if CATALOG["revision"] != REVISION:
    raise ValueError("Raw input checksums and normalized task revision differ")


def file_digest(path, digest):
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_verified(path, entry):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    if "sha256" in entry:
        return file_digest(path, hashlib.sha256()) == entry["sha256"]
    git_hash = hashlib.sha1(f"blob {entry['bytes']}\0".encode("ascii"))
    return file_digest(path, git_hash) == entry["git_blob_sha1"]


def ensure_file(entry, task, dest, download):
    path = dest / entry["name"]
    source = f"{BASE}/{REVISION}/data/longds/{task}/data/{quote(entry['name'])}"
    if not file_verified(path, entry):
        if not download:
            raise ValueError(f"Missing or invalid raw input {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
            try:
                # A stale CDN redirect may yield an expired LFS URL on retry.
                url = source if attempt == 0 else f"{source}?download=true&ts={time.time_ns()}"
                with urlopen(url, timeout=60) as response, temporary.open("wb") as stream:
                    size = 0
                    while data := response.read(1024 * 1024):
                        size += len(data)
                        if size > entry["bytes"]:
                            raise ValueError(f"Oversize raw input {path}")
                        stream.write(data)
                if not file_verified(temporary, entry):
                    raise ValueError(f"Checksum mismatch for {path}")
                temporary.replace(path)
                break
            except (HTTPError, URLError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(0.25 * (attempt + 1))
            finally:
                temporary.unlink(missing_ok=True)
    return dict(entry, sha256=file_digest(path, hashlib.sha256()), source=source)


def ensure_inputs(name, directory=DEFAULT_DIR, *, download=True):
    """Verify all raw tables for an alias. Returns the offline-verifiable manifest."""
    task = TASKS[name]
    dest = Path(directory) / name
    def ensure(entry):
        return ensure_file(entry, task["task_id"], dest, download)
    with ThreadPoolExecutor(max_workers=6) as pool:
        files = list(pool.map(ensure, task["files"]))
    result = {"task_id": task["task_id"], "revision": REVISION, "files": files}
    if download:
        write_json(dest / "manifest.json", result, indent=2)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=tuple(TASKS), default=list(TASKS))
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--verify-only", action="store_true", help="Check local files without using the network.")
    args = parser.parse_args()
    for name in args.tasks:
        report = ensure_inputs(name, args.directory, download=not args.verify_only)
        print(f"{name}: {len(report['files'])} verified raw CSVs, "
              f"{sum(f['bytes'] for f in report['files']):,} bytes", flush=True)


if __name__ == "__main__":
    main()
