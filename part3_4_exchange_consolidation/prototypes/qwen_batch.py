"""Local vLLM process management for the benchmark runners."""
from contextlib import contextmanager
from pathlib import Path
import fcntl
import os
import signal
import subprocess
import time
from prototypes.qwen_client import QwenClient


ROOT = Path(__file__).resolve().parent.parent


@contextmanager
def batch_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A batch already owns this directory") from None
        yield


def stop_owned(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def serve_ready(process, port, timeout=300):
    client = QwenClient(base_url=f"http://127.0.0.1:{port}/v1", timeout=3)
    try:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if process.poll() is not None:
                raise RuntimeError("Local vLLM exited during startup. See server.log")
            try:
                models = client.check_model()
            except RuntimeError:
                time.sleep(2)
                continue
            return models
        raise RuntimeError("Local vLLM did not become ready. See server.log")
    finally:
        client.close()
