"""Isolate generated analysis code in a disposable, network-disabled Docker container per turn."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import re
import selectors
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
import time
from uuid import uuid4
from zipfile import ZipFile
from io import BytesIO

DEFAULT_IMAGE = "conpath-longds-python:1"
WORKSPACE_CAP = 17 * 1024 * 1024  # 16 MiB of files plus bounded archive metadata


@dataclass
class Result:
    returncode: int
    out: bytes
    err: bytes
    clipped: bool


def bounded(command, data=b"", *, limit=8192, timeout=45):
    """A process cannot make us buffer arbitrary output. No shell or inherited stdin."""
    with TemporaryFile() as source:
        source.write(data)
        source.seek(0)
        try:
            proc = subprocess.Popen(command, stdin=source, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except FileNotFoundError:
            raise RuntimeError("Docker CLI is required for fresh local source capture") from None
        try:
            deadline = time.monotonic() + timeout
            chunks, clipped = [bytearray(), bytearray()], False
            with selectors.DefaultSelector() as sel:
                for i, stream in enumerate((proc.stdout, proc.stderr)):
                    sel.register(stream, selectors.EVENT_READ, i)
                while sel.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Local Python sandbox command timed out")
                    for key, _ in sel.select(remaining):
                        data = os.read(key.fd, 65536)
                        if not data:
                            sel.unregister(key.fileobj)
                            continue
                        target = chunks[key.data]
                        left = (limit if key.data == 0 else 2048) - len(target)
                        target.extend(data[:left])
                        clipped |= len(data) > left
            code = proc.wait(timeout=max(0, deadline - time.monotonic()))
            return Result(code, bytes(chunks[0]), bytes(chunks[1]), clipped)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdout.close()
            proc.stderr.close()


@contextmanager
def prepare_data(raw):
    # A read-only mount of exactly the verified public CSVs. Raw cache files are
    # often mode 0600, so stage a copy readable by the container's unprivileged UID.
    with TemporaryDirectory(prefix="conpath-qwen-") as tmp:
        directory = Path(tmp) / "data"
        directory.mkdir(mode=0o755)
        directory.chmod(0o755)
        with ZipFile(BytesIO(raw)) as archive:
            for item in archive.infolist():
                name = PurePosixPath(item.filename)
                if (name.is_absolute() or ".." in name.parts or name.suffix != ".csv"
                        or name.as_posix() != item.filename):
                    raise ValueError("Invalid pinned data filename")
                dest = directory / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                for parent in dest.parents:
                    if parent == directory:
                        break
                    parent.chmod(0o755)
                dest.write_bytes(archive.read(item))
                dest.chmod(0o444)
        yield directory


class Docker:
    def __init__(self, image, config):
        if (not isinstance(image, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/@-]{0,255}", image)):
            raise ValueError("Invalid local Docker image name")
        daemon = os.environ.get("DOCKER_HOST") or "unix:///var/run/docker.sock"
        if not daemon.startswith("unix:///"):
            raise ValueError("Use a local Unix Docker socket for source capture")
        # Empty CLI config avoids injecting proxy variables (and proxy credentials).
        self.cli = ["docker", "--config", str(config), "--host", daemon]
        inspected = bounded([*self.cli, "image", "inspect", "--format", "{{.Id}}", image])
        image_id = inspected.out.decode("ascii", errors="replace").strip()
        if inspected.returncode or not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
            raise RuntimeError("Cannot inspect the local Docker analysis image. Verify the daemon and build the image first.")
        self.image_id = image_id

    @contextmanager
    def turn(self, data, workspace):
        args = [*self.cli, "run", "--detach", "--rm", "--pull=never", "--network=none", "--read-only",
                "--log-driver=none", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                "--pids-limit=64", "--cpus=1", "--memory=1g", "--memory-swap=1g",
                "--user=65534:65534", "--workdir=/work", "--env=OPENBLAS_NUM_THREADS=1",
                "--env=OMP_NUM_THREADS=1", "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777",
                "--tmpfs=/work:rw,nosuid,nodev,noexec,size=64m,mode=1777",
                "--mount", f"type=bind,src={data},dst=/data,readonly",
                "--name", "conpath-qwen-" + uuid4().hex, "--entrypoint=/bin/sleep", self.image_id, "3600"]
        started = bounded(args)
        cid = started.out.decode("ascii", errors="replace").strip()
        if started.returncode or not re.fullmatch(r"[a-f0-9]{64}", cid):
            raise RuntimeError("Docker could not start the restricted analysis container")
        worker = Worker(self.cli, cid)
        try:
            if workspace is not None:
                restored = bounded([*worker.exe, "python", "-I", "/opt/conpath/workspace.py", "restore"], workspace)
                if restored.returncode:
                    raise RuntimeError("Could not restore the committed local workspace")
            yield worker
        finally:
            # The container also self-expires after one hour if the driver dies.
            cleaned = bounded([*self.cli, "rm", "--force", cid])
            if cleaned.returncode:
                import warnings
                warnings.warn("Docker cleanup failed. Check the task container; its configured lifetime is one hour.")


class Worker:
    def __init__(self, cli, cid):
        self.exe = [*cli, "exec", "-i", cid]

    def python(self, code):
        # timeout runs inside Docker too, so losing the CLI cannot leave this call unbounded.
        return bounded([*self.exe, "timeout", "--kill-after=2", "30", "python", "-I", "-"],
                       code.encode(), limit=4096, timeout=38)

    def snapshot(self):
        saved = bounded([*self.exe, "python", "-I", "/opt/conpath/workspace.py", "pack"], limit=WORKSPACE_CAP)
        if saved.returncode or saved.clipped:
            raise RuntimeError("Could not checkpoint workspace files (limit 16 MiB and 256 entries)")
        return saved.out
