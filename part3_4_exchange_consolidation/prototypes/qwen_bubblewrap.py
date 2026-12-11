"""Unprivileged Linux bubblewrap analysis with an allowlisted Python runtime."""
import base64
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import sysconfig

from prototypes.qwen_docker import Result, WORKSPACE_CAP, bounded

BWRAP = "/usr/bin/bwrap"
HERE = Path(__file__).resolve().parent
SYSTEM_LIBS = ("libc", "libm", "libdl", "librt", "libpthread", "libutil", "libseccomp", "libz",
               "libgcc_s", "libstdc++", "libffi", "libbz2", "liblzma", "libexpat", "libcrypto",
               "libssl", "libgfortran", "libgomp", "libopenblas", "libsqlite3", "libuuid", "libquadmath")
PREFIX_LIBS = SYSTEM_LIBS + ("libpython*", "libiomp5", "libmkl_*", "libtbb", "libmpdec", "libgomp",
                            "libzstd", "libncursesw", "libtinfo", "libreadline")
PACKAGES = ("numpy", "pandas", "dateutil", "pytz", "tzdata", "six")


def runtime():
    if sys.platform != "linux" or platform.machine() != "x86_64" or not Path(BWRAP).is_file():
        raise RuntimeError("The bubblewrap backend requires x86_64 Linux and /usr/bin/bwrap")
    mounts = {}
    def add(source, target):
        source = Path(source)
        if not source.exists():
            raise RuntimeError(f"Missing sandbox runtime component {source.name}")
        mounts[str(target)] = source.resolve()
    add(sys.executable, "/runtime/bin/python3")
    loader = "/lib64/ld-linux-x86-64.so.2"
    add(loader, loader)
    syslib = Path("/lib/x86_64-linux-gnu")
    add(syslib / "libseccomp.so.2", "/syslib/libseccomp.so.2")
    for folder, target, libs in ((syslib, "/syslib", SYSTEM_LIBS),
                                 (Path(sys.base_prefix)/"lib", "/runtime/lib", PREFIX_LIBS)):
        for name in libs:
            for p in sorted(folder.glob(name + ".so*")):
                if p.is_file():
                    add(p, Path(target)/p.name)
    stdlib = Path(sysconfig.get_path("stdlib"))
    stdname = f"python{sys.version_info.major}.{sys.version_info.minor}"
    # Do not bind the entire prefix, stdlib adjacent site-packages, or user site.
    for p in sorted(stdlib.iterdir()):
        if ((p.is_dir() and p.name in sys.stdlib_module_names) or p.name == "lib-dynload"
                or (p.suffix == ".py" and p.stem in sys.stdlib_module_names)
                or (p.suffix == ".py" and p.name.startswith("_sysconfigdata_"))):
            add(p, Path("/runtime/lib") / stdname / p.name)
    for name in PACKAGES:
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.origin:
            if name in ("pytz", "tzdata"):
                continue
            raise RuntimeError(f"Install {name} in the trusted analysis Python environment")
        origin = Path(spec.origin)
        pkg = origin.parent if spec.submodule_search_locations else origin
        add(pkg, Path("/runtime/site")/pkg.name)
        bundled = pkg.parent/(name+".libs")
        if bundled.is_dir():
            add(bundled, Path("/runtime/site")/bundled.name)
    for file in ("workspace.py", "bubblewrap_runner.py"):
        add(HERE/"qwen_sandbox"/file, Path("/opt/conpath")/file)
    return mounts


@lru_cache(maxsize=1)
def _runtime_config():
    mounts = runtime()
    digest = hashlib.sha256()
    seen = {}
    # Hash mounted contents once at startup. A different runtime cannot resume
    # a frozen trajectory under the same identity.
    for dest, src in sorted(mounts.items()):
        digest.update(dest.encode() + b"\0")
        files = sorted(src.rglob("*")) if src.is_dir() else [src]
        for f in files:
            if f.is_symlink():
                digest.update(str(f.relative_to(src)).encode()+b"->"+os.readlink(f).encode()+b"\0")
            elif f.is_file():
                if f not in seen:
                    with f.open("rb") as stream:
                        h = hashlib.sha256()
                        for buf in iter(lambda: stream.read(1024*1024), b""):
                            h.update(buf)
                    seen[f] = h.digest()
                digest.update(str(f.relative_to(src)).encode()+b"\0"+seen[f])
    digest.update(Path(__file__).read_bytes())
    options = [BWRAP, "--unshare-user", "--unshare-all", "--disable-userns", "--uid","65534","--gid","65534",
               "--cap-drop","ALL","--die-with-parent","--new-session","--clearenv","--setenv","HOME","/tmp",
               "--setenv","LD_LIBRARY_PATH","/runtime/lib:/syslib","--setenv","LC_ALL","C.UTF-8",
               "--setenv","OPENBLAS_NUM_THREADS","1","--setenv","MKL_NUM_THREADS","1",
               "--setenv","MKL_THREADING_LAYER","SEQUENTIAL","--setenv","OMP_NUM_THREADS","1"]
    for dest, src in sorted(mounts.items()):
        options.extend(["--ro-bind", str(src), dest])
    # There is no /proc, entire /dev, /sys, /home, Docker socket, GPU, or writable host bind.
    options.extend(["--ro-bind","/dev/null","/dev/null","--size",str(32*1024*1024),"--perms","1777",
                    "--tmpfs","/tmp","--size",str(64*1024*1024),"--perms","1777","--tmpfs","/work"])
    return "bwrap-sha256:"+digest.hexdigest(), options


class Bubblewrap:
    def __init__(self, image, config):
        self.image_id, self.options = _runtime_config()
        # The caller supplies a freshly allocated, empty temporary directory.
        # Check the exact isolation policy and numeric runtime before sending a model request.
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=config) as empty_data, self.turn(empty_data, None) as w:
            outcome = w.python("import numpy as np, pandas as pd\nprint(pd.Series(np.arange(3)).sum())")
        if outcome.returncode or outcome.out.strip() != b"3":
            raise RuntimeError("The restricted analysis Python could not load NumPy and pandas. "
                               "Use a Python environment with compatible wheels, or the Docker backend.")

    @contextmanager
    def turn(self, data, workspace):
        command = [*self.options, "--ro-bind",str(Path(data).resolve()),"/data","--chdir","/work",
                   "--remount-ro","/","--","/runtime/bin/python3","-I","-S","/opt/conpath/bubblewrap_runner.py"]
        yield Worker(command, workspace)


class Worker:
    def __init__(self, command, workspace):
        self.command = command
        self.workspace = workspace

    def python(self, code):
        encoded = code.encode("utf-8")
        if len(encoded) > 16384:
            raise ValueError("Local analysis code is too large")
        body = len(encoded).to_bytes(4, "big") + encoded + (self.workspace or b"")
        result = bounded(self.command, body, limit=WORKSPACE_CAP + 16384, timeout=42)
        if result.returncode or result.clipped:
            raise RuntimeError("Bubblewrap could not start or checkpoint the restricted Python action")
        n = int.from_bytes(result.out[:4], "big")
        if not 1 <= n <= 12288 or len(result.out) < 4 + n:
            raise RuntimeError("Invalid sandbox response")
        fields = json.loads(result.out[4:4+n])
        if (not isinstance(fields, dict) or type(fields.get("returncode")) is not int
                or type(fields.get("clipped")) is not bool or not isinstance(fields.get("out"), str)
                or not isinstance(fields.get("err"), str)):
            raise RuntimeError("Invalid sandbox execution metadata")
        stdout = base64.b64decode(fields["out"], validate=True)
        stderr = base64.b64decode(fields["err"], validate=True)
        new_workspace = result.out[4+n:]
        if len(stdout) > 4096 or len(stderr) > 2048 or not new_workspace or len(new_workspace) > WORKSPACE_CAP:
            raise RuntimeError("Invalid sandbox workspace size")
        self.workspace = new_workspace
        return Result(fields["returncode"], stdout, stderr, fields["clipped"])

    def snapshot(self):
        if self.workspace is None:
            raise RuntimeError("No confirmed local workspace")
        return self.workspace
