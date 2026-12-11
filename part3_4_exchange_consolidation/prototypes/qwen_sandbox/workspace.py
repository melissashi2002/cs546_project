"""Transfer bounded regular workspace files. Runs inside the disposable container only."""

import io
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import zipfile


ROOT = Path("/work")
MAX_BYTES = 16 * 1024 * 1024
MAX_FILES = 256


def check_name(name):
    path = PurePosixPath(name)
    if (path.is_absolute() or not path.parts or ".." in path.parts or str(path) != name
            or "\\" in name or len(name.encode()) > 512):
        raise ValueError("Unsafe workspace path")
    return path


def pack(root, target):
    # Reject symlinks and special files. Never follow them into /data or /proc.
    # Read each regular file through a no-follow FD and enforce limits while reading.
    total, count = 0, 0
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for folder, dirs, files, dirfd in os.fwalk(root, follow_symlinks=False):
            count += len(dirs) + len(files)
            if count > MAX_FILES:
                raise ValueError("Too many workspace entries")
            for directory in dirs:
                if not stat.S_ISDIR(os.stat(directory, dir_fd=dirfd, follow_symlinks=False).st_mode):
                    raise ValueError("Non-directory in workspace tree")
                name = str((Path(folder) / directory).relative_to(root))
                check_name(name)
                archive.writestr(name + "/", b"")
            for filename in files:
                name = str((Path(folder) / filename).relative_to(root))
                check_name(name)
                with os.fdopen(os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dirfd), "rb") as f:
                    if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                        raise ValueError("Non-regular workspace file")
                    data = f.read(MAX_BYTES - total + 1)
                total += len(data)
                if total > MAX_BYTES:
                    raise ValueError("Workspace exceeds the checkpoint limit")
                archive.writestr(name, data)


def restore(root, content):
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        entries = archive.infolist()
        if len(entries) > MAX_FILES or sum(i.file_size for i in entries) > MAX_BYTES:
            raise ValueError("Workspace exceeds the checkpoint limit")
        for item in entries:
            path = root / check_name(item.filename.rstrip("/") if item.is_dir() else item.filename)
            if item.is_dir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as target:
                    target.write(archive.read(item))


if __name__ == "__main__":
    if sys.argv[1:] == ["pack"]:
        pack(ROOT, sys.stdout.buffer)
    elif sys.argv[1:] == ["restore"]:
        restore(ROOT, sys.stdin.buffer.read(MAX_BYTES + 1024 * 1024))
    else:
        raise SystemExit(2)
