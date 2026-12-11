"""Trusted supervisor and restricted child, launched only inside an isolated bubblewrap mount."""
import array
import base64
import ctypes
import errno
import io
import json
import os
import resource
import select
import socket
import subprocess
import sys
import tempfile
import time


sys.path.insert(0, "/opt/conpath")
from workspace import MAX_BYTES, ROOT, pack, restore


class Arg(ctypes.Structure):
    _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_uint), ("a", ctypes.c_uint64), ("b", ctypes.c_uint64)]


class Reply(ctypes.Structure):
    _fields_ = [("id", ctypes.c_uint64), ("val", ctypes.c_int64), ("error", ctypes.c_int32), ("flags", ctypes.c_uint32)]


def restrict(channel):
    # No new processes/threads, networking, cross-process access, or namespace changes.
    # All syscalls outside this whitelist return EPERM. libseccomp also checks the ABI.
    lib = ctypes.CDLL("/syslib/libseccomp.so.2", use_errno=True)
    lib.seccomp_init.argtypes = (ctypes.c_uint32,)
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
    lib.seccomp_rule_add.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint)
    lib.seccomp_rule_add_array.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                          ctypes.c_uint, ctypes.POINTER(Arg))
    lib.seccomp_notify_fd.argtypes = (ctypes.c_void_p,)
    lib.seccomp_load.argtypes = (ctypes.c_void_p,)
    lib.seccomp_release.argtypes = (ctypes.c_void_p,)
    ctx = lib.seccomp_init(0x00050000 | errno.EPERM)
    if not ctx:
        raise RuntimeError("Could not allocate syscall filter")
    names = """read write readv writev pread64 pwrite64 close lseek mmap mprotect munmap mremap madvise
        brk arch_prctl fstat newfstatat stat lstat statx statfs fstatfs access faccessat faccessat2
        getdents64 readlink readlinkat getcwd chdir fchdir getpid getppid gettid
        getuid geteuid getgid getegid getgroups uname sysinfo clock_gettime clock_getres gettimeofday
        nanosleep clock_nanosleep rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack restart_syscall
        futex getrandom sched_getaffinity sched_yield getcpu getrusage times getrlimit
        fcntl dup dup2 dup3 pipe pipe2 poll ppoll select pselect6
        fsync fdatasync truncate ftruncate rmdir unlink unlinkat rename renameat renameat2
        chmod fchmod fchmodat umask utime utimes utimensat
        getxattr lgetxattr fgetxattr listxattr llistxattr flistxattr exit exit_group""".split()
    try:
        for name in names:
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and lib.seccomp_rule_add(ctx, 0x7fff0000, number, 0):
                raise RuntimeError("Could not configure syscall filter")
        allow, notify = 0x7fff0000, 0x7fc00000
        def rule(action, name, arg=None):
            nr = lib.seccomp_syscall_resolve_name(name.encode())
            if nr < 0 or lib.seccomp_rule_add_array(ctx, action, nr, int(arg is not None),
                                                    ctypes.byref(arg) if arg is not None else None):
                raise RuntimeError("Could not configure file creation budget")
        # Only potentially inode-creating opens require a supervisor decision.
        # O_TMPFILE includes O_DIRECTORY. Mask only its unique bit.
        tmpbit = os.O_TMPFILE & ~os.O_DIRECTORY
        for name, index in (("open", 1), ("openat", 2)):
            rule(allow, name, Arg(index, 7, os.O_CREAT | tmpbit, 0))
            for bit in (os.O_CREAT, tmpbit):
                rule(notify, name, Arg(index, 7, bit, bit))
        for name in ("mkdir", "mkdirat", "link", "linkat", "symlink", "symlinkat"):
            rule(notify, name)
        # Pass the notification FD to our supervisor, then close the sole socket
        # before entering generated code. Creating or receiving sockets is denied.
        rule(allow, "sendmsg", Arg(0, 4, channel.fileno(), 0))
        if lib.seccomp_load(ctx):
            raise RuntimeError("Could not load syscall filter")
        fd = lib.seccomp_notify_fd(ctx)
        if fd < 0:
            raise RuntimeError("Kernel lacks seccomp user notification")
        channel.sendmsg([b"F"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))])
        channel.close()
    finally:
        lib.seccomp_release(ctx)


def set_limit(which, size):
    soft, hard = resource.getrlimit(which)
    actual = size if hard == resource.RLIM_INFINITY else min(hard, size)
    resource.setrlimit(which, (actual, actual))


def child():
    code = sys.stdin.buffer.read(16385)
    if len(code) > 16384:
        raise ValueError("Oversized program")
    # Single-thread execution also bounds memory and CPU for the entire untrusted process.
    set_limit(resource.RLIMIT_CPU, 25)
    set_limit(resource.RLIMIT_AS, 1024 * 1024 * 1024)
    set_limit(resource.RLIMIT_FSIZE, MAX_BYTES)
    set_limit(resource.RLIMIT_NOFILE, 64)
    set_limit(resource.RLIMIT_CORE, 0)
    os.chdir("/work")
    sys.path = [p for p in sys.path if p != "/opt/conpath"] + ["/runtime/site", "/work"]
    restrict(socket.socket(fileno=int(sys.argv[2])))
    exec(compile(code, "<analysis>", "exec"), {"__name__": "__main__"})


def supervise(proc, channel, code):
    # Keep the kernel metadata consumed by small files bounded as well as the
    # tmpfs data capacity. The child cannot start any new threads or processes.
    channel.settimeout(5)
    proc.stdin.write(code)
    proc.stdin.close()
    raw, anc, _, _ = channel.recvmsg(1, socket.CMSG_SPACE(4))
    if raw != b"F" or len(anc) != 1 or anc[0][:2] != (socket.SOL_SOCKET, socket.SCM_RIGHTS):
        raise RuntimeError("No file budget monitor")
    fd = int.from_bytes(anc[0][2], sys.byteorder)
    lib = ctypes.CDLL("/syslib/libseccomp.so.2")
    req, resp = ctypes.c_void_p(), ctypes.c_void_p()
    if lib.seccomp_notify_alloc(ctypes.byref(req), ctypes.byref(resp)) != 0:
        os.close(fd)
        raise RuntimeError("Could not allocate file budget monitor")
    try:
        sizes = (ctypes.c_ushort * 3)()
        # SECCOMP_GET_NOTIF_SIZES on x86_64. The kernel requires zeroed receive buffers.
        if ctypes.CDLL(None).syscall(317, 3, 0, ctypes.byref(sizes)) < 0:
            raise RuntimeError("Cannot query kernel notification buffers")
        deadline = time.monotonic() + 30
        created = 0
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        while proc.poll() is None:
            if time.monotonic() > deadline:
                raise TimeoutError("Local Python action timed out")
            events = poll.poll(50)
            if not events or not events[0][1] & select.POLLIN:
                continue
            ctypes.memset(req, 0, sizes[0])
            rc = lib.seccomp_notify_receive(fd, req)
            if rc in (-errno.ENOENT, -errno.ECANCELED, -errno.EINTR):
                continue
            if rc != 0:
                raise RuntimeError(f"Failed to read file budget notification ({rc})")
            reply = ctypes.cast(resp, ctypes.POINTER(Reply)).contents
            reply.id = ctypes.cast(req, ctypes.POINTER(ctypes.c_uint64)).contents.value
            reply.val = 0
            created += 1
            reply.flags, reply.error = (1, 0) if created <= 512 else (0, -errno.EDQUOT)
            if lib.seccomp_notify_respond(fd, resp) not in (0, -errno.ENOENT):
                raise RuntimeError("Failed to resolve file budget notification")
    finally:
        os.close(fd)
        lib.seccomp_notify_free(req, resp)


def dispatch():
    # The file archive is decoded, restored and packed only inside this mount namespace.
    # No process running generated code exists while restore/pack touches the workspace.
    set_limit(resource.RLIMIT_CPU, 35)
    set_limit(resource.RLIMIT_AS, 1280 * 1024 * 1024)
    set_limit(resource.RLIMIT_CORE, 0)
    header = sys.stdin.buffer.read(4)
    code_length = int.from_bytes(header, "big")
    if len(header) != 4 or code_length > 16384:
        raise ValueError("Invalid command length")
    code = sys.stdin.buffer.read(code_length)
    prior = sys.stdin.buffer.read(17 * 1024 * 1024 + 1)
    if len(prior) > 17 * 1024 * 1024:
        raise ValueError("Oversized workspace")
    if prior:
        restore(ROOT, prior)
    # These files live in this namespace's bounded tmpfs, with no path visible to
    # the child. Output never enters the host subprocess pipes until the child exits.
    with tempfile.TemporaryFile(dir="/tmp") as out, tempfile.TemporaryFile(dir="/tmp") as err:
        parent, worker = socket.socketpair()
        with parent, worker:
            proc = subprocess.Popen([sys.executable, "-I", "-S", "/opt/conpath/bubblewrap_runner.py",
                                     "child", str(worker.fileno())], stdin=subprocess.PIPE, stdout=out,
                                    stderr=err, pass_fds=(worker.fileno(),))
            worker.close()
            try:
                supervise(proc, parent, code)
            finally:
                proc.kill()
                proc.wait()
                proc.stdin.close()
        clipped = False
        result = {"returncode": proc.returncode}
        for stream, key, limit in ((out, "out", 4096), (err, "err", 2048)):
            stream.seek(0)
            value = stream.read(limit + 1)
            clipped |= len(value) > limit
            result[key] = base64.b64encode(value[:limit]).decode("ascii")
        result["clipped"] = clipped
    archive = io.BytesIO()
    pack(ROOT, archive)
    metadata = json.dumps(result).encode()
    sys.stdout.buffer.write(len(metadata).to_bytes(4, "big") + metadata + archive.getvalue())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "child":
        child()
    elif not sys.argv[1:]:
        dispatch()
    else:
        raise SystemExit(2)
