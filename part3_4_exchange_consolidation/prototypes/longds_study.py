"""Isolate writers to a LongDS study directory."""
from contextlib import contextmanager
import fcntl


@contextmanager
def exclusive(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".study.lock").open("a") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"A study process is already active in {directory}") from None
        yield
