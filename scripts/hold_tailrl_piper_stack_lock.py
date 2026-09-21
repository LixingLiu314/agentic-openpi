#!/usr/bin/env python3
"""Hold the immutable dual-puppet stack flock until stdin closes.

The helper exists because opening a lock file with shell redirection follows
symlinks.  This Python 3.8-compatible process uses ``O_NOFOLLOW`` and retains
the advisory lock for the launcher's full lifetime.  It never imports ROS or
the Piper SDK and cannot open CAN.
"""

from __future__ import annotations

# This helper runs under the robot's CPython 3.8 deployment interpreter.
# ruff: noqa: UP006, UP007, UP035
import argparse
from contextlib import suppress
import fcntl
import os
import signal
import stat
from typing import Optional, Sequence


def hold(lock_path: str) -> int:
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        print(f"LOCK_ERROR cannot safely open stack lock: {exc}", flush=True)
        return 4
    try:
        metadata = os.fstat(fd)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid():
            print("LOCK_ERROR stack lock is not a caller-owned regular file", flush=True)
            return 4
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("LOCK_BUSY another supervised dual-puppet stack owns the immutable roles", flush=True)
            return 4

        def stop(_signum: int, _frame: object) -> None:
            raise SystemExit(0)

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        print("LOCKED", flush=True)
        while os.read(0, 1):
            pass
        return 0
    finally:
        with suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock-path", required=True)
    args = parser.parse_args(argv)
    return hold(args.lock_path)


if __name__ == "__main__":
    raise SystemExit(main())
