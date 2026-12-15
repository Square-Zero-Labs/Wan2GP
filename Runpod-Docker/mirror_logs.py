"""Batch local Supervisor logs to a global volume without blocking the app."""

import json
import os
from pathlib import Path
import signal
import sys
import threading

LOCAL = Path("/opt/wan2gp-local")
WORKSPACE = Path("/workspace")
MAX_BYTES = 50 * 1024 * 1024


def mirror(name):
    source = LOCAL / name
    if not source.exists():
        return
    dest = WORKSPACE / name
    cursor = LOCAL / f".{name}.cursor"
    inode, offset = json.loads(cursor.read_text()) if cursor.exists() else (None, 0)
    # Drain the previous file if Supervisor rotated between polls.
    paths = [source]
    if inode is not None and source.stat().st_ino != inode:
        old = LOCAL / f"{name}.1"
        if old.exists() and old.stat().st_ino == inode:
            paths.insert(0, old)
    for path in paths:
        with path.open("rb") as reader:
            stat = os.fstat(reader.fileno())
            if stat.st_ino != inode or stat.st_size < offset:
                inode, offset = stat.st_ino, 0
            reader.seek(offset)
            while data := reader.read(1024 * 1024):
                # Close after each batch to publish writes on object storage.
                # Truncate in place at the limit so tail -f keeps its handle.
                mode = "wb" if dest.exists() and dest.stat().st_size >= MAX_BYTES else "ab"
                with dest.open(mode) as out:
                    out.write(data)
                offset = reader.tell()
                temp = cursor.with_suffix(".tmp")
                temp.write_text(json.dumps([inode, offset]))
                temp.replace(cursor)


def main():
    names = ("wan2gp.log", "supervisord.log")
    # Let tail attach even if Wan2GP hasn't emitted its first line yet.
    for name in names:
        try:
            if not (WORKSPACE / name).exists():
                (WORKSPACE / name).touch()
        except OSError as exc:
            print(f"Could not create {name}: {exc}", file=sys.stderr, flush=True)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    while True:
        stopping = stop.is_set()
        for name in names:
            try:
                mirror(name)
            except OSError as exc:
                print(f"Could not mirror {name}: {exc}", file=sys.stderr, flush=True)
        if stopping:
            return
        stop.wait(2)


if __name__ == "__main__":
    main()
