"""Select the RunPod runtime directory and persist settings on global volumes."""

import errno
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading

WORKSPACE = Path("/workspace")
LOCAL = Path("/opt/wan2gp-local")
RUNTIME = Path("/opt/wan2gp-runtime")
SOURCE = Path("/opt/wan2gp_source")


def storage_mode(requested):
    if requested in ("global", "standard"):
        return requested
    if requested != "auto":
        raise ValueError("WAN2GP_STORAGE must be auto, standard or global")

    # Global mounts may reject chmod or silently ignore it. Check both modes
    # on a new file only. Creation failures (full/read-only disk) must surface.
    with tempfile.NamedTemporaryFile(dir=WORKSPACE, prefix=".wan2gp-probe-") as probe:
        for mode in (0o600, 0o640):
            try:
                os.chmod(probe.name, mode)
            except OSError as exc:
                if exc.errno in (errno.EPERM, errno.EACCES, errno.ENOTSUP, errno.ENOSYS):
                    return "global"
                raise
            if os.stat(probe.name).st_mode & 0o777 != mode:
                return "global"
    return "standard"


def read_settings(path):
    data = path.read_bytes()
    if not isinstance(json.loads(data), dict):
        raise ValueError(f"Expected a settings object in {path}")
    return data


def prepare(requested):
    WORKSPACE.mkdir(exist_ok=True)
    mode = storage_mode(requested)
    root = LOCAL if mode == "global" else WORKSPACE
    app = root / "Wan2GP"
    print(f"Wan2GP storage: {mode}, application: {app}", flush=True)
    app.mkdir(parents=True, exist_ok=True)
    if not (app / "wgp.py").is_file():
        print("Restoring Wan2GP application files...", flush=True)
        subprocess.run(["rsync", "-a", "--no-owner", "--no-group",
                        f"{SOURCE}/", f"{app}/"], check=True)

    if mode == "global":
        # Only create links on the container disk. Never execute a checkout
        # or replay a dependency manifest from a failed global-volume restore.
        for name in ("ckpts", "loras", "outputs"):
            target = WORKSPACE / name
            target.mkdir(exist_ok=True)
            link = app / name
            if not link.is_symlink() or link.readlink() != target:
                link.symlink_to(target, target_is_directory=True)

        config = WORKSPACE / "config"
        config.mkdir(exist_ok=True)
        saved = config / "wgp_config.json"
        current = app / saved.name
        if not current.exists():
            for candidate in (saved, config / "wgp_config.backup.json"):
                try:
                    data = read_settings(candidate)
                except FileNotFoundError:
                    continue
                except ValueError as exc:
                    print(f"Skipping invalid settings in {candidate}: {exc}", file=sys.stderr)
                    continue
                current.write_bytes(data)
                break

    if RUNTIME.is_symlink():
        RUNTIME.unlink()
    RUNTIME.symlink_to(root, target_is_directory=True)


def sync_config():
    # Wan2GP atomically replaces its local JSON. Copy only complete changes,
    # without copying metadata or polling the object store every interval.
    current = LOCAL / "Wan2GP/wgp_config.json"
    saved = WORKSPACE / "config/wgp_config.json"
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    previous = None
    while True:
        stopping = stop.is_set()
        try:
            if current.is_file():
                data = read_settings(current)
                if data != previous:
                    # Never truncate both copies at once. A new container can
                    # fall back to the second if a write was interrupted.
                    saved.write_bytes(data)
                    saved.with_name("wgp_config.backup.json").write_bytes(data)
                    previous = data
        except (ValueError, OSError) as exc:
            print(f"Could not save Wan2GP settings: {exc}", file=sys.stderr, flush=True)
        if stopping:
            return
        stop.wait(5)


if __name__ == "__main__":
    if sys.argv[1:] == ["sync-config"]:
        sync_config()
    else:
        prepare(os.environ.get("WAN2GP_STORAGE", "auto"))
