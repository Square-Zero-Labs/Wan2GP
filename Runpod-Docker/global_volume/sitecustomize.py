"""Loaded via PYTHONPATH only for the global-volume runtime."""

import os
import sys


def install(workspace):
    import shutil
    from pathlib import Path

    original = shutil.copystat

    def copystat(src, dst, *, follow_symlinks=True):
        # shutil.move falls back to copy2 across mounts. Once the bytes are
        # copied, RunPod rejects the utime/chmod step. Resolve outputs/ and
        # other local links before deciding which filesystem owns the file.
        path = Path(os.fsdecode(dst))
        if not follow_symlinks and path.is_symlink():
            path = path.parent.resolve() / path.name
        else:
            path = path.resolve()
        if not path.is_relative_to(workspace):
            return original(src, dst, follow_symlinks=follow_symlinks)

    shutil.copystat = copystat


def install_hub_moves(workspace, hub):
    import shutil
    from pathlib import Path

    # huggingface-hub 0.36.2 probes the destination's mode and chmods the
    # incomplete file before moving it. Neither step is useful on this mount.
    original = getattr(hub, "_chmod_and_move", None)
    if original is None:
        return

    def chmod_and_move(src, dst):
        if Path(src).resolve().is_relative_to(workspace) and Path(dst).resolve().is_relative_to(workspace):
            shutil.move(str(src), str(dst), copy_function=shutil.copyfile)
        else:
            original(src, dst)

    hub._chmod_and_move = chmod_and_move


if os.environ.get("WAN2GP_GLOBAL_STORAGE") == "true" and os.path.basename(sys.argv[0]) == "wgp.py":
    install("/workspace")
    # Mirror wgp.py's offline flag before the Hub reads its environment.
    if "--offline" in sys.argv:
        os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        from huggingface_hub import file_download
    except ModuleNotFoundError as exc:
        if exc.name != "huggingface_hub":
            raise
    else:
        install_hub_moves("/workspace", file_download)
