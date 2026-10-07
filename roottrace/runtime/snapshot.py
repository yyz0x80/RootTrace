"""Independent copy-on-write snapshots for disposable verification worktrees."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
from pathlib import Path


def cow_available() -> bool:
    """The first implementation uses macOS clonefile, which never hard-links."""
    return platform.system() == "Darwin" and hasattr(ctypes.CDLL(None), "clonefile")


def clone_tree(source: Path, destination: Path) -> None:
    """Clone regular files without following symlinks or copying file contents."""
    if not cow_available():
        raise OSError("clonefile is unavailable")
    if source.stat().st_dev != destination.parent.stat().st_dev:
        raise OSError("source and sandbox are on different filesystems")
    libc = ctypes.CDLL(None, use_errno=True)
    clonefile = libc.clonefile
    clonefile.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
    clonefile.restype = ctypes.c_int

    def clone_file(src: str, dst: str) -> str:
        if clonefile(os.fsencode(src), os.fsencode(dst), 0) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        return dst

    shutil.copytree(source, destination, symlinks=True, copy_function=clone_file)
