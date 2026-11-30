"""Thread dumps: in-process via sys._current_frames, out-of-process via py-spy."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import traceback
from typing import Any


def in_process() -> list[dict[str, Any]]:
    names = {t.ident: (t.name, t.daemon) for t in threading.enumerate()}
    out = []
    for ident, frame in sys._current_frames().items():
        name, daemon = names.get(ident, (f"thread-{ident}", False))
        stack = [
            f"{fs.filename}:{fs.lineno} {fs.name}"
            for fs in traceback.extract_stack(frame)
        ]
        out.append(
            {
                "ident": ident,
                "name": name,
                "daemon": daemon,
                "stack": list(reversed(stack)),
            }
        )
    return out


def external(
    pid: int, native: bool = False, timeout: float = 20
) -> tuple[list[dict[str, Any]], str]:
    """Dump another process's threads with py-spy (needs ptrace permission)."""
    exe = shutil.which("py-spy")
    if not exe:
        return [], "py-spy not installed; pip install py-spy for external thread dumps"
    cmd = [exe, "dump", "--pid", str(pid), "--json"] + (["--native"] if native else [])
    try:
        # argv list from shutil.which + an int pid; no shell, no user strings.
        res = subprocess.run(  # noqa: S603
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        return [], "py-spy timed out"
    if res.returncode != 0:
        return [], f"py-spy failed: {res.stderr.strip()[:300]}"
    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError:
        return [], "py-spy output was not JSON"
    out = []
    for t in data:
        frames = [
            f"{f.get('filename')}:{f.get('line')} {f.get('name')}"
            for f in t.get("frames", [])
        ]
        out.append(
            {
                "ident": t.get("thread_id"),
                "name": t.get("thread_name") or "",
                "daemon": False,
                "stack": frames,
                "active": t.get("active"),
            }
        )
    return out, ""
