"""Process metadata from /proc (Linux), and workload classification."""

from __future__ import annotations

import os
import re
import socket

# Overridable so tests can build a fake process tree on any OS.
PROC_ROOT = "/proc"
MACHINE_ID_PATHS = ("/etc/machine-id", "/var/lib/dbus/machine-id")


def cmdline(pid: int) -> list[str]:
    try:
        with open(f"{PROC_ROOT}/{pid}/cmdline", "rb") as f:
            return [p.decode(errors="replace") for p in f.read().split(b"\0") if p]
    except OSError:
        return []


def comm(pid: int) -> str:
    try:
        with open(f"{PROC_ROOT}/{pid}/comm") as f:
            return f.read().strip()
    except OSError:
        return ""


def _stat_field(pid: int, field: int) -> int:
    """Integer field ``field`` (1-based, as in proc(5)) of /proc/<pid>/stat."""
    try:
        with open(f"{PROC_ROOT}/{pid}/stat") as f:
            # comm (field 2) may contain spaces, so split after the closing paren;
            # the remainder starts at field 3.
            return int(f.read().rsplit(")", 1)[1].split()[field - 3])
    except (OSError, IndexError, ValueError):
        return 0


def ppid(pid: int) -> int:
    return _stat_field(pid, 4)


def start_ticks(pid: int) -> int:
    """Process start time in clock ticks since boot (field 22). With the pid it
    identifies one process lifetime, so a restarted engine gets a new identity."""
    return _stat_field(pid, 22)


_machine_id: str | None = None


def machine_id() -> str:
    """Stable, non-secret host identity: /etc/machine-id, else the hostname."""
    global _machine_id
    if _machine_id is None:
        for path in MACHINE_ID_PATHS:
            try:
                with open(path) as f:
                    value = f.read().strip()
            except OSError:
                continue
            if value:
                _machine_id = value
                break
        else:
            _machine_id = socket.gethostname()
    return _machine_id


def ancestry_cmdlines(pid: int, depth: int = 4) -> list[list[str]]:
    """cmdline of pid and its parents. vLLM GPU workers are child processes of
    the API server, so the flags we care about live on an ancestor."""
    out, cur = [], pid
    for _ in range(depth):
        if cur <= 1:
            break
        out.append(cmdline(cur))
        cur = ppid(cur)
    return out


def _ancestors(pid: int, depth: int) -> list[int]:
    out, cur = [], pid
    for _ in range(depth):
        if cur <= 1 or cur in out:
            break
        out.append(cur)
        cur = ppid(cur)
    return out


def is_vllm_entrypoint(argv: list[str]) -> bool:
    """True for a vLLM server command line: ``vllm serve``, ``-m vllm.entrypoints.*``
    or ``-m dynamo.vllm``. Child process titles such as ``VLLM::EngineCore`` are not
    entrypoints; they belong to the engine root above them."""
    for i, arg in enumerate(argv):
        if arg.startswith(("vllm.entrypoints", "dynamo.vllm")):
            return True
        if os.path.basename(arg) == "vllm" and argv[i + 1 : i + 2] == ["serve"]:
            return True
    return False


def _mentions_vllm(pid: int) -> bool:
    return "vllm" in " ".join(cmdline(pid)).lower() or comm(pid).lower().startswith(
        "vllm"
    )


def engine_root(pid: int, depth: int = 8) -> tuple[int, bool]:
    """Map a vLLM GPU process to its engine root.

    Returns ``(root_pid, is_entrypoint)``. The root is the top-most ancestor whose
    command line is a vLLM entrypoint (the API server that owns the HTTP port). If no
    entrypoint is visible, the top-most ancestor that mentions vLLM is returned with
    ``is_entrypoint=False`` so the caller can report that the endpoint is unknown.
    """
    chain = _ancestors(pid, depth)
    entry = [p for p in chain if is_vllm_entrypoint(cmdline(p))]
    if entry:
        return entry[-1], True
    vllm_like = [p for p in chain if _mentions_vllm(p)]
    return (vllm_like[-1] if vllm_like else pid), False


def engine_chain(pid: int, root: int, depth: int = 8) -> list[int]:
    """PIDs from ``pid`` up to and including ``root``."""
    chain = _ancestors(pid, depth)
    return chain[: chain.index(root) + 1] if root in chain else [pid]


def classify(pid: int) -> str:
    joined = " ".join(" ".join(c) for c in ancestry_cmdlines(pid)).lower()
    name = comm(pid).lower()
    if "vllm" in joined or name.startswith("vllm"):
        return "vllm"
    if "torch" in joined or "python" in name:
        return "torch"
    return "other"


_FLAG = re.compile(r"^--([\w-]+)(?:=(.*))?$")
_SHORT_FLAGS = {
    "-tp": "tensor-parallel-size",
    "-pp": "pipeline-parallel-size",
    "-dp": "data-parallel-size",
}
_SECRET_FLAG = re.compile(r"(?i)(token|key|secret|password)")


def redact_cmdline(argv: list[str]) -> list[str]:
    """Redact values belonging to command-line flags that commonly carry secrets."""
    redacted: list[str] = []
    index = 0
    while index < len(argv):
        argument = argv[index]
        flag, separator, _ = argument.partition("=")
        if flag.startswith("-") and _SECRET_FLAG.search(flag):
            if separator:
                redacted.append(f"{flag}=***")
                index += 1
                continue
            redacted.append(argument)
            if index + 1 < len(argv) and not argv[index + 1].startswith("-"):
                redacted.append("***")
                index += 2
                continue
        else:
            redacted.append(argument)
        index += 1
    return redacted


def vllm_flags(pid: int, depth: int = 4) -> dict[str, str]:
    """Parse vLLM CLI flags from the process tree, nearest process first.

    Long flags (``--port 8001``, ``--port=8001``), the short parallelism aliases
    ``-tp/-pp/-dp``, and the positional model of ``vllm serve <model>`` (as ``model``).
    Pass ``depth=1`` for an engine root: processes above it are not vLLM, so their
    flags (e.g. a wrapper script's ``--port``) must not leak into the engine's.
    """
    flags: dict[str, str] = {}
    for argv in ancestry_cmdlines(pid, depth):
        for i, arg in enumerate(argv):
            nxt = argv[i + 1] if i + 1 < len(argv) else None
            if arg == "serve" and i and os.path.basename(argv[i - 1]) == "vllm":
                if nxt is not None and not nxt.startswith("-"):
                    flags.setdefault("model", nxt)
                continue
            short_key, _, short_val = arg.partition("=")
            if short_key in _SHORT_FLAGS:
                val = short_val or (nxt if nxt and not nxt.startswith("-") else "")
                flags.setdefault(_SHORT_FLAGS[short_key], val)
                continue
            m = _FLAG.match(arg)
            if not m:
                continue
            key, val = m.group(1).replace("_", "-"), m.group(2)
            if val is None and nxt is not None and not nxt.startswith("--"):
                val = nxt
            flags.setdefault(key, val or "")
    return flags


def same_process(pid: int) -> bool:
    return pid == os.getpid()
