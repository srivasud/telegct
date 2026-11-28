"""Process metadata from /proc (Linux), and workload classification."""

from __future__ import annotations

import os
import re


def cmdline(pid: int) -> list[str]:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return [p.decode(errors="replace") for p in f.read().split(b"\0") if p]
    except OSError:
        return []


def comm(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/comm") as f:
            return f.read().strip()
    except OSError:
        return ""


def ppid(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/stat") as f:
            # field 4; comm may contain spaces so split after the closing paren
            return int(f.read().rsplit(")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return 0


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


def classify(pid: int) -> str:
    joined = " ".join(" ".join(c) for c in ancestry_cmdlines(pid)).lower()
    name = comm(pid).lower()
    if "vllm" in joined or name.startswith("vllm"):
        return "vllm"
    if "torch" in joined or "python" in name:
        return "torch"
    return "other"


_FLAG = re.compile(r"^--([\w-]+)(?:=(.*))?$")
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


def vllm_flags(pid: int) -> dict[str, str]:
    """Parse vLLM CLI flags (--port, --gpu-memory-utilization) from the process tree."""
    flags: dict[str, str] = {}
    for argv in ancestry_cmdlines(pid):
        it = iter(range(len(argv)))
        for i in it:
            m = _FLAG.match(argv[i])
            if not m:
                continue
            key, val = m.group(1).replace("_", "-"), m.group(2)
            if val is None and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                val = argv[i + 1]
            flags.setdefault(key, val or "")
    return flags


def same_process(pid: int) -> bool:
    return pid == os.getpid()
