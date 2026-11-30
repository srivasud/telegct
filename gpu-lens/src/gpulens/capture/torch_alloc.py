"""PyTorch caching-allocator capture (works for ROCm/HIP and CUDA builds alike;
PyTorch exposes HIP devices through the torch.cuda namespace).

* ``enable_history`` turns on stack recording so each live block remembers the
  Python stack that allocated it.
* ``stats`` is cheap - used on every sample.
* ``allocation_map`` takes the full snapshot and summarizes it into segments and
  top allocation sites. The raw pickle can also be kept; it opens directly in
  https://pytorch.org/memory_viz.
"""

from __future__ import annotations

import contextlib
import logging
import pickle
from collections import defaultdict
from typing import Any

from gpulens.model import AllocatorStats, AllocSite

log = logging.getLogger(__name__)
_IGNORE = ("torch/", "gpulens/", "<frozen", "site-packages/torch")


def _torch():
    # torch is optional, and a broken CUDA/ROCm install can raise anything on import.
    with contextlib.suppress(Exception):
        import torch  # type: ignore

        if torch.cuda.is_available():
            return torch
    return None


def available() -> bool:
    return _torch() is not None


def enable_history(max_entries: int = 100_000) -> bool:
    torch = _torch()
    if torch is None:
        return False
    try:
        torch.cuda.memory._record_memory_history(max_entries=max_entries)
        return True
    except Exception as e:  # pragma: no cover
        log.warning("could not enable allocator history: %s", e)
        return False


def stats() -> list[AllocatorStats]:
    torch = _torch()
    if torch is None:
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        try:
            s = torch.cuda.memory_stats(i)
        except Exception:  # noqa: S112  # pragma: no cover - skip a device that errors
            continue
        out.append(
            AllocatorStats(
                gpu_index=i,
                reserved_bytes=int(s.get("reserved_bytes.all.current", 0)),
                allocated_bytes=int(s.get("allocated_bytes.all.current", 0)),
                peak_allocated_bytes=int(s.get("allocated_bytes.all.peak", 0)),
                num_alloc_retries=int(s.get("num_alloc_retries", 0)),
                num_ooms=int(s.get("num_ooms", 0)),
            )
        )
    return out


def _frame_str(fr: dict[str, Any]) -> str:
    return f"{fr.get('filename', '?')}:{fr.get('line', 0)} {fr.get('name', '?')}"


def _user_stack(frames: list[dict[str, Any]], depth: int) -> list[str]:
    """Drop framework-internal frames so sites group by the user's code."""
    user = [
        f for f in frames if not any(s in str(f.get("filename", "")) for s in _IGNORE)
    ]
    return [_frame_str(f) for f in (user or frames)[:depth]]


def summarize(
    snapshot: dict[str, Any], top_n: int = 25, depth: int = 6
) -> tuple[list[dict], list[AllocSite]]:
    """Turn a raw torch memory snapshot into per-device segment stats and top sites."""
    seg_summary: dict[int, dict[str, Any]] = defaultdict(
        lambda: {
            "segments": 0,
            "reserved_bytes": 0,
            "allocated_bytes": 0,
            "inactive_bytes": 0,
            "largest_free_block": 0,
            "blocks": 0,
        }
    )
    sites: dict[tuple[str, ...], list[int]] = defaultdict(lambda: [0, 0])
    for seg in snapshot.get("segments", []):
        d = seg_summary[int(seg.get("device", 0))]
        d["segments"] += 1
        d["reserved_bytes"] += int(seg.get("total_size", 0))
        d["allocated_bytes"] += int(seg.get("allocated_size", 0))
        for b in seg.get("blocks", []):
            d["blocks"] += 1
            size = int(b.get("size", 0))
            if b.get("state") == "inactive":
                d["inactive_bytes"] += size
                d["largest_free_block"] = max(d["largest_free_block"], size)
            elif b.get("state") == "active_allocated":
                key = tuple(_user_stack(b.get("frames", []), depth)) or (
                    "<no stack: enable history>",
                )
                sites[key][0] += size
                sites[key][1] += 1
    segments = []
    for dev, d in sorted(seg_summary.items()):
        d["device"] = dev
        # Fragmentation: share of free-but-reserved memory not in the largest hole.
        d["fragmentation"] = (
            round(1 - d["largest_free_block"] / d["inactive_bytes"], 4)
            if d["inactive_bytes"]
            else 0.0
        )
        segments.append(d)
    top = sorted(sites.items(), key=lambda kv: kv[1][0], reverse=True)[:top_n]
    return segments, [AllocSite(list(k), v[0], v[1]) for k, v in top]


def allocation_map(
    keep_raw: bool = False,
) -> tuple[list[dict], list[AllocSite], bytes | None]:
    torch = _torch()
    if torch is None:
        return [], [], None
    try:
        snap = torch.cuda.memory._snapshot()
    except Exception as e:  # pragma: no cover
        log.warning("allocator snapshot failed: %s", e)
        return [], [], None
    segments, sites = summarize(snap)
    raw = pickle.dumps(snap) if keep_raw else None
    return segments, sites, raw
