"""Findings computed from the hot store: leak suspects and vLLM right-sizing.

Kept database-agnostic: the HotStore returns aggregates, the math lives here.
"""

from __future__ import annotations

import math
from typing import Any

GiB = 1024**3


def fit_line(r: dict[str, Any]) -> tuple[float, float]:
    """slope (GiB/s) and r^2 from least-squares sums."""
    n, sx, sy, sxx, sxy, syy = (
        float(r[k]) for k in ("n", "sx", "sy", "sxx", "sxy", "syy")
    )
    den_x = n * sxx - sx * sx
    den_y = n * syy - sy * sy
    if den_x <= 0:
        return 0.0, 0.0
    slope = (n * sxy - sx * sy) / den_x
    if den_y <= 0:
        return slope, 0.0
    r = (n * sxy - sx * sy) / math.sqrt(den_x * den_y)
    return slope, r * r


def leaks(
    store,
    start: float,
    end: float,
    min_gib_per_hour: float = 0.5,
    min_r2: float = 0.8,
    min_span_s: float = 600,
) -> list[dict[str, Any]]:
    out = []
    for r in store.leak_candidates(start, end):
        span = float(r["t1"]) - float(r["t0"])
        if span < min_span_s:
            continue
        slope, r2 = fit_line(r)
        rate_h = slope * 3600
        if rate_h < min_gib_per_hour or r2 < min_r2:
            continue
        total = int(r["gpu_total_bytes"] or 0)
        used = (
            store.latest_gpu_used(r["gpu_uuid"], end)
            if hasattr(store, "latest_gpu_used")
            else None
        )
        free_gib = (total - used) / GiB if (total and used is not None) else None
        tto = (free_gib / rate_h) if (free_gib is not None and rate_h > 0) else None
        out.append(
            {
                "host": r["host"],
                "pid": r["pid"],
                "gpu_uuid": r["gpu_uuid"],
                "proc_name": r["proc_name"],
                "workload": r["workload"],
                "rack": r["rack"],
                "tray": r["tray"],
                "slot": r["slot"],
                "signal": "allocator" if r["has_alloc"] else "device",
                "growth_gib_per_hour": round(rate_h, 3),
                "r2": round(r2, 3),
                "observed_hours": round(span / 3600, 2),
                "gpu_free_gib": round(free_gib, 2) if free_gib is not None else None,
                "hours_to_oom": round(tto, 2) if tto is not None else None,
                "severity": "high" if (tto is not None and tto < 24) else "medium",
            }
        )
    return sorted(
        out, key=lambda x: x["hours_to_oom"] if x["hours_to_oom"] is not None else 1e9
    )


def vllm_rightsizing(
    store, start: float, end: float, headroom: float = 0.10, step: float = 0.05
) -> list[dict[str, Any]]:
    """Recommend a lower --gpu-memory-utilization where the KV pool sits mostly empty.

    peak usage p over the window -> keep (p + headroom) of the pool, free the rest.
    """
    out = []
    for r in store.vllm_usage(start, end):
        peak = float(r["kv_peak"] or 0)
        gmu = float(r["gmu"] or 0.9)
        total = int(r["gpu_total_bytes"] or 0)
        pool = r["kv_pool_bytes"]
        keep = min(1.0, peak + headroom)
        rec = {
            "host": r["host"],
            "pid": r["pid"],
            "gpu_uuid": r["gpu_uuid"],
            "proc_name": r["proc_name"],
            "engine_id": r.get("engine_id"),
            "rack": r["rack"],
            "tray": r["tray"],
            "slot": r["slot"],
            "kv_peak": round(peak, 3),
            "kv_avg": round(float(r["kv_avg"] or 0), 3),
            "kv_capacity_tokens": r.get("kv_capacity_tokens"),
            "gpu_memory_utilization": gmu,
            "samples": r["n"],
            "recoverable_gib": None,
            "suggested_gpu_memory_utilization": None,
        }
        if pool and total:
            free_bytes = (1.0 - keep) * int(pool)
            new = gmu - free_bytes / total
            new = math.ceil(new / step) * step  # round up: stay on the safe side
            new = round(min(gmu, max(new, 0.05)), 2)
            rec["recoverable_gib"] = round((gmu - new) * total / GiB, 1)
            rec["suggested_gpu_memory_utilization"] = new
        else:
            rec["note"] = "KV pool size unknown; showing usage only"
        if rec["recoverable_gib"] is None or rec["recoverable_gib"] >= 1:
            out.append(rec)
    return sorted(out, key=lambda x: -(x["recoverable_gib"] or 0))


def hot_gpus(
    store, start: float, end: float, threshold: float = 0.93
) -> list[dict[str, Any]]:
    hm = store.heatmap("gpu", "pressure", start, end, buckets=12)
    out = []
    for row in hm["rows"]:
        if row["last"] is not None and row["last"] >= threshold:
            out.append(
                {
                    "gpu_uuid": row["id"],
                    "label": row["label"],
                    "pressure": row["last"],
                    "rack": row["meta"]["rack"],
                    "tray": row["meta"]["tray"],
                }
            )
    return sorted(out, key=lambda x: -x["pressure"])
