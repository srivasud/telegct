"""Synthetic Helios-style fleet for demos and tests (no GPUs needed).

Default: 2 racks x 6 trays x 4 MI355X-class GPUs (288 GB each), 6 hours at 30 s.
Scenarios baked in so the UI has something to find:

* most GPUs run vLLM at --gpu-memory-utilization 0.9 with a KV pool that rarely
  passes ~50% -> right-sizing findings
* some GPUs share vLLM (0.6) with two small PyTorch services -> co-tenancy
* R01/T03 slot 2: a fine-tuning job leaking ~3 GiB/h next to a small vLLM
  -> leak finding, time-to-OOM for the shared GPU, hourly snapshots
* R02/T05 slot 1: a vLLM at 0.95 running hot -> pressure hotspot
"""

from __future__ import annotations

import math
import random
from typing import Any

from gpulens import store as st
from gpulens.server.collector import Collector, Item, snapshot_meta

GiB = 1024**3


def _fleet(
    racks: int, trays: int, gpus: int, total_gb: int, rng: random.Random
) -> list[dict[str, Any]]:
    fleet = []
    for r in range(1, racks + 1):
        for t in range(1, trays + 1):
            host = f"helios-r{r:02d}-t{t:02d}"
            for g in range(gpus):
                gpu = {
                    "rack": f"R{r:02d}",
                    "tray": f"T{t:02d}",
                    "host": host,
                    "slot": f"OAM{g}",
                    "gpu_index": g,
                    "gpu_uuid": f"amd-{r:02d}{t:02d}{g:02d}-{rng.randrange(16**6):06x}",
                    "total": total_gb * GiB,
                    "procs": [],
                }
                base_pid = 10_000 + r * 1000 + t * 100 + g * 10
                if (r, t, g) == (1, 3, 2):
                    # leaking fine-tune sharing a GPU with a small vLLM: the neighbour is at risk
                    gpu["procs"] += [
                        {
                            "pid": base_pid,
                            "name": "finetune.py",
                            "workload": "torch",
                            "kind": "leak",
                            "start_gb": 52,
                            "rate_gb_h": 3.2,
                        },
                        {
                            "pid": base_pid + 1,
                            "name": "vllm-8b",
                            "workload": "vllm",
                            "gmu": 0.5,
                            "weights_gb": 18,
                            "kv_peak": 0.7,
                            "phase": rng.random(),
                        },
                    ]
                elif (r, t, g) == (2, 5, 1):
                    gpu["procs"].append(
                        {
                            "pid": base_pid,
                            "name": "vllm-405b",
                            "workload": "vllm",
                            "gmu": 0.95,
                            "weights_gb": 120,
                            "kv_peak": 0.97,
                            "phase": rng.random(),
                        }
                    )
                elif rng.random() < 0.08:
                    pass  # idle GPU
                elif rng.random() < 0.3:
                    gpu["procs"] += [
                        {
                            "pid": base_pid,
                            "name": "vllm-8b",
                            "workload": "vllm",
                            "gmu": 0.6,
                            "weights_gb": 18,
                            "kv_peak": rng.uniform(0.5, 0.85),
                            "phase": rng.random(),
                        },
                        {
                            "pid": base_pid + 1,
                            "name": "embed-svc",
                            "workload": "torch",
                            "kind": "steady",
                            "alloc_gb": rng.uniform(6, 14),
                            "cache_gb": rng.uniform(2, 8),
                        },
                        {
                            "pid": base_pid + 2,
                            "name": "reranker",
                            "workload": "torch",
                            "kind": "steady",
                            "alloc_gb": rng.uniform(4, 9),
                            "cache_gb": rng.uniform(1, 5),
                        },
                    ]
                else:
                    gpu["procs"].append(
                        {
                            "pid": base_pid,
                            "name": "vllm-70b",
                            "workload": "vllm",
                            "gmu": 0.9,
                            "weights_gb": 75,
                            "kv_peak": rng.uniform(0.3, 0.6),
                            "phase": rng.random(),
                        }
                    )
                fleet.append(gpu)
    return fleet


def _proc_state(
    p: dict[str, Any], total: int, hours: float, rng: random.Random
) -> dict[str, Any]:
    if p["workload"] == "vllm":
        pool = p["gmu"] * total - p["weights_gb"] * GiB
        # traffic: smooth cycle plus noise, peaking at kv_peak
        wave = 0.5 + 0.5 * math.sin(2 * math.pi * (hours / 3.0 + p["phase"]))
        kv = max(
            0.02, min(1.0, p["kv_peak"] * (0.35 + 0.65 * wave) + rng.gauss(0, 0.02))
        )
        return {
            "used": int(p["gmu"] * total),
            "kv": kv,
            "pool": int(pool),
            "gmu": p["gmu"],
        }
    if p["kind"] == "leak":
        alloc = (p["start_gb"] + p["rate_gb_h"] * hours + rng.gauss(0, 0.3)) * GiB
        reserved = alloc + (6 + rng.uniform(0, 2)) * GiB
        return {
            "used": int(reserved + 1.5 * GiB),
            "alloc": int(alloc),
            "reserved": int(reserved),
        }
    alloc = (p["alloc_gb"] + rng.gauss(0, 0.2)) * GiB
    reserved = alloc + p["cache_gb"] * GiB
    return {
        "used": int(reserved + 1 * GiB),
        "alloc": int(alloc),
        "reserved": int(reserved),
    }


def _leak_snapshot(
    gpu: dict[str, Any], p: dict[str, Any], ts: float, hours: float, cluster: str
) -> dict[str, Any]:
    leak = (8 + p["rate_gb_h"] * hours) * GiB
    sites = [
        {
            "stack": [
                "finetune.py:212 cache_activations",
                "finetune.py:180 train_step",
                "finetune.py:301 main",
            ],
            "bytes": int(leak),
            "blocks": int(400 + 120 * hours),
        },
        {
            "stack": [
                "model.py:88 load_weights",
                "finetune.py:150 build_model",
                "finetune.py:301 main",
            ],
            "bytes": int(48 * GiB),
            "blocks": 1200,
        },
        {
            "stack": [
                "optim.py:41 init_state",
                "finetune.py:160 build_optimizer",
                "finetune.py:301 main",
            ],
            "bytes": int(14 * GiB),
            "blocks": 860,
        },
    ]
    alloc = sum(s["bytes"] for s in sites)
    return {
        "v": 1,
        "ts": ts,
        "pid": p["pid"],
        "proc_name": p["name"],
        "workload": "torch",
        "cmdline": [
            "python",
            "finetune.py",
            "--model",
            "llama-3-70b",
            "--lora-r",
            "64",
        ],
        "reason": "threshold-growth" if hours > 0.1 else "manual",
        "loc": {
            "cluster": cluster,
            "rack": gpu["rack"],
            "tray": gpu["tray"],
            "slot": gpu["slot"],
            "host": gpu["host"],
            "node": gpu["host"],
            "pod": "ml/finetune-0",
        },
        "devices": [
            {
                "index": gpu["gpu_index"],
                "uuid": gpu["gpu_uuid"],
                "vendor": "amd",
                "name": "AMD Instinct MI355X",
                "pci_bus": "",
                "total_bytes": gpu["total"],
                "used_bytes": alloc + 8 * GiB,
                "compute_partition": "SPX",
                "memory_partition": "NPS1",
                "platform": {},
            }
        ],
        "process_mem": [
            {
                "pid": p["pid"],
                "gpu_index": gpu["gpu_index"],
                "used_bytes": alloc + 8 * GiB,
                "name": p["name"],
            }
        ],
        "allocator": [
            {
                "gpu_index": gpu["gpu_index"],
                "reserved_bytes": alloc + 6 * GiB,
                "allocated_bytes": alloc,
                "peak_allocated_bytes": alloc,
                "num_alloc_retries": int(hours * 3),
                "num_ooms": 0,
            }
        ],
        "segments": [
            {
                "device": gpu["gpu_index"],
                "segments": 140 + int(30 * hours),
                "reserved_bytes": alloc + 6 * GiB,
                "allocated_bytes": alloc,
                "inactive_bytes": 6 * GiB,
                "largest_free_block": int(0.9 * GiB),
                "blocks": 2600,
                "fragmentation": 0.85,
            }
        ],
        "top_sites": sites,
        "threads": [
            {
                "ident": 1,
                "name": "MainThread",
                "daemon": False,
                "stack": [
                    "finetune.py:212 cache_activations",
                    "finetune.py:180 train_step",
                    "finetune.py:301 main",
                ],
            },
            {
                "ident": 2,
                "name": "gpulens-agent",
                "daemon": True,
                "stack": ["gpulens/agent.py:190 _loop"],
            },
        ],
        "kv": None,
        "versions": {"python": "3.12.4", "torch": "2.9.0+rocm7.0", "hip": "7.0"},
        "notes": ["simulated"],
    }


def simulate(
    hot,
    archive: st.Store | None,
    start_ts: float,
    hours: float = 6.0,
    step_s: float = 30.0,
    racks: int = 2,
    trays: int = 6,
    gpus_per_tray: int = 4,
    total_gb: int = 288,
    cluster: str = "helios-lab",
    seed: int = 7,
) -> dict[str, int]:
    rng = random.Random(seed)  # noqa: S311 - deterministic demo data, not crypto
    fleet = _fleet(racks, trays, gpus_per_tray, total_gb, rng)
    col = Collector(hot, archive)
    steps = int(hours * 3600 / step_s)
    per_flush = max(
        1, int(300 / step_s)
    )  # one object per host per 5 min, like real agents
    buffers: dict[str, list[dict[str, Any]]] = {}
    n_rows = n_snaps = 0

    def flush(host: str) -> None:
        nonlocal n_rows
        rows = buffers.pop(host, [])
        if rows:
            key = st.sample_key(host, rows[0]["ts"], 0)
            col._process([Item("samples", key, st.encode_rows(rows), rows=rows)])
            n_rows += len(rows)

    for i in range(steps):
        ts = start_ts + i * step_s
        h = i * step_s / 3600
        for gpu in fleet:
            base = {
                "v": 1,
                "ts": ts,
                "cluster": cluster,
                "rack": gpu["rack"],
                "tray": gpu["tray"],
                "slot": gpu["slot"],
                "host": gpu["host"],
                "node": gpu["host"],
                "pod": "",
                "vendor": "amd",
                "gpu_index": gpu["gpu_index"],
                "gpu_uuid": gpu["gpu_uuid"],
                "gpu_name": "AMD Instinct MI355X",
                "gpu_total_bytes": gpu["total"],
                "compute_partition": "SPX",
                "memory_partition": "NPS1",
            }
            states = [(p, _proc_state(p, gpu["total"], h, rng)) for p in gpu["procs"]]
            used = min(gpu["total"], sum(s["used"] for _, s in states) + int(0.5 * GiB))
            rows = buffers.setdefault(gpu["host"], [])
            rows.append(
                {
                    **base,
                    "gpu_used_bytes": used,
                    "kind": "device",
                    "pid": 0,
                    "proc_name": "",
                    "workload": "",
                    "proc_used_bytes": 0,
                }
            )
            for p, s in states:
                rows.append(
                    {
                        **base,
                        "gpu_used_bytes": used,
                        "kind": "process",
                        "pid": p["pid"],
                        "proc_name": p["name"],
                        "workload": p["workload"],
                        "proc_used_bytes": s["used"],
                        "alloc_reserved_bytes": s.get("reserved"),
                        "alloc_allocated_bytes": s.get("alloc"),
                        "alloc_peak_bytes": s.get("alloc"),
                        "alloc_retries": None,
                        "kv_usage_frac": s.get("kv"),
                        "kv_pool_bytes": s.get("pool"),
                        "gpu_mem_util_setting": s.get("gmu"),
                    }
                )
                if p.get("kind") == "leak" and i % int(3600 / step_s) == 0:
                    doc = _leak_snapshot(gpu, p, ts, h, cluster)
                    key = st.snapshot_key(gpu["host"], p["pid"], ts, doc["reason"])
                    col._process(
                        [
                            Item(
                                "snapshot",
                                key,
                                st.encode_json(doc),
                                meta=snapshot_meta(doc, key),
                            )
                        ]
                    )
                    n_snaps += 1
        if (i + 1) % per_flush == 0:
            for host in list(buffers):
                flush(host)
    for host in list(buffers):
        flush(host)
    return {"rows": n_rows, "snapshots": n_snaps, "gpus": len(fleet)}
