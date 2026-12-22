"""Vendor-neutral data model shared by every backend, sink and the viewer.

Two record kinds:

* ``Sample`` - a lightweight row taken at the configured cadence. One row per GPU device
  (``kind="device"``) and one per (process, GPU) pair. Rows are flat so DuckDB can
  query them straight out of object storage. This is the time series behind the
  heat maps and leak detection.
* ``Snapshot`` - a point-in-time allocation map for one process, captured on a
  trigger (signal, threshold, OOM, on demand). This is what you drill into.

Every record carries a ``Location`` (cluster / rack / tray / slot / host / GPU), which
is what lets single-process snapshots be joined up into a tray or rack view.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = 1


@dataclass
class Location:
    cluster: str = "default"
    rack: str = "unknown"
    tray: str = "unknown"
    slot: str = ""  # physical slot / OAM module position within the tray
    host: str = ""
    node: str = ""  # Kubernetes node name, if any
    pod: str = ""  # Kubernetes namespace/pod, if any

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DeviceInfo:
    index: int
    uuid: str
    vendor: str  # "amd" | "nvidia" | "fake"
    name: str
    pci_bus: str
    total_bytes: int
    used_bytes: int
    # Partitioning matters for co-tenancy on AMD Instinct (SPX/CPX compute,
    # NPS1/NPS4 memory) and MIG on NVIDIA.
    compute_partition: str = ""
    memory_partition: str = ""
    # Physical position if the platform reports it (e.g. NVML platform info on
    # rack-scale NVIDIA systems). Empty means "use the inventory file".
    platform: dict[str, str] = field(default_factory=dict)


@dataclass
class ProcessMem:
    pid: int
    gpu_index: int
    used_bytes: int  # device-level, as the driver reports it
    name: str = ""


@dataclass
class AllocatorStats:
    """Framework allocator view (PyTorch caching allocator today)."""

    gpu_index: int
    reserved_bytes: int  # held from the driver by the allocator
    allocated_bytes: int  # handed out to tensors right now
    peak_allocated_bytes: int = 0
    num_alloc_retries: int = 0
    num_ooms: int = 0


@dataclass
class KVCacheStats:
    """Inference-engine KV cache view (vLLM today)."""

    usage_frac: float | None = None  # 0..1 of the KV pool in use
    pool_bytes: int | None = None  # size of the KV pool if known
    capacity_tokens: int | None = None  # num_gpu_blocks x block_size (P1-AG-22)
    used_bytes: int | None = None  # usage_frac x pool_bytes (P1-AG-09)
    bytes_per_token: int | None = None  # engine-wide, from config.json (D-031)
    bytes_source: str | None = None  # "config", or why bytes are unknown
    gpu_memory_utilization: float | None = None
    running_requests: int | None = None
    waiting_requests: int | None = None
    num_preemptions: int | None = None


@dataclass
class Sample:
    ts: float
    loc: Location
    device: DeviceInfo
    kind: str  # "device" | "process"
    pid: int = 0
    proc_name: str = ""
    workload: str = ""  # "vllm" | "torch" | "other"
    proc_used_bytes: int = 0
    alloc: AllocatorStats | None = None
    kv: KVCacheStats | None = None

    def to_row(self) -> dict[str, Any]:
        """Flatten to one JSON row; column names are the storage schema."""
        d = self.device
        row: dict[str, Any] = {
            "v": SCHEMA_VERSION,
            "ts": round(self.ts, 3),
            **self.loc.to_dict(),
            "vendor": d.vendor,
            "gpu_index": d.index,
            "gpu_uuid": d.uuid,
            "gpu_name": d.name,
            "gpu_total_bytes": d.total_bytes,
            "gpu_used_bytes": d.used_bytes,
            "compute_partition": d.compute_partition,
            "memory_partition": d.memory_partition,
            "kind": self.kind,
            "pid": self.pid,
            "proc_name": self.proc_name,
            "workload": self.workload,
            "proc_used_bytes": self.proc_used_bytes,
            "alloc_reserved_bytes": None,
            "alloc_allocated_bytes": None,
            "alloc_peak_bytes": None,
            "alloc_retries": None,
            "kv_usage_frac": None,
            "kv_pool_bytes": None,
            "kv_capacity_tokens": None,
            "kv_used_bytes": None,
            "kv_bytes_per_token": None,
            "kv_bytes_source": None,
            "kv_running_requests": None,
            "kv_waiting_requests": None,
            "kv_num_preemptions": None,
            "kv_metrics_scope": None,
            "engine_id": None,
            "vllm_metrics_json": None,
            "gpu_mem_util_setting": None,
            # engine rows only (D-025); null on device/process rows
            "vllm_scrape_status": None,
            "vllm_metrics_url": None,
            "engine_root_pid": None,
            "engine_root_start": None,
            "engine_gpu_uuids": None,
            "model_name": None,
        }
        if self.alloc:
            row.update(
                alloc_reserved_bytes=self.alloc.reserved_bytes,
                alloc_allocated_bytes=self.alloc.allocated_bytes,
                alloc_peak_bytes=self.alloc.peak_allocated_bytes,
                alloc_retries=self.alloc.num_alloc_retries,
            )
        if self.kv:
            row.update(
                kv_usage_frac=self.kv.usage_frac,
                kv_pool_bytes=self.kv.pool_bytes,
                kv_capacity_tokens=self.kv.capacity_tokens,
                kv_used_bytes=self.kv.used_bytes,
                kv_bytes_per_token=self.kv.bytes_per_token,
                kv_bytes_source=self.kv.bytes_source,
                kv_running_requests=self.kv.running_requests,
                kv_waiting_requests=self.kv.waiting_requests,
                kv_num_preemptions=self.kv.num_preemptions,
                gpu_mem_util_setting=self.kv.gpu_memory_utilization,
            )
        return row


@dataclass
class AllocSite:
    """Live bytes grouped by the (trimmed) Python stack that allocated them."""

    stack: list[str]  # "file.py:123 func", innermost first
    bytes: int
    blocks: int


@dataclass
class Snapshot:
    ts: float
    loc: Location
    pid: int
    proc_name: str
    cmdline: list[str]
    reason: str  # "signal" | "threshold" | "oom" | "manual" | "periodic"
    devices: list[DeviceInfo]
    process_mem: list[ProcessMem]
    allocator: list[AllocatorStats] = field(default_factory=list)
    segments: list[dict[str, Any]] = field(
        default_factory=list
    )  # per-device segment summary
    top_sites: list[AllocSite] = field(default_factory=list)
    threads: list[dict[str, Any]] = field(default_factory=list)
    kv: KVCacheStats | None = None
    engine_id: str | None = None
    vllm_metrics: list[dict[str, Any]] = field(default_factory=list)
    versions: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["v"] = SCHEMA_VERSION
        return d


def now() -> float:
    return time.time()
