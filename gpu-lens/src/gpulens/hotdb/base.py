"""HotStore: the short-term (hot) database interface.

Phase 1 ships one implementation (SQLite, embedded, zero-ops). Phase 2 adds
customer databases (PostgreSQL/TimescaleDB, ClickHouse, InfluxDB, ...) by
implementing this interface - the collector and API never import a concrete
database.

The queries are written in portable SQL on purpose (no window functions, no
vendor aggregates) so most implementations can reuse ``SqlHotStore`` and only
supply a connection + dialect tweaks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

# Columns stored for every sample row (matches model.Sample.to_row + derived).
SAMPLE_COLUMNS: list[tuple[str, str]] = [
    ("ts", "REAL"),
    ("cluster", "TEXT"),
    ("rack", "TEXT"),
    ("tray", "TEXT"),
    ("slot", "TEXT"),
    ("host", "TEXT"),
    ("node", "TEXT"),
    ("pod", "TEXT"),
    ("vendor", "TEXT"),
    ("gpu_index", "INTEGER"),
    ("gpu_uuid", "TEXT"),
    ("gpu_name", "TEXT"),
    ("gpu_total_bytes", "BIGINT"),
    ("gpu_used_bytes", "BIGINT"),
    ("compute_partition", "TEXT"),
    ("memory_partition", "TEXT"),
    ("kind", "TEXT"),
    ("pid", "INTEGER"),
    ("proc_name", "TEXT"),
    ("workload", "TEXT"),
    ("proc_used_bytes", "BIGINT"),
    ("alloc_reserved_bytes", "BIGINT"),
    ("alloc_allocated_bytes", "BIGINT"),
    ("alloc_peak_bytes", "BIGINT"),
    ("alloc_retries", "INTEGER"),
    ("kv_usage_frac", "REAL"),
    ("kv_pool_bytes", "BIGINT"),
    ("kv_capacity_tokens", "BIGINT"),  # num_gpu_blocks x block_size (P1-AG-22)
    ("kv_used_bytes", "BIGINT"),  # usage_frac x pool bytes (P1-AG-09)
    ("kv_bytes_per_token", "BIGINT"),  # engine-wide, from config.json (D-031)
    ("kv_bytes_source", "TEXT"),  # "config", or why KV bytes are unknown
    ("kv_running_requests", "INTEGER"),
    ("kv_waiting_requests", "INTEGER"),
    ("kv_num_preemptions", "BIGINT"),
    ("kv_metrics_scope", "TEXT"),
    ("engine_id", "TEXT"),
    ("vllm_metrics_json", "TEXT"),
    ("gpu_mem_util_setting", "REAL"),
    # engine rows (D-025): scrape outcome, endpoint and engine-root identity
    ("vllm_scrape_status", "TEXT"),
    ("vllm_metrics_url", "TEXT"),
    ("engine_root_pid", "INTEGER"),
    ("engine_root_start", "BIGINT"),
    ("engine_gpu_uuids", "TEXT"),  # JSON array of GPU UUIDs under the engine root
    ("model_name", "TEXT"),
    # derived at ingest: memory held by the process but not doing work
    # (allocator cache not handed to tensors, or unused vLLM KV pool)
    ("idle_bytes", "BIGINT"),
]

SNAPSHOT_COLUMNS: list[tuple[str, str]] = [
    ("ts", "REAL"),
    ("cluster", "TEXT"),
    ("rack", "TEXT"),
    ("tray", "TEXT"),
    ("slot", "TEXT"),
    ("host", "TEXT"),
    ("pid", "INTEGER"),
    ("gpu_uuid", "TEXT"),
    ("proc_name", "TEXT"),
    ("workload", "TEXT"),
    ("reason", "TEXT"),
    ("allocated_bytes", "BIGINT"),
    ("reserved_bytes", "BIGINT"),
    ("n_sites", "INTEGER"),
    ("object_key", "TEXT"),
]

LEVELS = ("rack", "tray", "gpu", "process")
# pressure: what the driver reports (used / total)
# demand:   memory actually doing work (used minus idle)
# idle:     held but unused (allocator cache, empty vLLM KV pool) - the right-sizing opportunity
METRICS = ("pressure", "demand", "idle")


def derive_idle(row: dict[str, Any]) -> int | None:
    if row.get("kind") not in {"process", "engine"}:
        return None
    if row.get("kv_usage_frac") is not None and row.get("kv_pool_bytes"):
        return int((1.0 - float(row["kv_usage_frac"])) * int(row["kv_pool_bytes"]))
    if row.get("kind") == "engine":
        return None
    r, a = row.get("alloc_reserved_bytes"), row.get("alloc_allocated_bytes")
    if r is not None and a is not None:
        return max(int(r) - int(a), 0)
    return None


class HotStore(ABC):
    """Recent data for interactive queries. Old data lives in the archive (MinIO/S3)."""

    # -- writes (collector) --------------------------------------------------
    @abstractmethod
    def insert_samples(self, rows: list[dict[str, Any]]) -> int: ...

    @abstractmethod
    def insert_snapshot(self, meta: dict[str, Any]) -> None: ...

    @abstractmethod
    def prune(self, older_than_ts: float) -> int: ...

    # -- reads (API) ---------------------------------------------------------
    @abstractmethod
    def time_range(self) -> tuple[float | None, float | None]: ...

    @abstractmethod
    def hierarchy(self, start: float, end: float) -> list[dict[str, Any]]: ...

    @abstractmethod
    def heatmap(
        self,
        level: str,
        metric: str,
        start: float,
        end: float,
        buckets: int,
        rack: str | None = None,
        tray: str | None = None,
        gpu_uuid: str | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    def process_timeline(
        self, host: str, pid: int, start: float, end: float, gpu_uuid: str | None = None
    ) -> list[dict[str, Any]]: ...

    @abstractmethod
    def leak_candidates(self, start: float, end: float) -> list[dict[str, Any]]: ...

    @abstractmethod
    def vllm_usage(self, start: float, end: float) -> list[dict[str, Any]]: ...

    @abstractmethod
    def snapshots(
        self, host: str | None = None, pid: int | None = None, limit: int = 200
    ) -> list[dict[str, Any]]: ...

    def close(self) -> None:  # noqa: B027 - optional hook, default no-op
        pass
