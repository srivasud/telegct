"""vLLM metrics capture from its Prometheus-format ``/metrics`` endpoint."""

from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

from gpulens.capture import procinfo
from gpulens.model import KVCacheStats, Location

_METRIC_LINE = re.compile(
    r"^([a-zA-Z_:][\w:]*)(?:\{(.*)\})?\s+([-+0-9.eE]+|NaN|[+-]?Inf)(?:\s+\d+)?$"
)
_LABEL = re.compile(r'([a-zA-Z_]\w*)="((?:\\.|[^"\\])*)"')
_USAGE = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
_RUNNING = ("vllm:num_requests_running",)
_WAITING = ("vllm:num_requests_waiting",)
_PREEMPTIONS = ("vllm:num_preemptions_total",)
_PREEMPTIONS_LEGACY = ("vllm:num_preemptions",)


@dataclass(frozen=True)
class MetricSeries:
    name: str
    labels: dict[str, str]
    value: float


def parse_metrics(text: str) -> list[MetricSeries]:
    """Parse Prometheus text while retaining labels instead of summing series."""
    series: list[MetricSeries] = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = _METRIC_LINE.match(line.strip())
        if match is None:
            continue
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        labels_text = match.group(2) or ""
        labels = {
            label.group(1): json.loads(f'"{label.group(2)}"')
            for label in _LABEL.finditer(labels_text)
        }
        series.append(MetricSeries(match.group(1), labels, value))
    return series


def metrics_url(pid: int, override: str | None = None) -> str:
    if override:
        return override
    configured_url = os.environ.get("GPULENS_VLLM_METRICS_URL")
    if configured_url:
        return configured_url
    port = procinfo.vllm_flags(pid).get("port") or "8000"
    return f"http://127.0.0.1:{port}/metrics"


def engine_id(url: str, configured_id: str | None = None) -> str:
    if configured_id:
        return configured_id
    parsed = urlsplit(url)
    if parsed.hostname is None:
        raise ValueError("vLLM metrics URL must include a hostname")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return f"{parsed.hostname}:{port}"


def scrape(url: str, timeout: float = 2.0) -> list[MetricSeries]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return parse_metrics(response.read().decode())


def _single_value(series: list[MetricSeries], names: tuple[str, ...]) -> float | None:
    matches = [point.value for point in series if point.name in names]
    return matches[0] if len(matches) == 1 else None


def summarize(
    series: list[MetricSeries], gpu_memory_utilization: float | None = None
) -> KVCacheStats:
    usage = _single_value(series, _USAGE)
    preemptions = _single_value(series, _PREEMPTIONS)
    if preemptions is None and not any(point.name in _PREEMPTIONS for point in series):
        preemptions = _single_value(series, _PREEMPTIONS_LEGACY)
    return KVCacheStats(
        usage_frac=min(max(usage, 0.0), 1.0) if usage is not None else None,
        pool_bytes=None,
        gpu_memory_utilization=gpu_memory_utilization,
        running_requests=_as_int(_single_value(series, _RUNNING)),
        waiting_requests=_as_int(_single_value(series, _WAITING)),
        num_preemptions=_as_int(preemptions),
    )


def _as_int(value: float | None) -> int | None:
    return int(value) if value is not None else None


def kv_stats(pid: int, metrics_url_override: str | None = None) -> KVCacheStats | None:
    stats, _, _ = capture_metrics(pid, metrics_url_override)
    return stats


def capture_metrics(
    pid: int, metrics_url_override: str | None = None
) -> tuple[KVCacheStats | None, list[dict[str, object]], str | None]:
    """Capture normalized cache stats and labeled source series for a snapshot."""
    url = metrics_url(pid, metrics_url_override)
    try:
        series = scrape(url)
        endpoint_id = engine_id(url)
    except (OSError, ValueError):
        return None, [], None
    flags = procinfo.vllm_flags(pid)
    gmu = flags.get("gpu-memory-utilization")
    try:
        gpu_memory_utilization = float(gmu) if gmu else None
    except ValueError:
        gpu_memory_utilization = None
    stats = summarize(series, gpu_memory_utilization)
    return stats, [asdict(point) for point in series], endpoint_id


def engine_row(
    ts: float,
    loc: Location,
    endpoint_id: str,
    series: list[MetricSeries],
    gpu_memory_utilization: float | None = None,
) -> dict[str, object]:
    stats = summarize(series, gpu_memory_utilization)
    return {
        "v": 1,
        "ts": round(ts, 3),
        **loc.to_dict(),
        "kind": "engine",
        "workload": "vllm",
        "engine_id": endpoint_id,
        "kv_metrics_scope": "engine",
        "kv_usage_frac": stats.usage_frac,
        "kv_pool_bytes": stats.pool_bytes,
        "kv_used_bytes": None,
        "kv_running_requests": stats.running_requests,
        "kv_waiting_requests": stats.waiting_requests,
        "kv_num_preemptions": stats.num_preemptions,
        "gpu_mem_util_setting": gpu_memory_utilization,
        "vllm_metrics_json": json.dumps(
            [asdict(point) for point in series], separators=(",", ":")
        ),
    }
