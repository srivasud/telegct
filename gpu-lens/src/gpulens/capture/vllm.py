"""vLLM metrics capture from its Prometheus-format ``/metrics`` endpoint."""

from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from urllib.parse import urlsplit

from gpulens.capture import model_config, procinfo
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
_CACHE_CONFIG = "vllm:cache_config_info"


# vllm_scrape_status values (D-025). ``http_<code>`` is formed from the response code.
STATUS_OK = "ok"
STATUS_REFUSED = "refused"
STATUS_TIMEOUT = "timeout"
STATUS_NO_VLLM_METRICS = "no_vllm_metrics"
STATUS_PARSE_ERROR = "parse_error"
STATUS_UNREACHABLE = "unreachable"  # other network errors (reset, DNS, unreachable)
STATUS_NO_ENDPOINT = "no_endpoint"  # no vLLM entrypoint/port could be resolved
DEFAULT_PORT = "8000"  # vLLM's own default when the entrypoint has no --port


class MetricsParseError(ValueError):
    """The endpoint answered, but the body is not Prometheus text."""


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
    if urlsplit(url).scheme not in ("http", "https"):
        raise ValueError(f"vLLM metrics URL must be http(s): {url!r}")
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
        body = response.read()
    try:
        text = body.decode()
    except UnicodeDecodeError as exc:
        raise MetricsParseError("metrics body is not UTF-8") from exc
    series = parse_metrics(text)
    if not series and any(
        line.strip() and not line.startswith("#") for line in text.splitlines()
    ):
        raise MetricsParseError("no parseable Prometheus series in metrics body")
    return series


@dataclass
class ScrapeResult:
    status: str
    series: list[MetricSeries] = field(default_factory=list)


def _is_timeout(exc: BaseException | None) -> bool:
    return isinstance(exc, TimeoutError)  # socket.timeout is an alias since 3.10


def scrape_status(url: str, timeout: float = 2.0) -> ScrapeResult:
    """Scrape ``url`` and classify the attempt; never raises for network/parse errors."""
    try:
        series = scrape(url, timeout)
    except urllib.error.HTTPError as exc:
        return ScrapeResult(f"http_{exc.code}")
    except MetricsParseError:
        return ScrapeResult(STATUS_PARSE_ERROR)
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, ConnectionRefusedError):
            return ScrapeResult(STATUS_REFUSED)
        if _is_timeout(exc.reason):
            return ScrapeResult(STATUS_TIMEOUT)
        return ScrapeResult(STATUS_UNREACHABLE)
    except ConnectionRefusedError:
        return ScrapeResult(STATUS_REFUSED)
    except OSError as exc:
        if _is_timeout(exc):
            return ScrapeResult(STATUS_TIMEOUT)
        return ScrapeResult(STATUS_UNREACHABLE)
    except ValueError:  # malformed URL, e.g. a bad --vllm-metrics-url
        return ScrapeResult(STATUS_NO_ENDPOINT)
    if not any(point.name.startswith("vllm:") for point in series):
        return ScrapeResult(STATUS_NO_VLLM_METRICS, series)
    return ScrapeResult(STATUS_OK, series)


def endpoint_url(flags: Mapping[str, str]) -> str:
    """Metrics URL for an engine root, from its ``--host``/``--port`` flags."""
    host = flags.get("host") or ""
    if host in ("", "0.0.0.0", "::", "[::]"):  # noqa: S104 - wildcard -> loopback
        host = "127.0.0.1"
    elif ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{flags.get('port') or DEFAULT_PORT}/metrics"


def model_name(series: list[MetricSeries], flags: Mapping[str, str]) -> str | None:
    """Served model: the ``model_name`` label if unambiguous, else the root's flags."""
    labelled = {p.labels["model_name"] for p in series if "model_name" in p.labels}
    if len(labelled) == 1:
        return labelled.pop()
    return flags.get("served-model-name") or flags.get("model") or None


def gpu_memory_utilization(flags: Mapping[str, str]) -> float | None:
    try:
        value = flags.get("gpu-memory-utilization")
        return float(value) if value else None
    except ValueError:
        return None


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def env_options(environ: Mapping[str, str] | None = None) -> dict[str, object]:
    """``GPULENS_VLLM_*`` settings shared by ``attach()`` and ``gpulens agent``.

    Returns only the keys that are set: ``vllm_metrics_owner`` (bool),
    ``vllm_metrics_url``, ``vllm_engine_id`` and ``vllm_interval`` (float).
    """
    env = os.environ if environ is None else environ
    out: dict[str, object] = {}
    owner = env.get("GPULENS_VLLM_METRICS_OWNER")
    if owner is not None:
        normalized = owner.strip().lower()
        if normalized not in _TRUE | _FALSE:
            raise ValueError("GPULENS_VLLM_METRICS_OWNER must be a boolean value")
        out["vllm_metrics_owner"] = normalized in _TRUE
    if "GPULENS_VLLM_METRICS_URL" in env:
        out["vllm_metrics_url"] = env["GPULENS_VLLM_METRICS_URL"]
    if "GPULENS_VLLM_ENGINE_ID" in env:
        out["vllm_engine_id"] = env["GPULENS_VLLM_ENGINE_ID"]
    if "GPULENS_VLLM_INTERVAL" in env:
        try:
            interval = float(env["GPULENS_VLLM_INTERVAL"])
        except ValueError as exc:
            raise ValueError("GPULENS_VLLM_INTERVAL must be positive seconds") from exc
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("GPULENS_VLLM_INTERVAL must be positive seconds")
        out["vllm_interval"] = interval
    return out


def _single_value(series: list[MetricSeries], names: tuple[str, ...]) -> float | None:
    matches = [point.value for point in series if point.name in names]
    return matches[0] if len(matches) == 1 else None


def _positive_int(text: str | None) -> int | None:
    try:
        value = int(text) if text is not None else None
    except ValueError:  # e.g. num_gpu_blocks="None" before the KV pool is profiled
        return None
    return value if value is not None and value > 0 else None


def kv_capacity_tokens(series: list[MetricSeries]) -> int | None:
    """KV pool size in tokens from ``vllm:cache_config_info`` labels (P1-AG-22).

    ``num_gpu_blocks x block_size``. ``None`` when the info series is missing,
    its labels are absent or not positive integers, or more than one series is
    present (e.g. one per data-parallel engine): per-engine pools are not summed.
    """
    labels = _cache_config_labels(series)
    if labels is None:
        return None
    blocks = _positive_int(labels.get("num_gpu_blocks"))
    block_size = _positive_int(labels.get("block_size"))
    if blocks is None or block_size is None:
        return None
    return blocks * block_size


def _cache_config_labels(series: list[MetricSeries]) -> dict[str, str] | None:
    info = [point for point in series if point.name == _CACHE_CONFIG]
    return info[0].labels if len(info) == 1 else None


def summarize(
    series: list[MetricSeries],
    gpu_memory_utilization: float | None = None,
    flags: Mapping[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> KVCacheStats:
    """Normalize one scrape. With the engine's ``flags`` (its root command line),
    also derive the KV pool in bytes from the model's config.json (P1-AG-09, D-031).
    """
    usage = _single_value(series, _USAGE)
    usage = min(max(usage, 0.0), 1.0) if usage is not None else None
    preemptions = _single_value(series, _PREEMPTIONS)
    if preemptions is None and not any(point.name in _PREEMPTIONS for point in series):
        preemptions = _single_value(series, _PREEMPTIONS_LEGACY)
    capacity = kv_capacity_tokens(series)
    pool = used = per_token = source = None
    if flags is not None and series:
        if capacity is None:
            source = model_config.NO_CAPACITY
        else:
            labels = _cache_config_labels(series) or {}
            kvb = model_config.engine_kv_bytes(
                flags, cache_dtype=labels.get("cache_dtype"), environ=environ
            )
            per_token, source = kvb.bytes_per_token, kvb.source
            if per_token is not None:
                pool = capacity * per_token
                used = int(usage * pool) if usage is not None else None
    return KVCacheStats(
        usage_frac=usage,
        pool_bytes=pool,
        used_bytes=used,
        bytes_per_token=per_token,
        bytes_source=source,
        capacity_tokens=capacity,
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
    stats = summarize(series, gpu_memory_utilization(flags), flags)
    return stats, [asdict(point) for point in series], endpoint_id


@dataclass
class EngineRoot:
    """One logical vLLM engine found from the node's GPU process rows (D-025)."""

    root_pid: int
    root_start: int
    is_entrypoint: bool
    pids: list[int] = field(default_factory=list)  # GPU processes under this root
    chain: set[int] = field(default_factory=set)  # every pid from a GPU proc to root
    gpu_uuids: list[str] = field(default_factory=list)
    flags: dict[str, str] = field(default_factory=dict)

    def engine_id(self, machine: str) -> str:
        return f"{machine}:{self.root_pid}:{self.root_start}"


def discover_engines(procs: list[tuple[int, str]], depth: int = 8) -> list[EngineRoot]:
    """Group ``(pid, gpu_uuid)`` pairs of vLLM GPU processes by engine root."""
    roots: dict[tuple[int, int], EngineRoot] = {}
    for pid, gpu_uuid in procs:
        root_pid, is_entry = procinfo.engine_root(pid, depth)
        key = (root_pid, procinfo.start_ticks(root_pid))
        root = roots.get(key)
        if root is None:
            root = roots[key] = EngineRoot(
                root_pid=root_pid,
                root_start=key[1],
                is_entrypoint=is_entry,
                flags=procinfo.vllm_flags(root_pid, depth=1),
            )
        if pid not in root.pids:
            root.pids.append(pid)
        root.chain.update(procinfo.engine_chain(pid, root_pid, depth))
        if gpu_uuid and gpu_uuid not in root.gpu_uuids:
            root.gpu_uuids.append(gpu_uuid)
    for root in roots.values():
        root.pids.sort()
        root.gpu_uuids.sort()
    return sorted(roots.values(), key=lambda r: r.root_pid)


def engine_row(
    ts: float,
    loc: Location,
    endpoint_id: str,
    series: list[MetricSeries],
    gpu_memory_utilization: float | None = None,
    *,
    status: str = STATUS_OK,
    metrics_url: str | None = None,
    root: EngineRoot | None = None,
    model: str | None = None,
    flags: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """One ``kind="engine"`` row per scrape attempt; failures carry null metrics.

    ``flags`` (the engine root's command line) lets the row carry KV bytes.
    """
    stats = summarize(series, gpu_memory_utilization, flags)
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
        "kv_capacity_tokens": stats.capacity_tokens,
        "kv_used_bytes": stats.used_bytes,
        "kv_bytes_per_token": stats.bytes_per_token,
        "kv_bytes_source": stats.bytes_source,
        "kv_running_requests": stats.running_requests,
        "kv_waiting_requests": stats.waiting_requests,
        "kv_num_preemptions": stats.num_preemptions,
        "gpu_mem_util_setting": gpu_memory_utilization,
        "vllm_metrics_json": (
            json.dumps([asdict(point) for point in series], separators=(",", ":"))
            if series
            else None
        ),
        "vllm_scrape_status": status,
        "vllm_metrics_url": metrics_url,
        "engine_root_pid": root.root_pid if root else None,
        "engine_root_start": root.root_start if root else None,
        "engine_gpu_uuids": (
            json.dumps(root.gpu_uuids, separators=(",", ":")) if root else None
        ),
        "model_name": model,
    }
