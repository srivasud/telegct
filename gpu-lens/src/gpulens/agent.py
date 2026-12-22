"""The GPU Lens agent.

Two modes, same output schema:

* ``process`` - runs inside the customer's process (``gpulens.attach()``). Adds
  allocator stats, allocation-site stacks and an OOM hook.
* ``node``    - one per host (sidecar / DaemonSet / systemd). Samples every GPU
  process from the driver side; no code change in the workload.

Samples are buffered and flushed as one gzip'd NDJSON object per interval.
Snapshots (allocation maps) are written immediately.
If the sink is unreachable, data is spooled to a local directory instead of
being dropped; ``gpulens import`` replays the spool into a collector later.
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import math
import os
import signal
import sys
import threading
import time
from collections import deque
from typing import Any

from gpulens import store as st
from gpulens.backends import GpuBackend, get_backend
from gpulens.capture import procinfo, threads, torch_alloc, vllm
from gpulens.model import Sample, Snapshot, now
from gpulens.topology import LocationResolver

log = logging.getLogger("gpulens")
# Per-host runtime markers; override with GPULENS_RUNTIME_DIR (e.g. /run/gpulens).
MARKER_DIR = os.environ.get("GPULENS_RUNTIME_DIR", "/tmp/gpulens")  # noqa: S108
OWNER_MARKER_SUFFIX = ".vllm-owner"


def owner_marker(pid: int) -> str:
    """Marker an attached vLLM metrics owner writes so node agents skip its engine."""
    return os.path.join(MARKER_DIR, f"{pid}{OWNER_MARKER_SUFFIX}")


class Agent:
    def __init__(
        self,
        backend: GpuBackend | None = None,
        sink: st.Store | str | None = None,
        resolver: LocationResolver | None = None,
        mode: str = "process",
        interval: float = 300.0,
        flush_every: float = 60.0,
        record_history: bool = True,
        keep_raw_allocator_snapshot: bool = False,
        snapshot_interval: float | None = 300.0,
        pressure_threshold: float = 0.92,  # device used / total that triggers a snapshot
        growth_threshold: float = 0.20,  # allocator growth over the window that triggers a snapshot
        growth_window: int = 30,  # samples
        snapshot_cooldown: float = 300.0,
        spool_dir: str | None = None,
        device_only: bool = False,
        vllm_metrics_owner: bool = False,
        vllm_interval: float = 10.0,
        vllm_metrics_url: str | None = None,
        vllm_engine_id: str | None = None,
        vllm_discovery: bool = False,
        vllm_timeout: float = 2.0,
    ) -> None:
        for name, value in (
            ("interval", interval),
            ("flush_every", flush_every),
            ("vllm_interval", vllm_interval),
            ("snapshot_interval", snapshot_interval),
            ("vllm_timeout", vllm_timeout),
        ):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be greater than zero")
        if device_only and mode != "node":
            raise ValueError("device_only is only supported in node mode")
        if vllm_metrics_owner and mode == "node":
            # The node agent's own command line says nothing about any engine (D-025).
            raise ValueError(
                "vllm_metrics_owner is a process-mode setting; use vllm_discovery in node mode"
            )
        if vllm_discovery and mode != "node":
            raise ValueError("vllm_discovery is only supported in node mode")
        if vllm_discovery and device_only:
            raise ValueError(
                "vllm_discovery needs process enumeration; not with device_only"
            )
        self.backend = backend or get_backend()
        self.sink = (
            st.open_store(sink)
            if isinstance(sink, str)
            else (sink or st.open_store(st.default_store_url()))
        )
        self.resolver = resolver or LocationResolver()
        self.mode = mode
        self.device_only = device_only
        self.interval = interval
        self.flush_every = flush_every
        self.snapshot_interval = snapshot_interval
        self.pid = os.getpid()
        self.vllm_metrics_owner = vllm_metrics_owner
        self.vllm_discovery = vllm_discovery
        self.vllm_interval = vllm_interval
        self.vllm_timeout = vllm_timeout
        vllm_engine_id = vllm_engine_id or os.environ.get("GPULENS_VLLM_ENGINE_ID")
        if vllm_discovery:
            # Single-engine override only; otherwise URLs come from engine roots.
            self.vllm_metrics_url = vllm_metrics_url
            self.vllm_engine_id = vllm_engine_id if vllm_metrics_url else None
        else:
            self.vllm_metrics_url = (
                vllm.metrics_url(self.pid, vllm_metrics_url)
                if vllm_metrics_owner
                else None
            )
            self.vllm_engine_id = (
                vllm.engine_id(self.vllm_metrics_url, vllm_engine_id)
                if self.vllm_metrics_url
                else None
            )
        self._vllm_last_status: dict[str, str] = {}
        self._vllm_gpu_memory_utilization = None
        self._vllm_flags: dict[str, str] | None = None
        if vllm_metrics_owner and mode == "process":
            self._vllm_flags = procinfo.vllm_flags(self.pid)
            self._vllm_gpu_memory_utilization = vllm.gpu_memory_utilization(
                self._vllm_flags
            )
        self.keep_raw = keep_raw_allocator_snapshot
        self.pressure_threshold = pressure_threshold
        self.growth_threshold = growth_threshold
        self.snapshot_cooldown = snapshot_cooldown
        self.spool = st.LocalStore(spool_dir or os.path.join(MARKER_DIR, "spool"))
        self._rows: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._flush_thread: threading.Thread | None = None
        self._vllm_thread: threading.Thread | None = None
        self._snapshot_thread: threading.Thread | None = None
        self._last_snapshot: dict[int, float] = {}
        self._alloc_hist: dict[int, deque] = {}
        self._growth_window = growth_window
        self._history_on = (
            record_history and mode == "process" and torch_alloc.enable_history()
        )

    # ------------------------------------------------------------------ sampling
    def sample_once(self) -> list[Sample]:
        ts = now()
        devices = {d.index: d for d in self.backend.devices()}
        procs = [] if self.device_only else self.backend.processes()
        if self.mode == "process":
            procs = [p for p in procs if p.pid == self.pid]
        own_alloc = (
            {a.gpu_index: a for a in torch_alloc.stats()}
            if self.mode == "process"
            else {}
        )
        out: list[Sample] = []
        if self.mode == "node":
            for d in devices.values():
                out.append(Sample(ts, self.resolver.resolve(d), d, "device"))
        for p in procs:
            d = devices.get(p.gpu_index)
            if d is None:
                continue
            workload = procinfo.classify(p.pid)
            out.append(
                Sample(
                    ts,
                    self.resolver.resolve(d),
                    d,
                    "process",
                    pid=p.pid,
                    proc_name=p.name or procinfo.comm(p.pid),
                    workload=workload,
                    proc_used_bytes=p.used_bytes,
                    alloc=own_alloc.get(p.gpu_index) if p.pid == self.pid else None,
                )
            )
        with self._lock:
            self._rows.extend(s.to_row() for s in out)
        self._check_triggers(out)
        return out

    def sample_vllm_once(self) -> dict[str, object] | None:
        """Scrape one explicitly-owned vLLM endpoint and buffer an engine row."""
        if (
            not self.vllm_metrics_owner
            or self.vllm_metrics_url is None
            or self.vllm_engine_id is None
        ):
            return None
        result = vllm.scrape_status(self.vllm_metrics_url, self.vllm_timeout)
        self._note_status(self.vllm_engine_id, self.vllm_metrics_url, result.status)
        row = vllm.engine_row(
            now(),
            self.resolver.resolve(),
            self.vllm_engine_id,
            result.series,
            self._vllm_gpu_memory_utilization,
            status=result.status,
            metrics_url=self.vllm_metrics_url,
            model=vllm.model_name(result.series, self._vllm_flags or {}),
            flags=self._vllm_flags,
        )
        with self._lock:
            self._rows.append(row)
        return row

    def sample_engines_once(self) -> list[dict[str, object]]:
        """Node mode (D-025): discover vLLM engine roots from GPU processes, scrape
        each root once, and buffer one engine row per attempt (failures included)."""
        if not self.vllm_discovery:
            return []
        devices = {d.index: d for d in self.backend.devices()}
        found = vllm.discover_engines(
            [
                (p.pid, devices[p.gpu_index].uuid if p.gpu_index in devices else "")
                for p in self.backend.processes()
                if procinfo.classify(p.pid) == "vllm"
            ]
        )
        engines = [e for e in found if not _has_attached_owner(e)]
        targets: list[tuple[vllm.EngineRoot | None, str | None]]
        if self.vllm_metrics_url:
            if found and not engines:
                return []  # the only engines already have attached owners
            if len(engines) > 1:
                log.warning(
                    "gpulens: %d vLLM engines found but --vllm-metrics-url names one; "
                    "engine root fields left empty",
                    len(engines),
                )
            targets = [
                (engines[0] if len(engines) == 1 else None, self.vllm_metrics_url)
            ]
        else:
            targets = [
                (
                    e,
                    vllm.endpoint_url(e.flags)
                    if e.is_entrypoint or e.flags.get("port")
                    else None,
                )
                for e in engines
            ]
        machine = procinfo.machine_id()
        loc = self.resolver.resolve()
        rows: list[dict[str, object]] = []
        for root, url in targets:
            ts = now()
            result = (
                vllm.scrape_status(url, self.vllm_timeout)
                if url
                else vllm.ScrapeResult(vllm.STATUS_NO_ENDPOINT)
            )
            if self.vllm_engine_id:
                eid = self.vllm_engine_id
            elif root is not None:
                eid = root.engine_id(machine)
            else:
                eid = _url_engine_id(url)
            self._note_status(eid, url, result.status)
            flags = root.flags if root else {}
            rows.append(
                vllm.engine_row(
                    ts,
                    loc,
                    eid,
                    result.series,
                    vllm.gpu_memory_utilization(flags),
                    status=result.status,
                    metrics_url=url,
                    root=root,
                    model=vllm.model_name(result.series, flags),
                    flags=flags if root is not None else None,
                )
            )
        with self._lock:
            self._rows.extend(rows)
        return rows

    def _note_status(self, engine: str | None, url: str | None, status: str) -> None:
        """Log scrape failures on status change only; every attempt is still a row."""
        key = engine or url or ""
        if self._vllm_last_status.get(key) != status and status != vllm.STATUS_OK:
            log.warning("gpulens vLLM scrape of %s (%s): %s", engine, url, status)
        self._vllm_last_status[key] = status

    def _check_triggers(self, samples: list[Sample]) -> None:
        for s in samples:
            if s.kind != "process" or s.pid != self.pid:
                continue
            if (
                s.device.total_bytes
                and s.device.used_bytes / s.device.total_bytes
                >= self.pressure_threshold
            ):
                self._maybe_snapshot("threshold-pressure")
            if s.alloc:
                h = self._alloc_hist.setdefault(
                    s.device.index, deque(maxlen=self._growth_window)
                )
                h.append(s.alloc.allocated_bytes)
                if (
                    len(h) == h.maxlen
                    and h[0] > 0
                    and (h[-1] - h[0]) / h[0] >= self.growth_threshold
                ):
                    self._maybe_snapshot("threshold-growth")
                    h.clear()

    def _maybe_snapshot(self, reason: str, cooldown: float | None = None) -> None:
        with self._snapshot_lock:
            last = self._last_snapshot.get(self.pid, 0)
            if now() - last >= (
                self.snapshot_cooldown if cooldown is None else cooldown
            ):
                self._capture_snapshot(reason, self.pid)

    # ------------------------------------------------------------------ snapshots
    def snapshot(self, reason: str = "manual", pid: int | None = None) -> str | None:
        """Capture a point-in-time allocation map. Returns the stored key."""
        pid = pid or self.pid
        with self._snapshot_lock:
            return self._capture_snapshot(reason, pid)

    def _capture_snapshot(self, reason: str, pid: int) -> str | None:
        self._last_snapshot[pid] = now()
        ts = now()
        devices = self.backend.devices()
        pmem = [p for p in self.backend.processes() if p.pid == pid]
        gpu_idx = pmem[0].gpu_index if pmem else (devices[0].index if devices else 0)
        dev = next((d for d in devices if d.index == gpu_idx), None)
        notes: list[str] = []
        raw = None
        if pid == os.getpid():
            segments, sites, raw = torch_alloc.allocation_map(keep_raw=self.keep_raw)
            alloc = torch_alloc.stats()
            thr = threads.in_process()
            if not self._history_on:
                notes.append(
                    "allocation stacks unavailable: allocator history not enabled "
                    "or torch not present"
                )
        else:
            segments, sites, alloc = [], [], []
            thr, err = threads.external(pid)
            notes.append(
                "external snapshot: device-level memory only "
                "(attach the agent in-process for allocation sites)"
            )
            if err:
                notes.append(err)
        workload = procinfo.classify(pid)
        kv_stats = None
        vllm_metrics: list[dict[str, object]] = []
        engine_id = None
        if workload == "vllm" and (pid != self.pid or self.vllm_metrics_owner):
            metrics_url = (
                self.vllm_metrics_url
                if pid == self.pid and self.vllm_metrics_owner
                else None
            )
            kv_stats, vllm_metrics, engine_id = vllm.capture_metrics(pid, metrics_url)
            if kv_stats is None:
                notes.append("vLLM /metrics endpoint unavailable during snapshot")
        snap = Snapshot(
            ts=ts,
            loc=self.resolver.resolve(dev),
            pid=pid,
            proc_name=procinfo.comm(pid),
            cmdline=procinfo.redact_cmdline(procinfo.cmdline(pid)),
            reason=reason,
            devices=devices,
            process_mem=pmem,
            allocator=alloc,
            segments=segments,
            top_sites=sites,
            threads=thr,
            kv=kv_stats,
            engine_id=(
                self.vllm_engine_id
                if workload == "vllm" and pid == self.pid and self.vllm_metrics_owner
                else (engine_id if workload == "vllm" else None)
            ),
            vllm_metrics=vllm_metrics,
            versions=_versions(),
            notes=notes,
        )
        doc = snap.to_dict()
        doc["workload"] = workload
        key = st.snapshot_key(snap.loc.host, pid, ts, reason)
        self._write(key, st.encode_json(doc))
        if raw:
            self._write(
                st.snapshot_key(snap.loc.host, pid, ts, reason, "torch.pickle"), raw
            )
        log.info("gpulens snapshot (%s) -> %s", reason, key)
        return key

    # ------------------------------------------------------------------ io
    def _write(self, key: str, data: bytes) -> None:
        try:
            self.sink.put(key, data)
        except Exception as e:
            log.warning("gpulens sink write failed (%s); spooling %s", e, key)
            self.spool.put(key, data)

    def flush(self) -> str | None:
        with self._lock:
            rows, self._rows = self._rows, []
        if not rows:
            return None
        key = st.sample_key(rows[0]["host"], rows[0]["ts"], self.pid)
        self._write(key, st.encode_rows(rows))
        return key

    # ------------------------------------------------------------------ lifecycle
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.sample_once()
            except Exception:  # never take the host process down
                log.exception("gpulens sampling failed")
            self._stop.wait(self.interval)

    def _flush_loop(self) -> None:
        while not self._stop.wait(self.flush_every):
            try:
                self.flush()
            except Exception:
                log.exception("gpulens periodic flush failed")

    def _vllm_loop(self) -> None:
        while not self._stop.is_set():
            try:
                if self.vllm_discovery:
                    self.sample_engines_once()
                else:
                    self.sample_vllm_once()
            except Exception:
                log.exception("gpulens vLLM sampling failed")
            self._stop.wait(self.vllm_interval)

    def _snapshot_loop(self) -> None:
        interval = self.snapshot_interval
        if interval is None:
            return
        while not self._stop.wait(interval):
            try:
                self._maybe_snapshot("periodic", cooldown=interval)
            except Exception:
                log.exception("gpulens periodic snapshot failed")

    def start(self) -> Agent:
        if self._thread:
            return self
        self._thread = threading.Thread(
            target=self._loop, name="gpulens-agent", daemon=True
        )
        self._thread.start()
        self._flush_thread = threading.Thread(
            target=self._flush_loop, name="gpulens-flusher", daemon=True
        )
        self._flush_thread.start()
        if self.mode == "process" and self.vllm_metrics_owner:
            try:
                os.makedirs(MARKER_DIR, exist_ok=True)
                with open(owner_marker(self.pid), "w") as f:
                    f.write(self.vllm_engine_id or "")
            except OSError:
                log.warning("gpulens: cannot write vLLM owner marker in %s", MARKER_DIR)
        if self.vllm_metrics_owner or self.vllm_discovery:
            self._vllm_thread = threading.Thread(
                target=self._vllm_loop, name="gpulens-vllm-metrics", daemon=True
            )
            self._vllm_thread.start()
        if self.mode == "process" and self.snapshot_interval is not None:
            self._snapshot_thread = threading.Thread(
                target=self._snapshot_loop,
                name="gpulens-snapshots",
                daemon=True,
            )
            self._snapshot_thread.start()
        atexit.register(self.stop)
        if self.mode == "process":
            self._install_hooks()
        return self

    def stop(self) -> None:
        if self.pid != os.getpid():
            return
        self._stop.set()
        for thread in (
            self._thread,
            self._flush_thread,
            self._vllm_thread,
            self._snapshot_thread,
        ):
            if thread:
                thread.join(
                    timeout=max(self.interval, self.flush_every, self.vllm_interval) + 5
                )
        self._thread = self._flush_thread = self._vllm_thread = None
        self._snapshot_thread = None
        self.flush()
        for marker in (
            os.path.join(MARKER_DIR, f"{self.pid}.agent"),
            owner_marker(self.pid),
        ):
            with contextlib.suppress(OSError):
                os.unlink(marker)

    def _install_hooks(self) -> None:
        # 1) on-demand: kill -USR2 <pid>  (or `gpulens snapshot --pid <pid>`)
        if threading.current_thread() is threading.main_thread() and hasattr(
            signal, "SIGUSR2"
        ):
            signal.signal(
                signal.SIGUSR2,
                lambda *_: threading.Thread(
                    target=self.snapshot, args=("signal",), daemon=True
                ).start(),
            )
            os.makedirs(MARKER_DIR, exist_ok=True)
            with open(os.path.join(MARKER_DIR, f"{self.pid}.agent"), "w") as f:
                f.write(str(time.time()))
        # 2) OOM: capture the allocation map before the process dies
        prev_hook = sys.excepthook

        def hook(etype, value, tb):
            if _is_oom(value):
                try:
                    self.snapshot("oom")
                    self.flush()
                except Exception:
                    log.exception("gpulens OOM snapshot failed")
            prev_hook(etype, value, tb)

        sys.excepthook = hook
        prev_thread_hook = threading.excepthook

        def thread_hook(args):
            if _is_oom(args.exc_value):
                self.snapshot("oom")
            prev_thread_hook(args)

        threading.excepthook = thread_hook


def _has_attached_owner(engine: vllm.EngineRoot) -> bool:
    return any(os.path.exists(owner_marker(pid)) for pid in engine.chain)


def _url_engine_id(url: str | None) -> str:
    try:
        return vllm.engine_id(url or "")
    except ValueError:
        return url or "unknown"


def _is_oom(exc: BaseException | None) -> bool:
    if exc is None:
        return False
    name = type(exc).__name__
    return name == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def _versions() -> dict[str, str]:
    # Best effort: a broken optional install must never stop the agent (D-011).
    v = {"python": sys.version.split()[0]}
    with contextlib.suppress(Exception):
        import gpulens

        v["gpulens"] = gpulens.__version__
    with contextlib.suppress(Exception):
        import torch  # type: ignore

        v["torch"] = torch.__version__
        v["hip"] = str(getattr(torch.version, "hip", "") or "")
        v["cuda"] = str(getattr(torch.version, "cuda", "") or "")
    return v
