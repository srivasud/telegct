"""NVIDIA backend via NVML (nvidia-ml-py). Same interface as the AMD backend.

On rack-scale systems (GB200/GB300 NVL72, Vera Rubin) NVML's platform info
reports chassis serial, slot and tray index, which we pass through so the
location resolver can use it.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any

from gpulens.backends.base import BackendUnavailable, GpuBackend
from gpulens.model import DeviceInfo, ProcessMem

log = logging.getLogger(__name__)


class NvidiaBackend(GpuBackend):
    vendor = "nvidia"

    def __init__(self) -> None:
        try:
            import pynvml  # type: ignore  (provided by nvidia-ml-py)
        except ImportError as e:  # pragma: no cover
            raise BackendUnavailable("nvidia-ml-py not installed") from e
        self.nv = pynvml
        try:
            pynvml.nvmlInit()
            self._n = pynvml.nvmlDeviceGetCount()
        except Exception as e:  # pragma: no cover
            raise BackendUnavailable(f"NVML init failed: {e}") from e
        if self._n == 0:
            raise BackendUnavailable("NVML found no GPUs")

    def close(self) -> None:  # pragma: no cover
        with contextlib.suppress(Exception):  # best-effort shutdown
            self.nv.nvmlShutdown()

    def _safe(self, fn: str, *args: Any, default: Any = None) -> Any:
        f = getattr(self.nv, fn, None)
        if f is None:
            return default
        try:
            return f(*args)
        except Exception as e:  # pragma: no cover
            log.debug("NVML %s failed: %s", fn, e)
            return default

    def _platform(self, h: Any) -> dict[str, str]:
        info = self._safe("nvmlDeviceGetPlatformInfo", h)
        if info is None:
            return {}
        out = {}
        for src, dst in (
            ("chassisSerialNumber", "chassis"),
            ("slotNumber", "slot"),
            ("trayIndex", "tray"),
            ("hostId", "host_id"),
            ("moduleId", "module"),
        ):
            val = getattr(info, src, None)
            if val is not None:
                out[dst] = val.decode() if isinstance(val, bytes) else str(val)
        return out

    def devices(self) -> list[DeviceInfo]:
        out = []
        for i in range(self._n):
            h = self.nv.nvmlDeviceGetHandleByIndex(i)
            mem = self.nv.nvmlDeviceGetMemoryInfo(h)
            pci = self._safe("nvmlDeviceGetPciInfo", h)
            name = self._safe("nvmlDeviceGetName", h, default="NVIDIA GPU")
            mig = self._safe("nvmlDeviceGetMigMode", h)
            out.append(
                DeviceInfo(
                    index=i,
                    uuid=str(self._safe("nvmlDeviceGetUUID", h, default=f"nv-{i}")),
                    vendor="nvidia",
                    name=name.decode() if isinstance(name, bytes) else str(name),
                    pci_bus=str(getattr(pci, "busId", "")) if pci else "",
                    total_bytes=int(mem.total),
                    used_bytes=int(mem.used),
                    compute_partition="MIG" if mig and mig[0] else "",
                    platform=self._platform(h),
                )
            )
        return out

    def processes(self) -> list[ProcessMem]:
        out: list[ProcessMem] = []
        for i in range(self._n):
            h = self.nv.nvmlDeviceGetHandleByIndex(i)
            for fn in (
                "nvmlDeviceGetComputeRunningProcesses",
                "nvmlDeviceGetGraphicsRunningProcesses",
            ):
                for p in self._safe(fn, h, default=[]) or []:
                    used = getattr(p, "usedGpuMemory", None) or 0
                    out.append(
                        ProcessMem(pid=int(p.pid), gpu_index=i, used_bytes=int(used))
                    )
        return out
