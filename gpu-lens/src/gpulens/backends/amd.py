"""AMD Instinct backend (MI300X / MI325X / MI355X / MI4xx in Helios racks) via amdsmi.

amdsmi's Python API has shifted between ROCm releases (process list returning
handles vs. dicts, MB vs. bytes). Every call here is defensive so one missing
field never kills sampling.

NOTE: written against the amdsmi docs; validate on real hardware before a demo
(see designs/design.md, open questions Q-2 and Q-5).
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any

from gpulens.backends.base import BackendUnavailable, GpuBackend
from gpulens.model import DeviceInfo, ProcessMem

log = logging.getLogger(__name__)
MB = 1024 * 1024


def _get(obj: Any, *keys: str, default: Any = None) -> Any:
    """Read a key from a dict, or an attribute from an object, trying names in order."""
    for k in keys:
        if isinstance(obj, dict) and k in obj:
            return obj[k]
        if hasattr(obj, k):
            return getattr(obj, k)
    return default


class AmdBackend(GpuBackend):
    vendor = "amd"

    def __init__(self) -> None:
        try:
            import amdsmi  # type: ignore
        except ImportError as e:  # pragma: no cover - depends on host
            raise BackendUnavailable(
                "amdsmi not importable (install ROCm's amdsmi package)"
            ) from e
        self.smi = amdsmi
        try:
            amdsmi.amdsmi_init()
            self._handles = amdsmi.amdsmi_get_processor_handles()
        except Exception as e:  # pragma: no cover
            raise BackendUnavailable(f"amdsmi init failed: {e}") from e
        if not self._handles:
            raise BackendUnavailable("amdsmi found no AMD GPUs")

    def close(self) -> None:  # pragma: no cover
        with contextlib.suppress(Exception):  # best-effort shutdown
            self.smi.amdsmi_shut_down()

    # -- helpers -----------------------------------------------------------
    def _safe(self, fn: str, *args: Any, default: Any = None) -> Any:
        f = getattr(self.smi, fn, None)
        if f is None:
            return default
        try:
            return f(*args)
        except Exception as e:  # pragma: no cover - hardware dependent
            log.debug("amdsmi.%s failed: %s", fn, e)
            return default

    def _vram(self, h: Any) -> tuple[int, int]:
        # Preferred: exact bytes from memory usage APIs.
        mt = getattr(self.smi, "AmdSmiMemoryType", None)
        if mt is not None:
            total = self._safe("amdsmi_get_gpu_memory_total", h, mt.VRAM)
            used = self._safe("amdsmi_get_gpu_memory_usage", h, mt.VRAM)
            if total is not None and used is not None:
                return int(total), int(used)
        # Fallback: amdsmi_get_gpu_vram_usage returns MB.
        v = self._safe("amdsmi_get_gpu_vram_usage", h, default={}) or {}
        return int(_get(v, "vram_total", default=0)) * MB, int(
            _get(v, "vram_used", default=0)
        ) * MB

    # -- interface ---------------------------------------------------------
    def devices(self) -> list[DeviceInfo]:
        out = []
        for i, h in enumerate(self._handles):
            total, used = self._vram(h)
            asic = self._safe("amdsmi_get_gpu_asic_info", h, default={}) or {}
            out.append(
                DeviceInfo(
                    index=i,
                    uuid=str(
                        self._safe("amdsmi_get_gpu_device_uuid", h, default=f"amd-{i}")
                    ),
                    vendor="amd",
                    name=str(_get(asic, "market_name", default="AMD Instinct")),
                    pci_bus=str(self._safe("amdsmi_get_gpu_device_bdf", h, default="")),
                    total_bytes=total,
                    used_bytes=used,
                    compute_partition=str(
                        self._safe("amdsmi_get_gpu_compute_partition", h, default="")
                        or ""
                    ),
                    memory_partition=str(
                        self._safe("amdsmi_get_gpu_memory_partition", h, default="")
                        or ""
                    ),
                )
            )
        return out

    def processes(self) -> list[ProcessMem]:
        out: list[ProcessMem] = []
        for i, h in enumerate(self._handles):
            plist = self._safe("amdsmi_get_gpu_process_list", h, default=[]) or []
            for p in plist:
                # Older ROCm returned opaque handles; newer returns dicts.
                info = (
                    p
                    if isinstance(p, dict)
                    else self._safe("amdsmi_get_gpu_process_info", h, p, default={})
                )
                if not info:
                    continue
                mem = _get(info, "memory_usage", default={}) or {}
                vram = _get(mem, "vram_mem", default=None)
                if vram is None:
                    vram = _get(info, "mem", default=0)
                out.append(
                    ProcessMem(
                        pid=int(_get(info, "pid", default=0)),
                        gpu_index=i,
                        used_bytes=int(vram or 0),
                        name=str(_get(info, "name", default="")),
                    )
                )
        return out
