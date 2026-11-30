"""The one interface every GPU vendor implements.

Keep this small: anything vendor-specific stays inside the backend and is
surfaced through the vendor-neutral types in ``gpulens.model``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from gpulens.model import DeviceInfo, ProcessMem


class BackendUnavailable(RuntimeError):
    """Raised when a backend's library or driver is not present on this host."""


class GpuBackend(ABC):
    vendor: str = "unknown"

    @abstractmethod
    def devices(self) -> list[DeviceInfo]:
        """All GPUs visible on this host, with current memory use."""

    @abstractmethod
    def processes(self) -> list[ProcessMem]:
        """Device memory used by each process on each GPU."""

    def close(self) -> None:  # noqa: B027  # pragma: no cover - optional hook
        pass

    def __enter__(self) -> GpuBackend:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
