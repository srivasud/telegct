"""A deterministic fake backend so everything runs and tests without GPUs."""

from __future__ import annotations

import os

from gpulens.backends.base import GpuBackend
from gpulens.model import DeviceInfo, ProcessMem

GB = 1024**3


class FakeBackend(GpuBackend):
    vendor = "fake"

    def __init__(
        self,
        n_gpus: int = 4,
        total_gb: int = 192,
        procs: list[ProcessMem] | None = None,
    ) -> None:
        self.n = n_gpus
        self.total = total_gb * GB
        # By default the calling process "uses" 10 GB on GPU 0.
        self._procs = (
            procs
            if procs is not None
            else [ProcessMem(os.getpid(), 0, 10 * GB, "python")]
        )

    def set_processes(self, procs: list[ProcessMem]) -> None:
        self._procs = procs

    def devices(self) -> list[DeviceInfo]:
        out = []
        for i in range(self.n):
            used = sum(p.used_bytes for p in self._procs if p.gpu_index == i)
            out.append(
                DeviceInfo(
                    i,
                    f"fake-gpu-{i}",
                    "fake",
                    "Fake MI355X",
                    f"0000:{i:02x}:00.0",
                    self.total,
                    used,
                    "SPX",
                    "NPS1",
                )
            )
        return out

    def processes(self) -> list[ProcessMem]:
        return list(self._procs)
