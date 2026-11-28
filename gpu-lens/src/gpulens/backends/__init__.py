"""Backend selection. AMD is tried first, then NVIDIA.

Override with ``GPULENS_BACKEND=amd|nvidia|fake``.
"""

from __future__ import annotations

import os

from gpulens.backends.base import BackendUnavailable, GpuBackend

__all__ = ["GpuBackend", "BackendUnavailable", "get_backend"]


def _make(name: str) -> GpuBackend:
    if name == "amd":
        from gpulens.backends.amd import AmdBackend

        return AmdBackend()
    if name == "nvidia":
        from gpulens.backends.nvidia import NvidiaBackend

        return NvidiaBackend()
    if name == "fake":
        from gpulens.backends.fake import FakeBackend

        return FakeBackend()
    raise ValueError(f"unknown backend {name!r}")


def get_backend(name: str | None = None) -> GpuBackend:
    name = name or os.environ.get("GPULENS_BACKEND", "auto")
    if name != "auto":
        return _make(name)
    errors = []
    for candidate in ("amd", "nvidia"):
        try:
            return _make(candidate)
        except BackendUnavailable as e:
            errors.append(f"{candidate}: {e}")
    raise BackendUnavailable(
        "no GPU backend available (" + "; ".join(errors) + "). "
        "Set GPULENS_BACKEND=fake to try GPU Lens without GPUs."
    )
