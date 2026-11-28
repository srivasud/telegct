"""GPU Lens: allocation maps and memory time series for GPU processes.

In-process use::

    import gpulens
    gpulens.attach(sink="http://gpulens-collector:8686")   # or s3://bucket, or a local dir
    ...
    gpulens.snapshot("before-eval")                        # on demand

Or with no code change:

* ``python -m gpulens.run train.py --args``   (wraps the script, attaches first)
* ``gpulens agent --mode node``                (one per host, samples every GPU process)
* ``gpulens snapshot --pid 1234``              (one-off, runtime attach)
"""

from __future__ import annotations

import math
import os
import threading
from typing import Any

__version__ = "0.1.0"

_agent = None
_attach_lock = threading.Lock()


def _reset_after_fork() -> None:
    global _agent, _attach_lock
    _agent = None
    _attach_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def attach(sink: Any = None, **kwargs: Any):
    """Start the per-process agent once; call from each model worker after it starts.

    ``GPULENS_STORE`` selects the sink and ``GPULENS_INTERVAL`` sets the sample
    interval when the corresponding arguments are not supplied.
    ``GPULENS_SNAPSHOT_INTERVAL`` sets the full snapshot interval in seconds.
    """
    global _agent
    with _attach_lock:
        if _agent is not None and _agent.pid != os.getpid():
            _agent = None
        if _agent is None:
            from gpulens.agent import Agent

            if "vllm_metrics_owner" not in kwargs:
                owner = os.environ.get("GPULENS_VLLM_METRICS_OWNER")
                if owner is not None:
                    normalized = owner.strip().lower()
                    if normalized not in {
                        "1",
                        "true",
                        "yes",
                        "on",
                        "0",
                        "false",
                        "no",
                        "off",
                    }:
                        raise ValueError(
                            "GPULENS_VLLM_METRICS_OWNER must be a boolean value"
                        )
                    kwargs["vllm_metrics_owner"] = normalized in {
                        "1",
                        "true",
                        "yes",
                        "on",
                    }
            if (
                "vllm_metrics_url" not in kwargs
                and "GPULENS_VLLM_METRICS_URL" in os.environ
            ):
                kwargs["vllm_metrics_url"] = os.environ["GPULENS_VLLM_METRICS_URL"]
            if (
                "vllm_engine_id" not in kwargs
                and "GPULENS_VLLM_ENGINE_ID" in os.environ
            ):
                kwargs["vllm_engine_id"] = os.environ["GPULENS_VLLM_ENGINE_ID"]
            if "vllm_interval" not in kwargs and "GPULENS_VLLM_INTERVAL" in os.environ:
                try:
                    kwargs["vllm_interval"] = float(os.environ["GPULENS_VLLM_INTERVAL"])
                except ValueError as exc:
                    raise ValueError(
                        "GPULENS_VLLM_INTERVAL must be positive seconds"
                    ) from exc
            if "interval" not in kwargs and "GPULENS_INTERVAL" in os.environ:
                try:
                    interval = float(os.environ["GPULENS_INTERVAL"])
                except ValueError as exc:
                    raise ValueError(
                        "GPULENS_INTERVAL must be a positive number of seconds"
                    ) from exc
                if not math.isfinite(interval) or interval <= 0:
                    raise ValueError(
                        "GPULENS_INTERVAL must be a positive number of seconds"
                    )
                kwargs["interval"] = interval
            if (
                "snapshot_interval" not in kwargs
                and "GPULENS_SNAPSHOT_INTERVAL" in os.environ
            ):
                try:
                    snapshot_interval = float(os.environ["GPULENS_SNAPSHOT_INTERVAL"])
                except ValueError as exc:
                    raise ValueError(
                        "GPULENS_SNAPSHOT_INTERVAL must be positive seconds"
                    ) from exc
                if not math.isfinite(snapshot_interval) or snapshot_interval <= 0:
                    raise ValueError(
                        "GPULENS_SNAPSHOT_INTERVAL must be positive seconds"
                    )
                kwargs["snapshot_interval"] = snapshot_interval
            _agent = Agent(sink=sink, mode="process", **kwargs).start()
        return _agent


def snapshot(reason: str = "manual") -> str | None:
    if _agent is None:
        raise RuntimeError("gpulens.attach() has not been called")
    return _agent.snapshot(reason)


def detach() -> None:
    global _agent
    if _agent is not None:
        _agent.stop()
        _agent = None
