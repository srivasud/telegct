"""gpulens command line.

gpulens probe                       # what the backend sees on this host (run first on real GPUs)
gpulens agent --mode node           # sample every GPU process on this host
gpulens agent --mode node --device-only  # device rows alongside in-process workers
gpulens agent --mode node --no-vllm      # skip vLLM engine discovery/scraping
gpulens snapshot --pid 1234         # one-off allocation map / runtime attach
gpulens collector                   # async ingest -> hot DB + archive
gpulens api                         # backend API + micro-frontend UI
gpulens serve                       # collector + API in one process (dev / POC)
gpulens simulate --hours 6          # synthetic Helios fleet into the hot DB + archive
gpulens import ./spool --to http://collector:8686   # replay spooled files
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
from dataclasses import asdict


def _probe(a) -> None:
    from gpulens.backends import get_backend
    from gpulens.topology import LocationResolver

    be = get_backend(a.backend)
    res = LocationResolver()
    devs = be.devices()
    print(
        json.dumps(
            {
                "backend": be.vendor,
                "devices": [
                    {**asdict(d), "location": res.resolve(d).to_dict()} for d in devs
                ],
                "processes": [asdict(p) for p in be.processes()],
            },
            indent=2,
            default=str,
        )
    )


def agent_kwargs(a, environ=None) -> dict:
    """Agent keyword arguments from CLI flags; ``GPULENS_VLLM_*`` fill unset flags.

    Node mode discovers vLLM engines by default (D-025) unless ``--device-only``;
    ``GPULENS_VLLM_METRICS_OWNER=false`` disables it, ``--vllm``/``--no-vllm`` win.
    In process mode the same switch selects ``vllm_metrics_owner`` (off by default).
    """
    from gpulens.capture import vllm

    env = vllm.env_options(environ)
    enabled = a.vllm if a.vllm is not None else env.get("vllm_metrics_owner")
    kw = {
        "sink": a.store,
        "mode": a.mode,
        "interval": a.interval,
        "flush_every": a.flush_every,
        "device_only": a.device_only,
        "vllm_interval": (
            a.vllm_interval
            if a.vllm_interval is not None
            else env.get("vllm_interval", 10.0)
        ),
        "vllm_metrics_url": a.vllm_metrics_url or env.get("vllm_metrics_url"),
        "vllm_engine_id": env.get("vllm_engine_id"),
    }
    if a.mode == "node":
        kw["vllm_discovery"] = (
            bool(enabled) if enabled is not None else not a.device_only
        )
    else:
        kw["vllm_metrics_owner"] = bool(enabled)
    return kw


def _agent(a) -> None:
    from gpulens.agent import Agent
    from gpulens.backends import get_backend

    kw = agent_kwargs(a)
    ag = Agent(backend=get_backend(a.backend), **kw).start()
    logging.info(
        "gpulens agent (%s mode) -> %s every %.0fs; vLLM %s every %.0fs",
        a.mode,
        a.store,
        a.interval,
        "on" if kw.get("vllm_discovery") or kw.get("vllm_metrics_owner") else "off",
        kw["vllm_interval"],
    )
    stop = lambda *_: (ag.stop(), sys.exit(0))  # noqa: E731
    signal.signal(signal.SIGTERM, stop)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        ag.stop()


def _snapshot(a) -> None:
    from gpulens.agent import MARKER_DIR, Agent
    from gpulens.backends import get_backend

    marker = os.path.join(MARKER_DIR, f"{a.pid}.agent")
    if os.path.exists(marker) and not a.external:
        os.kill(a.pid, signal.SIGUSR2)
        print(f"signalled in-process agent in pid {a.pid}; it writes to its own sink")
        return
    ag = Agent(backend=get_backend(a.backend), sink=a.store, mode="node")
    print(ag.snapshot(a.reason, pid=a.pid))


def _uvicorn(app, host: str, port: int) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="info")


def _collector(a) -> None:
    from gpulens.hotdb import open_hotdb
    from gpulens.server.collector import create_collector_app

    _uvicorn(
        create_collector_app(
            open_hotdb(a.hotdb), a.archive, retention_hours=a.retention_hours
        ),
        a.host,
        a.port,
    )


def _api(a) -> None:
    from gpulens.hotdb import open_hotdb
    from gpulens.server.api import create_api_app

    _uvicorn(create_api_app(open_hotdb(a.hotdb), a.archive), a.host, a.port)


def _serve(a) -> None:
    from gpulens.hotdb import open_hotdb
    from gpulens.server.api import create_api_app
    from gpulens.server.collector import create_collector_app

    hot = open_hotdb(a.hotdb)
    app = create_collector_app(hot, a.archive, retention_hours=a.retention_hours)
    app.mount("/", create_api_app(hot, a.archive))
    _uvicorn(app, a.host, a.port)


def _simulate(a) -> None:
    from gpulens import store as st
    from gpulens.hotdb import open_hotdb
    from gpulens.simulate import simulate

    start = a.start or (time.time() - a.hours * 3600)
    out = simulate(
        open_hotdb(a.hotdb),
        st.open_store(a.archive) if a.archive else None,
        start,
        hours=a.hours,
        step_s=a.step,
        racks=a.racks,
        trays=a.trays,
        gpus_per_tray=a.gpus,
    )
    print(json.dumps(out))


def _import(a) -> None:
    from gpulens import store as st

    src, dst = st.LocalStore(a.source), st.open_store(a.to)
    keys = [k for k in src.list("") if k.startswith(("samples/", "snapshots/"))]
    for k in keys:
        dst.put(k, src.get(k))
    print(f"imported {len(keys)} objects into {a.to}")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=os.environ.get("GPULENS_LOG", "INFO"),
        format="%(asctime)s %(name)s %(message)s",
    )
    a = build_parser().parse_args(argv)
    a.fn(a)


def build_parser() -> argparse.ArgumentParser:
    store_default = os.environ.get("GPULENS_STORE", "./gpulens-data/archive")
    hot_default = os.environ.get("GPULENS_HOTDB", "sqlite:///gpulens-data/hot.db")
    archive_default = os.environ.get("GPULENS_ARCHIVE", "./gpulens-data/archive")

    p = argparse.ArgumentParser(prog="gpulens", description="GPU Lens")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("probe", help="show devices, processes and resolved locations")
    s.add_argument("--backend", default=None)
    s.set_defaults(fn=_probe)

    s = sub.add_parser("agent", help="run the sampling agent")
    s.add_argument("--mode", choices=["node", "process"], default="node")
    s.add_argument(
        "--store",
        default=store_default,
        help="dir, s3://, gs:// or http(s)://collector",
    )
    s.add_argument(
        "--interval",
        type=float,
        default=300,
        help="sample interval in seconds (default: 300; use 600 for 10 minutes)",
    )
    s.add_argument("--flush-every", type=float, default=60)
    s.add_argument("--backend", default=None)
    s.add_argument(
        "--device-only",
        action="store_true",
        help="in node mode, emit device rows without duplicating attached workers' process rows",
    )
    s.add_argument(
        "--vllm",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="discover and scrape vLLM engines (default: on in node mode unless "
        "--device-only; env GPULENS_VLLM_METRICS_OWNER)",
    )
    s.add_argument(
        "--vllm-interval",
        type=float,
        default=None,
        help="vLLM /metrics scrape interval in seconds (default: 10; env GPULENS_VLLM_INTERVAL)",
    )
    s.add_argument(
        "--vllm-metrics-url",
        default=None,
        help="scrape this single engine URL instead of the discovered root's port "
        "(env GPULENS_VLLM_METRICS_URL)",
    )
    s.set_defaults(fn=_agent)

    s = sub.add_parser("snapshot", help="capture an allocation map for a pid")
    s.add_argument("--pid", type=int, required=True)
    s.add_argument("--reason", default="manual")
    s.add_argument("--store", default=store_default)
    s.add_argument(
        "--external",
        action="store_true",
        help="ignore an in-process agent; snapshot from outside",
    )
    s.add_argument("--backend", default=None)
    s.set_defaults(fn=_snapshot)

    for name, fn, port in (
        ("collector", _collector, 8686),
        ("api", _api, 8687),
        ("serve", _serve, 8686),
    ):
        s = sub.add_parser(name)
        # Server components run in containers (deploy/docker-compose.yml relies on this).
        s.add_argument("--host", default="0.0.0.0")  # noqa: S104
        s.add_argument("--port", type=int, default=port)
        s.add_argument("--hotdb", default=hot_default)
        s.add_argument("--archive", default=archive_default)
        s.add_argument("--retention-hours", type=float, default=168)
        s.set_defaults(fn=fn)

    s = sub.add_parser("simulate", help="generate a synthetic Helios fleet")
    s.add_argument("--hours", type=float, default=6)
    s.add_argument("--step", type=float, default=30)
    s.add_argument("--racks", type=int, default=2)
    s.add_argument("--trays", type=int, default=6)
    s.add_argument("--gpus", type=int, default=4)
    s.add_argument("--start", type=float, default=None)
    s.add_argument("--hotdb", default=hot_default)
    s.add_argument("--archive", default=archive_default)
    s.set_defaults(fn=_simulate)

    s = sub.add_parser(
        "import", help="replay a local dir/spool into a store or collector"
    )
    s.add_argument("source")
    s.add_argument("--to", required=True)
    s.set_defaults(fn=_import)
    return p


if __name__ == "__main__":
    main()
