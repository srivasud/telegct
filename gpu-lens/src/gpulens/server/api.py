"""Backend API for the GPU Lens UI (and anything else: Grafana, notebooks, CLIs).

Reads recent data from the hot DB and full allocation maps from the archive.
Read-only; the collector is the only writer. Serves the micro-frontend bundle
under /ui so a host portal can either iframe /ui or load
/ui/gpulens-elements.js and drop <gpu-lens-app api="..."> into its own page.
"""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from gpulens import analysis
from gpulens import store as st
from gpulens.hotdb import HotStore, open_hotdb

STATIC = os.path.join(os.path.dirname(__file__), "static")
DEFAULT_WINDOW_S = 6 * 3600


def diff_sites(a: dict[str, Any], b: dict[str, Any]) -> list[dict[str, Any]]:
    """Allocation-site growth between two snapshots of the same process (b later)."""

    def index(doc):
        return {" | ".join(s["stack"]): s for s in doc.get("top_sites", [])}

    ia, ib = index(a), index(b)
    out = []
    for k in set(ia) | set(ib):
        ba, bb = ia.get(k, {}).get("bytes", 0), ib.get(k, {}).get("bytes", 0)
        out.append(
            {
                "stack": (ib.get(k) or ia.get(k))["stack"],
                "before": ba,
                "after": bb,
                "delta": bb - ba,
            }
        )
    return sorted(out, key=lambda x: -x["delta"])


def create_api_app(
    hot: HotStore | None = None,
    archive: st.Store | str | None = None,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    hot = hot or open_hotdb()
    if isinstance(archive, str):
        archive = st.open_store(archive)
    elif archive is None and os.environ.get("GPULENS_ARCHIVE"):
        archive = st.open_store(os.environ["GPULENS_ARCHIVE"])

    app = FastAPI(title="GPU Lens API", version="0.1.0")
    origins = cors_origins or [
        o for o in os.environ.get("GPULENS_CORS_ORIGINS", "*").split(",") if o
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET"],
        allow_headers=["*"],
    )
    app.state.hot, app.state.archive = hot, archive

    def window(start: float | None, end: float | None) -> tuple[float, float]:
        lo, hi = hot.time_range()
        if hi is None:
            raise HTTPException(404, "no data yet")
        end = end or hi + 1
        start = start or max(lo, end - DEFAULT_WINDOW_S)
        if start >= end:
            raise HTTPException(400, "start must be before end")
        return start, end

    @app.get("/api/v1/range")
    def range_():
        lo, hi = hot.time_range()
        return {"min": lo, "max": hi, "default_window_s": DEFAULT_WINDOW_S}

    @app.get("/api/v1/hierarchy")
    def hierarchy(start: float | None = None, end: float | None = None):
        s, e = window(start, end)
        return {"start": s, "end": e, "gpus": hot.hierarchy(s, e)}

    @app.get("/api/v1/heatmap")
    def heatmap(
        level: str = Query("rack"),
        metric: str = Query("pressure"),
        start: float | None = None,
        end: float | None = None,
        buckets: int = 48,
        rack: str | None = None,
        tray: str | None = None,
        gpu_uuid: str | None = None,
    ):
        s, e = window(start, end)
        try:
            return hot.heatmap(
                level, metric, s, e, buckets, rack=rack, tray=tray, gpu_uuid=gpu_uuid
            )
        except ValueError as ex:
            raise HTTPException(400, str(ex)) from ex

    @app.get("/api/v1/process/{host}/{pid}/timeline")
    def timeline(
        host: str,
        pid: int,
        start: float | None = None,
        end: float | None = None,
        gpu_uuid: str | None = None,
    ):
        s, e = window(start, end)
        return {
            "host": host,
            "pid": pid,
            "points": hot.process_timeline(host, pid, s, e, gpu_uuid),
        }

    @app.get("/api/v1/findings")
    def findings(start: float | None = None, end: float | None = None):
        s, e = window(start, end)
        return {
            "start": s,
            "end": e,
            "leaks": analysis.leaks(hot, s, e),
            "vllm_rightsizing": analysis.vllm_rightsizing(hot, s, e),
            "hot_gpus": analysis.hot_gpus(hot, s, e),
        }

    @app.get("/api/v1/snapshots")
    def snapshots(host: str | None = None, pid: int | None = None, limit: int = 200):
        return {"snapshots": hot.snapshots(host, pid, limit)}

    def load(key: str) -> dict[str, Any]:
        if archive is None or not archive.readable:
            raise HTTPException(501, "no readable archive configured (GPULENS_ARCHIVE)")
        if not key.startswith("snapshots/") or ".." in key:
            raise HTTPException(400, "bad key")
        try:
            return st.decode_json(archive.get(key))
        except FileNotFoundError as ex:
            raise HTTPException(404, "snapshot not found") from ex

    @app.get("/api/v1/snapshot")
    def snapshot(key: str):
        return load(key)

    @app.get("/api/v1/snapshot/diff")
    def snapshot_diff(a: str, b: str):
        return {"a": a, "b": b, "sites": diff_sites(load(a), load(b))}

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    if os.path.isdir(STATIC):
        app.mount("/ui", StaticFiles(directory=STATIC, html=True), name="ui")

        @app.get("/")
        def root():
            return RedirectResponse("/ui/")

    return app
