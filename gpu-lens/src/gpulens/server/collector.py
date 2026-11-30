"""Async collector: receives streamed samples, snapshots and files from agents.

    agents --(PUT /ingest/{key} | POST /v1/samples | POST /v1/snapshots)--> collector
    collector --> hot DB (recent, queryable)       [batched inserts]
              --> archive store (MinIO/S3/GCS/dir)  [every object, kept long term]

Handlers only validate and enqueue (202 Accepted); a background worker batches
writes, so slow storage never blocks agents. When the queue is full the
collector answers 503 + Retry-After and agents spool locally.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, HTTPException, Request

from gpulens import store as st
from gpulens.hotdb import HotStore, open_hotdb

log = logging.getLogger("gpulens.collector")


@dataclass
class Item:
    kind: str  # "samples" | "snapshot" | "blob"
    key: str
    data: bytes
    rows: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] | None = None


@dataclass
class CollectorStats:
    received: int = 0
    rows: int = 0
    snapshots: int = 0
    archived: int = 0
    rejected: int = 0
    errors: int = 0
    started: float = field(default_factory=time.time)


def snapshot_meta(doc: dict[str, Any], key: str) -> dict[str, Any]:
    loc = doc.get("loc", {})
    pm = doc.get("process_mem") or []
    devs = {d.get("index"): d for d in doc.get("devices", [])}
    gpu_uuid = devs.get(pm[0]["gpu_index"], {}).get("uuid") if pm else None
    alloc = doc.get("allocator") or []
    return {
        "ts": doc.get("ts"),
        "cluster": loc.get("cluster"),
        "rack": loc.get("rack"),
        "tray": loc.get("tray"),
        "slot": loc.get("slot"),
        "host": loc.get("host"),
        "pid": doc.get("pid"),
        "gpu_uuid": gpu_uuid,
        "proc_name": doc.get("proc_name"),
        "workload": doc.get("workload"),
        "reason": doc.get("reason"),
        "allocated_bytes": sum(a.get("allocated_bytes", 0) for a in alloc) or None,
        "reserved_bytes": sum(a.get("reserved_bytes", 0) for a in alloc) or None,
        "n_sites": len(doc.get("top_sites") or []),
        "object_key": key,
    }


def _valid_key(key: str) -> bool:
    return (
        key.startswith(("samples/", "snapshots/"))
        and ".." not in key
        and not key.startswith("/")
    )


class Collector:
    def __init__(
        self,
        hot: HotStore,
        archive: st.Store | None,
        queue_size: int = 10_000,
        batch_rows: int = 5_000,
        retention_hours: float = 168,
        token: str | None = None,
    ) -> None:
        self.hot = hot
        self.archive = archive
        self.queue: asyncio.Queue[Item] = asyncio.Queue(maxsize=queue_size)
        self.batch_rows = batch_rows
        self.retention_s = retention_hours * 3600
        self.token = token
        self.stats = CollectorStats()
        self._tasks: list[asyncio.Task] = []

    # -- lifecycle -----------------------------------------------------------
    async def start(self) -> None:
        self._tasks = [
            asyncio.create_task(self._worker()),
            asyncio.create_task(self._retention()),
        ]

    async def stop(self) -> None:
        await self.queue.join()
        for t in self._tasks:
            t.cancel()

    # -- intake --------------------------------------------------------------
    def offer(self, item: Item) -> None:
        try:
            self.queue.put_nowait(item)
            self.stats.received += 1
        except asyncio.QueueFull:
            self.stats.rejected += 1
            raise HTTPException(
                503, "collector busy", headers={"Retry-After": "5"}
            ) from None

    def classify(self, key: str, data: bytes) -> Item:
        if not _valid_key(key):
            raise HTTPException(400, "key must start with samples/ or snapshots/")
        if key.startswith("samples/"):
            try:
                rows = st.decode_rows(data)
            except Exception as e:
                raise HTTPException(400, f"bad samples object: {e}") from e
            return Item("samples", key, data, rows=rows)
        if key.endswith(".json.gz"):
            try:
                doc = st.decode_json(data)
            except Exception as e:
                raise HTTPException(400, f"bad snapshot object: {e}") from e
            return Item("snapshot", key, data, meta=snapshot_meta(doc, key))
        return Item("blob", key, data)

    # -- worker --------------------------------------------------------------
    async def _worker(self) -> None:
        while True:
            first = await self.queue.get()
            batch = [first]
            n_rows = len(first.rows)
            while n_rows < self.batch_rows and not self.queue.empty():
                nxt = self.queue.get_nowait()
                batch.append(nxt)
                n_rows += len(nxt.rows)
            try:
                await asyncio.to_thread(self._process, batch)
            except Exception:
                self.stats.errors += 1
                log.exception("collector batch failed")
            finally:
                for _ in batch:
                    self.queue.task_done()

    def _process(self, batch: list[Item]) -> None:
        rows = [r for it in batch for r in it.rows]
        if rows:
            self.stats.rows += self.hot.insert_samples(rows)
        for it in batch:
            if it.meta:
                self.hot.insert_snapshot(it.meta)
                self.stats.snapshots += 1
            if self.archive is not None:
                self.archive.put(it.key, it.data)
                self.stats.archived += 1

    async def _retention(self) -> None:
        while True:
            await asyncio.sleep(3600)
            try:
                n = await asyncio.to_thread(
                    self.hot.prune, time.time() - self.retention_s
                )
                log.info(
                    "pruned %d hot rows older than %.0fh", n, self.retention_s / 3600
                )
            except Exception:
                log.exception("retention failed")


def create_collector_app(
    hot: HotStore | None = None,
    archive: st.Store | str | None = None,
    token: str | None = None,
    **kw: Any,
) -> FastAPI:
    hot = hot or open_hotdb()
    if isinstance(archive, str):
        archive = st.open_store(archive)
    elif archive is None and os.environ.get("GPULENS_ARCHIVE"):
        archive = st.open_store(os.environ["GPULENS_ARCHIVE"])
    col = Collector(
        hot, archive, token=token or os.environ.get("GPULENS_COLLECTOR_TOKEN"), **kw
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await col.start()
        yield
        await col.stop()

    app = FastAPI(title="GPU Lens collector", version="0.1.0", lifespan=lifespan)
    app.state.collector = col

    def auth(request: Request) -> None:
        # Placeholder shared-token check; real authn/authz is on the roadmap.
        if col.token and request.headers.get("authorization") != f"Bearer {col.token}":
            raise HTTPException(401, "missing or bad token")

    @app.put("/ingest/{key:path}", status_code=202)
    async def ingest(key: str, request: Request):
        auth(request)
        col.offer(col.classify(key, await request.body()))
        return {"accepted": key}

    @app.post("/v1/samples", status_code=202)
    async def samples(request: Request):
        """JSON array or NDJSON (optionally gzip'd) of sample rows."""
        auth(request)
        body = await request.body()
        if request.headers.get("content-encoding") == "gzip" or body[:2] == b"\x1f\x8b":
            body = gzip.decompress(body)
        text = body.decode().strip()
        try:
            rows = (
                json.loads(text)
                if text.startswith("[")
                else [json.loads(line) for line in text.splitlines() if line]
            )
        except json.JSONDecodeError as e:
            raise HTTPException(400, f"bad JSON: {e}") from e
        if not rows:
            return {"accepted": 0}
        first = rows[0]
        key = st.sample_key(
            first.get("host", "unknown"),
            float(first.get("ts", time.time())),
            int(first.get("pid", 0)),
        )
        col.offer(Item("samples", key, st.encode_rows(rows), rows=rows))
        return {"accepted": len(rows), "key": key}

    @app.post("/v1/snapshots", status_code=202)
    async def snapshots(request: Request):
        auth(request)
        doc = await request.json()
        loc = doc.get("loc", {})
        key = st.snapshot_key(
            loc.get("host", "unknown"),
            int(doc.get("pid", 0)),
            float(doc.get("ts", time.time())),
            doc.get("reason", "manual"),
        )
        col.offer(
            Item("snapshot", key, st.encode_json(doc), meta=snapshot_meta(doc, key))
        )
        return {"accepted": key}

    @app.post("/v1/flush")
    async def flush():
        await col.queue.join()
        return {"ok": True}

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, "queue": col.queue.qsize()}

    @app.get("/v1/stats")
    async def stats():
        s = col.stats
        return {
            **s.__dict__,
            "queue": col.queue.qsize(),
            "uptime_s": round(time.time() - s.started),
        }

    return app
