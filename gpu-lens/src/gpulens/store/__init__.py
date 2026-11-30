"""Storage: one small interface for where dumps go and where the viewer reads.

URLs accepted by ``open_store``:

* ``/var/lib/gpulens`` or ``file:///var/lib/gpulens`` - local directory
* ``s3://bucket/prefix`` - AWS S3 or MinIO (set GPULENS_S3_ENDPOINT / AWS_ENDPOINT_URL
  for MinIO, credentials via the normal AWS env vars)
* ``gs://bucket/prefix`` - Google Cloud Storage
* ``http(s)://collector:8686`` - stream to a GPU Lens collector (write-only)

Object layout (Hive-style partitions so DuckDB can prune by date and host)::

    samples/date=2026-11-12/host=<host>/<epoch_ms>-<pid>.jsonl.gz
    snapshots/date=2026-11-12/host=<host>/pid=<pid>/<epoch_ms>-<reason>.json.gz
    snapshots/.../<epoch_ms>-<reason>.torch.pickle      (optional raw allocator snapshot)
"""

from __future__ import annotations

import gzip
import json
import os
import time
from collections.abc import Iterable
from typing import Any

from gpulens.store.base import Store
from gpulens.store.local import LocalStore

__all__ = [
    "LocalStore",
    "Store",
    "decode_json",
    "decode_rows",
    "encode_json",
    "encode_rows",
    "open_store",
    "sample_key",
    "snapshot_key",
]


def open_store(url: str) -> Store:
    if url.startswith("s3://"):
        from gpulens.store.s3 import S3Store

        return S3Store.from_url(url)
    if url.startswith("gs://"):
        from gpulens.store.gcs import GcsStore

        return GcsStore.from_url(url)
    if url.startswith(("http://", "https://")):
        from gpulens.store.http import HttpStore

        return HttpStore(url)
    if url.startswith("file://"):
        url = url[len("file://") :]
    return LocalStore(url)


def _date(ts: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ts))


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s) or "unknown"


def sample_key(host: str, ts: float, pid: int) -> str:
    return (
        f"samples/date={_date(ts)}/host={_safe(host)}/{int(ts * 1000)}-{pid}.jsonl.gz"
    )


def snapshot_key(
    host: str, pid: int, ts: float, reason: str, ext: str = "json.gz"
) -> str:
    return (
        f"snapshots/date={_date(ts)}/host={_safe(host)}/pid={pid}/"
        f"{int(ts * 1000)}-{_safe(reason)}.{ext}"
    )


def encode_rows(rows: Iterable[dict[str, Any]]) -> bytes:
    body = "\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n"
    return gzip.compress(body.encode(), compresslevel=6)


def decode_rows(data: bytes) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in gzip.decompress(data).decode().splitlines() if line
    ]


def encode_json(obj: Any) -> bytes:
    return gzip.compress(json.dumps(obj, separators=(",", ":"), default=str).encode())


def decode_json(data: bytes) -> Any:
    return json.loads(gzip.decompress(data))


def default_store_url() -> str:
    return os.environ.get("GPULENS_STORE", "./gpulens-data")
