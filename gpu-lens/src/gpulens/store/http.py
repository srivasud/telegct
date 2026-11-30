"""Stream to a GPU Lens collector (``gpulens serve`` exposes PUT /ingest/{key}).

Useful when GPU nodes should not hold object-store credentials: only the
collector does.
"""

from __future__ import annotations

import os
import urllib.request
from urllib.parse import urlsplit

from gpulens.store.base import Store


class HttpStore(Store):
    readable = False

    def __init__(
        self, base_url: str, token: str | None = None, timeout: float = 10.0
    ) -> None:
        if urlsplit(base_url).scheme not in ("http", "https"):
            raise ValueError(f"collector URL must be http(s): {base_url!r}")
        self.base = base_url.rstrip("/")
        self.token = token or os.environ.get("GPULENS_COLLECTOR_TOKEN")
        self.timeout = timeout

    def put(self, key: str, data: bytes) -> None:
        req = urllib.request.Request(  # noqa: S310 - scheme checked in __init__
            f"{self.base}/ingest/{key}", data=data, method="PUT"
        )
        req.add_header("Content-Type", "application/octet-stream")
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310
            if r.status >= 300:
                raise OSError(f"collector returned {r.status}")

    def get(self, key: str) -> bytes:
        raise NotImplementedError("the collector store is write-only")

    def list(self, prefix: str) -> list[str]:
        raise NotImplementedError("the collector store is write-only")
