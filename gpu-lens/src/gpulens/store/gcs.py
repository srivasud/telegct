"""Google Cloud Storage.

Writes use google-cloud-storage. For the viewer, DuckDB reads GCS through its
S3-compatible interop API, which needs HMAC keys: set GPULENS_GCS_HMAC_KEY_ID and
GPULENS_GCS_HMAC_SECRET.
"""

from __future__ import annotations

import os
from urllib.parse import urlparse

from gpulens.store.base import Store


class GcsStore(Store):
    def __init__(self, bucket: str, prefix: str = "") -> None:
        from google.cloud import (
            storage,
        )  # optional dependency: pip install gpu-lens[gcs]

        self.bucket_name = bucket
        self.prefix = prefix.strip("/")
        self.bucket = storage.Client().bucket(bucket)

    @classmethod
    def from_url(cls, url: str) -> GcsStore:
        u = urlparse(url)
        return cls(u.netloc, u.path)

    def _k(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def put(self, key: str, data: bytes) -> None:
        self.bucket.blob(self._k(key)).upload_from_string(data)

    def get(self, key: str) -> bytes:
        return self.bucket.blob(self._k(key)).download_as_bytes()

    def list(self, prefix: str) -> list[str]:
        strip = len(self.prefix) + 1 if self.prefix else 0
        return sorted(
            b.name[strip:] for b in self.bucket.list_blobs(prefix=self._k(prefix))
        )

    def glob_uri(self, pattern: str) -> str:
        return f"gcs://{self.bucket_name}/{self._k(pattern)}"

    def configure_duckdb(self, con) -> None:
        con.execute("INSTALL httpfs; LOAD httpfs;")
        key, secret = (
            os.environ.get("GPULENS_GCS_HMAC_KEY_ID"),
            os.environ.get("GPULENS_GCS_HMAC_SECRET"),
        )
        if key and secret:
            # CREATE SECRET takes no bound parameters, so quote the values as literals.
            con.execute(
                "CREATE OR REPLACE SECRET gpulens_gcs "
                f"(TYPE gcs, KEY_ID {_literal(key)}, SECRET {_literal(secret)})"
            )


def _literal(value: str) -> str:
    """SQL string literal: wrap in single quotes and double any embedded ones."""
    return "'" + value.replace("'", "''") + "'"
