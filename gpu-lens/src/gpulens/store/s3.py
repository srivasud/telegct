"""AWS S3 and MinIO (any S3-compatible store)."""

from __future__ import annotations

import os
from urllib.parse import urlparse

from gpulens.store.base import Store


class S3Store(Store):
    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        endpoint_url: str | None = None,
        region: str | None = None,
    ) -> None:
        import boto3  # optional dependency: pip install gpu-lens[s3]

        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.endpoint_url = (
            endpoint_url
            or os.environ.get("GPULENS_S3_ENDPOINT")
            or os.environ.get("AWS_ENDPOINT_URL")
        )
        self.region = (
            region
            or os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
            or "us-east-1"
        )
        self.client = boto3.client(
            "s3", endpoint_url=self.endpoint_url, region_name=self.region
        )

    @classmethod
    def from_url(cls, url: str) -> "S3Store":
        u = urlparse(url)
        return cls(u.netloc, u.path)

    def _k(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def put(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=self._k(key), Body=data)

    def get(self, key: str) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=self._k(key))[
            "Body"
        ].read()

    def list(self, prefix: str) -> list[str]:
        out, strip = [], (len(self.prefix) + 1 if self.prefix else 0)
        pager = self.client.get_paginator("list_objects_v2")
        for page in pager.paginate(Bucket=self.bucket, Prefix=self._k(prefix)):
            out.extend(obj["Key"][strip:] for obj in page.get("Contents", []))
        return sorted(out)

    def glob_uri(self, pattern: str) -> str:
        return f"s3://{self.bucket}/{self._k(pattern)}"

    def configure_duckdb(self, con) -> None:  # noqa: ANN001
        con.execute("INSTALL httpfs; LOAD httpfs;")
        creds = (
            self.client._request_signer._credentials
        )  # resolved by boto3's normal chain
        frozen = creds.get_frozen_credentials() if creds else None
        parts = ["TYPE s3", f"REGION '{self.region}'"]
        if frozen:
            parts += [f"KEY_ID '{frozen.access_key}'", f"SECRET '{frozen.secret_key}'"]
            if frozen.token:
                parts.append(f"SESSION_TOKEN '{frozen.token}'")
        if self.endpoint_url:
            u = urlparse(self.endpoint_url)
            parts += [
                f"ENDPOINT '{u.netloc}'",
                "URL_STYLE 'path'",
                f"USE_SSL {'true' if u.scheme == 'https' else 'false'}",
            ]
        con.execute(f"CREATE OR REPLACE SECRET gpulens_s3 ({', '.join(parts)})")
