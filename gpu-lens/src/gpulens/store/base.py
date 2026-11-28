from __future__ import annotations

from abc import ABC, abstractmethod


class Store(ABC):
    """Minimal object store. Keys are '/'-separated relative paths."""

    readable = True

    @abstractmethod
    def put(self, key: str, data: bytes) -> None: ...

    @abstractmethod
    def get(self, key: str) -> bytes: ...

    @abstractmethod
    def list(self, prefix: str) -> list[str]: ...

    def glob_uri(self, pattern: str) -> str:
        """A URI DuckDB can read for ``pattern`` (e.g. 'samples/**/*.jsonl.gz')."""
        raise NotImplementedError(f"{type(self).__name__} cannot be queried directly")

    def configure_duckdb(self, con) -> None:  # noqa: ANN001 - duckdb connection
        """Install/load extensions and credentials DuckDB needs to read this store."""
