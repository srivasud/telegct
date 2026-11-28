"""Phase-1 hot store: SQLite in WAL mode.

Zero-ops and safe for one writer (the collector) plus many readers (API
replicas) on the same host/volume. Not for multi-node HA - that is what the
Phase-2 pluggable databases are for.
"""

from __future__ import annotations

import os
import sqlite3

from gpulens.hotdb.sql import SqlHotStore


class SqliteHotStore(SqlHotStore):
    def __init__(self, path: str) -> None:
        self.path = path
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        super().__init__()

    def _connect(self):
        conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn
