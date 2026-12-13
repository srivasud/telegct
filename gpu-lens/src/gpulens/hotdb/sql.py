"""Portable-SQL HotStore. Phase 1 binds it to SQLite; Phase 2 subclasses bind it
to PostgreSQL/TimescaleDB etc. by overriding ``_connect``, ``_param_style`` and
``bucket_expr``.

SQL is written with ``:name`` parameters and rewritten per dialect.
"""

from __future__ import annotations

import re
import threading
from typing import Any

from gpulens.hotdb.base import (
    LEVELS,
    METRICS,
    SAMPLE_COLUMNS,
    SNAPSHOT_COLUMNS,
    HotStore,
    derive_idle,
)

_ENTITY = {
    "rack": ("rack", "rack"),
    "tray": ("tray", "tray"),
    "gpu": ("gpu_uuid", "host || ' / ' || slot"),
    "process": (
        "host || ':' || CAST(pid AS TEXT)",
        "proc_name || ' (' || CAST(pid AS TEXT) || ')'",
    ),
}


class SqlHotStore(HotStore):
    param_style = "named"  # ":name" (sqlite). "pyformat" -> "%(name)s" (psycopg)

    def __init__(self) -> None:
        self._wlock = threading.Lock()
        self.conn = self._connect()
        self._init_schema()

    # -- dialect hooks ---------------------------------------------------------
    def _connect(self):  # pragma: no cover - abstract
        raise NotImplementedError

    def bucket_expr(self) -> str:
        """Integer bucket index for ts. Truncation == floor because ts >= :start."""
        return "CAST((ts - :start) / :width AS INTEGER)"

    def _sql(self, q: str) -> str:
        if self.param_style == "pyformat":
            return re.sub(r":(\w+)", r"%(\1)s", q)
        return q

    def _q(self, q: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        cur = self.conn.cursor()
        cur.execute(self._sql(q), params or {})
        cols = [c[0] for c in cur.description] if cur.description else []
        return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]

    # -- schema ----------------------------------------------------------------
    def _init_schema(self) -> None:
        cols = ", ".join(f"{n} {t}" for n, t in SAMPLE_COLUMNS)
        scols = ", ".join(f"{n} {t}" for n, t in SNAPSHOT_COLUMNS)
        with self._wlock:
            cur = self.conn.cursor()
            cur.execute(f"CREATE TABLE IF NOT EXISTS samples ({cols})")
            cur.execute("PRAGMA table_info(samples)")
            existing_columns = {row[1] for row in cur.fetchall()}
            for name, sql_type in SAMPLE_COLUMNS:
                if name not in existing_columns:
                    cur.execute(f"ALTER TABLE samples ADD COLUMN {name} {sql_type}")
            cur.execute(f"CREATE TABLE IF NOT EXISTS snapshots ({scols})")
            cur.execute("CREATE INDEX IF NOT EXISTS ix_samples_ts ON samples (ts)")
            cur.execute(
                "CREATE INDEX IF NOT EXISTS ix_samples_loc ON samples (rack, tray, gpu_uuid, ts)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS ix_samples_proc ON samples (host, pid, ts)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS ix_snap_proc ON snapshots (host, pid, ts)"
            )
            self.conn.commit()

    # -- writes ------------------------------------------------------------------
    def insert_samples(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        names = [n for n, _ in SAMPLE_COLUMNS]
        placeholders = ", ".join(":" + n for n in names)
        q = self._sql(
            f"INSERT INTO samples ({', '.join(names)}) VALUES ({placeholders})"
        )
        data = []
        for r in rows:
            r = dict(r)
            r["idle_bytes"] = derive_idle(r)
            data.append({n: r.get(n) for n in names})
        with self._wlock:
            self.conn.cursor().executemany(q, data)
            self.conn.commit()
        return len(data)

    def insert_snapshot(self, meta: dict[str, Any]) -> None:
        names = [n for n, _ in SNAPSHOT_COLUMNS]
        placeholders = ", ".join(":" + n for n in names)
        q = self._sql(
            f"INSERT INTO snapshots ({', '.join(names)}) VALUES ({placeholders})"
        )
        with self._wlock:
            self.conn.cursor().execute(q, {n: meta.get(n) for n in names})
            self.conn.commit()

    def prune(self, older_than_ts: float) -> int:
        with self._wlock:
            cur = self.conn.cursor()
            cur.execute(
                self._sql("DELETE FROM samples WHERE ts < :t"), {"t": older_than_ts}
            )
            n = cur.rowcount
            cur.execute(
                self._sql("DELETE FROM snapshots WHERE ts < :t"), {"t": older_than_ts}
            )
            self.conn.commit()
        return n

    # -- reads -------------------------------------------------------------------
    def time_range(self) -> tuple[float | None, float | None]:
        r = self._q("SELECT MIN(ts) AS lo, MAX(ts) AS hi FROM samples")[0]
        return r["lo"], r["hi"]

    def hierarchy(self, start: float, end: float) -> list[dict[str, Any]]:
        return self._q(
            """SELECT cluster, rack, tray, host, slot, gpu_index, gpu_uuid, gpu_name, vendor,
                      MAX(gpu_total_bytes) AS gpu_total_bytes
               FROM samples WHERE kind = 'device' AND ts >= :start AND ts < :end
               GROUP BY cluster, rack, tray, host, slot, gpu_index, gpu_uuid, gpu_name, vendor
               ORDER BY rack, tray, host, gpu_index""",
            {"start": start, "end": end},
        )

    def heatmap(
        self,
        level: str,
        metric: str,
        start: float,
        end: float,
        buckets: int,
        rack: str | None = None,
        tray: str | None = None,
        gpu_uuid: str | None = None,
    ) -> dict[str, Any]:
        if level not in LEVELS or metric not in METRICS:
            raise ValueError(f"level must be one of {LEVELS}, metric one of {METRICS}")
        buckets = max(1, min(int(buckets), 500))
        width = max((end - start) / buckets, 1e-6)
        ent, label = _ENTITY[level]
        b = self.bucket_expr()
        p: dict[str, Any] = {"start": start, "end": end, "width": width}
        filt = ""
        for col, val in (("rack", rack), ("tray", tray), ("gpu_uuid", gpu_uuid)):
            if val is not None:
                filt += f" AND {col} = :{col}"
                p[col] = val

        # per-process bytes for idle (held, unused) and demand (actually in use)
        proc_expr = (
            "COALESCE(idle_bytes, 0)"
            if metric == "idle"
            else "proc_used_bytes - COALESCE(idle_bytes, 0)"
        )
        if level == "process":
            val = (
                "AVG(CAST(proc_used_bytes AS REAL) / gpu_total_bytes)"
                if metric == "pressure"
                else f"AVG(CAST({proc_expr} AS REAL) / gpu_total_bytes)"
            )
            q = f"""SELECT {ent} AS ent, {b} AS b, {val} AS v FROM samples
                    WHERE kind = 'process' AND ts >= :start AND ts < :end {filt}
                    GROUP BY {ent}, {b}"""
        elif metric == "pressure":
            # hottest GPU in the entity, per bucket
            q = f"""SELECT ent, b, MAX(v) AS v FROM (
                      SELECT {ent} AS ent, gpu_uuid, {b} AS b,
                             AVG(CAST(gpu_used_bytes AS REAL) / gpu_total_bytes) AS v
                      FROM samples WHERE kind = 'device' AND ts >= :start AND ts < :end {filt}
                      GROUP BY {ent}, gpu_uuid, {b}) t GROUP BY ent, b"""
        else:
            # idle / demand bytes as a share of the entity's GPU memory
            q = f"""SELECT ent, b, SUM(idle) / SUM(total) AS v FROM (
                      SELECT ent, gpu_uuid, b, AVG(idle) AS idle, MAX(total) AS total FROM (
                        SELECT {ent} AS ent, gpu_uuid, ts, {b} AS b,
                               CAST(SUM({proc_expr}) AS REAL) AS idle,
                               MAX(gpu_total_bytes) AS total
                        FROM samples WHERE kind = 'process' AND ts >= :start AND ts < :end {filt}
                        GROUP BY {ent}, gpu_uuid, ts, {b}) t1
                      GROUP BY ent, gpu_uuid, b) t2 GROUP BY ent, b"""
        cells = self._q(q, p)
        kind = "process" if level == "process" else "device"
        labels = self._q(
            f"""SELECT {ent} AS ent, MAX({label}) AS label, MAX(workload) AS workload,
                                    MAX(rack) AS rack, MAX(tray) AS tray, MAX(host) AS host,
                                    MAX(gpu_uuid) AS gpu_uuid, MAX(pid) AS pid
                             FROM samples WHERE kind = '{kind}'
                               AND ts >= :start AND ts < :end {filt}
                             GROUP BY {ent} ORDER BY {ent}""",
            p,
        )
        matrix: dict[str, list[float | None]] = {
            r["ent"]: [None] * buckets for r in labels
        }
        for c in cells:
            i = int(c["b"])
            if c["ent"] in matrix and 0 <= i < buckets and c["v"] is not None:
                matrix[c["ent"]][i] = round(float(c["v"]), 4)
        rows = []
        for r in labels:
            vals = matrix[r["ent"]]
            present = [v for v in vals if v is not None]
            rows.append(
                {
                    "id": r["ent"],
                    "label": r["label"],
                    "values": vals,
                    "max": max(present) if present else None,
                    "last": present[-1] if present else None,
                    "meta": {
                        k: r[k]
                        for k in ("workload", "rack", "tray", "host", "gpu_uuid", "pid")
                    },
                }
            )
        return {
            "level": level,
            "metric": metric,
            "start": start,
            "end": end,
            "bucket_seconds": width,
            "buckets": buckets,
            "rows": rows,
        }

    def process_timeline(
        self, host: str, pid: int, start: float, end: float, gpu_uuid: str | None = None
    ) -> list[dict[str, Any]]:
        p: dict[str, Any] = {"host": host, "pid": pid, "start": start, "end": end}
        filt = ""
        if gpu_uuid:
            filt, p["gpu_uuid"] = " AND gpu_uuid = :gpu_uuid", gpu_uuid
        return self._q(
            f"""SELECT ts, gpu_uuid, slot, proc_used_bytes,
                       alloc_reserved_bytes, alloc_allocated_bytes, kv_usage_frac,
                       kv_pool_bytes, idle_bytes, gpu_used_bytes, gpu_total_bytes
                FROM samples WHERE kind = 'process' AND host = :host AND pid = :pid
                  AND ts >= :start AND ts < :end {filt} ORDER BY ts""",
            p,
        )

    def leak_candidates(self, start: float, end: float) -> list[dict[str, Any]]:
        # Sums for a least-squares line per process; the math lives in analysis.py.
        # x = seconds since :start (keeps numbers small), y = bytes in GiB.
        return self._q(
            """SELECT host, pid, gpu_uuid, MAX(proc_name) AS proc_name, MAX(workload) AS workload,
                      MAX(rack) AS rack, MAX(tray) AS tray, MAX(slot) AS slot,
                      MAX(alloc_allocated_bytes) IS NOT NULL AS has_alloc,
                      COUNT(*) AS n, MIN(ts) AS t0, MAX(ts) AS t1,
                      SUM(x) AS sx, SUM(y) AS sy,
                      SUM(x * x) AS sxx, SUM(x * y) AS sxy, SUM(y * y) AS syy,
                      MAX(gpu_total_bytes) AS gpu_total_bytes
               FROM (SELECT *, (ts - :start) AS x,
                            CAST(COALESCE(alloc_allocated_bytes, proc_used_bytes) AS REAL)
                              / 1073741824.0 AS y
                     FROM samples WHERE kind = 'process' AND ts >= :start AND ts < :end) s
               GROUP BY host, pid, gpu_uuid HAVING COUNT(*) >= 5""",
            {"start": start, "end": end},
        )

    def latest_gpu_used(self, gpu_uuid: str, end: float) -> int | None:
        r = self._q(
            """SELECT gpu_used_bytes FROM samples WHERE kind = 'device' AND gpu_uuid = :g
                       AND ts < :end ORDER BY ts DESC LIMIT 1""",
            {"g": gpu_uuid, "end": end},
        )
        return r[0]["gpu_used_bytes"] if r else None

    def vllm_usage(self, start: float, end: float) -> list[dict[str, Any]]:
        return self._q(
            """SELECT host, pid, gpu_uuid, engine_id, MAX(proc_name) AS proc_name,
                      MAX(rack) AS rack, MAX(tray) AS tray, MAX(slot) AS slot,
                      MAX(kv_usage_frac) AS kv_peak, AVG(kv_usage_frac) AS kv_avg,
                      MAX(kv_pool_bytes) AS kv_pool_bytes,
                      MAX(kv_capacity_tokens) AS kv_capacity_tokens,
                      MAX(gpu_mem_util_setting) AS gmu,
                      MAX(proc_used_bytes) AS proc_used_bytes,
                      MAX(gpu_total_bytes) AS gpu_total_bytes,
                      COUNT(*) AS n
               FROM samples WHERE ((kind = 'process' AND workload = 'vllm') OR kind = 'engine')
                 AND kv_usage_frac IS NOT NULL
                 AND ts >= :start AND ts < :end
               GROUP BY host, pid, gpu_uuid, engine_id""",
            {"start": start, "end": end},
        )

    def snapshots(
        self, host: str | None = None, pid: int | None = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        p: dict[str, Any] = {"limit": int(limit)}
        filt = ""
        if host is not None:
            filt += " AND host = :host"
            p["host"] = host
        if pid is not None:
            filt += " AND pid = :pid"
            p["pid"] = pid
        return self._q(
            f"SELECT * FROM snapshots WHERE 1 = 1 {filt} ORDER BY ts DESC LIMIT :limit",
            p,
        )

    def close(self) -> None:
        self.conn.close()
