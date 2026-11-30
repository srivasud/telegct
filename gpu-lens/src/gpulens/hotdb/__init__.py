"""Hot (short-term) database registry.

``open_hotdb(url)``:

* ``sqlite:////var/lib/gpulens/hot.db`` (absolute) or ``sqlite:///hot.db`` (relative) - Phase 1
* ``postgresql://...``, ``timescale://...``, ``clickhouse://...`` - Phase 2
  (see designs/roadmap.md). Register new drivers with ``register()``.
"""

from __future__ import annotations

import os
from collections.abc import Callable

from gpulens.hotdb.base import HotStore

_DRIVERS: dict[str, Callable[[str], HotStore]] = {}


def register(scheme: str, factory: Callable[[str], HotStore]) -> None:
    _DRIVERS[scheme] = factory


def _sqlite(url: str) -> HotStore:
    from gpulens.hotdb.sqlite import SqliteHotStore

    # SQLAlchemy convention: sqlite:///relative.db, sqlite:////absolute/path.db
    if url.startswith("sqlite:///"):
        path = url[len("sqlite:///") :]
    elif "://" in url:
        path = url.split("://", 1)[1]
    else:
        path = url
    return SqliteHotStore(path or ":memory:")


register("sqlite", _sqlite)


def open_hotdb(url: str | None = None) -> HotStore:
    url = url or os.environ.get("GPULENS_HOTDB", "sqlite:///./gpulens-data/hot.db")
    scheme = url.split("://", 1)[0] if "://" in url else "sqlite"
    if scheme not in _DRIVERS:
        raise ValueError(
            f"no hot-db driver for {scheme!r} (available: {sorted(_DRIVERS)}). "
            "Pluggable databases arrive in Phase 2."
        )
    return _DRIVERS[scheme](url)


__all__ = ["HotStore", "open_hotdb", "register"]
