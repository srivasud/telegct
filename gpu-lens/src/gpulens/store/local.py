from __future__ import annotations

import os
import tempfile

from gpulens.store.base import Store


class LocalStore(Store):
    def __init__(self, root: str) -> None:
        self.root = os.path.abspath(os.path.expanduser(root))
        os.makedirs(self.root, exist_ok=True)

    def _path(self, key: str) -> str:
        p = os.path.abspath(os.path.join(self.root, key))
        if not p.startswith(self.root + os.sep):
            raise ValueError(f"key escapes store root: {key!r}")
        return p

    def put(self, key: str, data: bytes) -> None:
        path = self._path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # write-then-rename so readers never see half a file
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)

    def get(self, key: str) -> bytes:
        with open(self._path(key), "rb") as f:
            return f.read()

    def list(self, prefix: str) -> list[str]:
        base = self._path(prefix.rstrip("/") or ".") if prefix else self.root
        out = []
        if not os.path.exists(base):
            return out
        for dirpath, _, files in os.walk(base):
            for fn in files:
                if fn.startswith(".tmp-"):
                    continue
                out.append(
                    os.path.relpath(os.path.join(dirpath, fn), self.root).replace(
                        os.sep, "/"
                    )
                )
        return sorted(out)

    def glob_uri(self, pattern: str) -> str:
        return os.path.join(self.root, pattern)
