"""Zero-code-change attach: ``python -m gpulens.run your_script.py [args...]``
or ``python -m gpulens.run -m your.module [args...]``.

Sink comes from GPULENS_STORE (default ./gpulens-data).
Capture intervals and optional vLLM metrics ownership can be configured through
the GPULENS_* environment variables documented in the README.

Wrapping a vLLM server attaches to this process. It does not automatically install
the SDK in child GPU worker processes; use a server worker hook for allocator maps
and in-process thread stacks on those workers.
"""

from __future__ import annotations

import runpy
import sys

import gpulens


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: python -m gpulens.run script.py [args] | -m module [args]")
    gpulens.attach()
    if sys.argv[1] == "-m":
        mod, sys.argv = sys.argv[2], sys.argv[2:]
        runpy.run_module(mod, run_name="__main__", alter_sys=True)
    else:
        path, sys.argv = sys.argv[1], sys.argv[1:]
        runpy.run_path(path, run_name="__main__")


if __name__ == "__main__":
    main()
