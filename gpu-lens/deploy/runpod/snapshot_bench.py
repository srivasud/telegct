"""Steady GPU workload to measure attached-snapshot overhead (P1-AG-19, P1-OPS-09).

Holds a fixed set of tensors (so the allocator map is non-trivial but does not grow)
and runs a timed matmul loop. ``--attach`` calls ``gpulens.attach()`` first; the
snapshot interval comes from GPULENS_SNAPSHOT_INTERVAL. Writes ``ts,step_ms`` rows so
step times can be lined up with snapshot timestamps afterwards.
"""

from __future__ import annotations

import argparse
import csv
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--out", required=True)
    ap.add_argument("--attach", action="store_true")
    ap.add_argument("--hold-mib", type=int, default=2048)
    args = ap.parse_args()

    import torch

    if args.attach:
        import gpulens

        gpulens.attach()

    dev = "cuda"
    # 64 MiB blocks -> many allocator segments, constant total.
    held = [
        torch.empty(16 * 1024 * 1024, dtype=torch.float32, device=dev)
        for _ in range(args.hold_mib // 64)
    ]
    a = torch.randn(4096, 4096, device=dev)
    b = torch.randn(4096, 4096, device=dev)
    for _ in range(20):  # warm-up
        a @ b
    torch.cuda.synchronize()

    rows = []
    end = time.time() + args.seconds
    while time.time() < end:
        t0 = time.perf_counter()
        (a @ b).sum().item()
        rows.append((time.time(), (time.perf_counter() - t0) * 1000))

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts", "step_ms"])
        w.writerows((f"{ts:.3f}", f"{ms:.3f}") for ts, ms in rows)
    print(f"{len(rows)} steps, held {len(held) * 64} MiB, attach={args.attach}")


if __name__ == "__main__":
    main()
