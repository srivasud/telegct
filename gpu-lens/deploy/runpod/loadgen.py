"""Synthetic ticket-classification load for the RunPod validation (P1-OPS-09).

Stdlib only. Sends OpenAI-compatible chat requests built from made-up tickets; no
real customer text. Prints a JSON summary (requests, errors, latency) to stdout.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
import urllib.request

PRODUCTS = ["billing portal", "mobile app", "VPN client", "printer", "email", "laptop"]
SYMPTOMS = [
    "crashes on start",
    "is very slow since Monday",
    "shows error 0x80070005",
    "rejects my password",
    "lost all saved settings",
    "charges me twice",
]
LABELS = "billing, access, hardware, software, network"


def ticket(rng: random.Random) -> str:
    lines = [
        f"Ticket #{rng.randint(10000, 99999)}: the {rng.choice(PRODUCTS)} "
        f"{rng.choice(SYMPTOMS)}."
        for _ in range(rng.randint(1, 6))  # varied prompt length -> varied KV use
    ]
    return " ".join(lines)


def worker(args, deadline: float, seed: int, out: list, lock: threading.Lock) -> None:
    rng = random.Random(seed)  # noqa: S311 - synthetic text, not security
    while time.time() < deadline:
        body = {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": f"Classify into one of [{LABELS}] and explain briefly:"
                    f"\n{ticket(rng)}",
                }
            ],
            "max_tokens": rng.choice([32, 128, 256]),
            "temperature": 0.2,
        }
        req = urllib.request.Request(  # noqa: S310 - fixed local http URL
            f"{args.url}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310
                usage = json.load(r).get("usage", {})
            ok = True
        except Exception:  # count and keep going
            usage, ok = {}, False
        with lock:
            out.append((ok, time.time() - t0, usage.get("completion_tokens", 0)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    results: list = []
    lock = threading.Lock()
    deadline = time.time() + args.seconds
    threads = [
        threading.Thread(target=worker, args=(args, deadline, i, results, lock))
        for i in range(args.concurrency)
    ]
    start = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lat = sorted(r[1] for r in results if r[0])
    print(
        json.dumps(
            {
                "start": start,
                "end": time.time(),
                "concurrency": args.concurrency,
                "requests": len(results),
                "errors": sum(1 for r in results if not r[0]),
                "completion_tokens": sum(r[2] for r in results),
                "latency_p50_s": round(statistics.median(lat), 3) if lat else None,
                "latency_p95_s": round(lat[int(0.95 * (len(lat) - 1))], 3)
                if lat
                else None,
            }
        )
    )


if __name__ == "__main__":
    main()
