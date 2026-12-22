"""Continuous synthetic inference load for RunPod runs (P1-OPS-09, leak soak).

Stdlib only. Sends OpenAI-compatible chat requests built from made-up support tickets;
no real customer text. A *scenario* shapes the load; built-ins are listed in
SCENARIOS, and a JSON file with the same keys defines a new one without code:

    {"name": "my-case", "seconds": 600, "concurrency": 16, "max_tokens": [64, 512],
     "ticket_lines": [20, 60], "shared_prefix_words": 800,
     "burst": {"on_s": 60, "off_s": 30}, "abort_frac": 0.2, "abort_after_s": 0.5}

Prints a JSON summary to stdout; ``--requests-csv`` writes one row per request
(start time, latency, outcome, token counts) to line up with memory timelines.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import threading
import time
import urllib.error
import urllib.request
from typing import Any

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
POLICY_WORDS = [
    "support",
    "policy",
    "section",
    "clause",
    "customers",
    "agents",
    "escalate",
    "within",
    "hours",
    "unless",
    "the",
    "ticket",
    "concerns",
    "payment",
    "security",
    "outage",
    "or",
    "data",
    "loss",
    "in",
    "which",
    "case",
]

DEFAULTS: dict[str, Any] = {
    "seconds": 600,
    "concurrency": 8,
    "ticket_lines": [1, 6],  # varied prompt length -> varied KV use
    "max_tokens": [32, 128, 256],
    "shared_prefix_words": 0,  # same preamble on every request (prefix caching)
    "burst": None,  # {"on_s": .., "off_s": ..}: idle gaps to see KV released
    "abort_frac": 0.0,  # share of requests the client abandons mid-generation
    "abort_after_s": 0.5,
}
SCENARIOS: dict[str, dict[str, Any]] = {
    "steady": {},
    "burst": {"concurrency": 16, "burst": {"on_s": 60, "off_s": 60}},
    "long_context": {"ticket_lines": [60, 160], "max_tokens": [256, 512]},
    "shared_prefix": {"shared_prefix_words": 1500, "max_tokens": [32, 64]},
    "aborts": {"abort_frac": 0.3, "max_tokens": [512], "abort_after_s": 0.5},
}


def load_scenario(ref: str) -> dict[str, Any]:
    """A built-in name or a path to a JSON file; unknown keys are rejected."""
    if ref in SCENARIOS:
        spec = {"name": ref, **SCENARIOS[ref]}
    else:
        with open(ref, encoding="utf-8") as f:
            spec = json.load(f)
        spec.setdefault("name", ref.rsplit("/", 1)[-1].removesuffix(".json"))
    unknown = set(spec) - set(DEFAULTS) - {"name", "description"}
    if unknown:
        raise SystemExit(f"loadgen: unknown scenario keys {sorted(unknown)}")
    return {**DEFAULTS, **spec}


def ticket(rng: random.Random, lines: list[int]) -> str:
    return " ".join(
        f"Ticket #{rng.randint(10000, 99999)}: the {rng.choice(PRODUCTS)} "
        f"{rng.choice(SYMPTOMS)}."
        for _ in range(rng.randint(lines[0], lines[1]))
    )


def preamble(words: int) -> str:
    return " ".join(POLICY_WORDS[i % len(POLICY_WORDS)] for i in range(words))


def in_burst_off(spec: dict[str, Any], t0: float) -> float:
    """Seconds left in the current idle gap, or 0 while load is on."""
    burst = spec.get("burst")
    if not burst:
        return 0.0
    period = burst["on_s"] + burst["off_s"]
    phase = (time.time() - t0) % period
    return max(0.0, period - phase) if phase >= burst["on_s"] else 0.0


def worker(
    spec: dict[str, Any],
    args: argparse.Namespace,
    t0: float,
    deadline: float,
    seed: int,
    out: list,
    lock: threading.Lock,
) -> None:
    rng = random.Random(seed)  # noqa: S311 - synthetic text, not security
    prefix = preamble(spec["shared_prefix_words"])
    while time.time() < deadline:
        idle = in_burst_off(spec, t0)
        if idle:
            time.sleep(min(idle, deadline - time.time(), 1.0))
            continue
        content = (
            f"Classify into one of [{LABELS}] and explain briefly:\n"
            f"{ticket(rng, spec['ticket_lines'])}"
        )
        if prefix:
            content = f"{prefix}\n\n{content}"
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": rng.choice(spec["max_tokens"]),
            "temperature": 0.2,
        }
        abort = rng.random() < spec["abort_frac"]
        req = urllib.request.Request(  # noqa: S310 - fixed local http URL
            f"{args.url}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = time.time()
        usage: dict[str, Any] = {}
        detail = ""
        try:
            timeout = spec["abort_after_s"] if abort else 300
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
                usage = json.load(r).get("usage", {})
            outcome = "ok"
        except TimeoutError:  # socket.timeout is an alias since 3.10
            outcome = "aborted" if abort else "error"  # abort: hung up on purpose
            detail = "timeout"
        except urllib.error.HTTPError as exc:  # e.g. 400 context too long, 503
            outcome, detail = "error", f"http_{exc.code}"
        except urllib.error.URLError as exc:
            is_timeout = isinstance(exc.reason, TimeoutError)
            outcome = "aborted" if abort and is_timeout else "error"
            detail = "timeout" if is_timeout else type(exc.reason).__name__
        except Exception as exc:  # count and keep going
            outcome, detail = "error", type(exc).__name__
        with lock:
            out.append(
                (
                    start,
                    time.time() - start,
                    outcome,
                    usage.get("prompt_tokens"),
                    usage.get("completion_tokens"),
                    detail,
                )
            )


def run(spec: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    results: list = []
    lock = threading.Lock()
    t0 = time.time()
    deadline = t0 + spec["seconds"]
    threads = [
        threading.Thread(
            target=worker, args=(spec, args, t0, deadline, i, results, lock)
        )
        for i in range(spec["concurrency"])
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if args.requests_csv:
        with open(args.requests_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "start",
                    "latency_s",
                    "outcome",
                    "prompt_tokens",
                    "completion_tokens",
                    "detail",
                ]
            )
            for row in sorted(results):
                w.writerow([f"{row[0]:.3f}", f"{row[1]:.3f}", *row[2:]])
    lat = sorted(r[1] for r in results if r[2] == "ok")
    count = {
        k: sum(1 for r in results if r[2] == k) for k in ("ok", "error", "aborted")
    }
    return {
        "scenario": spec["name"],
        "spec": {k: spec[k] for k in DEFAULTS},
        "start": t0,
        "end": time.time(),
        "concurrency": spec["concurrency"],
        "requests": len(results),
        "errors": count["error"],
        "aborted": count["aborted"],
        "prompt_tokens": sum(r[3] or 0 for r in results),
        "completion_tokens": sum(r[4] or 0 for r in results),
        "latency_p50_s": round(statistics.median(lat), 3) if lat else None,
        "latency_p95_s": round(lat[int(0.95 * (len(lat) - 1))], 3) if lat else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--scenario",
        default="steady",
        help=f"built-in ({', '.join(SCENARIOS)}) or a JSON file",
    )
    ap.add_argument("--seconds", type=float, help="override the scenario duration")
    ap.add_argument("--concurrency", type=int, help="override the scenario concurrency")
    ap.add_argument("--requests-csv", help="write one row per request here")
    args = ap.parse_args()

    spec = load_scenario(args.scenario)
    if args.seconds is not None:
        spec["seconds"] = args.seconds
    if args.concurrency is not None:
        spec["concurrency"] = args.concurrency
    print(json.dumps(run(spec, args)))


if __name__ == "__main__":
    main()
