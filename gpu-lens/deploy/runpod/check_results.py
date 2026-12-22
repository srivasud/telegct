"""Check a RunPod result archive against the P1-OPS-09 acceptance criteria. Runs on your laptop.

    python3 deploy/runpod/check_results.py runpod-results/gpulens-results-<stamp>.tar.gz

Stdlib only. Prints a Markdown report (PASS/FAIL/INFO per check) to paste into
designs/hw-validation.md. Exit code 1 if any check FAILs.
"""

from __future__ import annotations

import gzip
import itertools
import json
import re
import statistics
import sys
import tarfile
from collections import Counter
from pathlib import Path

RESULTS: list[tuple[str, str, str]] = []


def check(name: str, ok: bool | None, detail: str) -> None:
    RESULTS.append(("INFO" if ok is None else "PASS" if ok else "FAIL", name, detail))


def rows(archive: Path) -> list[dict]:
    out: list[dict] = []
    for f in sorted(archive.glob("samples/**/*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            out.extend(json.loads(line) for line in fh if line.strip())
    return out


def snapshots(archive: Path) -> list[Path]:
    return sorted(archive.glob("snapshots/**/*.json.gz"))


def cache_config(metrics: Path) -> dict[str, str] | None:
    if not metrics.exists():
        return None
    for line in metrics.read_text().splitlines():
        if line.startswith("vllm:cache_config_info{"):
            return dict(re.findall(r'(\w+)="([^"]*)"', line))
    return None


_LOG_GIB = re.compile(r"Available KV cache memory:\s*([\d.]+)\s*GiB")
_LOG_TOKENS = re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens")


def vllm_log_kv(log: Path) -> tuple[float | None, int | None]:
    """vLLM's own startup view of the KV pool: GiB per worker and tokens."""
    if not log.exists():
        return None, None
    text = log.read_text(errors="replace")
    gib = _LOG_GIB.findall(text)
    tokens = _LOG_TOKENS.findall(text)
    return (
        float(gib[-1]) if gib else None,
        int(tokens[-1].replace(",", "")) if tokens else None,
    )


def kv_bytes_check(ok: list[dict], log: Path, phase: str) -> None:
    """P1-AG-09 / D-031: derived pool bytes vs vLLM's startup log (within 5%)."""
    sources = Counter(y.get("kv_bytes_source") for y in ok)
    pools = {y.get("kv_pool_bytes") for y in ok}
    pool = next(iter(pools)) if len(pools) == 1 else None
    check(
        f"{phase}: kv_pool_bytes derived (P1-AG-09)",
        bool(pool) and set(sources) == {"config"},
        f"sources {dict(sources)}; bytes/token {ok[-1].get('kv_bytes_per_token')}; "
        f"pool {pool / 2**30:.2f} GiB"
        if pool
        else f"sources {dict(sources)}",
    )
    gib, tokens = vllm_log_kv(log)
    if pool and gib:
        n_gpus = max(1, len(json.loads(ok[-1].get("engine_gpu_uuids") or "[]")))
        ours = pool / 2**30 / n_gpus
        check(
            f"{phase}: pool bytes vs vLLM log (D-031 validation)",
            abs(ours / gib - 1) <= 0.05,
            f"derived {ours:.2f} GiB/GPU vs log 'Available KV cache memory' "
            f"{gib:.2f} GiB ({(ours / gib - 1) * 100:+.1f}%); log tokens {tokens}, "
            f"rows {ok[-1].get('kv_capacity_tokens')}",
        )
    else:
        check(
            f"{phase}: pool bytes vs vLLM log (D-031 validation)",
            None,
            f"not compared: log GiB {gib}, log tokens {tokens}",
        )
    used = [y["kv_used_bytes"] for y in ok if y.get("kv_used_bytes") is not None]
    if used:
        check(f"{phase}: KV used bytes", None, f"peak {max(used) / 2**30:.2f} GiB")


def median_gap(ts: list[float]) -> float | None:
    ts = sorted(ts)
    gaps = [b - a for a, b in itertools.pairwise(ts)]
    return round(statistics.median(gaps), 1) if gaps else None


def phase_a(d: Path) -> None:
    r = rows(d / "node")
    by_kind = Counter(x["kind"] for x in r)
    check("A: rows written", bool(r), f"{dict(by_kind)}")
    dev = [x for x in r if x["kind"] == "device"]
    if dev:
        check(
            "A: device memory",
            None,
            f"{dev[0]['gpu_name']}, total {dev[0]['gpu_total_bytes'] / 1e9:.1f} GB, "
            f"used max {max(x['gpu_used_bytes'] for x in dev) / 1e9:.1f} GB",
        )
    procs = [x for x in r if x["kind"] == "process"]
    check(
        "A: vLLM process rows",
        any(x["workload"] == "vllm" for x in procs),
        f"{sorted({(x['proc_name'], x['workload']) for x in procs})}",
    )
    eng = [x for x in r if x["kind"] == "engine"]
    status = Counter(x["vllm_scrape_status"] for x in eng)
    check("A: engine rows (P1-AG-20)", bool(eng), f"{len(eng)} rows")
    check("A: scrape status ok (P1-AG-21)", status.get("ok", 0) > 0, f"{dict(status)}")
    ids = {x["engine_id"] for x in eng}
    check(
        "A: one engine despite several processes",
        len(ids) == 1,
        f"{len(ids)} engine id(s) (machine-id not printed)",
    )
    ok = [x for x in eng if x["vllm_scrape_status"] == "ok"]
    if ok:
        x = ok[-1]
        check(
            "A: engine root and model",
            bool(x["engine_root_pid"] and x["model_name"]),
            f"root pid {x['engine_root_pid']}, model {x['model_name']}, "
            f"url {x['vllm_metrics_url']}, "
            f"{len(json.loads(x['engine_gpu_uuids'] or '[]'))} GPU(s)",
        )
        caps = {y["kv_capacity_tokens"] for y in ok}
        cfg = cache_config(d / "metrics-load.txt")
        expect = None
        if cfg and cfg.get("num_gpu_blocks", "").isdigit():
            expect = int(cfg["num_gpu_blocks"]) * int(cfg["block_size"])
        check(
            "A: kv_capacity_tokens (P1-AG-22)",
            caps == {expect} if expect else (None not in caps and len(caps) == 1),
            f"rows {caps}; /metrics num_gpu_blocks={cfg and cfg.get('num_gpu_blocks')} "
            f"block_size={cfg and cfg.get('block_size')} -> {expect}",
        )
        if cfg:
            check("A: cache_config_info labels", None, json.dumps(cfg, sort_keys=True))
        kv_bytes_check(ok, d / "vllm.log", "A")
        peak = max((y["kv_usage_frac"] or 0) for y in ok)
        run = max((y["kv_running_requests"] or 0) for y in ok)
        check(
            "A: occupancy rises under load",
            peak > 0 and run > 0,
            f"kv peak {peak:.3f}, running max {run}",
        )
        check(
            "A: vLLM scrape cadence ~10 s",
            None,
            f"median gap {median_gap([y['ts'] for y in eng])} s",
        )
    else:
        check("A: kv_capacity_tokens (P1-AG-22)", False, "no ok engine rows")
    check(
        "A: device sample cadence ~30 s",
        None,
        f"median gap {median_gap([x['ts'] for x in dev])} s",
    )
    lg = d / "loadgen.json"
    if lg.exists():
        check("A: load generator", None, lg.read_text().strip())


def phase_b(d: Path) -> None:
    node = rows(d / "node")
    att = rows(d / "attached")
    node_eng = [x for x in node if x["kind"] == "engine"]
    att_eng = [x for x in att if x["kind"] == "engine"]
    markers = (d / "markers.txt").read_text() if (d / "markers.txt").exists() else ""
    check(
        "B: owner marker written",
        ".vllm-owner" in markers,
        markers.strip().replace("\n", "; ")[:200],
    )
    check(
        "B: node agent skips attached engine",
        not node_eng,
        f"{len(node_eng)} node engine rows",
    )
    check(
        "B: attached owner engine rows",
        any(x["vllm_scrape_status"] == "ok" for x in att_eng),
        f"{Counter(x['vllm_scrape_status'] for x in att_eng)}",
    )
    snaps = snapshots(d / "attached")
    sizes = [p.stat().st_size for p in snaps]
    with_metrics = sum(
        1
        for p in snaps
        if json.loads(gzip.decompress(p.read_bytes())).get("vllm_metrics")
    )
    check(
        "B: attached snapshots (owner includes /metrics)",
        bool(snaps) and with_metrics > 0,
        f"{len(snaps)} snapshots, {with_metrics} with vllm_metrics, "
        f"{sum(sizes) / 1024:.1f} KiB total",
    )


def phase_c(d: Path) -> None:
    def steps(name: str) -> list[tuple[float, float]]:
        f = d / name
        if not f.exists():
            return []
        lines = f.read_text().splitlines()[1:]
        return [(float(a), float(b)) for a, b in (ln.split(",") for ln in lines)]

    base, att = steps("baseline.csv"), steps("attached.csv")
    if not base or not att:
        check("C: snapshot bench", False, "baseline.csv or attached.csv missing")
        return
    snaps = snapshots(d / "attached")
    snap_ts = [int(p.name.split("-", 1)[0]) / 1000 for p in snaps]
    sizes = [p.stat().st_size for p in snaps]
    pickles = list((d / "attached").glob("snapshots/**/*.torch.pickle"))

    def p(v: list[float], q: float) -> float:
        v = sorted(v)
        return v[min(len(v) - 1, int(q * len(v)))]

    b = [ms for _, ms in base]
    a = [ms for _, ms in att]
    near = [ms for ts, ms in att if any(abs(ts - s) <= 1.0 for s in snap_ts)]
    check(
        "C: periodic snapshots (P1-AG-19)",
        len(snaps) >= 2,
        f"{len(snaps)} snapshots, median gap {median_gap(snap_ts)} s; json.gz "
        f"{min(sizes, default=0) / 1024:.1f}-{max(sizes, default=0) / 1024:.1f} KiB; "
        f"{len(pickles)} raw pickles",
    )
    check(
        "C: step time baseline vs attached",
        None,
        f"p50 {p(b, 0.5):.2f} -> {p(a, 0.5):.2f} ms, p99 {p(b, 0.99):.2f} -> {p(a, 0.99):.2f} ms, "
        f"steps {len(b)} -> {len(a)} ({(len(a) / len(b) - 1) * 100:+.1f}%)",
    )
    if near:
        check(
            "C: step time within 1 s of a snapshot",
            None,
            f"{len(near)} steps, p50 {p(near, 0.5):.2f} ms, max {max(near):.2f} ms",
        )


# ---------------------------------------------------------------- soak (S) and leak (D)
# Thresholds are first guesses for diagnosis runs; every check prints its numbers.
GPU_GROWTH_MIB = 64  # per-process GPU memory growth during a soak
HOST_GROWTH_MIB = 256  # per-process host RSS growth during a soak
KV_IDLE_FRAC = 0.02  # KV still "in use" after the drain window


def linfit(points: list[tuple[float, float]]) -> tuple[float, float]:
    """Least-squares slope (per second) and R^2."""
    n = len(points)
    if n < 3:
        return 0.0, 0.0
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    sxy = sum((x - mx) * (y - my) for x, y in points)
    syy = sum((y - my) ** 2 for _, y in points)
    if not sxx:
        return 0.0, 0.0
    slope = sxy / sxx
    return slope, (sxy * sxy / (sxx * syy)) if syy else 1.0


def csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    if not lines:
        return []
    header = [h.strip() for h in lines[0].split(",")]
    return [
        dict(
            zip(
                header,
                (c.strip() for c in ln.split(",", len(header) - 1)),
                strict=False,
            )
        )
        for ln in lines[1:]
    ]


def growth(
    series: dict[str, list[tuple[float, float]]], label: str, limit: float, unit: str
):
    """One check per process: start -> end delta and slope over the run."""
    for key, pts in sorted(series.items()):
        if len(pts) < 3:
            continue
        pts.sort()
        slope, r2 = linfit(pts)
        delta = pts[-1][1] - pts[0][1]
        check(
            f"{label} {key}",
            delta <= limit,
            f"{pts[0][1]:.0f} -> {pts[-1][1]:.0f} {unit} ({delta:+.0f}), "
            f"slope {slope * 3600:+.1f} {unit}/h, R2 {r2:.2f}, {len(pts)} samples",
        )


def phase_s(d: Path) -> None:
    name = f"S[{d.name}]"
    lg = d / "loadgen.json"
    summary = (
        json.loads(lg.read_text()) if lg.exists() and lg.read_text().strip() else {}
    )
    check(
        f"{name}: load",
        bool(summary) and summary.get("requests", 0) > 0,
        json.dumps(
            {
                k: summary.get(k)
                for k in (
                    "requests",
                    "errors",
                    "aborted",
                    "completion_tokens",
                    "latency_p50_s",
                    "latency_p95_s",
                )
            }
        )
        if summary
        else "no loadgen summary",
    )
    load_end = summary.get("end")

    gpu: dict[str, list[tuple[float, float]]] = {}
    for r in csv_rows(d / "gpu-procs.csv"):
        try:
            gpu.setdefault(f"pid {r['pid']} {r['process_name']}", []).append(
                (float(r["ts"]), float(r["used_mib"]))
            )
        except (KeyError, ValueError):
            continue
    growth(gpu, f"{name}: GPU memory", GPU_GROWTH_MIB, "MiB")

    host: dict[str, list[tuple[float, float]]] = {}
    for r in csv_rows(d / "host-rss.csv"):
        try:
            host.setdefault(f"pid {r['pid']} {r['args'][:40]}", []).append(
                (float(r["ts"]), float(r["rss_kib"]) / 1024)
            )
        except (KeyError, ValueError):
            continue
    growth(host, f"{name}: host RSS", HOST_GROWTH_MIB, "MiB")

    eng = sorted(
        (
            x
            for x in rows(d / "node")
            if x["kind"] == "engine" and x["vllm_scrape_status"] == "ok"
        ),
        key=lambda x: x["ts"],
    )
    if eng:
        peak = max(eng, key=lambda x: x["kv_usage_frac"] or 0)
        last = eng[-1]

        def gib(row: dict) -> str:
            b = row.get("kv_used_bytes")
            return f" ({b / 2**30:.2f} GiB)" if b else ""

        check(
            f"{name}: KV released after drain",
            (last["kv_usage_frac"] or 0) <= KV_IDLE_FRAC
            and not (last["kv_running_requests"] or last["kv_waiting_requests"]),
            f"peak {(peak['kv_usage_frac'] or 0):.3f}{gib(peak)}, "
            f"end {(last['kv_usage_frac'] or 0):.3f}{gib(last)}, "
            f"running {last['kv_running_requests']}, "
            f"waiting {last['kv_waiting_requests']}",
        )
        check(
            f"{name}: preemptions",
            None,
            f"{(last['kv_num_preemptions'] or 0) - (eng[0]['kv_num_preemptions'] or 0)} "
            f"during the run; bytes source {last.get('kv_bytes_source')}",
        )
    else:
        check(f"{name}: engine rows", False, "no ok engine rows from the node agent")

    reqs = csv_rows(d / "requests.csv")
    errors = Counter(
        r.get("detail") or "unknown" for r in reqs if r.get("outcome") == "error"
    )
    if errors:
        check(
            f"{name}: request errors by cause",
            None,
            json.dumps(dict(errors.most_common(8))),
        )
    ok = [
        (float(r["start"]), float(r["latency_s"]))
        for r in reqs
        if r.get("outcome") == "ok"
    ]
    if len(ok) >= 20:
        ok.sort()
        t0, t1 = ok[0][0], ok[-1][0]
        span = max(t1 - t0, 1.0)
        first = sorted(lat for t, lat in ok if t < t0 + span / 5)
        last_ = sorted(lat for t, lat in ok if t >= t1 - span / 5)
        if first and last_:
            check(
                f"{name}: latency drift (first vs last fifth)",
                None,
                f"p50 {first[len(first) // 2]:.2f} -> {last_[len(last_) // 2]:.2f} s, "
                f"requests {len(first)} -> {len(last_)}",
            )
    if load_end and (d / "metrics-timeline.txt").exists():
        n = sum(1 for _ in (d / "metrics-timeline.txt").open())
        check(
            f"{name}: diagnostics captured", None, f"{n} /metrics lines in the timeline"
        )


def phase_d(d: Path) -> None:
    att = rows(d / "attached")
    alloc: dict[str, list[tuple[float, float]]] = {}
    for x in att:
        if x["kind"] == "process" and x.get("alloc_allocated_bytes") is not None:
            alloc.setdefault(str(x["pid"]), []).append(
                (x["ts"], x["alloc_allocated_bytes"] / 2**30)
            )
    best = max(alloc.values(), key=len, default=[])
    slope, r2 = linfit(sorted(best))
    span = (max(t for t, _ in best) - min(t for t, _ in best)) if best else 0
    check(
        "D: leak detectable (allocator trend)",
        slope * 3600 >= 0.5 and r2 >= 0.8 and span >= 600,
        f"{slope * 3600:+.2f} GiB/h, R2 {r2:.2f}, over {span / 60:.1f} min "
        f"({len(best)} samples); finding needs >= 0.5 GiB/h, R2 >= 0.8, >= 10 min",
    )
    snaps = snapshots(d / "attached")
    if len(snaps) < 2:
        check(
            "D: snapshot diff names the leaking line",
            False,
            f"{len(snaps)} snapshot(s)",
        )
        return

    def sites(p: Path) -> dict[str, int]:
        doc = json.loads(gzip.decompress(p.read_bytes()))
        return {" | ".join(s["stack"]): s["bytes"] for s in doc.get("top_sites", [])}

    first, last = sites(snaps[0]), sites(snaps[-1])
    grown = sorted(
        ((last.get(k, 0) - first.get(k, 0), k) for k in set(first) | set(last)),
        reverse=True,
    )
    top_delta, top_stack = grown[0] if grown else (0, "")
    check(
        "D: snapshot diff names the leaking line",
        "cache_activations" in top_stack,
        f"top growth {top_delta / 2**30:+.2f} GiB at {top_stack[:160] or 'no sites'} "
        f"({len(snaps)} snapshots)",
    )


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    if src.is_file():
        dest = src.with_name(src.name.removesuffix(".tar.gz"))
        if not dest.exists():
            with tarfile.open(src) as tf:
                tf.extractall(dest, filter="data")
        src = dest
    out = src / "out" if (src / "out").exists() else src
    versions = (
        (out / "versions.txt").read_text() if (out / "versions.txt").exists() else ""
    )
    for name, fn in (("A", phase_a), ("B", phase_b), ("C", phase_c), ("D", phase_d)):
        if (out / name).exists():
            fn(out / name)
        else:
            check(f"{name}: phase", None, "not run")
    soaks = (
        sorted(p for p in (out / "S").glob("*") if p.is_dir())
        if (out / "S").exists()
        else []
    )
    for scenario in soaks:
        phase_s(scenario)
    if not soaks:
        check("S: phase", None, "not run")

    print(
        f"## RunPod validation (P1-OPS-09), {src.name}\n\n```\n{versions.strip()}\n```\n"
    )
    print("| Result | Check | Detail |\n|---|---|---|")
    for res, name, detail in RESULTS:
        print(f"| {res} | {name} | {detail.replace('|', '/')} |")
    sys.exit(1 if any(r[0] == "FAIL" for r in RESULTS) else 0)


if __name__ == "__main__":
    main()
