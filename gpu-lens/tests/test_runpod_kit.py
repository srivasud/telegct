"""RunPod validation kit (P1-OPS-09): result checker and load generator, without a GPU."""

import argparse
import gzip
import importlib.util
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from gpulens import store as st
from gpulens.capture import vllm
from gpulens.model import Location

KIT = Path(__file__).resolve().parents[1] / "deploy" / "runpod"
CFG = (
    'vllm:cache_config_info{block_size="16",cache_dtype="auto",engine="0",'
    'num_gpu_blocks="13544"} 1.0\n'
)
T0 = 1.8e9


@pytest.fixture
def checker():
    spec = importlib.util.spec_from_file_location(
        "check_results", KIT / "check_results.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.RESULTS.clear()
    return mod


def _put_rows(root: Path, rows: list[dict]) -> None:
    path = root / st.sample_key("pod", rows[0]["ts"], 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        fh.write("\n".join(json.dumps(r) for r in rows))


def _put_snapshots(root: Path, docs: list[dict]) -> None:
    for i, doc in enumerate(docs):
        path = root / st.snapshot_key("pod", 1, T0 + 30 * i, "periodic")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(json.dumps(doc).encode()))


MISTRAL = {
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "torch_dtype": "bfloat16",
}
POOL_GIB = 13544 * 16 * 131072 / 2**30  # 26.45 GiB


def _engine_rows(n: int, model_dir: Path) -> list[dict]:
    root = vllm.EngineRoot(root_pid=42, root_start=7, is_entrypoint=True)
    root.gpu_uuids = ["GPU-x"]
    return [
        vllm.engine_row(
            T0 + 10 * i,
            Location(host="pod"),
            "machine:42:7",
            vllm.parse_metrics(
                f'vllm:kv_cache_usage_perc{{engine="0"}} {0.1 * i}\n'
                f'vllm:num_requests_running{{engine="0"}} {i}\n' + CFG
            ),
            status="ok",
            metrics_url="http://127.0.0.1:8000/metrics",
            root=root,
            model="mistral",
            flags={"model": str(model_dir)},
        )
        for i in range(n)
    ]


def _results(tmp_path: Path, *, node_skips: bool = True, log_gib: float = 26.5) -> Path:
    out = tmp_path / "out"
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(MISTRAL))
    dev = {
        "kind": "device",
        "ts": T0,
        "gpu_name": "NVIDIA A40",
        "gpu_total_bytes": 48e9,
        "gpu_used_bytes": 46e9,
        "workload": "",
        "proc_name": "",
    }
    proc = {
        "kind": "process",
        "ts": T0,
        "workload": "vllm",
        "proc_name": "VLLM::EngineCor",
    }
    a = out / "A"
    _put_rows(a / "node", [dev, {**dev, "ts": T0 + 30}, proc, *_engine_rows(6, model)])
    (a / "metrics-load.txt").write_text(CFG)
    (a / "vllm.log").write_text(
        f"INFO gpu_worker.py: Available KV cache memory: {log_gib:.2f} GiB\n"
        "INFO kv_cache_utils.py: GPU KV cache size: 216,704 tokens\n"
    )
    b = out / "B"
    _put_rows(b / "node", [dev, proc] + ([] if node_skips else _engine_rows(1, model)))
    _put_rows(b / "attached", _engine_rows(2, model))
    (b / "markers.txt").write_text("123.vllm-owner\n")
    _put_snapshots(b / "attached", [{"vllm_metrics": [{"name": "vllm:x"}]}, {}])
    c = out / "C"
    _put_snapshots(c / "attached", [{}, {}, {}])
    for name in ("baseline.csv", "attached.csv"):
        rows = "".join(f"{T0 + i * 0.01:.3f},5.0\n" for i in range(500))
        (c / name).write_text("ts,step_ms\n" + rows)
    return out


def test_checker_passes_on_expected_results(checker, tmp_path, monkeypatch, capsys):
    out = _results(tmp_path)
    monkeypatch.setattr(sys, "argv", ["check_results.py", str(out)])

    with pytest.raises(SystemExit) as exit_:
        checker.main()

    report = capsys.readouterr().out
    assert exit_.value.code == 0, report
    assert "| PASS | A: kv_capacity_tokens (P1-AG-22) |" in report
    assert "-> 216704" in report  # 13544 blocks x 16 tokens
    assert "| PASS | A: kv_pool_bytes derived (P1-AG-09) |" in report
    assert "| PASS | A: pool bytes vs vLLM log (D-031 validation) |" in report
    assert "| PASS | B: node agent skips attached engine |" in report
    assert "1 with vllm_metrics" in report
    assert "| PASS | C: periodic snapshots (P1-AG-19) |" in report
    assert "FAIL" not in report


def test_checker_fails_when_node_agent_scrapes_an_attached_engine(
    checker, tmp_path, monkeypatch, capsys
):
    out = _results(tmp_path, node_skips=False)
    monkeypatch.setattr(sys, "argv", ["check_results.py", str(out)])

    with pytest.raises(SystemExit) as exit_:
        checker.main()

    assert exit_.value.code == 1
    assert "| FAIL | B: node agent skips attached engine |" in capsys.readouterr().out


def test_cache_config_labels_and_gaps(checker, tmp_path):
    metrics = tmp_path / "m.txt"
    metrics.write_text("# HELP x\nvllm:other 1\n" + CFG)

    assert checker.cache_config(metrics)["num_gpu_blocks"] == "13544"
    assert checker.cache_config(tmp_path / "missing.txt") is None
    assert checker.median_gap([30.0, 0.0, 10.0, 20.0]) == 10.0
    assert checker.median_gap([1.0]) is None


def test_loadgen_reports_requests_against_fake_openai_server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["messages"][0]["content"].startswith("Classify")
            data = json.dumps({"usage": {"completion_tokens": 5}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv: this kit script
            [
                sys.executable,
                str(KIT / "loadgen.py"),
                "--url",
                f"http://127.0.0.1:{server.server_port}",
                "--model",
                "m",
                "--seconds",
                "0.5",
                "--concurrency",
                "2",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
    finally:
        server.shutdown()

    summary = json.loads(out)
    assert summary["requests"] > 0
    assert summary["errors"] == 0
    assert summary["completion_tokens"] == 5 * summary["requests"]


def test_checker_fails_when_derived_pool_disagrees_with_vllm_log(
    checker, tmp_path, monkeypatch, capsys
):
    out = _results(tmp_path, log_gib=POOL_GIB * 1.2)  # derived is 17% low
    monkeypatch.setattr(sys, "argv", ["check_results.py", str(out)])

    with pytest.raises(SystemExit) as exit_:
        checker.main()

    report = capsys.readouterr().out
    assert exit_.value.code == 1
    assert "| FAIL | A: pool bytes vs vLLM log (D-031 validation) |" in report
    assert "(-16.7%)" in report


def test_vllm_log_kv_parsing(checker, tmp_path):
    log = tmp_path / "vllm.log"
    log.write_text(
        "Available KV cache memory: 1.00 GiB\n"
        "Available KV cache memory: 26.47 GiB\n"  # last one wins (after profiling)
        "GPU KV cache size: 216,704 tokens\n"
    )
    assert checker.vllm_log_kv(log) == (26.47, 216704)
    assert checker.vllm_log_kv(tmp_path / "missing.log") == (None, None)


# ---------------------------------------------------------------- soak scenarios (loadgen)
@pytest.fixture
def loadgen():
    spec = importlib.util.spec_from_file_location("loadgen", KIT / "loadgen.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_builtin_and_file_scenarios(loadgen, tmp_path):
    assert loadgen.load_scenario("steady")["seconds"] == 600
    assert loadgen.load_scenario("aborts")["abort_frac"] == 0.3
    example = loadgen.load_scenario(str(KIT / "scenarios" / "example.json"))
    assert example["name"] == "example" and example["burst"] == {
        "on_s": 90,
        "off_s": 30,
    }

    bad = tmp_path / "typo.json"
    bad.write_text('{"concurrency": 2, "max_token": [8]}')
    with pytest.raises(SystemExit, match="max_token"):
        loadgen.load_scenario(str(bad))


def test_burst_idle_window(loadgen, monkeypatch):
    spec = {"burst": {"on_s": 10, "off_s": 5}}
    monkeypatch.setattr(loadgen.time, "time", lambda: 112.0)  # 12 s into a 15 s period
    assert loadgen.in_burst_off(spec, 100.0) == pytest.approx(3.0)
    monkeypatch.setattr(loadgen.time, "time", lambda: 104.0)
    assert loadgen.in_burst_off(spec, 100.0) == 0.0
    assert loadgen.in_burst_off({"burst": None}, 100.0) == 0.0


def test_aborted_requests_and_requests_csv(loadgen, tmp_path):
    class Slow(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            time.sleep(0.3)  # longer than abort_after_s
            data = b'{"usage": {"prompt_tokens": 7, "completion_tokens": 3}}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    spec = loadgen.load_scenario("steady")
    spec.update(seconds=1.0, concurrency=2, abort_frac=0.5, abort_after_s=0.1)
    out_csv = tmp_path / "requests.csv"
    args = argparse.Namespace(
        url=f"http://127.0.0.1:{server.server_port}",
        model="m",
        requests_csv=str(out_csv),
    )
    try:
        summary = loadgen.run(spec, args)
    finally:
        server.shutdown()

    assert summary["scenario"] == "steady"
    assert summary["aborted"] > 0 and summary["errors"] == 0
    assert summary["requests"] == summary["aborted"] + len(
        [r for r in out_csv.read_text().splitlines()[1:] if ",ok," in r]
    )
    assert out_csv.read_text().startswith("start,latency_s,outcome")


# ---------------------------------------------------------------- checker: soak (S), leak (D)
def _soak_dir(tmp_path: Path, *, gpu_growth_mib: int = 0, kv_end: float = 0.0) -> Path:
    d = tmp_path / "out" / "S" / "steady"
    model = tmp_path / "model-s"
    model.mkdir(parents=True, exist_ok=True)
    (model / "config.json").write_text(json.dumps(MISTRAL))
    d.mkdir(parents=True)
    (d / "loadgen.json").write_text(
        json.dumps({"requests": 100, "errors": 0, "aborted": 0, "end": T0 + 600})
    )
    gpu = ["ts,pid,process_name,used_mib"]
    rss = ["ts,pid,rss_kib,args"]
    for i in range(61):
        ts = int(T0) + 10 * i
        gpu.append(f"{ts},410,VLLM::EngineCore,{45000 + gpu_growth_mib * i // 60}")
        rss.append(f"{ts},400,2048000,python3 /usr/local/bin/vllm serve")
    (d / "gpu-procs.csv").write_text("\n".join(gpu) + "\n")
    (d / "host-rss.csv").write_text("\n".join(rss) + "\n")
    rows = _engine_rows(6, model)
    for i, r in enumerate(rows):
        r["kv_usage_frac"] = 0.5 if i < 5 else kv_end
        r["kv_running_requests"] = 3 if i < 5 else 0
    _put_rows(d / "node", rows)
    (d / "requests.csv").write_text(
        "start,latency_s,outcome,prompt_tokens,completion_tokens\n"
        + "".join(f"{T0 + i * 6:.3f},1.0,ok,50,20\n" for i in range(100))
    )
    (d / "metrics-timeline.txt").write_text("1 vllm:x 1\n")
    return tmp_path / "out"


def _report(checker, out, monkeypatch, capsys) -> tuple[int, str]:
    monkeypatch.setattr(sys, "argv", ["check_results.py", str(out)])
    with pytest.raises(SystemExit) as exit_:
        checker.main()
    return exit_.value.code, capsys.readouterr().out


def test_soak_passes_when_memory_is_flat_and_kv_drains(
    checker, tmp_path, monkeypatch, capsys
):
    code, report = _report(checker, _soak_dir(tmp_path), monkeypatch, capsys)

    assert code == 0, report
    assert "| PASS | S[steady]: GPU memory pid 410 VLLM::EngineCore |" in report
    assert "| PASS | S[steady]: host RSS pid 400" in report
    assert "| PASS | S[steady]: KV released after drain |" in report
    assert "latency drift" in report


def test_soak_flags_gpu_growth_and_kv_not_released(
    checker, tmp_path, monkeypatch, capsys
):
    out = _soak_dir(tmp_path, gpu_growth_mib=900, kv_end=0.3)
    code, report = _report(checker, out, monkeypatch, capsys)

    assert code == 1
    assert (
        "| FAIL | S[steady]: GPU memory pid 410 VLLM::EngineCore | 45000 -> 45900"
        in report
    )
    assert "| FAIL | S[steady]: KV released after drain |" in report


def test_leak_phase_names_the_leaking_line(checker, tmp_path, monkeypatch, capsys):
    d = tmp_path / "out" / "D"
    rows = [
        {
            "kind": "process",
            "ts": T0 + 30 * i,
            "pid": 7,
            "alloc_allocated_bytes": i * 2**28,
        }
        for i in range(25)  # 12 min, +0.25 GiB per 30 s
    ]
    _put_rows(d / "attached", rows)
    leak = ["leaky_train.py:14 cache_activations", "leaky_train.py:19 train_step"]
    model = ["torch/nn/modules/linear.py:116 forward"]
    _put_snapshots(
        d / "attached",
        [
            {
                "top_sites": [
                    {"stack": leak, "bytes": 2**28},
                    {"stack": model, "bytes": 2**27},
                ]
            },
            {
                "top_sites": [
                    {"stack": leak, "bytes": 6 * 2**30},
                    {"stack": model, "bytes": 2**27},
                ]
            },
        ],
    )
    _code, report = _report(checker, tmp_path / "out", monkeypatch, capsys)

    assert "| PASS | D: leak detectable (allocator trend) | +30.00 GiB/h" in report
    assert "| PASS | D: snapshot diff names the leaking line |" in report
    assert "cache_activations" in report


def test_request_errors_record_their_cause(loadgen, tmp_path):
    class TooLong(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(400)  # e.g. vLLM: prompt longer than max_model_len
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), TooLong)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    spec = loadgen.load_scenario("long_context")
    spec.update(seconds=0.3, concurrency=1)
    out_csv = tmp_path / "requests.csv"
    args = argparse.Namespace(
        url=f"http://127.0.0.1:{server.server_port}",
        model="m",
        requests_csv=str(out_csv),
    )
    try:
        summary = loadgen.run(spec, args)
    finally:
        server.shutdown()

    assert summary["errors"] == summary["requests"] > 0
    lines = out_csv.read_text().splitlines()
    assert lines[0].endswith(",detail")
    assert all(line.endswith(",error,,,http_400") for line in lines[1:])
