"""Node-agent vLLM engine discovery and scrape status (D-025, P1-AG-20/21).

The process tree is a fake ``/proc`` under ``tmp_path`` (``procinfo.PROC_ROOT``), shaped
like the RunPod run: ``vllm serve`` API server -> ``VLLM::EngineCore`` -> TP workers.
``/metrics`` is served by a real local HTTP server so every scrape status is exercised
through urllib, not a stub.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gpulens import agent as agent_mod
from gpulens import cli
from gpulens import store as st
from gpulens.agent import Agent
from gpulens.backends.fake import GB, FakeBackend
from gpulens.capture import procinfo, vllm
from gpulens.hotdb.base import SAMPLE_COLUMNS
from gpulens.model import ProcessMem
from gpulens.topology import LocationResolver

METRICS = """\
# HELP vllm:kv_cache_usage_perc KV cache usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="mistral-7b"} 0.4
vllm:num_requests_running{engine="0",model_name="mistral-7b"} 2
vllm:num_requests_waiting{engine="0",model_name="mistral-7b"} 1
vllm:num_preemptions_total{engine="0",model_name="mistral-7b"} 7
"""

API_PID, ENGINE_PID, TP0_PID, TP1_PID, WRAPPER_PID = 400, 410, 420, 421, 300
API_START = 123456


# ---------------------------------------------------------------- fake /proc
def _make_proc(root, pid, ppid, argv, comm, start=1000):
    d = root / str(pid)
    d.mkdir()
    (d / "cmdline").write_bytes(b"".join(a.encode() + b"\0" for a in argv))
    (d / "comm").write_text(comm + "\n")
    # proc(5): fields after "(comm)" start at field 3; starttime is field 22.
    rest = ["S", str(ppid)] + ["0"] * 17 + [str(start)] + ["0"] * 5
    (d / "stat").write_text(f"{pid} ({comm}) " + " ".join(rest) + "\n")


class FakeProc:
    def __init__(self, root):
        self.root = root

    def add(self, pid, ppid, argv, comm=None, start=1000):
        _make_proc(
            self.root, pid, ppid, argv, comm or os.path.basename(argv[0])[:15], start
        )

    def add_engine(
        self, port, api_pid=API_PID, engine_pid=ENGINE_PID, workers=(), start=API_START
    ):
        """`vllm serve` API server -> VLLM::EngineCore (-> VLLM::Worker_TPn)."""
        self.add(
            api_pid,
            WRAPPER_PID,
            [
                "/usr/bin/python3",
                "/usr/local/bin/vllm",
                "serve",
                "mistralai/Mistral-7B-Instruct-v0.3",
                "--port",
                str(port),
                "--gpu-memory-utilization",
                "0.9",
                "-tp",
                str(max(1, len(workers))),
                "--served-model-name",
                "mistral-7b",
            ],
            comm="vllm",
            start=start,
        )
        self.add(
            engine_pid,
            api_pid,
            ["VLLM::EngineCore"],
            comm="VLLM::EngineCor",
            start=start + 5,
        )
        for i, pid in enumerate(workers):
            self.add(
                pid,
                engine_pid,
                [f"VLLM::Worker_TP{i}"],
                comm=f"VLLM::Worker_TP{i}"[:15],
            )


@pytest.fixture
def proc(tmp_path, monkeypatch):
    root = tmp_path / "proc"
    root.mkdir()
    monkeypatch.setattr(procinfo, "PROC_ROOT", str(root))
    monkeypatch.setattr(procinfo, "_machine_id", "machine-1")
    monkeypatch.setattr(agent_mod, "MARKER_DIR", str(tmp_path / "run"))
    fake = FakeProc(root)
    # A wrapper whose own --port must never be picked over the engine root's.
    fake.add(WRAPPER_PID, 1, ["/bin/bash", "/start.sh", "--port", "9999"], comm="bash")
    return fake


# ---------------------------------------------------------------- fake /metrics
class MetricsServer:
    def __init__(self):
        self.code, self.body, self.delay = 200, METRICS, 0.0
        self.hits = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.hits += 1
                if outer.delay:
                    time.sleep(outer.delay)
                payload = (
                    outer.body.encode() if isinstance(outer.body, str) else outer.body
                )
                self.send_response(outer.code if self.path == "/metrics" else 404)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, args=(0.05,), daemon=True
        )
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    s = MetricsServer()
    yield s
    s.close()


def _closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _node_agent(tmp_path, procs, n_gpus=2, **kw):
    return Agent(
        backend=FakeBackend(n_gpus=n_gpus, procs=procs),
        sink=st.LocalStore(str(tmp_path / "archive")),
        resolver=LocationResolver(hostname="gpu-host"),
        mode="node",
        vllm_discovery=True,
        **kw,
    )


ENGINE_ON_GPU0 = [ProcessMem(ENGINE_PID, 0, 45 * GB, "VLLM::EngineCor")]


# ---------------------------------------------------------------- procinfo
def test_engine_root_maps_enginecore_child_to_api_server(proc):
    proc.add_engine(8001)

    assert procinfo.classify(ENGINE_PID) == "vllm"
    assert procinfo.engine_root(ENGINE_PID) == (API_PID, True)
    assert procinfo.start_ticks(API_PID) == API_START
    assert procinfo.engine_chain(ENGINE_PID, API_PID) == [ENGINE_PID, API_PID]


def test_root_flags_include_short_parallel_flags_and_positional_model(proc):
    proc.add_engine(8001, workers=(TP0_PID, TP1_PID))

    flags = procinfo.vllm_flags(API_PID, depth=1)

    assert flags["port"] == "8001"
    # from a worker, the ancestry walk reaches the root's flags
    assert procinfo.vllm_flags(TP0_PID)["tensor-parallel-size"] == "2"
    assert flags["gpu-memory-utilization"] == "0.9"
    assert flags["tensor-parallel-size"] == "2"
    assert flags["served-model-name"] == "mistral-7b"
    assert flags["model"] == "mistralai/Mistral-7B-Instruct-v0.3"


def test_start_ticks_handles_comm_with_spaces_and_parens(proc):
    proc.add(777, 1, ["odd"], comm="a) b (c", start=4242)

    assert procinfo.start_ticks(777) == 4242
    assert procinfo.ppid(777) == 1


def test_entrypoint_detection():
    assert procinfo.is_vllm_entrypoint(["vllm", "serve", "m"])
    assert procinfo.is_vllm_entrypoint(
        ["python", "-m", "vllm.entrypoints.openai.api_server"]
    )
    assert procinfo.is_vllm_entrypoint(["python3", "-m", "dynamo.vllm"])
    assert not procinfo.is_vllm_entrypoint(["VLLM::EngineCore"])
    assert not procinfo.is_vllm_entrypoint(["sh", "-c", "vllm serve m"])


def test_discover_groups_tp_workers_under_one_root(proc):
    proc.add_engine(8001, workers=(TP0_PID, TP1_PID))

    engines = vllm.discover_engines([(TP1_PID, "fake-gpu-1"), (TP0_PID, "fake-gpu-0")])

    assert len(engines) == 1
    e = engines[0]
    assert (e.root_pid, e.root_start, e.is_entrypoint) == (API_PID, API_START, True)
    assert e.pids == [TP0_PID, TP1_PID]
    assert e.gpu_uuids == ["fake-gpu-0", "fake-gpu-1"]
    assert e.chain == {TP0_PID, TP1_PID, ENGINE_PID, API_PID}
    assert e.engine_id("machine-1") == f"machine-1:{API_PID}:{API_START}"


# ---------------------------------------------------------------- node agent
def test_node_agent_scrapes_root_port_and_writes_engine_row(
    proc, server, tmp_path, monkeypatch
):
    proc.add_engine(server.port)
    proc.add(999, 1, ["python", "train.py"], comm="python")

    def agent_cmdline_must_not_be_used(*_a, **_k):
        raise AssertionError("node mode must not derive the URL from the agent process")

    monkeypatch.setattr(vllm, "metrics_url", agent_cmdline_must_not_be_used)
    agent = _node_agent(
        tmp_path, [*ENGINE_ON_GPU0, ProcessMem(999, 1, 10 * GB, "python")]
    )

    rows = agent.sample_engines_once()

    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "engine" and row["host"] == "gpu-host"
    assert row["vllm_scrape_status"] == "ok"
    assert row["vllm_metrics_url"] == f"http://127.0.0.1:{server.port}/metrics"
    assert row["engine_id"] == f"machine-1:{API_PID}:{API_START}"
    assert row["engine_root_pid"] == API_PID
    assert row["engine_root_start"] == API_START
    assert json.loads(row["engine_gpu_uuids"]) == ["fake-gpu-0"]
    assert row["model_name"] == "mistral-7b"
    assert row["gpu_mem_util_setting"] == 0.9
    assert row["kv_usage_frac"] == 0.4
    assert row["kv_running_requests"] == 2
    assert len(json.loads(row["vllm_metrics_json"])) == 4
    assert {name for name, _ in SAMPLE_COLUMNS} >= set(row) - {"v"}

    stored = st.decode_rows(agent.sink.get(agent.flush()))
    assert [r["kind"] for r in stored] == ["engine"]


def test_each_root_is_scraped_once_per_tick(proc, server, tmp_path):
    proc.add_engine(server.port, workers=(TP0_PID, TP1_PID))
    agent = _node_agent(
        tmp_path,
        [
            ProcessMem(TP0_PID, 0, 40 * GB, "VLLM::Worker_TP"),
            ProcessMem(TP1_PID, 1, 40 * GB, "VLLM::Worker_TP"),
        ],
    )

    rows = agent.sample_engines_once()

    assert server.hits == 1
    assert len(rows) == 1
    assert json.loads(rows[0]["engine_gpu_uuids"]) == ["fake-gpu-0", "fake-gpu-1"]


def test_two_engines_get_two_rows_with_distinct_ids(proc, tmp_path):
    a, b = MetricsServer(), MetricsServer()
    try:
        proc.add_engine(a.port, api_pid=400, engine_pid=410, start=1000)
        proc.add_engine(b.port, api_pid=500, engine_pid=510, start=2000)
        agent = _node_agent(
            tmp_path,
            [
                ProcessMem(410, 0, 40 * GB, "VLLM::EngineCor"),
                ProcessMem(510, 1, 40 * GB, "VLLM::EngineCor"),
            ],
        )

        rows = agent.sample_engines_once()
    finally:
        a.close()
        b.close()

    assert (a.hits, b.hits) == (1, 1)
    assert [r["engine_id"] for r in rows] == [
        "machine-1:400:1000",
        "machine-1:500:2000",
    ]
    assert all(r["vllm_scrape_status"] == "ok" for r in rows)


def test_restarted_engine_gets_a_new_identity(proc, server, tmp_path):
    proc.add_engine(server.port, start=1000)
    agent = _node_agent(tmp_path, ENGINE_ON_GPU0)
    first = agent.sample_engines_once()[0]["engine_id"]
    stat = proc.root / str(API_PID) / "stat"
    stat.write_text(stat.read_text().replace(" 1000 ", " 3000 "))

    second = agent.sample_engines_once()[0]["engine_id"]

    assert first != second and second.endswith(":3000")


@pytest.mark.parametrize(
    ("code", "body", "status"),
    [
        (500, "boom", "http_500"),
        (404, "not found", "http_404"),
        (200, "process_cpu_seconds_total 12.5\n", "no_vllm_metrics"),
        (200, "<html>this is not prometheus</html>\n", "parse_error"),
        (200, b"\xff\xfe\x00bad", "parse_error"),
    ],
)
def test_failed_scrape_still_writes_a_status_row(
    proc, server, tmp_path, code, body, status
):
    server.code, server.body = code, body
    proc.add_engine(server.port)
    agent = _node_agent(tmp_path, ENGINE_ON_GPU0)

    rows = agent.sample_engines_once()

    assert len(rows) == 1
    row = rows[0]
    assert row["vllm_scrape_status"] == status
    assert row["engine_root_pid"] == API_PID
    assert row["kv_usage_frac"] is None
    assert row["kv_running_requests"] is None


def test_scrape_timeout_status(proc, server, tmp_path):
    server.delay = 0.5
    proc.add_engine(server.port)
    agent = _node_agent(tmp_path, ENGINE_ON_GPU0, vllm_timeout=0.1)

    (row,) = agent.sample_engines_once()

    assert row["vllm_scrape_status"] == "timeout"
    assert row["vllm_metrics_json"] is None


def test_connection_refused_status(proc, tmp_path):
    proc.add_engine(_closed_port())
    agent = _node_agent(tmp_path, ENGINE_ON_GPU0)

    (row,) = agent.sample_engines_once()

    assert row["vllm_scrape_status"] == "refused"
    assert row["kv_usage_frac"] is None


def test_no_entrypoint_and_no_port_is_no_endpoint_not_a_default_url(
    proc, server, tmp_path
):
    proc.add(600, WRAPPER_PID, ["python3", "launcher.py"], comm="python3")
    proc.add(610, 600, ["VLLM::EngineCore"], comm="VLLM::EngineCor")
    agent = _node_agent(tmp_path, [ProcessMem(610, 0, 40 * GB, "VLLM::EngineCor")])

    (row,) = agent.sample_engines_once()

    assert row["vllm_scrape_status"] == "no_endpoint"
    assert row["vllm_metrics_url"] is None
    assert row["engine_root_pid"] == 610
    assert server.hits == 0


def test_entrypoint_without_port_uses_vllm_default_and_records_it(
    proc, tmp_path, monkeypatch
):
    proc.add(API_PID, WRAPPER_PID, ["vllm", "serve", "m"], comm="vllm")
    proc.add(ENGINE_PID, API_PID, ["VLLM::EngineCore"], comm="VLLM::EngineCor")
    seen = []
    monkeypatch.setattr(
        vllm,
        "scrape_status",
        lambda url, timeout: seen.append(url) or vllm.ScrapeResult("refused"),
    )
    agent = _node_agent(tmp_path, ENGINE_ON_GPU0)

    (row,) = agent.sample_engines_once()

    assert seen == ["http://127.0.0.1:8000/metrics"]
    assert row["vllm_metrics_url"] == "http://127.0.0.1:8000/metrics"
    assert row["model_name"] == "m"


def test_metrics_url_override_scrapes_single_engine(proc, server, tmp_path):
    proc.add_engine(_closed_port())  # the root's own port is not used
    url = f"http://127.0.0.1:{server.port}/metrics"
    agent = _node_agent(tmp_path, ENGINE_ON_GPU0, vllm_metrics_url=url)

    (row,) = agent.sample_engines_once()

    assert row["vllm_scrape_status"] == "ok"
    assert row["vllm_metrics_url"] == url
    assert row["engine_root_pid"] == API_PID


def test_metrics_url_override_without_discovered_engine(proc, server, tmp_path):
    url = f"http://127.0.0.1:{server.port}/metrics"
    agent = _node_agent(tmp_path, [], vllm_metrics_url=url, vllm_engine_id="engine-a")

    (row,) = agent.sample_engines_once()

    assert row["engine_id"] == "engine-a"
    assert row["engine_root_pid"] is None
    assert row["vllm_scrape_status"] == "ok"


def test_no_vllm_processes_means_no_engine_rows(proc, server, tmp_path):
    proc.add(999, 1, ["python", "train.py"], comm="python")
    agent = _node_agent(tmp_path, [ProcessMem(999, 0, 10 * GB, "python")])

    assert agent.sample_engines_once() == []
    assert server.hits == 0


def test_attached_owner_and_node_agent_emit_one_engine_row(proc, server, tmp_path):
    """Duplicate-owner protection: an attached owner marks its pid; the node agent
    skips any engine whose root chain contains a marked pid."""
    me = os.getpid()
    proc.add_engine(server.port, engine_pid=me)
    url = f"http://127.0.0.1:{server.port}/metrics"
    owner = Agent(
        backend=FakeBackend(procs=[ProcessMem(me, 0, 40 * GB, "VLLM::EngineCor")]),
        sink=st.LocalStore(str(tmp_path / "owner")),
        mode="process",
        record_history=False,
        snapshot_interval=None,
        vllm_metrics_owner=True,
        vllm_metrics_url=url,
        vllm_interval=3600,
    ).start()
    try:
        assert os.path.exists(agent_mod.owner_marker(me))
        node = _node_agent(tmp_path, [ProcessMem(me, 0, 40 * GB, "VLLM::EngineCor")])
        assert node.sample_engines_once() == []
        assert owner.sample_vllm_once()["vllm_scrape_status"] == "ok"
    finally:
        owner.stop()
    assert not os.path.exists(agent_mod.owner_marker(me))
    assert len(node.sample_engines_once()) == 1  # owner gone -> node agent takes over


def test_process_owner_failed_scrape_writes_status_row(tmp_path):
    agent = Agent(
        backend=FakeBackend(),
        sink=st.LocalStore(str(tmp_path / "archive")),
        mode="process",
        record_history=False,
        vllm_metrics_owner=True,
        vllm_metrics_url=f"http://127.0.0.1:{_closed_port()}/metrics",
    )

    row = agent.sample_vllm_once()

    assert row is not None
    assert row["vllm_scrape_status"] == "refused"
    assert row["kv_usage_frac"] is None


def test_node_discovery_thread_scrapes_at_vllm_interval(proc, server, tmp_path):
    proc.add_engine(server.port)
    agent = _node_agent(
        tmp_path, ENGINE_ON_GPU0, interval=300, vllm_interval=0.02, flush_every=60
    )

    agent.start()
    deadline = time.time() + 2
    while server.hits < 3 and time.time() < deadline:
        time.sleep(0.01)
    agent.stop()

    assert server.hits >= 3
    assert agent.interval == 300


def test_invalid_vllm_mode_combinations(tmp_path):
    sink = st.LocalStore(str(tmp_path / "archive"))
    with pytest.raises(ValueError, match="process-mode setting"):
        Agent(backend=FakeBackend(), sink=sink, mode="node", vllm_metrics_owner=True)
    with pytest.raises(ValueError, match="only supported in node mode"):
        Agent(backend=FakeBackend(), sink=sink, mode="process", vllm_discovery=True)
    with pytest.raises(ValueError, match="device_only"):
        Agent(
            backend=FakeBackend(),
            sink=sink,
            mode="node",
            device_only=True,
            vllm_discovery=True,
        )


def test_failed_and_ok_engine_rows_are_stored_in_hot_db(proc, server, tmp_path, hot):
    proc.add_engine(server.port)
    agent = _node_agent(tmp_path, ENGINE_ON_GPU0)
    ok = agent.sample_engines_once()[0]
    server.code = 503
    failed = agent.sample_engines_once()[0]

    hot.insert_samples([ok, failed])
    stored = hot._q(
        "SELECT vllm_scrape_status, engine_root_pid, model_name, engine_gpu_uuids "
        "FROM samples WHERE kind = 'engine' ORDER BY ts",
        {},
    )

    assert [r["vllm_scrape_status"] for r in stored] == ["ok", "http_503"]
    assert {r["engine_root_pid"] for r in stored} == {API_PID}
    assert stored[0]["model_name"] == "mistral-7b"
    assert json.loads(stored[0]["engine_gpu_uuids"]) == ["fake-gpu-0"]
    usage = hot.vllm_usage(ok["ts"] - 1, failed["ts"] + 1)
    assert len(usage) == 1 and usage[0]["kv_peak"] == 0.4


# ---------------------------------------------------------------- CLI / env
def _parse(*args):
    return cli.build_parser().parse_args(["agent", *args])


def test_cli_node_mode_discovers_vllm_by_default():
    kw = cli.agent_kwargs(_parse(), environ={})

    assert kw["vllm_discovery"] is True
    assert kw["vllm_interval"] == 10.0
    assert kw["vllm_metrics_url"] is None
    assert "vllm_metrics_owner" not in kw


def test_cli_flags():
    kw = cli.agent_kwargs(
        _parse(
            "--no-vllm",
            "--vllm-interval",
            "3",
            "--vllm-metrics-url",
            "http://h:9/metrics",
        ),
        environ={},
    )
    assert kw["vllm_discovery"] is False
    assert kw["vllm_interval"] == 3.0
    assert kw["vllm_metrics_url"] == "http://h:9/metrics"

    assert (
        cli.agent_kwargs(_parse("--device-only"), environ={})["vllm_discovery"] is False
    )
    assert (
        cli.agent_kwargs(_parse("--mode", "process", "--vllm"), environ={})[
            "vllm_metrics_owner"
        ]
        is True
    )


def test_cli_reads_gpulens_vllm_environment():
    env = {
        "GPULENS_VLLM_INTERVAL": "5",
        "GPULENS_VLLM_METRICS_URL": "http://127.0.0.1:8123/metrics",
        "GPULENS_VLLM_ENGINE_ID": "engine-a",
    }
    kw = cli.agent_kwargs(_parse(), environ=env)
    assert (kw["vllm_interval"], kw["vllm_metrics_url"], kw["vllm_engine_id"]) == (
        5.0,
        "http://127.0.0.1:8123/metrics",
        "engine-a",
    )

    assert (
        cli.agent_kwargs(_parse("--vllm-interval", "2"), environ=env)["vllm_interval"]
        == 2.0
    )
    off = {"GPULENS_VLLM_METRICS_OWNER": "false"}
    assert cli.agent_kwargs(_parse(), environ=off)["vllm_discovery"] is False
    assert cli.agent_kwargs(_parse("--vllm"), environ=off)["vllm_discovery"] is True
    with pytest.raises(ValueError, match="positive seconds"):
        cli.agent_kwargs(_parse(), environ={"GPULENS_VLLM_INTERVAL": "-1"})
    with pytest.raises(ValueError, match="boolean"):
        cli.agent_kwargs(_parse(), environ={"GPULENS_VLLM_METRICS_OWNER": "maybe"})


def test_endpoint_url_from_flags():
    assert vllm.endpoint_url({"port": "8001"}) == "http://127.0.0.1:8001/metrics"
    assert (
        vllm.endpoint_url({"host": "0.0.0.0", "port": "8001"})
        == "http://127.0.0.1:8001/metrics"
    )
    assert (
        vllm.endpoint_url({"host": "10.0.0.5", "port": "8001"})
        == "http://10.0.0.5:8001/metrics"
    )
    assert (
        vllm.endpoint_url({"host": "fd00::1", "port": "8001"})
        == "http://[fd00::1]:8001/metrics"
    )


def test_node_engine_row_carries_kv_bytes_from_hub_cache(proc, server, tmp_path):
    """P1-AG-09: root `vllm serve <repo> -tp 2`, config.json in the local HF cache."""
    snap = (
        tmp_path
        / "hf-home/hub/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/abc"
    )
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "torch_dtype": "bfloat16",
            }
        )
    )
    server.body = METRICS + (
        'vllm:cache_config_info{block_size="16",cache_dtype="auto",engine="0",'
        'num_gpu_blocks="1000"} 1.0\n'
    )
    proc.add_engine(server.port, workers=(TP0_PID, TP1_PID))
    agent = _node_agent(
        tmp_path,
        [
            ProcessMem(TP0_PID, 0, 40 * GB, "VLLM::Worker_TP0"),
            ProcessMem(TP1_PID, 1, 40 * GB, "VLLM::Worker_TP1"),
        ],
    )

    (row,) = agent.sample_engines_once()

    per_token = 2 * 32 * 128 * 2 * 8  # TP=2 still stores 8 KV heads in total
    assert row["kv_bytes_source"] == "config"
    assert row["kv_bytes_per_token"] == per_token
    assert row["kv_pool_bytes"] == 16_000 * per_token
    assert row["kv_used_bytes"] == int(0.4 * 16_000 * per_token)
