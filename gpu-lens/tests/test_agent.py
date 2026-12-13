import multiprocessing
import os

import gpulens
from gpulens import store as st
from gpulens.agent import Agent, _is_oom
from gpulens.backends.fake import GB, FakeBackend
from gpulens.capture import procinfo, torch_alloc, vllm
from gpulens.model import ProcessMem
from gpulens.topology import LocationResolver


def _sample_process_worker(store_path, result_queue):
    agent = gpulens.attach(
        backend=FakeBackend(n_gpus=1),
        sink=st.LocalStore(store_path),
        record_history=False,
    )
    same_agent = gpulens.attach()
    samples = agent.sample_once()
    agent.flush()
    result_queue.put(
        (
            os.getpid(),
            [sample.kind for sample in samples],
            agent is same_agent,
            agent.interval,
        )
    )
    gpulens.detach()


def test_node_mode_samples_and_flush(tmp_store):
    be = FakeBackend(
        n_gpus=2,
        procs=[ProcessMem(111, 0, 20 * GB, "a"), ProcessMem(222, 1, 30 * GB, "b")],
    )
    ag = Agent(
        backend=be,
        sink=tmp_store,
        mode="node",
        resolver=LocationResolver(hostname="h1"),
    )
    samples = ag.sample_once()
    assert [s.kind for s in samples].count("device") == 2
    assert {s.pid for s in samples if s.kind == "process"} == {111, 222}
    key = ag.flush()
    rows = st.decode_rows(tmp_store.get(key))
    assert len(rows) == 4 and rows[0]["host"] == "h1"
    assert ag.flush() is None  # nothing buffered


def test_default_sampling_interval_is_five_minutes(tmp_store):
    ag = Agent(backend=FakeBackend(), sink=tmp_store, mode="node")
    assert ag.interval == 300


def test_process_mode_only_own_pid(tmp_store):
    be = FakeBackend(
        procs=[ProcessMem(os.getpid(), 0, 5 * GB), ProcessMem(999999, 0, 5 * GB)]
    )
    ag = Agent(backend=be, sink=tmp_store, mode="process", record_history=False)
    pids = {s.pid for s in ag.sample_once() if s.kind == "process"}
    assert pids == {os.getpid()}


def test_process_mode_emits_only_own_process_rows(tmp_store):
    agent = Agent(
        backend=FakeBackend(n_gpus=2),
        sink=tmp_store,
        mode="process",
        record_history=False,
    )

    samples = agent.sample_once()

    assert samples
    assert {sample.kind for sample in samples} == {"process"}
    assert {sample.pid for sample in samples} == {os.getpid()}


def test_node_device_only_emits_one_device_row_per_gpu(tmp_store):
    backend = FakeBackend(n_gpus=2, procs=[ProcessMem(123, 0, 100, "worker")])
    agent = Agent(backend=backend, sink=tmp_store, mode="node", device_only=True)

    samples = agent.sample_once()

    assert [sample.kind for sample in samples] == ["device", "device"]


def test_device_only_requires_node_mode(tmp_store):
    import pytest

    with pytest.raises(ValueError, match="only supported in node mode"):
        Agent(backend=FakeBackend(), sink=tmp_store, mode="process", device_only=True)


def test_agent_interval_must_be_finite_and_positive(tmp_store):
    import pytest

    for interval in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="interval must be greater than zero"):
            Agent(backend=FakeBackend(), sink=tmp_store, interval=interval)


def test_snapshot_interval_must_be_finite_and_positive(tmp_store):
    import pytest

    for interval in (0, -1, float("inf"), float("nan")):
        with pytest.raises(
            ValueError, match="snapshot_interval must be greater than zero"
        ):
            Agent(
                backend=FakeBackend(),
                sink=tmp_store,
                snapshot_interval=interval,
            )


def test_attach_uses_snapshot_interval_environment_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("GPULENS_SNAPSHOT_INTERVAL", "45")
    gpulens.detach()

    agent = gpulens.attach(
        backend=FakeBackend(),
        sink=st.LocalStore(str(tmp_path / "archive")),
        record_history=False,
    )

    assert agent.snapshot_interval == 45
    gpulens.detach()


def test_attach_uses_vllm_owner_environment_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("GPULENS_VLLM_METRICS_OWNER", "true")
    monkeypatch.setenv("GPULENS_VLLM_METRICS_URL", "http://127.0.0.1:8123/metrics")
    monkeypatch.setenv("GPULENS_VLLM_ENGINE_ID", "test-engine")
    gpulens.detach()

    agent = gpulens.attach(
        backend=FakeBackend(),
        sink=st.LocalStore(str(tmp_path / "archive")),
        record_history=False,
    )

    assert agent.vllm_metrics_owner
    assert agent.vllm_metrics_url == "http://127.0.0.1:8123/metrics"
    assert agent.vllm_engine_id == "test-engine"
    gpulens.detach()


def test_attach_rejects_invalid_vllm_owner_environment_value(monkeypatch):
    import pytest

    monkeypatch.setenv("GPULENS_VLLM_METRICS_OWNER", "sometimes")
    gpulens.detach()

    with pytest.raises(ValueError, match="must be a boolean value"):
        gpulens.attach(backend=FakeBackend(), record_history=False)


def test_periodic_snapshot_thread_runs(tmp_path, monkeypatch):
    import threading

    captured = threading.Event()
    monkeypatch.setattr(
        Agent,
        "_capture_snapshot",
        lambda self, reason, pid: captured.set() or "snapshot",
    )
    agent = Agent(
        backend=FakeBackend(),
        sink=st.LocalStore(str(tmp_path / "archive")),
        record_history=False,
        snapshot_interval=0.02,
    )

    agent.start()
    assert captured.wait(timeout=1)
    agent.stop()


def test_snapshot_can_disable_periodic_capture(tmp_store):
    agent = Agent(
        backend=FakeBackend(),
        sink=tmp_store,
        snapshot_interval=None,
    )

    assert agent.snapshot_interval is None
    assert agent._snapshot_thread is None


def test_attached_workers_write_process_rows_without_device_duplicates(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("GPULENS_INTERVAL", "17.5")
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    archive_path = str(tmp_path / "archive")
    node_agent = Agent(
        backend=FakeBackend(n_gpus=1),
        sink=st.LocalStore(archive_path),
        mode="node",
        device_only=True,
    )
    device_samples = node_agent.sample_once()
    node_agent.flush()
    assert [sample.kind for sample in device_samples] == ["device"]

    workers = [
        context.Process(target=_sample_process_worker, args=(archive_path, results))
        for _ in range(2)
    ]

    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=20)
        assert not worker.is_alive()
        assert worker.exitcode == 0

    worker_results = [results.get(timeout=2) for _ in workers]
    assert len({pid for pid, _, _, _ in worker_results}) == 2
    assert all(kinds == ["process"] for _, kinds, _, _ in worker_results)
    assert all(
        is_idempotent and interval == 17.5
        for _, _, is_idempotent, interval in worker_results
    )

    stored = st.LocalStore(archive_path)
    sample_keys = [key for key in stored.list("samples") if key.endswith(".jsonl.gz")]
    rows = [row for key in sample_keys for row in st.decode_rows(stored.get(key))]
    assert sum(row["kind"] == "device" for row in rows) == 1
    process_rows = [row for row in rows if row["kind"] == "process"]
    assert {row["pid"] for row in process_rows} == {
        pid for pid, _, _, _ in worker_results
    }


def test_snapshot_written(tmp_store):
    ag = Agent(
        backend=FakeBackend(), sink=tmp_store, mode="process", record_history=False
    )
    key = ag.snapshot("manual")
    doc = st.decode_json(tmp_store.get(key))
    assert doc["reason"] == "manual" and doc["pid"] == os.getpid()
    assert any(t["name"] == "MainThread" for t in doc["threads"])


def test_vllm_snapshot_contains_cache_summary_and_labeled_metrics(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(procinfo, "classify", lambda _pid: "vllm")
    monkeypatch.setattr(
        vllm,
        "scrape",
        lambda _url, timeout=2.0: vllm.parse_metrics(
            'vllm:kv_cache_usage_perc{engine="0"} 0.4\n'
            'vllm:num_requests_running{engine="0"} 2\n'
        ),
    )
    archive = st.LocalStore(str(tmp_path / "archive"))
    agent = Agent(
        backend=FakeBackend(),
        sink=archive,
        record_history=False,
        vllm_metrics_owner=True,
        vllm_metrics_url="http://127.0.0.1:8000/metrics",
        vllm_engine_id="mistral-engine",
    )

    key = agent.snapshot("manual")

    assert key is not None
    doc = st.decode_json(archive.get(key))
    assert doc["kv"]["usage_frac"] == 0.4
    assert doc["engine_id"] == "mistral-engine"
    assert len(doc["vllm_metrics"]) == 2
    assert doc["vllm_metrics"][0]["labels"] == {"engine": "0"}


def test_non_owner_snapshot_does_not_scrape_shared_vllm_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(procinfo, "classify", lambda _pid: "vllm")

    def unexpected_scrape(_url, timeout=2.0):
        raise AssertionError("non-owner must not scrape the engine endpoint")

    monkeypatch.setattr(vllm, "scrape", unexpected_scrape)
    archive = st.LocalStore(str(tmp_path / "archive"))
    agent = Agent(
        backend=FakeBackend(),
        sink=archive,
        record_history=False,
        vllm_metrics_owner=False,
    )

    key = agent.snapshot("manual")

    assert key is not None
    doc = st.decode_json(archive.get(key))
    assert doc["kv"] is None
    assert doc["vllm_metrics"] == []


def test_sink_failure_spools(tmp_path):
    class Broken(st.Store):
        def put(self, k, d):
            raise OSError("down")

        def get(self, k):
            raise OSError

        def list(self, p):
            return []

    ag = Agent(
        backend=FakeBackend(),
        sink=Broken(),
        mode="node",
        spool_dir=str(tmp_path / "spool"),
    )
    ag.sample_once()
    key = ag.flush()
    assert ag.spool.get(key)


def test_oom_detection():
    class OutOfMemoryError(RuntimeError): ...

    assert _is_oom(OutOfMemoryError("x"))
    assert _is_oom(RuntimeError("HIP out of memory. Tried to allocate 2.00 GiB"))
    assert not _is_oom(ValueError("nope"))


def test_location_precedence(tmp_path, monkeypatch):
    inv = tmp_path / "inv.toml"
    inv.write_text(
        '[defaults]\ncluster="c1"\n[hosts."n1"]\nrack="R9"\ntray="T9"\nslots=["S0","S1"]\n'
    )
    from gpulens.backends.fake import FakeBackend as FB

    dev = FB(n_gpus=2).devices()[1]
    loc = LocationResolver(str(inv), hostname="n1").resolve(dev)
    assert (loc.cluster, loc.rack, loc.tray, loc.slot) == ("c1", "R9", "T9", "S1")
    monkeypatch.setenv("GPULENS_RACK", "ENV-R")
    assert LocationResolver(str(inv), hostname="n1").resolve(dev).rack == "ENV-R"
    monkeypatch.delenv("GPULENS_RACK")
    assert LocationResolver(None, hostname="zzz").resolve(dev).rack == "unknown"


def test_torch_snapshot_summary():
    snap = {
        "segments": [
            {
                "device": 0,
                "total_size": 100,
                "allocated_size": 60,
                "blocks": [
                    {
                        "size": 40,
                        "state": "active_allocated",
                        "frames": [{"filename": "train.py", "line": 5, "name": "f"}],
                    },
                    {
                        "size": 20,
                        "state": "active_allocated",
                        "frames": [{"filename": "train.py", "line": 5, "name": "f"}],
                    },
                    {"size": 30, "state": "inactive"},
                    {"size": 10, "state": "inactive"},
                ],
            }
        ]
    }
    segs, sites = torch_alloc.summarize(snap)
    assert segs[0]["reserved_bytes"] == 100 and segs[0]["fragmentation"] == 0.25
    assert (
        sites[0].bytes == 60
        and sites[0].blocks == 2
        and sites[0].stack == ["train.py:5 f"]
    )


def test_vllm_metrics_parse():
    text = (
        "# HELP x\n"
        'vllm:kv_cache_usage_perc{engine="0"} 0.42\n'
        'vllm:num_requests_running{a="b"} 3\n'
    )
    series = vllm.parse_metrics(text)
    assert series[0].name == "vllm:kv_cache_usage_perc"
    assert series[0].labels == {"engine": "0"} and series[0].value == 0.42
    assert series[1].labels == {"a": "b"} and series[1].value == 3


def test_agent_imports_without_a_toml_parser(tmp_path, monkeypatch, caplog):
    """Python 3.10 without tomli: the agent must still start (D-011); only an
    inventory file is skipped, with a warning."""
    import importlib
    import sys

    import gpulens.topology as topology

    monkeypatch.setitem(sys.modules, "tomllib", None)
    monkeypatch.setitem(sys.modules, "tomli", None)
    try:
        reloaded = importlib.reload(topology)
        assert reloaded.tomllib is None
        inventory = tmp_path / "inventory.toml"
        inventory.write_text('[hosts."h"]\nrack = "R1"\n')

        assert reloaded.load_inventory(None) == {}
        assert reloaded.load_inventory(str(inventory)) == {}
        assert "tomli" in caplog.text
        loc = reloaded.LocationResolver(str(inventory), hostname="h").resolve()
        assert loc.host == "h"
    finally:
        monkeypatch.undo()
        importlib.reload(topology)
