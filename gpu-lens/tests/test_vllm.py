import json

import pytest

from gpulens import store as st
from gpulens.agent import Agent
from gpulens.backends.fake import FakeBackend
from gpulens.capture import vllm
from gpulens.hotdb.base import SAMPLE_COLUMNS
from gpulens.model import KVCacheStats, Location, Sample

METRICS = """\
# HELP vllm:kv_cache_usage_perc KV cache usage.
vllm:kv_cache_usage_perc{engine="0"} 0.4
vllm:num_requests_running{engine="0"} 2
vllm:num_requests_waiting{engine="0"} 1
vllm:num_preemptions_total{engine="0"} 7
"""


def test_parse_metrics_preserves_labels_without_aggregating():
    series = vllm.parse_metrics(
        'vllm:kv_cache_usage_perc{engine="0",worker="0"} 0.4\n'
        'vllm:kv_cache_usage_perc{engine="0",worker="1"} 0.6\n'
        "vllm:num_requests_waiting 2\n"
    )

    stats = vllm.summarize(series)

    assert stats.usage_frac is None
    assert stats.waiting_requests == 2
    assert len(series) == 3


def test_summarize_supports_current_and_legacy_preemption_names():
    current = vllm.parse_metrics(
        'vllm:num_preemptions_total{engine="0",model_name="mistral"} 4.0\n'
    )
    legacy = vllm.parse_metrics('vllm:num_preemptions{engine="0"} 3\n')
    both = current + legacy

    assert vllm.summarize(current).num_preemptions == 4
    assert vllm.summarize(legacy).num_preemptions == 3
    assert vllm.summarize(both).num_preemptions == 4


def test_engine_row_has_engine_scope_and_serialized_source_metrics():
    series = vllm.parse_metrics(METRICS)
    row = vllm.engine_row(123.0, Location(host="gpu-host"), "engine-a", series)

    assert row["kind"] == "engine"
    assert row["engine_id"] == "engine-a"
    assert row["kv_metrics_scope"] == "engine"
    assert row["kv_usage_frac"] == 0.4
    assert row["kv_pool_bytes"] is None
    assert row["kv_running_requests"] == 2
    assert row["kv_waiting_requests"] == 1
    assert row["kv_num_preemptions"] == 7
    assert len(json.loads(row["vllm_metrics_json"])) == 4
    assert {name for name, _ in SAMPLE_COLUMNS} >= set(row) - {"v"}


def test_agent_scrapes_and_persists_engine_row(tmp_path, monkeypatch):
    monkeypatch.setattr(
        vllm, "scrape", lambda _url, timeout=2.0: vllm.parse_metrics(METRICS)
    )
    archive = st.LocalStore(str(tmp_path / "archive"))
    agent = Agent(
        backend=FakeBackend(),
        sink=archive,
        mode="process",
        record_history=False,
        vllm_metrics_owner=True,
        vllm_metrics_url="http://127.0.0.1:8000/metrics",
        vllm_engine_id="mistral-engine",
    )

    row = agent.sample_vllm_once()
    key = agent.flush()

    assert row is not None
    assert row["engine_id"] == "mistral-engine"
    assert key is not None
    stored = st.decode_rows(archive.get(key))
    assert len(stored) == 1 and stored[0]["kind"] == "engine"


def test_vllm_metrics_owner_has_independent_interval(tmp_store):
    agent = Agent(
        backend=FakeBackend(),
        sink=tmp_store,
        vllm_metrics_owner=True,
        vllm_metrics_url="http://127.0.0.1:8000/metrics",
        vllm_interval=10,
    )

    assert agent.interval == 300
    assert agent.vllm_interval == 10


def test_vllm_metrics_are_scraped_on_independent_thread(tmp_path, monkeypatch):
    import threading
    import time

    scrape_count = 0
    scraped = threading.Event()

    def fake_scrape(_url, timeout=2.0):
        nonlocal scrape_count
        scrape_count += 1
        scraped.set()
        return vllm.parse_metrics(METRICS)

    monkeypatch.setattr(vllm, "scrape", fake_scrape)
    agent = Agent(
        backend=FakeBackend(),
        sink=st.LocalStore(str(tmp_path / "archive")),
        mode="process",
        interval=300,
        flush_every=0.1,
        record_history=False,
        vllm_metrics_owner=True,
        vllm_metrics_url="http://127.0.0.1:8000/metrics",
        vllm_interval=0.02,
    )

    agent.start()
    assert scraped.wait(timeout=1)
    time.sleep(0.055)
    agent.stop()

    assert scrape_count >= 2
    assert agent.interval == 300


def test_vllm_rows_are_queryable_from_hot_store(hot, monkeypatch):
    monkeypatch.setattr(
        vllm, "scrape", lambda _url, timeout=2.0: vllm.parse_metrics(METRICS)
    )
    agent = Agent(
        backend=FakeBackend(),
        mode="process",
        record_history=False,
        vllm_metrics_owner=True,
        vllm_metrics_url="http://127.0.0.1:8000/metrics",
        vllm_engine_id="mistral-engine",
    )
    row = agent.sample_vllm_once()
    assert row is not None

    hot.insert_samples([row])
    results = hot.vllm_usage(row["ts"] - 1, row["ts"] + 1)

    assert len(results) == 1
    assert results[0]["engine_id"] == "mistral-engine"
    assert results[0]["kv_peak"] == 0.4


# P1-AG-22: KV capacity in tokens from vllm:cache_config_info labels.
CACHE_CONFIG = (
    "# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig\n"
    "# TYPE vllm:cache_config_info gauge\n"
    'vllm:cache_config_info{block_size="16",cache_dtype="auto",'
    'enable_prefix_caching="True",engine="0",gpu_memory_utilization="0.9",'
    'num_cpu_blocks="None",num_gpu_blocks="13544"} 1.0\n'
)


def test_kv_capacity_tokens_from_cache_config_info():
    series = vllm.parse_metrics(METRICS + CACHE_CONFIG)

    assert vllm.kv_capacity_tokens(series) == 13544 * 16
    assert vllm.summarize(series).capacity_tokens == 13544 * 16


@pytest.mark.parametrize(
    "text",
    [
        METRICS,  # no cache_config_info series
        CACHE_CONFIG.replace('num_gpu_blocks="13544"', 'num_gpu_blocks="None"'),
        CACHE_CONFIG.replace('num_gpu_blocks="13544"', 'num_gpu_blocks="0"'),
        CACHE_CONFIG.replace('block_size="16",', ""),
        CACHE_CONFIG.replace('block_size="16"', 'block_size="x"'),
        # two data-parallel engines: per-engine pools are not summed
        CACHE_CONFIG + CACHE_CONFIG.replace('engine="0"', 'engine="1"'),
    ],
)
def test_kv_capacity_tokens_unknown_when_absent_or_ambiguous(text):
    assert vllm.kv_capacity_tokens(vllm.parse_metrics(text)) is None


def test_engine_row_and_hot_store_carry_kv_capacity_tokens(hot, monkeypatch):
    series = vllm.parse_metrics(METRICS + CACHE_CONFIG)
    row = vllm.engine_row(123.0, Location(host="gpu-host"), "engine-a", series)
    failed = vllm.engine_row(
        124.0, Location(host="gpu-host"), "engine-a", [], status="refused"
    )

    assert row["kv_capacity_tokens"] == 13544 * 16
    assert row["kv_pool_bytes"] is None  # bytes need bytes_per_token (P1-AG-09)
    assert failed["kv_capacity_tokens"] is None

    hot.insert_samples([row, failed])
    (usage,) = hot.vllm_usage(122.0, 125.0)
    assert usage["kv_capacity_tokens"] == 13544 * 16


def test_process_sample_row_carries_kv_capacity_tokens():
    backend = FakeBackend()
    sample = Sample(
        ts=1.0,
        loc=Location(),
        device=backend.devices()[0],
        kind="process",
        workload="vllm",
        kv=KVCacheStats(usage_frac=0.5, capacity_tokens=4096),
    )

    assert sample.to_row()["kv_capacity_tokens"] == 4096
    assert (
        Sample(
            ts=1.0, loc=Location(), device=backend.devices()[0], kind="device"
        ).to_row()["kv_capacity_tokens"]
        is None
    )
