"""P1-AG-09 / D-031: per-engine KV pool bytes from config.json x kv_capacity_tokens."""

import json

import pytest

from gpulens.capture import model_config as mc
from gpulens.capture import vllm
from gpulens.hotdb.base import SAMPLE_COLUMNS
from gpulens.model import Location

# Fields as published in mistralai/Mistral-7B-Instruct-v0.3 config.json.
MISTRAL_V03 = {
    "architectures": ["MistralForCausalLM"],
    "model_type": "mistral",
    "hidden_size": 4096,
    "head_dim": 128,
    "num_attention_heads": 32,
    "num_hidden_layers": 32,
    "num_key_value_heads": 8,
    "sliding_window": None,
    "torch_dtype": "bfloat16",
}
MISTRAL_BPT = 2 * 32 * 128 * 2 * 8  # 131072 = 128 KiB per token (design.md §5.4a)
CFG = (
    'vllm:cache_config_info{block_size="16",cache_dtype="auto",engine="0",'
    'num_gpu_blocks="13544"} 1.0\n'
)
USAGE = 'vllm:kv_cache_usage_perc{engine="0"} 0.25\n'


def _hub_model(hub, repo, config, *, commit="abc123", ref="main"):
    repo_dir = hub / ("models--" + repo.replace("/", "--"))
    snap = repo_dir / "snapshots" / commit
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps(config))
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / ref).write_text(commit)
    return snap / "config.json"


# ---------------------------------------------------------------- formula
def test_mistral_7b_bytes_per_token_matches_design_example():
    kvb = mc.kv_bytes_per_token(MISTRAL_V03)
    assert kvb == mc.KvBytes(MISTRAL_BPT, "config")


@pytest.mark.parametrize(
    ("tp", "expected"),
    [
        ("1", 2 * 80 * 128 * 2 * 8),
        ("8", 2 * 80 * 128 * 2 * 8),  # 1 KV head per rank: no replication
        ("16", 2 * 80 * 128 * 2 * 16),  # TP > KV heads: heads are replicated
    ],
)
def test_tensor_parallel_replicates_kv_heads_beyond_their_count(tp, expected):
    llama70b = {
        "num_hidden_layers": 80,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "hidden_size": 8192,
        "torch_dtype": "bfloat16",
    }
    kvb = mc.kv_bytes_per_token(llama70b, flags={"tensor-parallel-size": tp})
    assert kvb.bytes_per_token == expected


@pytest.mark.parametrize(
    ("cache_dtype", "flags", "torch_dtype", "elem"),
    [
        ("auto", {}, "bfloat16", 2),
        ("auto", {}, "float32", 2),  # vLLM runs FP32 checkpoints in FP16
        ("auto", {"dtype": "float32"}, "bfloat16", 4),
        ("fp8", {}, "bfloat16", 1),
        ("fp8_e5m2", {}, "bfloat16", 1),
        (None, {"kv-cache-dtype": "fp8"}, "bfloat16", 1),  # label wins when present
        ("auto", {}, "mystery", None),
    ],
)
def test_kv_dtype(cache_dtype, flags, torch_dtype, elem):
    cfg = {**MISTRAL_V03, "torch_dtype": torch_dtype}
    kvb = mc.kv_bytes_per_token(cfg, cache_dtype=cache_dtype, flags=flags)
    if elem is None:
        assert kvb == mc.KvBytes(None, "unknown_dtype")
    else:
        assert kvb.bytes_per_token == MISTRAL_BPT // 2 * elem


def test_head_dim_from_hidden_size_and_mha_default():
    cfg = {"num_hidden_layers": 2, "num_attention_heads": 4, "hidden_size": 64}
    cfg["torch_dtype"] = "float16"
    assert mc.kv_bytes_per_token(cfg).bytes_per_token == 2 * 2 * 16 * 2 * 4


def test_multimodal_wrapper_uses_text_config():
    wrapped = {"model_type": "llava", "text_config": MISTRAL_V03}
    assert mc.kv_bytes_per_token(wrapped).bytes_per_token == MISTRAL_BPT


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        ({"kv_lora_rank": 512}, "unsupported:latent_attention"),
        ({"sliding_window": 4096}, "unsupported:sliding_window"),  # Mistral v0.1
        (
            {"layer_types": ["full_attention", "sliding_attention"]},
            "unsupported:hybrid_layers",
        ),
        ({"model_type": "mamba"}, "unsupported:state_space"),
        ({"is_encoder_decoder": True}, "unsupported:encoder_decoder"),
        ({"num_hidden_layers": None}, "bad_config"),
        ({"hidden_size": 4095, "head_dim": None}, "bad_config"),
    ],
)
def test_layouts_the_formula_does_not_cover_are_unknown(extra, reason):
    assert mc.kv_bytes_per_token({**MISTRAL_V03, **extra}) == mc.KvBytes(None, reason)


def test_disabled_sliding_window_and_all_full_layers_are_supported():
    qwen_like = {**MISTRAL_V03, "use_sliding_window": False, "sliding_window": 32768}
    full = {**MISTRAL_V03, "layer_types": ["full_attention"] * 32}
    assert mc.kv_bytes_per_token(qwen_like).source == "config"
    assert mc.kv_bytes_per_token(full).source == "config"


# ---------------------------------------------------------------- locating config.json
def test_find_config_in_hub_cache_via_refs(tmp_path):
    path = _hub_model(tmp_path / "hf-home" / "hub", "mistralai/Mistral-7B", MISTRAL_V03)
    assert mc.find_config("mistralai/Mistral-7B") == str(path)


def test_find_config_honours_hf_hub_cache_and_revision(tmp_path, monkeypatch):
    hub = tmp_path / "other-hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    path = _hub_model(hub, "org/m", MISTRAL_V03, commit="c1", ref="v2")

    assert mc.find_config("org/m", revision="v2") == str(path)
    assert mc.find_config("org/m", revision="v9") is None  # never another revision


def test_find_config_falls_back_to_newest_snapshot(tmp_path):
    repo = tmp_path / "hf-home" / "hub" / "models--org--m" / "snapshots" / "only"
    repo.mkdir(parents=True)
    (repo / "config.json").write_text("{}")
    assert mc.find_config("org/m") == str(repo / "config.json")


def test_find_config_local_dir_explicit_path_and_model_dirs(tmp_path, monkeypatch):
    model_dir = tmp_path / "models" / "Mistral-7B"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}")
    explicit = tmp_path / "custom.json"
    explicit.write_text("{}")

    assert mc.find_config(str(model_dir)) == str(model_dir / "config.json")
    assert mc.find_config("x/y", hf_config_path=str(explicit)) == str(explicit)
    assert mc.find_config("org/Mistral-7B") is None
    monkeypatch.setenv("GPULENS_MODEL_DIRS", str(tmp_path / "models"))
    assert mc.find_config("org/Mistral-7B") == str(model_dir / "config.json")
    assert mc.find_config(str(tmp_path / "missing")) is None


def test_engine_kv_bytes_reasons(tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "config.json").write_text("not json")

    assert mc.engine_kv_bytes({}).source == "no_model"
    assert mc.engine_kv_bytes({"model": "org/absent"}).source == "no_config"
    assert mc.engine_kv_bytes({"model": str(bad)}).source == "bad_config"


# ---------------------------------------------------------------- engine rows
@pytest.fixture
def mistral_dir(tmp_path):
    d = tmp_path / "Mistral-7B-Instruct-v0.3"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(MISTRAL_V03))
    return str(d)


def test_engine_row_carries_allocated_and_used_bytes(mistral_dir):
    series = vllm.parse_metrics(USAGE + CFG)
    row = vllm.engine_row(
        1.0, Location(host="h"), "e", series, flags={"model": mistral_dir}
    )

    pool = 13544 * 16 * MISTRAL_BPT  # ~26.5 GiB, close to the ~28 GB estimated in Nov
    assert row["kv_capacity_tokens"] == 13544 * 16
    assert row["kv_bytes_per_token"] == MISTRAL_BPT
    assert row["kv_pool_bytes"] == pool
    assert row["kv_used_bytes"] == int(0.25 * pool)
    assert row["kv_bytes_source"] == "config"
    assert {name for name, _ in SAMPLE_COLUMNS} >= set(row) - {"v"}


def test_engine_row_explains_missing_bytes(mistral_dir):
    no_cap = vllm.parse_metrics(USAGE)
    rows = {
        "no_capacity": vllm.engine_row(
            1.0, Location(), "e", no_cap, flags={"model": mistral_dir}
        ),
        "no_config": vllm.engine_row(
            1.0,
            Location(),
            "e",
            vllm.parse_metrics(USAGE + CFG),
            flags={"model": "a/b"},
        ),
        None: vllm.engine_row(
            1.0, Location(), "e", [], status="refused", flags={"model": mistral_dir}
        ),
    }
    for source, row in rows.items():
        assert row["kv_bytes_source"] == source
        assert row["kv_pool_bytes"] is None and row["kv_used_bytes"] is None
    # Without flags (e.g. an override URL with several engines) nothing is derived.
    plain = vllm.engine_row(1.0, Location(), "e", vllm.parse_metrics(USAGE + CFG))
    assert plain["kv_bytes_source"] is None and plain["kv_pool_bytes"] is None


def test_fp8_cache_label_halves_the_pool(mistral_dir):
    series = vllm.parse_metrics(USAGE + CFG.replace('"auto"', '"fp8_e4m3"'))
    row = vllm.engine_row(1.0, Location(), "e", series, flags={"model": mistral_dir})
    assert row["kv_bytes_per_token"] == MISTRAL_BPT // 2


def test_engine_rows_with_bytes_are_queryable(hot, mistral_dir):
    series = vllm.parse_metrics(USAGE + CFG)
    row = vllm.engine_row(
        10.0, Location(host="h"), "e", series, flags={"model": mistral_dir}
    )
    hot.insert_samples([row])

    (usage,) = hot.vllm_usage(9.0, 11.0)
    assert usage["kv_pool_bytes"] == 13544 * 16 * MISTRAL_BPT


def test_attached_owner_row_uses_its_own_command_line(
    tmp_path, monkeypatch, mistral_dir
):
    from gpulens.agent import Agent
    from gpulens.backends.fake import FakeBackend
    from gpulens.capture import procinfo

    monkeypatch.setattr(
        procinfo, "vllm_flags", lambda _pid, depth=4: {"model": mistral_dir}
    )
    monkeypatch.setattr(
        vllm, "scrape", lambda _url, timeout=2.0: vllm.parse_metrics(USAGE + CFG)
    )
    agent = Agent(
        backend=FakeBackend(),
        mode="process",
        record_history=False,
        vllm_metrics_owner=True,
        vllm_metrics_url="http://127.0.0.1:8000/metrics",
    )

    row = agent.sample_vllm_once()

    assert row["kv_bytes_source"] == "config"
    assert row["kv_pool_bytes"] == 13544 * 16 * MISTRAL_BPT
