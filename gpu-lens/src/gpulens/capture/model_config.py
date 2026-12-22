"""KV-cache bytes per token from a model's ``config.json`` (P1-AG-09, D-031).

vLLM's ``/metrics`` reports the KV pool in tokens (``num_gpu_blocks x block_size``,
P1-AG-22) and the fraction in use, but never in bytes. This module derives the bytes
one token occupies across a whole engine:

    2 (K and V) x layers x head_dim x dtype bytes x KV heads stored across TP ranks

Each tensor-parallel rank stores ``max(1, kv_heads // tp)`` heads (heads are
replicated when TP exceeds the KV head count); pipeline stages split the layers, so
the per-token total over all ranks still counts every layer once.

Stdlib only. ``config.json`` is read from local disk (an explicit path, a model
directory, or the Hugging Face hub cache); nothing is ever downloaded. Architectures
whose KV layout does not follow this formula (latent attention, sliding-window or
hybrid layers, state-space models, encoder-decoder) return a reason instead of a
number: an estimate that is wrong is worse than "unknown".
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

# kv_bytes_source values (engine rows). "config" means kv_pool_bytes was derived.
SOURCE_CONFIG = "config"
NO_CAPACITY = "no_capacity"  # no kv_capacity_tokens (P1-AG-22) on this scrape
NO_MODEL = "no_model"  # the engine's model path/name is not visible
NO_CONFIG = "no_config"  # config.json not found locally
BAD_CONFIG = "bad_config"  # unreadable, or required fields missing
UNKNOWN_DTYPE = "unknown_dtype"
UNSUPPORTED = "unsupported"  # "unsupported:<reason>"

_DTYPE_BYTES = {
    "float32": 4,
    "float": 4,
    "fp32": 4,
    "float16": 2,
    "half": 2,
    "fp16": 2,
    "bfloat16": 2,
    "bf16": 2,
    "int8": 1,
    "uint8": 1,
}


@dataclass(frozen=True)
class KvBytes:
    bytes_per_token: int | None  # engine total over all TP/PP ranks
    source: str  # SOURCE_CONFIG or a reason it is unknown


def hub_cache_dirs(environ: Mapping[str, str] | None = None) -> list[str]:
    """Hugging Face hub caches to search, in the same order huggingface_hub uses."""
    env = os.environ if environ is None else environ
    dirs = [env[k] for k in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE") if env.get(k)]
    home = env.get("HF_HOME") or os.path.join(
        env.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "huggingface"
    )
    dirs.append(os.path.join(home, "hub"))
    # Extra hub caches or model parent dirs, e.g. a shared model volume.
    dirs.extend(d for d in env.get("GPULENS_MODEL_DIRS", "").split(os.pathsep) if d)
    return list(dict.fromkeys(dirs))


def _snapshot_dir(repo_dir: str, revision: str | None) -> str | None:
    rev = revision or "main"
    ref = os.path.join(repo_dir, "refs", rev)
    if os.path.isfile(ref):
        with open(ref) as f:
            rev = f.read().strip()
    snap = os.path.join(repo_dir, "snapshots", rev)
    if os.path.isfile(os.path.join(snap, "config.json")):
        return snap
    if revision:  # an explicit revision that is not cached: do not guess another
        return None
    snaps = os.path.join(repo_dir, "snapshots")
    try:
        candidates = [
            os.path.join(snaps, s)
            for s in os.listdir(snaps)
            if os.path.isfile(os.path.join(snaps, s, "config.json"))
        ]
    except OSError:
        return None
    return max(candidates, key=os.path.getmtime) if candidates else None


def find_config(
    model: str | None,
    *,
    revision: str | None = None,
    hf_config_path: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Local path of the engine's ``config.json``, or ``None``."""
    for ref in (hf_config_path, model):
        if not ref:
            continue
        path = os.path.expanduser(ref)
        if os.path.isfile(path) and path.endswith(".json"):
            return path
        if os.path.isfile(os.path.join(path, "config.json")):
            return os.path.join(path, "config.json")
    if not model or model.startswith(("/", ".", "~")):
        return None
    repo = "models--" + model.strip("/").replace("/", "--")
    for cache in hub_cache_dirs(environ):
        snap = _snapshot_dir(os.path.join(cache, repo), revision)
        if snap:
            return os.path.join(snap, "config.json")
        local = os.path.join(cache, model.rsplit("/", 1)[-1], "config.json")
        if os.path.isfile(local):  # GPULENS_MODEL_DIRS holding plain model dirs
            return local
    return None


@lru_cache(maxsize=32)
def _load(path: str, mtime: float) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_config(path: str) -> dict[str, Any] | None:
    try:
        return _load(path, os.path.getmtime(path))
    except OSError:
        return None


def _int(cfg: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = cfg.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def _unsupported(cfg: Mapping[str, Any]) -> str | None:
    if cfg.get("is_encoder_decoder"):
        return "encoder_decoder"
    if cfg.get("kv_lora_rank") or cfg.get("q_lora_rank"):
        return "latent_attention"
    layer_types = cfg.get("layer_types")
    if isinstance(layer_types, list) and any(
        t != "full_attention" for t in layer_types
    ):
        return "hybrid_layers"
    if cfg.get("use_sliding_window", True) and cfg.get("sliding_window"):
        return "sliding_window"
    if any(
        k in cfg for k in ("layers_block_type", "hybrid_override_pattern", "ssm_cfg")
    ) or "mamba" in str(cfg.get("model_type", "")):
        return "state_space"
    return None


def dtype_bytes(
    cache_dtype: str | None, flags: Mapping[str, str], cfg: Mapping[str, Any]
) -> int | None:
    """Bytes per KV element: the cache dtype, or for ``auto`` the model's run dtype."""
    cache = (cache_dtype or flags.get("kv-cache-dtype") or "auto").lower()
    if cache.startswith("fp8"):
        return 1
    if cache != "auto":
        return _DTYPE_BYTES.get(cache)
    run = (flags.get("dtype") or "auto").lower()
    if run == "auto":
        run = str(cfg.get("torch_dtype") or cfg.get("dtype") or "").lower()
        if run in ("float32", "float"):
            return 2  # vLLM's dtype=auto runs FP32 checkpoints in FP16
    return _DTYPE_BYTES.get(run)


def kv_bytes_per_token(
    config: Mapping[str, Any],
    *,
    cache_dtype: str | None = None,
    flags: Mapping[str, str] | None = None,
) -> KvBytes:
    """Engine-wide KV bytes per token for a standard (full) attention model."""
    flags = flags or {}
    # Multimodal wrappers keep the language model's settings in text_config.
    text = config.get("text_config")
    cfg: Mapping[str, Any] = text if isinstance(text, dict) else config
    reason = _unsupported(cfg)
    if reason:
        return KvBytes(None, f"{UNSUPPORTED}:{reason}")
    layers = _int(cfg, "num_hidden_layers", "n_layer", "num_layers")
    heads = _int(cfg, "num_attention_heads", "n_head")
    if layers is None or heads is None:
        return KvBytes(None, BAD_CONFIG)
    kv_heads = _int(cfg, "num_key_value_heads", "num_kv_heads", "n_head_kv") or heads
    head_dim = _int(cfg, "head_dim")
    if head_dim is None:
        hidden = _int(cfg, "hidden_size", "n_embd")
        if hidden is None or hidden % heads:
            return KvBytes(None, BAD_CONFIG)
        head_dim = hidden // heads
    elem = dtype_bytes(cache_dtype, flags, {**config, **cfg})
    if elem is None:
        return KvBytes(None, UNKNOWN_DTYPE)
    try:
        tp = max(1, int(flags.get("tensor-parallel-size") or 1))
    except ValueError:
        tp = 1
    heads_stored = max(1, kv_heads // tp) * tp
    return KvBytes(2 * layers * head_dim * elem * heads_stored, SOURCE_CONFIG)


def engine_kv_bytes(
    flags: Mapping[str, str],
    *,
    cache_dtype: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> KvBytes:
    """Bytes per token for the engine started with ``flags`` (root command line)."""
    model = flags.get("model")
    if not model and not flags.get("hf-config-path"):
        return KvBytes(None, NO_MODEL)
    path = find_config(
        model,
        revision=flags.get("revision") or None,
        hf_config_path=flags.get("hf-config-path") or None,
        environ=environ,
    )
    if path is None:
        return KvBytes(None, NO_CONFIG)
    config = load_config(path)
    if config is None:
        return KvBytes(None, BAD_CONFIG)
    return kv_bytes_per_token(config, cache_dtype=cache_dtype, flags=flags)
