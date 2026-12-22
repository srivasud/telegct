import os
import time

import pytest

os.environ.setdefault("GPULENS_BACKEND", "fake")


@pytest.fixture
def tmp_store(tmp_path):
    from gpulens.store import LocalStore

    return LocalStore(str(tmp_path / "archive"))


@pytest.fixture
def hot(tmp_path):
    from gpulens.hotdb import open_hotdb

    return open_hotdb(f"sqlite:///{tmp_path}/hot.db")


@pytest.fixture
def fleet(hot, tmp_store):
    """2 racks x 6 trays x 4 GPUs, 3 hours at 60 s, ending now."""
    from gpulens.simulate import simulate

    start = time.time() - 3 * 3600
    simulate(
        hot, tmp_store, start, hours=3, step_s=60, racks=2, trays=6, gpus_per_tray=4
    )
    return hot, tmp_store


@pytest.fixture(autouse=True)
def _isolated_hf_cache(tmp_path, monkeypatch):
    """KV-bytes lookup (P1-AG-09) reads the Hugging Face cache; never the real one."""
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "GPULENS_MODEL_DIRS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-home"))
