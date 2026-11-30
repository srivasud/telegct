"""Hardening that came with the ruff rule set (S310 URL schemes, SQL literal quoting)."""

import pytest

from gpulens.capture import vllm
from gpulens.store.gcs import GcsStore, _literal
from gpulens.store.http import HttpStore


def test_http_store_rejects_non_http_schemes():
    assert HttpStore("https://collector:8686").base == "https://collector:8686"
    with pytest.raises(ValueError, match="http"):
        HttpStore("file:///etc/passwd")


def test_vllm_scrape_rejects_non_http_url_as_no_endpoint():
    with pytest.raises(ValueError, match="http"):
        vllm.scrape("file:///etc/passwd")
    assert vllm.scrape_status("file:///etc/passwd").status == "no_endpoint"


def test_gcs_duckdb_secret_values_are_quoted(monkeypatch):
    monkeypatch.setenv("GPULENS_GCS_HMAC_KEY_ID", "key")
    monkeypatch.setenv("GPULENS_GCS_HMAC_SECRET", "s3cr'et")
    executed = []

    class Con:
        def execute(self, q):
            executed.append(q)

    store = GcsStore.__new__(GcsStore)  # skip the google-cloud client
    store.configure_duckdb(Con())

    assert _literal("a'b") == "'a''b'"
    assert executed[-1].endswith("(TYPE gcs, KEY_ID 'key', SECRET 's3cr''et')")
