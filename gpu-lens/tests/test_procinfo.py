from gpulens import store as st
from gpulens.agent import Agent
from gpulens.backends.fake import FakeBackend
from gpulens.capture import procinfo


def test_redact_cmdline_flag_values():
    argv = [
        "python",
        "train.py",
        "--api-key",
        "plain-secret",
        "--HF_TOKEN=inline-secret",
        "--password",
        "another-secret",
        "--model",
        "demo",
    ]

    assert procinfo.redact_cmdline(argv) == [
        "python",
        "train.py",
        "--api-key",
        "***",
        "--HF_TOKEN=***",
        "--password",
        "***",
        "--model",
        "demo",
    ]


def test_snapshot_redacts_cmdline_values(monkeypatch, tmp_store):
    monkeypatch.setattr(
        procinfo,
        "cmdline",
        lambda pid: ["python", "--api-key", "snapshot-secret", "--model", "demo"],
    )
    agent = Agent(
        backend=FakeBackend(), sink=tmp_store, mode="process", record_history=False
    )

    key = agent.snapshot("manual")

    doc = st.decode_json(tmp_store.get(key))
    assert doc["cmdline"] == ["python", "--api-key", "***", "--model", "demo"]
