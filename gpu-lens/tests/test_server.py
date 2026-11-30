import time

from fastapi.testclient import TestClient

from gpulens import store as st
from gpulens.server.api import create_api_app
from gpulens.server.collector import create_collector_app


def _row(ts, kind="process", pid=1, **kw):
    r = {
        "v": 1,
        "ts": ts,
        "cluster": "c",
        "rack": "R01",
        "tray": "T01",
        "slot": "OAM0",
        "host": "h1",
        "node": "",
        "pod": "",
        "vendor": "amd",
        "gpu_index": 0,
        "gpu_uuid": "g0",
        "gpu_name": "MI355X",
        "gpu_total_bytes": 100,
        "gpu_used_bytes": 50,
        "kind": kind,
        "pid": pid if kind == "process" else 0,
        "proc_name": "p",
        "workload": "torch",
        "proc_used_bytes": 40 if kind == "process" else 0,
    }
    r.update(kw)
    return r


def test_collector_ingest_paths(hot, tmp_store):
    app = create_collector_app(hot, tmp_store)
    now = time.time()
    with TestClient(app) as c:
        # 1) agent-style object PUT
        rows = [_row(now, "device"), _row(now)]
        key = st.sample_key("h1", now, 1)
        assert c.put(f"/ingest/{key}", content=st.encode_rows(rows)).status_code == 202
        # 2) NDJSON stream
        body = "\n".join(__import__("json").dumps(_row(now + i)) for i in range(1, 4))
        assert c.post("/v1/samples", content=body).json()["accepted"] == 3
        # 3) snapshot doc
        doc = {
            "ts": now,
            "pid": 1,
            "reason": "manual",
            "loc": {"host": "h1", "rack": "R01"},
            "devices": [{"index": 0, "uuid": "g0"}],
            "process_mem": [{"pid": 1, "gpu_index": 0}],
            "allocator": [{"allocated_bytes": 10, "reserved_bytes": 20}],
            "top_sites": [],
        }
        assert c.post("/v1/snapshots", json=doc).status_code == 202
        # bad key rejected
        assert c.put("/ingest/../etc/passwd", content=b"x").status_code in (400, 404)
        c.post("/v1/flush")
        s = c.get("/v1/stats").json()
    assert s["rows"] == 5 and s["snapshots"] == 1 and s["archived"] == 3
    assert hot.snapshots()[0]["gpu_uuid"] == "g0"
    assert any(k.startswith("snapshots/") for k in tmp_store.list(""))


def test_collector_backpressure(hot):
    app = create_collector_app(hot, None, queue_size=1)
    col = app.state.collector
    import pytest
    from fastapi import HTTPException

    from gpulens.server.collector import Item

    col.offer(Item("blob", "samples/x", b""))
    with pytest.raises(HTTPException) as e:
        col.offer(Item("blob", "samples/y", b""))
    assert e.value.status_code == 503


def test_collector_token(hot):
    app = create_collector_app(hot, None, token="s3cret")
    with TestClient(app) as c:
        assert c.post("/v1/samples", content="[]").status_code == 401
        assert (
            c.post(
                "/v1/samples", content="[]", headers={"Authorization": "Bearer s3cret"}
            ).status_code
            == 202
        )


def test_api_drilldown_and_findings(fleet):
    hot, archive = fleet
    c = TestClient(create_api_app(hot, archive))
    racks = c.get(
        "/api/v1/heatmap", params={"level": "rack", "metric": "pressure", "buckets": 12}
    ).json()
    assert {r["id"] for r in racks["rows"]} == {"R01", "R02"}
    assert all(len(r["values"]) == 12 for r in racks["rows"])
    trays = c.get(
        "/api/v1/heatmap", params={"level": "tray", "rack": "R01", "metric": "idle"}
    ).json()
    assert {r["id"] for r in trays["rows"]} == {f"T{i:02d}" for i in range(1, 7)}
    gpus = c.get(
        "/api/v1/heatmap",
        params={"level": "gpu", "rack": "R01", "tray": "T03", "metric": "demand"},
    ).json()
    assert len(gpus["rows"]) == 4
    leak_gpu = next(r for r in gpus["rows"] if r["label"].endswith("OAM2"))
    procs = c.get(
        "/api/v1/heatmap", params={"level": "process", "gpu_uuid": leak_gpu["id"]}
    ).json()
    assert any("finetune" in r["label"] for r in procs["rows"])

    f = c.get("/api/v1/findings").json()
    assert len(f["leaks"]) == 1 and f["leaks"][0]["proc_name"] == "finetune.py"
    assert 2.5 < f["leaks"][0]["growth_gib_per_hour"] < 4
    assert f["vllm_rightsizing"] and f["vllm_rightsizing"][0]["recoverable_gib"] > 0
    assert f["hot_gpus"][0]["rack"] == "R02"

    leak = f["leaks"][0]
    tl = c.get(f"/api/v1/process/{leak['host']}/{leak['pid']}/timeline").json()[
        "points"
    ]
    assert tl[-1]["alloc_allocated_bytes"] > tl[0]["alloc_allocated_bytes"]
    snaps = c.get(
        "/api/v1/snapshots", params={"host": leak["host"], "pid": leak["pid"]}
    ).json()["snapshots"]
    assert len(snaps) >= 2
    d = c.get(
        "/api/v1/snapshot/diff",
        params={"a": snaps[-1]["object_key"], "b": snaps[0]["object_key"]},
    ).json()
    assert (
        d["sites"][0]["stack"][0].startswith("finetune.py:212")
        and d["sites"][0]["delta"] > 0
    )


def test_api_bad_params(fleet):
    hot, archive = fleet
    c = TestClient(create_api_app(hot, archive))
    assert c.get("/api/v1/heatmap", params={"level": "planet"}).status_code == 400
    assert (
        c.get("/api/v1/snapshot", params={"key": "../../etc/passwd"}).status_code == 400
    )
    assert c.get("/ui/").status_code == 200
