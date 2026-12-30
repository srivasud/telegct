# CLAUDE.md — instructions for coding agents working on GPU Lens

Read these first, in order:
1. `designs/design.md` — architecture, data model, API contract, open questions.
2. `designs/roadmap.md` — task IDs, acceptance criteria, status (✅ done / 🟡 partial / ⬜ to do).
3. `designs/decision.md` — why things are the way they are. Do not silently reverse a decision; add a new D-0xx entry that supersedes it.

## Project layout

```
src/gpulens/
  model.py            vendor-neutral dataclasses (Sample, Snapshot, Location, ...) — the schema
  backends/           GpuBackend interface + amd.py (primary), nvidia.py, fake.py
  topology.py         rack/tray/slot resolution (env → inventory TOML → platform)
  capture/            procinfo, torch_alloc (allocation maps), threads, vllm (KV cache)
  agent.py            sampling loop, snapshot triggers, OOM hook, spool
  store/              archive stores: local, s3 (MinIO/AWS), gcs, http (→ collector)
  hotdb/              HotStore interface and ClickHouse target (SQLite is prototype-only)
  analysis.py         leak detection, vLLM right-sizing, hot GPUs
  server/collector.py async ingest → hot DB + archive
  server/api.py       read-only REST API, serves the micro-frontend at /ui
  server/static/      Web Components UI (no build step)
  simulate.py         synthetic Helios fleet for demos/tests
  cli.py              `gpulens` command
designs/              roadmap.md, design.md, decision.md
deploy/               Dockerfile, docker-compose.yml (target: ClickHouse + Iceberg stack + collector + API)
deploy/runpod/        RunPod hardware-validation kit (P1-OPS-09): no repo on the pod; see its README
examples/             inventory.toml, leaky_train.py, attach examples
tests/                pytest, runs without GPUs (GPULENS_BACKEND=fake)
```

## Commands

```bash
pip install -e ".[all]"            # dev install
pytest -q                          # all tests, no GPU needed
ruff format . && ruff check .      # pinned in [dev]; same checks as CI (gpu-lens job)
gpulens simulate --hours 6         # fill ./gpulens-data with a synthetic fleet
gpulens serve --port 8686          # collector + API + UI → http://localhost:8686/ui/
gpulens probe                      # on a real GPU host: what the backend sees
docker compose -f deploy/docker-compose.yml up --build
```

## Rules

- **Reference roadmap task IDs** in commit messages and PR titles (e.g. `P1-COL-06: dedupe ingested keys`). Update the task's status in `designs/roadmap.md` in the same PR.
- **The agent runs inside customer processes**: never raise out of the sampling thread, never block the host, no new hard dependencies in `agent.py`, `capture/`, `backends/`, `store/` (stdlib only; vendor libs and boto3 stay optional imports). See D-011.
- **Never read GPU memory contents** (D-001).
- **Vendor-specific code stays inside `backends/`.** Everything else uses `model.py` types. If a new field is needed, add a neutral field to `model.py` + `SAMPLE_COLUMNS` in `hotdb/base.py` and bump nothing else.
- **Hot DB queries must stay portable SQL** in `hotdb/sql.py` (named `:params`, no window functions, no vendor aggregates). Dialect differences go in driver subclasses (`bucket_expr`, `param_style`, `_connect`). Phase-2 drivers must pass the same tests.
- **Storage target (D-013): ClickHouse hot + Iceberg archive.** SQLite + MinIO is the current prototype, not the enterprise target. Check `designs/roadmap.md` before treating storage work as complete; do not assume an Iceberg catalog/query engine until design Q-6 is resolved.
- **Sampling target (D-014/D-015/D-024):** device/process metrics use a 5-minute baseline, configurable to 10 minutes, with growth-based adaptive sampling enabled by default. Adaptive rates must be bounded and configurable per target. In attached process mode, full allocator and thread snapshots run every 5 minutes by default, configurable/disableable separately from samples; manual and trigger captures remain supported. GPU power is optional when available from a backend.
- **Ingest/storage target (D-017/D-018):** Agent I/O stays off the workload path and streams directly to the collector; Kafka is not planned unless load/availability measurements justify revisiting the decision. Collector stores snapshot documents in MinIO and indexes stable object keys in ClickHouse. GPU topology assignments are versioned/effective-dated; never rewrite historical placement. See roadmap tasks P1-COL-09/10 and P1-API-08.
- **Fleet upload scheduling (D-019):** use deterministic client-side jitter from a stable, non-secret identity; no collector-issued counter/registration. Batch node samples and randomize bounded retries. Jitter reduces bursts but is not a hard concurrency limit; validate distribution and restarts under load (P1-AG-15).
- **Packaging (D-020):** keep the workload-side agent SDK independently installable and dependency-light; collector and read API/UI are separate server components. Keep the wire/schema contract versioned. See P1-OPS-08.
- **Multi-worker sampling (D-021):** attach SDK once per worker after process startup; process mode emits only that worker's rows. One node agent emits host device rows; use `--device-only` when workers are attached. Do not initialize only in a pre-fork master. See P1-AG-16.
- **vLLM capture (D-023):** the SDK scrapes vLLM's Prometheus-format `/metrics` directly; no Prometheus server is required. Set `vllm_metrics_owner=True` on exactly one selected process per engine. Preserve labeled series and do not sum ambiguous labels. vLLM sampling defaults to 10 seconds, separately from baseline sampling and flushing. KV pool bytes per engine are derived from the model's local `config.json` × `kv_capacity_tokens` and marked with `kv_bytes_source` (D-031, proposed until the RunPod check against vLLM's startup log); never download a config or infer bytes from `gpu_memory_utilization`. See P1-AG-08/09/17/18.
- **Node-agent vLLM discovery (D-025, proposed):** in node mode, map `vllm` process rows to their engine root, read flags from the root (never the agent's own command line), scrape each root once per `vllm_interval`, and write `vllm_scrape_status` on every attempt. Never fall back silently to a default URL. See P1-AG-20/21/22.
- **Intelligence (D-026–D-030, proposed):** every recommendation maps to a findings-catalog entry with threshold, duration, evidence and estimated saving; Slurm integration is advisory before enforcement; flow attribution uses request rows that never contain prompt/completion text; model-owner reports use runtime metrics only.
- **Token-ops efficiency (D-032, proposed):** gpu-lens measures GPU health, vLLM token/latency/offload counters and the node's host (NUMA, PSI); facility cooling and rack power come from the telegct collectors via topology, never polled here. GPU health uses its own cadence (default 10 s); store counters raw, compute rates and $/joules-per-token KPIs at query time with their assumptions shown. Normalise a vLLM series only after it appears in a captured `/metrics` of the deployed version (P1-OPS-10). See P1-EFF/HLT/OOM/HOST.
- **Diagnostic snapshots (D-024):** attached process agents capture PyTorch allocator metadata and Python thread stacks every 300 seconds by default, configurable with `snapshot_interval` / `GPULENS_SNAPSHOT_INTERVAL` or disabled with `snapshot_interval=None`. Keep these captures distinct from lightweight samples; only the designated vLLM owner includes endpoint metrics in its snapshots. Measure snapshot overhead and volume on hardware. See P1-AG-19.
- **Schema changes**: sample rows and snapshot docs carry `v` (`model.SCHEMA_VERSION`). Additive changes keep the version; breaking changes bump it and the collector must accept both during transition.
- **UI**: keep it framework-free Web Components with Shadow DOM; colours via `--gl-*` variables; every chart needs hover tooltips and a legend for ≥ 2 series; sequential (blue ramp) for heat maps — never rainbow.
- **Tests**: every new endpoint/driver/capture gets a pytest using the fake backend or simulator. Hardware-only code paths get a `@pytest.mark.hardware` test that is skipped in CI.
- **Hardware validation** results (amdsmi version, ROCm version, `gpulens probe` output) go into `designs/hw-validation.md`.

## Good first tasks (from the roadmap)

1. P1-OPS-05 — run `gpulens probe` on an MI300X/MI355X box, fix `backends/amd.py` field mapping, record results.
2. P1-AG-09 — populate `kv_pool_bytes` for vLLM so right-sizing reports GiB on real hardware.
3. P1-AG-07 — redact secrets in captured command lines.
4. P1-COL-06 — idempotent ingest (dedupe by object key).
5. P1-OPS-07 — select and validate the Iceberg catalog/query integration.
