# GPU Lens

**See what's really inside your GPUs: from one process up to a whole rack.**

GPU Lens attaches to GPU processes (AMD Instinct first; NVIDIA uses the same interface). It records memory over time and captures point-in-time **allocation maps**: which line of code holds how much GPU memory. It tags everything with its physical location (rack → tray → slot → GPU) and shows drill-down heat maps, so you can:

- **catch memory leaks before they cause OOM**, down to the source line, with an estimate of when the GPU fills up;
- **right-size vLLM**: find KV-cache pools reserved but mostly empty, and get the `--gpu-memory-utilization` value that frees memory for co-located models;
- **see contention** across a tray or rack before a big model freezes its small neighbors.

**Storage target:** ClickHouse for current/recent queries and Apache Iceberg on object storage for long-term sample history (see [D-013](designs/decision.md)). The checked-in full-stack prototype still uses SQLite and MinIO; migration is tracked in the roadmap.

![Process drill-down](docs/screenshot-process.png)

## Quick start (no GPU needed)

```bash
pip install -e ".[all]"
gpulens simulate --hours 6           # synthetic 2-rack Helios fleet with a leak and over-reserved vLLMs
gpulens serve --port 8686            # collector + API + UI
open http://localhost:8686/ui/
```

## On a GPU node

```bash
pip install -e ".[amd]"              # amdsmi ships with ROCm
gpulens probe                        # check devices, processes, resolved rack/tray
gpulens agent --mode node --store http://<collector>:8686
```

Inside a PyTorch / vLLM process (adds allocation sites + OOM capture):

```python
import gpulens

gpulens.attach(
    sink="http://<collector>:8686",
    vllm_metrics_owner=True,  # enable on exactly one process per vLLM engine
    vllm_interval=10,
    snapshot_interval=300,  # full allocator/thread snapshot every 5 minutes
)
gpulens.snapshot("before-inference")
# run inference
gpulens.snapshot("after-inference")
```

…or without changing code: `python -m gpulens.run train.py --your-args`.
Attached processes take a full allocator/thread snapshot every 5 minutes by default. Change
the cadence with `snapshot_interval` (seconds) or `GPULENS_SNAPSHOT_INTERVAL`; pass
`snapshot_interval=None` to disable periodic captures. Full snapshots also remain available
on demand via `gpulens.snapshot()` or `kill -USR2 <pid>`. The periodic timer starts after
the configured interval; call `gpulens.snapshot()` before and after a test for clear
comparison points.

These snapshots contain PyTorch allocator metadata and Python thread stacks—not tensor
contents, variable values, or a process virtual-memory map. A vLLM metrics owner includes
the labeled `/metrics` series and normalized cache/request summary in its snapshots. Raw
engine metrics are also sampled independently at `vllm_interval`; other workers should not
be designated owners. KV-cache capacity and used bytes remain unknown until validated for
the deployed vLLM version.

For `python -m gpulens.run ...`, `gpulens.attach()` reads these optional settings from the
environment: `GPULENS_VLLM_METRICS_OWNER` (`true`/`false`), `GPULENS_VLLM_METRICS_URL`,
`GPULENS_VLLM_ENGINE_ID`, `GPULENS_VLLM_INTERVAL`, and `GPULENS_SNAPSHOT_INTERVAL`.
Enable metrics ownership on exactly one process for each engine. Wrapping a vLLM server
attaches to the wrapped process; it does not automatically attach the SDK inside child GPU
workers, so their PyTorch allocator snapshots require an integration in each worker process.

Location comes from `GPULENS_RACK` / `GPULENS_TRAY`, or from an inventory file (`GPULENS_INVENTORY=examples/inventory.toml`).

### Multi-worker model servers

Call `gpulens.attach()` from each worker's startup hook after the worker process starts. Each attached process records only its own process/allocator data. Run one node agent per host to record device-level samples; use `--device-only` to avoid duplicating process rows:

```bash
gpulens agent --mode node --device-only --store ./gpulens-data
```

By default, in-process data is written to `./gpulens-data`; mount that directory into the container and ensure its runtime user can write to it. Configure `GPULENS_STORE` and `GPULENS_INTERVAL` in the workload environment, or pass `sink=` and `interval=` to `gpulens.attach()`. Do not attach only in a pre-fork server master; initialize the SDK in each worker.

To scrape vLLM's Prometheus-format `/metrics` endpoint, designate exactly one process per logical engine as the metrics owner. For example, in the selected worker's startup hook:

```python
gpulens.attach(
    vllm_metrics_owner=True,
    vllm_interval=10,  # initial collection cadence; tune after measuring overhead
    vllm_metrics_url="http://127.0.0.1:8000/metrics",  # optional if inferred/default is correct
    vllm_engine_id="mistral-engine",  # stable ID; optional
)
```

Other workers should call `gpulens.attach()` without `vllm_metrics_owner=True`. The metrics owner emits separate `kind="engine"` rows. Metric labels are retained; scalar summaries are set only for unambiguous series. KV pool capacity and used bytes remain unavailable until a version-supported capacity source is validated. vLLM metric samples are collected at `vllm_interval` and flushed independently at `flush_every` (60 seconds by default); neither requires a Prometheus server.

### Node agent: vLLM engines without code changes

`gpulens agent --mode node` discovers vLLM engines from the GPU processes it already sees
(e.g. `VLLM::EngineCore`), walks up to the engine's API server, reads `--port`/`--host`
from that process, and scrapes each engine once per `--vllm-interval` (default 10 s).
Every attempt writes a `kind="engine"` row with `vllm_scrape_status` (`ok`, `refused`,
`timeout`, `http_<code>`, `no_vllm_metrics`, `parse_error`, `unreachable`, `no_endpoint`),
so a broken scrape is visible as data. Engines that already have an attached
`vllm_metrics_owner` are skipped.

```bash
gpulens agent --mode node --interval 10                  # discovery on by default
gpulens agent --mode node --vllm-metrics-url http://127.0.0.1:8001/metrics  # one engine
gpulens agent --mode node --no-vllm                      # device/process rows only
```

`GPULENS_VLLM_INTERVAL`, `GPULENS_VLLM_METRICS_URL` and `GPULENS_VLLM_ENGINE_ID` set the
same options; `GPULENS_VLLM_METRICS_OWNER=false` turns discovery off.

## Current prototype stack (SQLite + MinIO)

```bash
docker compose -f deploy/docker-compose.yml up --build
# UI:     http://localhost:8687/ui/
# MinIO:  http://localhost:9001  (gpulens / gpulens-secret)
```

## Docs

- [designs/design.md](designs/design.md): architecture, data model, API
- [designs/roadmap.md](designs/roadmap.md): phases, milestones, tasks
- [designs/decision.md](designs/decision.md): scoping decisions
- [CLAUDE.md](CLAUDE.md): conventions for coding agents and contributors
