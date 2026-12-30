# GPU Lens — Architecture & Design

> Status: Phase 1 (POC). Audience: engineers (and Claude Code) implementing GPU Lens.
> Companion docs: [roadmap.md](roadmap.md) (what to build, in order) · [decision.md](decision.md) (why).
> Storage target: ClickHouse hot store + Iceberg archive (D-013). The current implementation is still a SQLite + MinIO prototype; see the roadmap for the migration work.
> Sampling target: 5-minute baseline with configurable growth-based adaptive sampling (D-014, D-015); attached processes also capture full allocator/thread snapshots every 5 minutes by default, independently of lightweight samples (D-024).
> Ingest and metadata target: direct asynchronous agent-to-collector ingestion without Kafka unless later measurements justify it; deterministic client-side upload jitter; immutable snapshot objects in MinIO with ClickHouse references; versioned GPU topology in ClickHouse (D-017–D-019).
> Packaging target: independently installable agent SDK, separate from collector and read API/UI deployment (D-020).
> Multi-worker target: each worker attaches after process startup and emits only its own process records; one node agent emits device-level rows (D-021).
> Physical topology target: Phase 2 adds AMD/NVIDIA provider-backed placement discovery where supported; configured environment and inventory mappings remain fallbacks (D-022).
> vLLM observability target: collect logical-engine KV-cache capacity/occupancy and request pressure separately from device/process metrics, with one scrape owner per engine and an independent configurable cadence (D-023).

## 1. Problem

GPU memory problems on shared AMD Instinct / Helios infrastructure are invisible at the level people need:

- **Leaks** grow slowly until a process (or its neighbour on the same GPU) dies with OOM.
- **Over-reservation**: vLLM pre-allocates ~90% of a GPU (`--gpu-memory-utilization`) for its KV cache. The driver reports the GPU as full even when most of the KV pool sits empty, so small models can't be co-located and expensive GPUs are under-used.
- **No fleet view**: `amd-smi` / `nvidia-smi` show one host at a time. Nobody can see what is happening across a tray or a rack, or connect one process's behaviour to the hardware it runs on.

## 2. What GPU Lens does

1. **Samples** GPU and process metrics on a 5-minute baseline (configurable to 10 minutes), including driver memory, optional framework allocator and vLLM KV-cache metrics, and GPU power where the backend supports it. When sustained GPU-memory growth is detected, adaptive sampling temporarily increases the metric sampling frequency for the affected process/GPU and returns toward baseline when stable.
2. **Captures allocation maps and thread maps** — point-in-time details about live allocations and process threads — on demand, on configured triggers, and on OOM, not on every metric interval.
3. **Tags everything with physical location** (cluster → rack → tray → slot → host → GPU → process), so single-process data rolls up to tray and rack views.
4. **Shows it** as drill-down heat maps (rack → tray → GPU → process) with findings: leak suspects with time-to-OOM, vLLM right-sizing with GiB recoverable, hot GPUs.

Explicit non-goal: GPU Lens does **not** dump GPU memory *contents* (see decision D-001).

## 3. Architecture

```mermaid
flowchart LR
  subgraph Node["GPU node (AMD Instinct / Helios tray)"]
    direction TB
    W1["Workload process<br/>PyTorch / vLLM"]
    A1["In-process agent<br/>gpulens.attach()"]
    A2["Node agent<br/>gpulens agent --mode node"]
    BE["GpuBackend<br/>AMD (amdsmi) · NVIDIA (NVML) · Fake"]
    SP[("Local spool<br/>(sink unreachable)")]
    W1 --- A1
    A1 --> BE
    A2 --> BE
    A1 -. fallback .-> SP
    A2 -. fallback .-> SP
  end

  subgraph AgentPkg["GPU workload environment"]
    SDK["GPU Lens agent SDK<br/>separate lightweight package"]
  end

  subgraph Ingest["Ingest tier"]
    C["Async collector<br/>agent stream / ingest endpoints<br/>validate → bounded queue → batch"]
  end

  subgraph Storage["Storage tier"]
    H[("Hot DB — current/recent queries<br/>ClickHouse")]
    O[("Iceberg sample archive<br/>on object storage")]
    S[("MinIO<br/>immutable snapshot JSON objects")]
  end

  subgraph Serve["Serving tier"]
    API["Backend API<br/>/api/v1/* (read-only)"]
    MFE["Micro-frontend<br/>&lt;gpu-lens-app&gt; web components"]
    HOST["Customer portal / Grafana / notebooks"]
  end

  A1 -- "async HTTP stream / batched uploads" --> C
  A2 -- "async HTTP stream / batched uploads" --> C
  SP -. "gpulens import" .-> C
  C -- "batched metrics + snapshot index + topology" --> H
  C -- "sample history" --> O
  C -- "snapshot documents" --> S
  API -- "recent queries" --> H
  API -- "snapshot fetch / diff via object key" --> S
  API -- "long-range query via selected engine" --> O
  MFE -- "REST" --> API
  HOST -- "embeds" --> MFE
```

### Sequence: OOM capture

```mermaid
sequenceDiagram
  participant P as Workload (PyTorch)
  participant A as In-process agent
  participant C as Collector
  participant H as Hot DB
  participant O as Archive (Iceberg + object storage)
  P->>P: torch.OutOfMemoryError raised
  P->>A: sys.excepthook / threading.excepthook
  A->>A: torch.cuda.memory._snapshot() → summarize sites/segments, dump threads
  A->>C: PUT /ingest/snapshots/.../<ts>-oom.json.gz
  A->>C: flush buffered samples
  C-->>A: accepted after the configured durable-acceptance point (or 503 → agent spools locally)
  C->>S: persist immutable snapshot document
  C->>H: insert snapshot index with stable object key + sample rows (batched)
  C->>O: archive sample history
  Note over P: original excepthook runs, process exits as before
```

## 4. Components

### 4.1 GpuBackend (vendor abstraction) — `src/gpulens/backends/`

One small interface; everything vendor-specific stays behind it.

```python
class GpuBackend(ABC):
    vendor: str

    def devices(
        self,
    ) -> list[
        DeviceInfo
    ]: ...  # index, uuid, name, pci_bus, total/used bytes, partitions, platform{}
    def processes(self) -> list[ProcessMem]: ...  # pid, gpu_index, used_bytes, name
```

| Backend | Library | Notes |
|---|---|---|
| `amd` (primary) | `amdsmi` (ships with ROCm) | API differs across ROCm releases (process list = handles vs dicts; MB vs bytes) → all calls defensive. Reports compute partition (SPX/CPX) and memory partition (NPS1/NPS4) because they matter for co-tenancy. |
| `nvidia` | `nvidia-ml-py` (NVML) | Passes through `nvmlDeviceGetPlatformInfo` (chassis serial, slot, tray index) on rack-scale systems. |
| `fake` | — | Deterministic; used by tests, CI and demos. |

Selection: `GPULENS_BACKEND=amd|nvidia|fake|auto` (auto tries AMD first).

### 4.2 Location resolver — `src/gpulens/topology.py`

Per field, first non-empty wins: **env** (`GPULENS_CLUSTER/RACK/TRAY`, populated from K8s node labels via downward API) → **inventory file** (`GPULENS_INVENTORY`, TOML keyed by hostname, optional `slots` per GPU index) → **platform-reported** (NVML today; AMD TBD) → `"unknown"`. See decision D-006.

In Phase 2, add provider-backed physical topology discovery for AMD and NVIDIA where supported by the provider's software/platform interfaces (D-022). The node agent reports hostname/host identity and GPU UUID/PCI identity; a supported provider integration may enrich those with authoritative chassis/rack, tray, and slot placement. Hostname and GPU identifiers alone are not sufficient to infer physical placement. Keep environment and inventory configuration as fallback sources, and leave fields `unknown` rather than guessing when no authoritative mapping is available. Store discovered assignments through the existing effective-dated topology model so moves preserve historical placement.

### 4.3 Captures — `src/gpulens/capture/`

| Capture | Source | Cost | When |
|---|---|---|---|
| Device + per-process memory, GPU power when supported | GpuBackend | cheap | 5-minute baseline; faster for affected targets while adaptive sampling is active |
| Allocator stats (reserved / allocated / peak / retries) | `torch.cuda.memory_stats` (works on ROCm builds) | cheap | every process metric sample, in-process only |
| vLLM engine metrics (KV-cache capacity and used bytes/occupancy; running/waiting and supported preemption/eviction signals) | Version-supported vLLM `/metrics` and validated cache configuration/capacity source | cheap | independent configurable cadence; one scrape owner per logical engine |
| Allocation map (segments, top allocation sites, fragmentation) | `torch.cuda.memory._snapshot()` with `_record_memory_history` | expensive | every 5 minutes in attached process mode by default, plus on demand and snapshot triggers |
| Thread map | `sys._current_frames` (in-process) / `py-spy dump` (external) | medium | every 5 minutes in attached process mode by default, plus on demand and snapshot triggers |
| Raw allocator pickle (optional) | same snapshot | large | opt-in; opens in pytorch.org/memory_viz |

**Memory metric meanings.** Driver-reported `proc_used_bytes` is total device memory attributed by the driver to a process; it is not the KV-cache size. PyTorch allocator `reserved_bytes` and `allocated_bytes` are framework allocator measurements and may not account for every vLLM/runtime allocation. `gpu_memory_utilization` is the configured fraction/limit used during vLLM startup, not measured reserved bytes or KV-cache capacity. The KV cache is a portion of vLLM's GPU memory; report its pool capacity and occupied bytes (or occupancy fraction) from vLLM-specific measurements. Only derive occupied bytes as `occupancy_fraction * pool_capacity_bytes` when both values have compatible, validated scope.

**Sampling and delivery are separate.** Device/process sampling uses `interval` (default 300 seconds); when explicitly enabled for one engine owner, vLLM `/metrics` sampling uses an independent `vllm_interval` (default 10 seconds). The periodic flusher runs independently at `flush_every` (default 60 seconds), so several timestamped vLLM observations can be batched without downsampling or being delayed until the next device sample. D-015 adaptive sampling remains unimplemented. Use 10 seconds for RunPod validation, then choose the production cadence after measuring detection usefulness and overhead.

**Diagnostic snapshot cadence.** In process mode, full allocator and thread snapshots run every 300 seconds by default, independently of lightweight metric samples and flushing. Configure `snapshot_interval` in seconds or `GPULENS_SNAPSHOT_INTERVAL`; pass `snapshot_interval=None` to disable periodic snapshots. Manual snapshots, SIGUSR2, OOM, pressure, and growth triggers remain available. Periodic snapshots begin after the configured interval, not immediately at attach. Every attached worker captures its own process snapshot, so multi-worker deployments should measure snapshot volume and overhead.

**Engine ownership and aggregation.** vLLM endpoint metrics are engine-scoped unless their labels establish a narrower worker/GPU scope. Enable scraping on exactly one selected process per logical engine with `gpulens.attach(vllm_metrics_owner=True, ...)`; in a worker integration, select that owner explicitly (for example, the designated rank) and leave scraping disabled in other workers. Set a stable `vllm_engine_id` when the endpoint identity is not sufficient. The sampler preserves all metric labels in `vllm_metrics_json` and does not sum across them. Scalar summary fields are populated only when the endpoint exposes exactly one matching series; ambiguous multi-series metrics remain available in the raw labeled payload and their scalar summary is null until metric semantics are validated. Engine rows have `kind="engine"` and carry the resolved host/location plus engine identity. The designated owner's full snapshots also include the labeled `/metrics` series and normalized cache/request summary; non-owner worker snapshots do not scrape the shared endpoint. This is explicit configuration, not automatic leader election; deployment must avoid enabling more than one owner for an endpoint. The node agent's `--device-only` mode still skips process enumeration and does not itself scrape vLLM endpoints (P1-AG-17 remains partial).

**Node-agent engine discovery (D-025, P1-AG-20).** Before P1-AG-20, `gpulens agent --mode node` never scraped vLLM: the CLI did not set `vllm_metrics_owner`, and `GPULENS_VLLM_*` variables were read only by `attach()`. Implemented behavior (`capture/vllm.discover_engines`, `Agent.sample_engines_once`), run on its own thread every `vllm_interval` with a fresh process listing so new engines are found without waiting for the baseline sample:

1. From the process rows of a sample, take every PID classified `vllm` (e.g. NVML reports `VLLM::EngineCor`).
2. Walk `PPid` to the **engine root**: the top-most ancestor whose command line is vLLM (`vllm serve`, `vllm.entrypoints.*`, `dynamo.vllm`). Group child PIDs and their GPU UUIDs under that root.
3. Read flags from the root's own command line with `procinfo.vllm_flags(root, depth=1)` (processes above the root are not vLLM; a wrapper's `--port` must not leak in): `--port`, `--host`, `--gpu-memory-utilization`, `-tp/--tensor-parallel-size`, `-pp`, `--data-parallel-size`, model / `--served-model-name`.
4. Engine identity = `(machine_id, root_pid, root_start_ticks)` (`/etc/machine-id`; field 22 of `/proc/<pid>/stat`). A restart is a new engine.
5. Scrape `http://<host or 127.0.0.1>:<port>/metrics` once per root per `vllm_interval`; an entrypoint without `--port` uses vLLM's own default 8000, and the URL scraped is recorded in `vllm_metrics_url`. If no vLLM entrypoint is visible the row has status `no_endpoint` and no URL is guessed. Skip engines where any pid from GPU process to root has an attached-owner marker `<pid>.vllm-owner` in `GPULENS_RUNTIME_DIR` (default `/tmp/gpulens/`), written by `attach(vllm_metrics_owner=True)`.
6. Emit one `kind="engine"` row per attempt with `vllm_scrape_status`, root identity, `engine_gpu_uuids`, `model_name` (from the `model_name` label, else flags), flags, and the summarized series. Failures produce a row with status and null metrics, never silence.

CLI: `--vllm/--no-vllm` (default on in node mode, off with `--device-only`), `--vllm-interval` (default 10 s), `--vllm-metrics-url` (single-engine override: scraped instead of the root's port; root fields are attached when exactly one engine is discovered). `GPULENS_VLLM_INTERVAL`, `GPULENS_VLLM_METRICS_URL`, `GPULENS_VLLM_ENGINE_ID` fill unset flags, and `GPULENS_VLLM_METRICS_OWNER=false` disables discovery; flags win. `vllm_metrics_owner=True` with `mode="node"` is rejected.

**Capacity gap.** KV pool bytes per engine are now derived from the model's `config.json` × `kv_capacity_tokens` (P1-AG-09, D-031, proposed until the RunPod comparison with vLLM's startup log). The vLLM `/metrics` implementation records occupancy fraction, request gauges, and the preemption counter (`vllm:num_preemptions_total`, with fallback to older `vllm:num_preemptions`) when each has an unambiguous series. A RunPod test on vLLM 0.34.0 confirmed these names and labels (`engine`, `model_name`); idle values were zero after one short request. `kv_capacity_tokens` (P1-AG-22) records the pool size in tokens from `vllm:cache_config_info`. `kv_pool_bytes` and `kv_used_bytes` remain null until a supported vLLM version's metrics or a validated capacity source provides pool size; `gpu_memory_utilization` is not used as a substitute.

### 4.4 Agent — `src/gpulens/agent.py`

The agent SDK is a separately installable, dependency-light package used inside model-serving environments. It must not require the collector, API, UI, or server-only dependencies. It communicates with the collector through the versioned ingest contract; its endpoint and sampling configuration are supplied by arguments or environment/config. Call `gpulens.attach()` once from each worker's startup hook after the worker process is created. Process mode emits that worker's process rows, allocator metrics, and snapshots, but no separate device rows. Select exactly one process per vLLM engine as its endpoint-metrics owner; other workers still emit their own process rows.

Modes (same output schema):

- **process** — `gpulens.attach()` or `python -m gpulens.run script.py`. Adds allocator stats, allocation sites, OOM hook, `SIGUSR2` handler and a marker file `/tmp/gpulens/<pid>.agent`.
- **node** — `gpulens agent --mode node` (DaemonSet / systemd). Samples every GPU process from the driver side; no code change in workloads. Use `--device-only` when in-process workers emit their own process rows.

Snapshot triggers: `manual` (API call / CLI), `signal` (SIGUSR2), `threshold-pressure` (device used ≥ 92%), `threshold-growth` (allocator +20% over the last 30 samples), `oom`. Cool-down 300 s per pid.

For multi-worker model servers, start one node agent per host with `--device-only`, then attach the SDK in each worker process after worker startup. This yields host-level device rows once per interval and worker-specific process/allocator rows without relying on process election. Without attached workers, ordinary node mode continues to emit both device and process rows. A pre-fork master should not call `attach()` as a substitute for worker startup hooks.

Rules: the agent must never crash or block the host process (all work on a daemon thread, every exception caught); on sink failure write to the local spool, never drop silently.

### 4.5 Async collector — `src/gpulens/server/collector.py`

- Endpoints: `PUT /ingest/{key}` (agent objects, key = storage key), `POST /v1/samples` (JSON array or NDJSON, optionally gzip), `POST /v1/snapshots` (JSON doc), `POST /v1/flush`, `GET /healthz`, `GET /v1/stats`. A long-lived asynchronous agent stream is an alternate transport to batched HTTP uploads.
- The agent library performs network I/O on a bounded background worker and spools locally on failure; it must never block or crash the workload process. In Phase 1, the collector writes directly to storage without Kafka, batches metric inserts into ClickHouse, archives sample history to Iceberg, and writes snapshot documents to MinIO.
- Agents derive a repeatable upload phase from a stable, non-secret identity and the configured sample interval. Stagger initial and periodic uploads without registering with the collector. Batch all samples owned by a node agent into one request; use bounded retry backoff with randomness. Jitter is burst reduction, not a hard concurrency guarantee.
- Snapshot processing writes the immutable MinIO object and then indexes its metadata and stable object key in ClickHouse. Use deterministic keys and idempotent writes; define reconciliation for an object written without an index row. Return success only after the documented durable-acceptance point; if storage cannot accept data, return backpressure and let the agent retry from its spool.
- GPU inventory and topology assignments live in ClickHouse as effective-dated/versioned records. Moves append a new assignment; historical samples and assignments are not rewritten. Expose a latest-topology query for current dashboards and resolve historical placement at the sample timestamp.
- Handlers validate and enqueue into a bounded queue. Workers batch storage writes off the event loop. Kafka is not part of the planned architecture (D-018); the direct collector queue, agent spool, retry, and recovery path must be sized and load-tested.
- Backpressure: queue full → `503` + `Retry-After: 5`; agents spool locally and retry/replay.
- Retention: hot ClickHouse sample/index retention is configurable and capacity-tested. Iceberg sample history and MinIO snapshot-object retention follow explicit archive policies; do not delete objects while ClickHouse index entries still reference them.
- Auth today: optional shared bearer token (`GPULENS_COLLECTOR_TOKEN`). Replaced in Phase 3.

### 4.6 Storage

**Hot DB (current/recent, queryable)** — ClickHouse is the target implementation of the `HotStore` contract in `src/gpulens/hotdb/base.py`. The current `SqliteHotStore` is a local prototype, not the enterprise target. Define the query and schema contract around the API's actual heat-map, timeline, findings, and snapshot-index workloads; do not assume generic portable SQL will map efficiently to ClickHouse.

**Sample archive (durable, long-term)** — Iceberg tables on object storage are the target for sample history. Select the catalog and query engine, then design commit/batching, partitioning, retention, and recovery behavior before implementing archive writes or long-range API queries.

**Snapshot archive** — MinIO stores immutable compressed JSON documents (allocation maps, thread maps, and optional raw allocator snapshots). ClickHouse stores searchable snapshot metadata plus a stable object key. The API uses the key to retrieve the object; do not store a public or expiring URL as the reference.

**GPU inventory and topology** — ClickHouse stores versioned GPU identity and effective-dated rack/tray/slot assignments. Assignment changes append history and feed a latest-state view. Metric samples retain the resolved topology/version at capture time, so moving a GPU does not relabel old telemetry.

```
Iceberg sample table: partitioning and physical layout to be designed
snapshots/date=YYYY-MM-DD/host=<host>/pid=<pid>/<epoch_ms>-<reason>.json.gz
snapshots/.../<epoch_ms>-<reason>.torch.pickle                           # optional raw allocator snapshot
```

### 4.7 Backend API — `src/gpulens/server/api.py`

Read-only REST over the hot DB (+ archive for snapshot bodies). CORS configurable (`GPULENS_CORS_ORIGINS`) so the micro-frontend can be hosted elsewhere.

| Method & path | Returns |
|---|---|
| `GET /api/v1/range` | min/max timestamps available |
| `GET /api/v1/hierarchy?start&end` | GPU inventory and topology effective for the requested time range |
| `GET /api/v1/heatmap?level=rack\|tray\|gpu\|process&metric=pressure\|demand\|idle&buckets&start&end&rack&tray&gpu_uuid` | rows × time-buckets matrix, plus max/last per row |
| `GET /api/v1/process/{host}/{pid}/timeline?start&end&gpu_uuid` | per-sample series for one process |
| `GET /api/v1/findings?start&end` | `leaks[]`, `vllm_rightsizing[]`, `hot_gpus[]` |
| `GET /api/v1/snapshots?host&pid` | snapshot index |
| `GET /api/v1/snapshot?key` | full snapshot document retrieved by its stable object key |
| `GET /api/v1/snapshot/diff?a&b` | per-allocation-site growth between two snapshots |

### 4.8 Micro-frontend — `src/gpulens/server/static/gpulens-elements.js`

Framework-free Web Components with Shadow DOM: `<gpu-lens-app>`, `<gpu-lens-heatmap>`, `<gpu-lens-findings>`, `<gpu-lens-process>`. A host portal embeds with one script tag + one element (`api="https://…"`); components talk through DOM `CustomEvent`s (`gl-drill`, `gl-open-process`); theming through `--gl-*` CSS custom properties; light/dark aware. See decision D-008.

## 5. Data model

### 5.1 Sample row (one per device, one per process×GPU, every interval)

| Column | Meaning |
|---|---|
| `ts` | epoch seconds |
| `cluster, rack, tray, slot, host, node, pod` | location |
| `vendor, gpu_index, gpu_uuid, gpu_name, gpu_total_bytes, gpu_used_bytes` | device (driver view) |
| `gpu_power_watts` | optional device power reading when supported by the backend |
| `compute_partition, memory_partition` | SPX/CPX, NPS1/NPS4 (AMD) or MIG |
| `kind` | `device` or `process` |
| `pid, proc_name, workload` | workload ∈ `vllm`, `torch`, `other` |
| `proc_used_bytes` | driver-reported for this process |
| `alloc_reserved_bytes, alloc_allocated_bytes, alloc_peak_bytes, alloc_retries` | allocator (in-process mode only) |
| `kv_usage_frac, kv_pool_bytes, gpu_mem_util_setting` | vLLM. On engine rows `kv_pool_bytes = kv_capacity_tokens × kv_bytes_per_token` and `kv_used_bytes = kv_usage_frac × kv_pool_bytes` (P1-AG-09, D-031; estimates until validated) |
| `kv_bytes_per_token, kv_bytes_source` *(engine rows, D-031)* | engine-wide bytes per token from the model's local `config.json`; source `config`, or why unknown: `no_capacity`, `no_model`, `no_config`, `bad_config`, `unknown_dtype`, `unsupported:<reason>` |
| `idle_bytes` *(derived at ingest)* | held but unused: `(1-kv_usage)×kv_pool` for vLLM, else `reserved−allocated` |
| `kv_capacity_tokens` *(P1-AG-22)* | `num_gpu_blocks × block_size` from the `vllm:cache_config_info` labels; exact, no model config needed. Null when the series is missing, a label is absent or not a positive integer, or several series are present (one per data-parallel engine; not summed) |
| `vllm_scrape_status` *(engine rows, D-025)* | `ok`, `refused`, `timeout`, `http_<code>`, `no_vllm_metrics`, `parse_error`, `unreachable` (other network errors), `no_endpoint` (no entrypoint/port visible, or malformed override URL) |
| `vllm_metrics_url` *(engine rows)* | URL scraped on that attempt; null for `no_endpoint` |
| `engine_root_pid, engine_root_start, engine_gpu_uuids, model_name` *(engine rows; root fields set by node discovery)* | engine identity and engine → GPU mapping; `engine_gpu_uuids` is a JSON array |
| `slurm_job_id, slurm_step_id` *(planned, D-027)* | Slurm attribution when known |

**Do not sum `gpu_used_bytes` across rows.** The device value is repeated on every process row of the same GPU and timestamp; take device memory from `kind="device"` rows (or one row per `gpu_uuid, ts`).

### 5.2 Snapshot document and index

The immutable document is stored in MinIO. Its ClickHouse index row includes `ts`, `loc`, `pid`, `proc_name`, `reason`, schema version, and a stable `object_key` used by the API to fetch the body.

`ts, loc{…}, pid, proc_name, cmdline[], workload, reason, devices[], process_mem[], allocator[], segments[{device, segments, reserved_bytes, allocated_bytes, inactive_bytes, largest_free_block, fragmentation}], top_sites[{stack[], bytes, blocks}], threads[{name, stack[]}], kv{}, versions{}, notes[]`.

### 5.3 GPU inventory and topology history

GPU identity records and location assignments (cluster/rack/tray/slot/host) are stored in ClickHouse as versioned, effective-dated rows. A relocation appends a new assignment with its effective time; a current-state view selects the latest applicable assignment. Samples preserve their capture-time location and assignment version. Inventory synchronization and the API's historical/current hierarchy semantics are implementation tasks in the roadmap.

### 5.4 Metrics shown in heat maps

| Metric | Definition | Rack/tray/GPU aggregation | Why |
|---|---|---|---|
| **pressure** | `gpu_used / gpu_total` (driver) | max over GPUs in the cell | what ops sees today |
| **demand** | `(proc_used − idle) / gpu_total` | Σ bytes / Σ capacity | memory really doing work |
| **idle** | `idle / gpu_total` | Σ bytes / Σ capacity | the right-sizing opportunity |

The demo story is the gap between **pressure** (~90%) and **demand** (~40%).

### 5.4a GPU memory map composition

The driver (NVML / amdsmi) reports device total/used and one opaque number per process. A per-GPU memory map is composed from several sources, never from memory contents (D-001):

```
GPU total
├── free
├── driver/context overhead   = device used − Σ process used
├── vLLM engine process(es)   (driver: one number per process)
│   ├── weights               startup log / model config (params × dtype bytes ÷ TP)
│   ├── workspace             remainder: activations, CUDA/HIP graphs, buffers
│   └── KV pool               kv_capacity_tokens × bytes_per_token ÷ TP
│       ├── in use            kv_usage_frac × pool
│       └── idle              (1 − kv_usage_frac) × pool
└── other processes           driver bytes; with attach(): allocated / cached-free / fragmented
```

`bytes_per_token = 2 × num_layers × num_kv_heads × head_dim × kv_dtype_bytes` from the model's `config.json` (latent-attention models need an architecture-specific formula). Per-rank KV heads = `max(1, num_kv_heads ÷ TP)`. Example (RunPod, A40 48.3 GB, Mistral-7B bf16): driver showed 45.96 GB device used and 45.34 GB for `VLLM::EngineCor`, flat across 21 samples; an estimated ~14.5 GB weights, ~1–3 GB workspace, ~28 GB KV pool at 128 KiB/token. Only vLLM metrics can split the pool into used and idle.

### 5.4b Request rows (planned, D-028)

`kind="request"`: `ts_start, ts_end, engine_id, request_id, flow_id, model_name, prompt_tokens, output_tokens, cached_tokens, kv_bytes_est`. Source: vLLM OpenTelemetry traces or gateway logs carrying the OpenAI `usage` object. No prompt or completion text is stored. Joined to engine rows by `engine_id` and time to attribute KV in use, KV byte-seconds, and shared overhead to flows.

### 5.5 Adaptive sampling

The normal metric interval is 5 minutes (user-configurable to 10 minutes). With adaptive sampling enabled by default, sustained growth in process allocator bytes—or driver-reported process memory when allocator metrics are unavailable—temporarily shortens the metric interval for the affected process/GPU. Once growth stabilizes, sampling backs off gradually to the configured baseline. Users can configure the growth policy and minimum interval. The implementation must bound per-target rates and use hysteresis; exact thresholds and interval floors are set and tested in P1-AG-14. Faster samples do not trigger full allocation maps or thread maps unless an independent snapshot trigger fires.

## 6. Analysis

- **Leak suspects** — per (host, pid, gpu): least-squares slope of allocator `allocated` bytes (fallback: driver bytes) over the window, computed from SQL sums (portable). Flag if slope ≥ 0.5 GiB/h, r² ≥ 0.8, span ≥ 10 min. Time-to-OOM = free bytes on that GPU ÷ slope. Severity high if < 24 h.
- **vLLM right-sizing** — peak KV usage `p` over the window; keep `p + 10%` headroom of the pool, release the rest; suggested `--gpu-memory-utilization` rounded **up** to 0.05. Requires `kv_pool_bytes` (see open question Q-3).
- **Hot GPUs** — latest-bucket driver pressure ≥ 93%.
- **Snapshot diff** — per allocation-site byte delta between two snapshots of a process; the top positive delta is the leak's source line.

### 6.1 Findings catalog (D-026, planned unless marked)

| Finding | Signal | Scope | Recommendation |
|---|---|---|---|
| Leak *(implemented)* | allocator/driver growth trend | process | allocation site with largest growth |
| Over-reserved KV *(implemented; needs pool size)* | KV peak ≪ pool, sustained | engine | lower `--gpu-memory-utilization` |
| KV saturation | occupancy ≈ 1, waiting > 0, preemptions rising | engine | add replica, raise memory setting, or lower `--max-model-len` |
| KV retention (D-030) | occupancy high with running = waiting = 0 for N min | engine | investigate request lifecycle; gated on Q-9 |
| Fragmentation (D-030) | `reserved − allocated` grows, `allocated` flat | process | allocator configuration or allocation-shape fix |
| Over-sharded engine | load fits a smaller TP with headroom | engine | more replicas at lower TP |
| Rank imbalance | one GPU of an engine/job consistently hotter or throttled | engine / job | rebalance stages; check hardware |
| Idle GPU allocation | allocated GPUs with near-zero activity | job | notify owner and scheduler |
| Starved GPU | memory held, compute low | job | input pipeline / I/O |
| Communication-bound | high NVLink/xGMI traffic, low compute | engine / job | lower TP or tighter placement |
| Peak spike | short peaks far above steady state | process / job | micro-batch or checkpointing for that phase |

Each finding records threshold, minimum duration, evidence window, confidence, and estimated saving.

### 6.2 Intelligence outputs

- **Users:** findings with the exact setting to change and expected effect; next run compared with the previous one.
- **Slurm (D-027):** reports → `job_submit` advisory hints → placement hints → enforcement only after validated precision.
- **Model owners (D-029):** per-model-version cost profile, usage profile, design hints as hypotheses, version comparison.
- **Flows (D-028):** per-flow KV in use, KV byte-seconds, token share, prefix-cache hit rate; in-flight flows listed on snapshots.

## 7. Deployment (Phase 1)

The target deployment runs ClickHouse, an object store plus the selected Iceberg catalog/query integration, and the collector/API. Agents point at `http://collector:8686`. The existing compose stack is a SQLite + MinIO prototype and must not be mistaken for the target deployment. Production deployment details are tracked in the roadmap.

## 8. Security & privacy (Phase 1 posture)

- No tensor contents, ever (D-001). Snapshots contain file names, line numbers, function names and command lines — treat as **internal-confidential**; command lines may contain secrets → redact flags matching `(?i)(token|key|secret|password)` before upload (roadmap task P1-AG-07).
- Collector: optional shared token; API: read-only, no auth. Real authn/authz is Phase 3.
- Request rows (D-028) hold counts, timings and identifiers only, never prompt or completion text. Slurm mapping (D-027) retains only `SLURM_JOB_ID` / `SLURM_STEP_ID` from a process environment.
- Agent needs no root for in-process mode; node mode needs access to `/dev/kfd` / `/dev/dri` (AMD) or NVML, and `CAP_SYS_PTRACE` only for `py-spy` thread dumps.

## 9. Open questions

| # | Question | Who can answer |
|---|---|---|
| Q-1 | How does Helios expose rack / tray / OAM slot to software (amdsmi, BMC/Redfish, inventory DB)? | HPE / AMD Helios contact |
| Q-2 | Which `amdsmi` API version ships with the target ROCm (process-list shape, bytes vs MB)? | validate with `gpulens probe` on hardware |
| Q-3 | Best way to get vLLM's KV pool size in bytes (startup log "GPU KV cache size", `cache_config_info` × block bytes)? | vLLM source / test on MI300X; working answer: D-031 (`config.json` × `cache_config_info` tokens), validated against the startup log on RunPod |
| Q-4 | vLLM V1 runs GPU work in worker subprocesses — confirm pid → API-server mapping for metrics scraping. | test on hardware |
| Q-5 | Do CPX / NPS4 partitions appear as separate devices in amdsmi process lists? | test on hardware |
| Q-6 | Which Iceberg catalog and query engine should back archive commits and long-range API queries? | evaluate operational fit and API query requirements before implementation |
| Q-7 | Which supported vLLM version/endpoint exposes KV-cache capacity, occupancy, and per-engine/per-GPU labels with validated semantics? | inspect versioned vLLM metrics and confirm on the RunPod workload |
| Q-8 | What production vLLM metric cadence meets the desired pressure-detection latency within acceptable CPU/network/storage overhead? | start RunPod validation at 10 seconds, measure on the workload, then record the production default |
| Q-9 | Does the deployed vLLM version count prefix-cached but unreferenced blocks in `kv_cache_usage_perc`? Gates the KV-retention finding. | vLLM source + RunPod test with prefix caching on/off |
| Q-10 | For V1 with `--api-server-count > 1` and `--data-parallel-size > 1`, which process is the engine root and how are DP engines labeled in `/metrics`? (RunPod: NVML showed `VLLM::EngineCor`, not the API server.) | RunPod / hardware test |
| Q-11 | Which Slurm mapping works on target clusters (cgroup v1/v2 path, environ access under the agent's privileges)? | test on a Slurm cluster |
| Q-12 | Is per-process compute utilization available from NVML/amdsmi inside containers on target platforms? | `gpulens probe` on hardware |
| Q-13 | Which token-efficiency and offload series does the deployed vLLM expose, under which names and flags (estimated FLOPs/read/write bytes, waiting-by-reason, KV-offload and fetch-pipeline counters)? | RunPod `/metrics` inventory (P1-OPS-10), vLLM release notes |
| Q-14 | Is DCGM profiling (`DRAM_ACTIVE`) or amdsmi UMC/HBM bandwidth available inside containers on target nodes, and at what overhead? | `gpulens probe` on hardware |
| Q-15 | How can XID / RAS events be collected without privileged access (kernel log, NVML events, amdsmi RAS events)? | hardware test, container permissions |
| Q-16 | How should host and cooling energy be allocated to GPUs for joules per token: a configurable factor, or the telegct PDU/CDU join? | owner decision; telegct C8/C9 data |
