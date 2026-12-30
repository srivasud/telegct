# GPU Lens — Roadmap

> Phases build on each other. Each task has an ID so commits/PRs can reference it (e.g. `P1-COL-03`).
> Status legend: ✅ done in the POC code · 🟡 partial / needs hardware validation · ⬜ to do.
> Architecture: [design.md](design.md) · Rationale: [decision.md](decision.md)
> Storage decision D-013 selects ClickHouse hot + Iceberg archive. Existing SQLite + MinIO code is prototype-only; storage tasks below are not complete until implemented and tested against the target architecture.
> Sampling decisions D-014/D-015: 5-minute device/process baseline (configurable to 10 minutes) with growth-based adaptive sampling as the target; adaptive sampling is not implemented yet. vLLM engine metrics use an independent configurable cadence under D-023. Under D-024, attached processes also capture full allocation/thread snapshots every 5 minutes by default; measure overhead and artifact volume.
> Ingest decisions D-016–D-019: agents stream directly to the collector with deterministic client-side jitter; Kafka is not planned absent measured need. Snapshot JSON is stored in MinIO and indexed by stable object keys in ClickHouse; topology changes are versioned in ClickHouse.
> Packaging decision D-020: the agent SDK is a separately installable workload-side package; collector and read API/UI are independently deployable server components.
> Multi-worker decision D-021: each worker SDK emits its own process data; one node agent emits device rows. Complete and validate the local agent before starting collector integration, then build the viewer.
> Topology decision D-022: provider-backed AMD/NVIDIA physical placement discovery is planned for Phase 2 where supported; environment and inventory mappings remain fallbacks, and unknown placement must not be guessed.
> vLLM observability decision D-023: measure KV-cache capacity/occupancy and request pressure at engine scope, explicitly assign one scrape owner per engine, and sample on an independent configurable cadence. Initial scrape/10-second collection is implemented; capacity bytes and automatic duplicate-owner protection remain open.
> Proposed decision D-032: token-ops efficiency telemetry (cost per token, power/thermals, OOM prevention, CPU/NUMA) with a separate health cadence; facility cooling stays in the telegct collectors.
> Proposed decisions D-025–D-030: node-agent vLLM engine discovery with recorded scrape status; observe → explain → act findings catalog; Slurm job mapping with advisory-first recommendations; request/flow attribution from request records; model-owner cost report from runtime metrics; KV retention and fragmentation findings.

## Current execution order

1. Complete local GPU Lens agent behavior and multi-worker correctness (P1-AG-16); keep local output under `./gpulens-data` by default.
2. Implement vLLM engine-level capacity/occupancy and request metrics, single-owner scraping, and a separate configurable cadence (P1-AG-08/09/17/18); first fix node-mode discovery and scrape status (P1-AG-20/21/22), which the Nov 2026 RunPod run showed were missing; use 10 seconds for the initial RunPod vLLM-metrics test cadence and measure overhead/detection usefulness before selecting a production default.
3. Validate on a rented RunPod GPU with a small Mistral-7B ticket-classification fine-tune using only synthetic sample tickets; verify metric meaning, worker/engine deduplication, sampling timestamps/cadences, overhead, and local artifacts.
4. Implement and validate the asynchronous collector and target storage path.
5. Integrate and validate the dashboard/viewer against the collector and stored data.

Collector and viewer work are intentionally out of scope until the local agent, vLLM metric contract, and RunPod validation pass.

## Overview

| Phase | Goal | Storage | Exit criteria |
|---|---|---|---|
| **Phase 1 — POC** | Working end-to-end on real AMD Instinct hardware; demo-ready for the AMD GPU engineering team / HPE Helios contacts | Hot DB: **ClickHouse** for current/recent queries · Archive: **Iceberg tables on object storage**, plus immutable snapshot documents | Demo script M1.6 runs on an MI300X/MI355X node with vLLM + a co-located small model; leak and right-sizing findings correct |
| **Phase 2 — Pluggable data** | Support additional customer databases and object stores | Optional PostgreSQL/TimescaleDB or other validated hot stores · additional object-store/catalog integrations | Same API + UI work unchanged on ≥ 2 hot-DB drivers; driver conformance suite passes |
| **Phase 3 — Secure multi-tenant** | Safe to run for multiple teams/customers | unchanged | AuthN (OIDC) + AuthZ (RBAC scoped by cluster/rack/namespace) on collector + API |
| **Phase 4 — Scale & intelligence** | Fleet-scale and proactive | Scale-out ClickHouse and Iceberg operations | 1,000+ GPUs, alerting, OOM forecasting |

---

## Phase 1 — POC (AMD-first, vendor-neutral interfaces)

### Milestones

| # | Milestone | Done when |
|---|---|---|
| M1.1 | Agent core | `gpulens probe` and `gpulens agent --mode node` run on an AMD node and produce correct sample rows |
| M1.2 | Async collector + storage | Agents asynchronously stream to the collector without blocking workloads; samples are queryable in ClickHouse and archived to Iceberg; snapshot JSON is stored immutably in MinIO and indexed by stable key in ClickHouse |
| M1.3 | Backend API | All `/api/v1/*` endpoints from design.md §4.7 return correct data from the hot DB |
| M1.4 | Micro-frontend | Rack → tray → GPU → process drill-down heat maps; process timeline; snapshot view + diff; findings panel |
| M1.5 | Packaging & deploy | `docker compose up` brings up ClickHouse, the Iceberg object-store/catalog/query integration, collector, and API; K8s manifests for node agent DaemonSet |
| M1.6 | Hardware demo | Scripted demo on real MI300X/MI355X: vLLM over-reservation found, injected leak found with correct source line |

### Data tiers in Phase 1

| Tier | Tech | Holds | Retention | Written by | Read by |
|---|---|---|---|---|---|
| Current/recent (hot) | ClickHouse | sample rows, snapshot index/object keys, versioned GPU inventory and topology assignments | Initial retention target to be capacity-tested; configurable | collector/topology sync | API |
| Long-term (archive) | Iceberg tables on object storage; MinIO snapshot objects | sample history in Iceberg; full snapshot documents and optional raw allocator snapshots as immutable objects | Define with retention and recovery requirements; preserve referenced objects | collector/archive worker | API via selected query engine; API fetches snapshots by object key |
| Edge spool | local dir on GPU node (`/tmp/gpulens/spool`) | objects the agent could not deliver | until replayed | agent | `gpulens import` |

### Tasks

#### Agent (`src/gpulens/agent.py`, `capture/`, `backends/`)

| ID | Task | Acceptance criteria | Status |
|---|---|---|---|
| P1-AG-01 | `GpuBackend` interface + `fake` backend | Interface in `backends/base.py`; fake backend used by all tests | ✅ |
| P1-AG-02 | AMD backend (`amdsmi`) | Devices (uuid, BDF, VRAM total/used, compute+memory partition) and per-process VRAM correct vs `amd-smi` CLI on MI300X | 🟡 written defensively, **validate on hardware** (design Q-2, Q-5) |
| P1-AG-03 | NVIDIA backend (NVML) | Same interface; platform info passthrough | 🟡 written, not hardware-tested (low priority) |
| P1-AG-04 | Location resolver (env → inventory TOML → platform → unknown) | Unit tests for precedence; `examples/inventory.toml` | ✅ |
| P1-AG-05 | In-process mode: `gpulens.attach()`, `python -m gpulens.run` | Allocator stats in rows; SIGUSR2 snapshot; marker file | ✅ needs ROCm PyTorch test |
| P1-AG-06 | OOM hook | Simulated `torch.OutOfMemoryError` produces an `oom` snapshot before exit; original excepthook still runs | ✅ |
| P1-AG-07 | Command-line redaction | Values of flags matching `(?i)(token\|key\|secret\|password)` replaced with `***` in snapshots | ✅ |
| P1-AG-08 | vLLM KV capture | Prometheus-format `/metrics` scraped by an explicitly designated owner; preserve labels; capture occupancy, running/waiting requests and preemption counter where unambiguous; hardware/version validation and engine-to-GPU mapping remain | 🟡 |
| P1-AG-09 | vLLM KV pool size in bytes | `kv_pool_bytes` and `kv_used_bytes` populated from a validated source; distinguish cache bytes from driver process memory, PyTorch allocator bytes, and `gpu_memory_utilization`; expose unknown when unavailable | 🟡 implemented (D-031, proposed): engine rows carry `kv_pool_bytes` (allocated) and `kv_used_bytes` per vLLM instance, from local `config.json` × `kv_capacity_tokens`, with `kv_bytes_per_token` and `kv_bytes_source`; unsupported layouts stay unknown; validate against vLLM's startup log in P1-OPS-09 (`check_results.py`, ±5%) |
| P1-AG-10 | Retry + spool replay | Agent retries spooled objects in the background with exponential backoff (today only `gpulens import`) | 🟡 |
| P1-AG-11 | External snapshot (`gpulens snapshot --pid`) | Signals in-process agent if present, else device-level + `py-spy` threads | ✅ |
| P1-AG-12 | Overhead budget | < 1% CPU, < 50 MB RSS at 5 min interval on an 8-GPU node; document measurement and capture costs | ⬜ |
| P1-AG-13 | GPU power sample | Add optional `gpu_power_watts` device metric when supported by AMD/NVIDIA backends; missing readings remain `None` | ⬜ |
| P1-AG-14 | Adaptive metric sampling | By default, sustained per-process/GPU memory growth shortens metric sampling interval; user-configurable growth policy and minimum interval; hysteresis, per-target rate limits, gradual return to baseline; no extra full snapshots | ⬜ |
| P1-AG-15 | Deterministic upload jitter | Compute restart-stable phase from stable agent identity + interval; stagger first and periodic uploads; batch node samples; retry jitter/backoff avoids synchronized retries; test distribution and restart behavior | ⬜ |
| P1-AG-16 | Multi-worker process ownership | SDK attachment is idempotent per process and fork-aware; each worker emits only its own process/allocator samples; one node agent in `--device-only` mode emits device rows; spawned-worker test proves no duplicate rows | 🟡 |
| P1-AG-17 | Single-owner vLLM engine scrape | Explicit `vllm_metrics_owner` enables one selected process to scrape each logical endpoint; preserve engine and per-GPU/worker labels; validate rank selection, duplicate-owner prevention, mapping, and rack/tray aggregation | 🟡 |
| P1-AG-18 | Independent vLLM sampling and delivery cadence | Configurable vLLM scrape cadence defaults to 10 seconds, independent of device/process sampling and periodic flushing; preserve each scrape timestamp and labeled series; measure detection usefulness/overhead and validate at RunPod; adaptive cadence remains bounded and testable | 🟡 |
| P1-AG-19 | Periodic in-process diagnostic snapshots | Attached process captures allocator map and Python thread stacks every 300 seconds by default; configurable or disabled; manual/OOM/pressure/growth triggers remain; designated vLLM owner snapshots include labeled `/metrics`; test cadence, multi-worker behavior, artifact size, and overhead | 🟡 |
| P1-AG-20 | Node-agent vLLM engine discovery (D-025) | `gpulens agent --mode node` maps `vllm` process rows to engine roots, reads port/flags from the root, scrapes each root once per `vllm_interval`, skips roots with an attached owner, emits `kind="engine"` rows with root identity, `engine_gpu_uuids`, `model_name`; CLI `--vllm/--no-vllm`, `--vllm-interval`, `--vllm-metrics-url` and `GPULENS_VLLM_*` env; tests with fake process tree + fake `/metrics` server; re-run P1-OPS-09 | 🟡 implemented and tested with a fake `/proc` tree and a local `/metrics` server (`tests/test_vllm_discovery.py`), including attached-owner skip via `<pid>.vllm-owner` markers; RunPod re-run (P1-OPS-09) pending |
| P1-AG-21 | vLLM scrape status (D-025) | Every scrape attempt writes `vllm_scrape_status` (`ok`, `refused`, `timeout`, `http_<code>`, `no_vllm_metrics`, `parse_error`); failures are rows, not only log lines; test each status | ✅ every status tested; also `unreachable` (other network errors) and `no_endpoint` (no vLLM entrypoint/port visible, or malformed override URL); process-mode owner rows carry the status too |
| P1-AG-22 | KV capacity in tokens | `kv_capacity_tokens = num_gpu_blocks × block_size` from `vllm:cache_config_info` labels; unknown when labels absent; feeds P1-AG-09 bytes once `bytes_per_token` is available from model config | 🟡 implemented: `kv_capacity_tokens` on engine/process rows and in `vllm_usage`/right-sizing; null when the series or labels are missing, non-positive (`num_gpu_blocks="None"` before profiling) or ambiguous (several series, e.g. data-parallel engines, are not summed); tested with recorded-format text; confirm the labels on real vLLM in the RunPod re-run (P1-OPS-09) |
| P1-AG-23 | Compute activity in backends | Optional device compute activity and per-process compute share (NVML process utilization / amdsmi engine usage) when available; `None` otherwise; Q-12 | ⬜ |
| P1-AG-24 | Slurm job mapping (D-027) | `slurm_job_id` / `slurm_step_id` on sample, engine and snapshot rows from cgroup path or `SLURM_*` environ entries only; record method; fixtures for cgroup v1/v2 and denied environ | ⬜ |

#### Async collector (`src/gpulens/server/collector.py`)

| ID | Task | Acceptance criteria | Status |
|---|---|---|---|
| P1-COL-01 | Async ingest endpoints | `PUT /ingest/{key}`, `POST /v1/samples` (JSON array, NDJSON, gzip), `POST /v1/snapshots`; 202 on accept | ✅ |
| P1-COL-02 | Bounded queue + batch worker | Writes run off the event loop; batches ≤ 5,000 rows; `/v1/stats` exposes counts | ✅ |
| P1-COL-03 | Backpressure | Queue full → 503 + `Retry-After`; agent spools; covered by test | ✅ (agent retry: P1-AG-10) |
| P1-COL-04 | Iceberg sample archive + MinIO snapshot objects | Accepted sample history is committed to Iceberg; full snapshot documents are stored immutably in MinIO and indexed in ClickHouse by stable object key; replay and object/index reconciliation are safe | ⬜ |
| P1-COL-05 | Hot-DB retention | Hourly prune older than `--retention-hours` | ✅ |
| P1-COL-06 | Idempotency | Re-sent object with same key does not duplicate rows (dedupe table of ingested keys) | ⬜ |
| P1-COL-07 | Schema validation | Reject rows missing `ts/host/gpu_uuid/kind`; reject unknown schema `v` | ⬜ |
| P1-COL-08 | Collector self-metrics | Prometheus `/metrics` (queue depth, rows/s, errors) | ⬜ |
| P1-COL-09 | Async agent-to-collector stream | Long-lived chunked NDJSON stream or equivalent batched transport; agent I/O stays off workload path; bounded queue, jitter, spool/retry, and backpressure are tested | ⬜ |
| P1-COL-10 | Durable collector acceptance | Define/test when sample and snapshot requests are acknowledged; snapshot object + ClickHouse index retries are idempotent and recoverable without Kafka | ⬜ |
| P1-COL-11 | Request-row ingest (D-028) | Accept `kind="request"` rows from OTLP traces or gateway logs; reject rows containing prompt/completion text fields; dedupe by `request_id` | ⬜ |

#### Backend API (`src/gpulens/server/api.py`, `hotdb/`, `analysis.py`)

| ID | Task | Acceptance criteria | Status |
|---|---|---|---|
| P1-API-01 | `HotStore` interface + ClickHouse impl | API query contract and ClickHouse implementation cover heat maps, timelines, findings, and snapshot index | ⬜ (SQLite is prototype-only) |
| P1-API-02 | Heat map endpoint | levels rack/tray/gpu/process × metrics pressure/demand/idle; ≤ 300 ms for 48 GPUs × 6 h | ✅ (perf test ⬜) |
| P1-API-03 | Process timeline, hierarchy, range | per design §4.7 | ✅ |
| P1-API-04 | Findings: leaks, vLLM right-sizing, hot GPUs | Thresholds configurable via query params/env | ✅ (configurability ⬜) |
| P1-API-05 | Snapshot fetch + diff from archive | `/snapshot`, `/snapshot/diff` | ✅ |
| P1-API-06 | OpenAPI contract published | `designs/openapi.json` generated in CI; UI built against it | ⬜ |
| P1-API-07 | Long-range queries over Iceberg | API reads archived sample history through the selected Iceberg query integration for windows outside hot retention | ⬜ (catalog/query engine decision required; design Q-6) |
| P1-API-08 | GPU inventory and topology history | Store versioned GPU identities and effective-dated location assignments in ClickHouse; current and historical hierarchy queries return correct placement after moves | ⬜ |
| P1-API-09 | Findings catalog (D-026, D-030) | Add KV saturation, KV retention (gated on Q-9), fragmentation, over-sharded engine, rank imbalance, idle GPU allocation; each with threshold, minimum duration, evidence window, confidence, estimated saving; simulator scenarios + false-positive tests | ⬜ |
| P1-API-10 | Flow attribution queries (D-028) | Per-flow KV in use over time, KV byte-seconds, token share, prefix-cache hit rate; in-flight flows for a snapshot timestamp | ⬜ |

#### Micro-frontend UI (`src/gpulens/server/static/`)

| ID | Task | Acceptance criteria | Status |
|---|---|---|---|
| P1-UI-01 | Web components shell `<gpu-lens-app api=…>` | Embeddable via one script tag; no framework | ✅ |
| P1-UI-02 | Heat map drill-down rack → tray → GPU → process | breadcrumbs, hover tooltip, legend, metric switch | ✅ |
| P1-UI-03 | Process view | timeline (driver / reserved / allocated / KV), snapshots table, snapshot detail, diff | ✅ |
| P1-UI-04 | Findings panel | recoverable-GiB hero number; click-through to GPU/process | ✅ |
| P1-UI-05 | Rack layout view | Physical Helios rack picture (trays × OAM slots) colored by metric | ⬜ |
| P1-UI-06 | Accessibility | Table view toggle for every heat map; keyboard navigation | ⬜ |
| P1-UI-07 | Time-range brush + auto-refresh | Drag on heat map axis to zoom; 30 s refresh | ⬜ |
| P1-UI-08 | GPU memory map view | Stacked bar per GPU per design §5.4a: free, driver overhead, per process; vLLM split into weights/workspace/KV in use/KV idle; unknown layers shown as unknown, not guessed | ⬜ |
| P1-UI-09 | Inference engine drill-down | Engine's GPUs side by side; KV in use, running/waiting, tokens/s per GPU, preemptions over time; `--gpu-memory-utilization` vs observed peak; flow breakdown when request rows exist | ⬜ |
| P1-UI-10 | Training job drill-down | Allocator allocated/reserved/peak timeline, top allocation sites, leak trend, OOM snapshot link, compute activity | ⬜ |

#### Token-ops efficiency (D-032, proposed; `backends/`, `capture/`, `analysis.py`)

Four signal groups from the Dec 2026 token-ops research. Ownership: gpu-lens measures GPUs, vLLM engines and the node's host; facility cooling and power (CDU, PDU, BMC) come from the telegct collectors and are joined by topology. vLLM metric names are normalised only after they are seen in a captured `/metrics` of the deployed version (P1-OPS-10); until then they stay in the raw labeled series that engine rows already keep (`vllm_metrics_json`).

**1. Cost efficiency (joules and $ per usable token)**

| ID | Task | Acceptance criteria | Status |
|---|---|---|---|
| P1-EFF-01 | Token throughput and request outcomes per engine | Raw counter totals on engine rows from `vllm:prompt_tokens_total`, `vllm:generation_tokens_total`, `vllm:request_success_total{finished_reason}` (stop/length/abort), `vllm:prefix_cache_queries_total` / `vllm:prefix_cache_hits_total`; rates and hit ratio at query time; abort ratio from `finished_reason="abort"`. Client retries are not visible to vLLM: they need request rows (D-028) | ⬜ |
| P1-EFF-02 | Latency tails | p50/p95/p99 per window from the TTFT, inter-token, queue-time and end-to-end histograms (`vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds`, `vllm:request_queue_time_seconds`, `vllm:e2e_request_latency_seconds`); cumulative buckets stored raw, quantiles at query time | ⬜ |
| P1-EFF-03 | GPU power and performance state | Backends fill the planned `gpu_power_watts`, plus power limit (fraction of cap) and performance state (NVIDIA P-state; AMD performance level / current clocks); sampled on the health cadence (D-032); null when unsupported | ⬜ |
| P1-EFF-04 | Compute- vs bandwidth-bound proxy | vLLM's estimated FLOPs and read/write bytes counters where the deployed version exposes them (names and enabling flag to be confirmed, Q-13); device memory-controller busy % (NVML memory utilization / amdsmi UMC activity). True HBM bandwidth (DCGM `DRAM_ACTIVE`) is Phase 2 (Q-14). Shares backend work with P1-AG-23 | ⬜ |
| P1-EFF-05 | Energy and cost per usable token (KPI) | Query-time KPI per engine and window: joules per accepted output token = ∫ GPU W of the engine's GPUs ÷ output tokens of successful requests; host/cooling share added from a configurable factor (PUE-style) or, when available, the telegct PDU/CDU join; $ per 1M output tokens from configurable $/kWh and GPU-hour price. Prefix-cache "avoided prefill" tokens are reported as a separate column, not folded into the denominator (modelling assumption, shown with its inputs). Feeds P4-MOD-01 | ⬜ |

**2. Power and cooling (anti-hotspot)**

| ID | Task | Acceptance criteria | Status |
|---|---|---|---|
| P1-HLT-01 | GPU thermals | Edge, hotspot/junction and HBM temperatures (amdsmi exposes all three; NVML GPU temperature plus memory temperature where supported); null when unsupported | ⬜ |
| P1-HLT-02 | Throttle reasons | Normalised throttle flags and cumulative throttled time: NVML clock-event reasons (HW thermal, SW thermal, SW power cap, HW power brake, sync boost) and amdsmi throttle status / violation counters | ⬜ |
| P1-HLT-03 | Per-node skew | Min/max/spread of temperature, power and clocks across GPUs of a tray/node; "hot GPU in tray" and "throttled while peers are not" findings extend `hot_gpus` (P1-API-09) | ⬜ |
| P1-HLT-04 | Facility cooling join | Airflow/fan (BMC Redfish), coolant supply/return ΔT and flow (CDU SNMP) and rack power (PDU) read from telegct tables (collector_plan C8/C9), joined to GPUs by topology; gpu-lens does not poll BMCs or CDUs. Datacenter GPUs are passively cooled, so there is no GPU fan RPM | ⬜ (needs telegct C8/C9) |

**3. OOM prevention (KV cache, offload, VRAM)**

| ID | Task | Acceptance criteria | Status |
|---|---|---|---|
| P1-OOM-01 | KV pressure trend | Rate of change of `kv_usage_frac` and projected time-to-full per engine; waiting requests split by reason where vLLM exposes it (Q-13); finding when the pool is projected full within N minutes while requests wait | ⬜ |
| P1-OOM-02 | Headroom vs reservation | Free device memory vs the engine's reservation (`gpu_mem_util_setting × total`); finding when co-located processes are growing into the reserved share (uses device, process and engine rows already collected) | ⬜ |
| P1-OOM-03 | KV offload / connector health | Offload pool used/pinned blocks, pending stores, load/store counters and fetch-pipeline depth from the KV connector in use (native CPU offload, LMCache, …); names are connector- and version-specific, so normalise only confirmed names (Q-13) | ⬜ |
| P1-OOM-04 | Memory integrity | ECC single-/double-bit counters, retired pages / row-remap state (NVML) or bad pages (amdsmi RAS), PCIe replay counter on the health cadence; XID errors are events, not counters: read from the kernel log or NVML event API as separate event rows where permitted (Q-15) | ⬜ |

**4. CPU and NUMA next to the GPU**

| ID | Task | Acceptance criteria | Status |
|---|---|---|---|
| P1-HOST-01 | GPU-local NUMA availability | GPU → NUMA node from `/sys/bus/pci/devices/<bdf>/numa_node` and `local_cpulist`; per NUMA node: idle cores (from `/proc/stat` deltas), longest run of contiguous idle cores, L3 sharing groups, free RAM (`/sys/devices/system/node/node*/meminfo`); stdlib only | ⬜ |
| P1-HOST-02 | Host pressure and contention | PSI (`/proc/pressure/{memory,cpu,io}`) as the primary stall signal, `/proc/vmstat` direct-reclaim and kswapd counters, per-NUMA run-queue depth and iowait; correlate with KV offload, weight-load and checkpoint windows. Pinned-memory allocation failures are only visible inside the process (optional attach-SDK hook) | ⬜ |
| P1-OPS-10 | vLLM metric inventory per version | From RunPod `/metrics` dumps (soak phase S), list every series name and label per vLLM version; P1-EFF/OOM tasks normalise only names in this inventory; results in `designs/hw-validation.md` | ⬜ |

#### Packaging, test, demo

| ID | Task | Acceptance criteria | Status |
|---|---|---|---|
| P1-OPS-01 | Simulator (`gpulens simulate`) | Helios-like fleet with leak, over-reservation, hotspot scenarios | ✅ |
| P1-OPS-02 | Unit + API tests (pytest, no GPU) | CI green on fake backend | ✅ (extend) |
| P1-OPS-03 | Dockerfile + docker-compose (ClickHouse, Iceberg stack, collector, API) | `docker compose up` → UI on :8687 with the target hot and archive stores | ⬜ (current compose is SQLite + MinIO prototype) |
| P1-OPS-04 | K8s manifests / Helm chart | DaemonSet (node agent) + Deployments + persistent ClickHouse and Iceberg/object-store services | ⬜ |
| P1-OPS-07 | Select Iceberg catalog and query integration | Record and test the catalog/commit path and API query engine; define local development and production deployment expectations (design Q-6) | ⬜ |
| P1-OPS-08 | Split agent and server distributions | Build/install a dependency-light agent artifact independently from collector/API/UI; verify model environments do not install server dependencies and validate the versioned agent-to-collector contract | ⬜ |
| P1-OPS-09 | RunPod agent hardware validation | After P1-AG-08/09/16/17/18/19, run a short Mistral-7B or Qwen-3B inference workload; verify device/process memory, vLLM occupancy/request pressure and labeled `/metrics`, `kv_capacity_tokens` from `vllm:cache_config_info` (P1-AG-22), one engine scrape despite multiple workers, periodic/manual snapshot contents and overhead, and saved local artifacts under mounted `./gpulens-data`; record GPU/runtime/commands/results and cost | 🟡 kit ready: `deploy/runpod/` (agent-side source only, no repo clone on the pod; phases A node discovery, B attached owner, C snapshot overhead) and `check_results.py`; results go to `designs/hw-validation.md`; soak phase S (scenario-driven continuous inference with per-process GPU/host memory, `/metrics` and per-request diagnostics) and injected-leak phase D (finding + snapshot diff to the line, M1.6); run pending |
| P1-OPS-05 | ROCm hardware test plan | `gpulens probe` output captured for MI300X/MI355X; results recorded in `designs/hw-validation.md` | ⬜ |
| P1-OPS-06 | Demo script | vLLM (gmu 0.9) + small model on one GPU + `examples/leaky_train.py`; walkthrough doc | ⬜ |

---

## Phase 2 — Pluggable databases and provider topology integrations

Goal: the collector and API never know which database they talk to. Customers plug in what they already run. Add optional AMD/NVIDIA provider integrations to discover authoritative physical GPU placement when exposed by the provider/platform; preserve environment/inventory fallbacks and `unknown` for unresolved fields (D-022).

| ID | Task | Acceptance criteria |
|---|---|---|
| P2-DB-01 | Freeze the `HotStore` contract | Versioned interface; docstrings define semantics (time units, null handling, aggregation rules) |
| P2-DB-02 | Driver conformance test suite | One parametrized pytest suite every driver must pass (same fixtures → same heat map / findings output) |
| P2-DB-03 | PostgreSQL / TimescaleDB driver | `postgresql://` and `timescale://`; hypertable + compression + retention policies; `time_bucket` override of `bucket_expr` |
| P2-DB-04 | ClickHouse scale-out operations | Validate replicated/cluster deployment and query behavior beyond the Phase-1 single-cluster setup |
| P2-DB-05 | InfluxDB / Prometheus-remote-write sink (write-only) | Samples exported as metrics so customers can use existing Grafana; API still needs a queryable driver |
| P2-DB-06 | Plugin discovery | Drivers register via Python entry points (`gpulens.hotdb`), installable as `gpu-lens-<driver>` packages |
| P2-DB-07 | Archive plugins | Azure Blob; S3 options (SSE-KMS, path-style, custom CA); object lock |
| P2-DB-08 | Iceberg table maintenance | Compaction, snapshot expiration, and orphan-file cleanup for long-running archives |
| P2-DB-09 | Migration tooling | `gpulens migrate --from sqlite:///… --to postgresql://…` and backfill from archive into a new hot DB |
| P2-DB-10 | Config file | Single `gpulens.toml` for collector/API (hot DB URL, archive URL, retention, thresholds) instead of flags/env only |
| P2-TOPO-01 | Provider-backed physical topology discovery | Optional AMD/NVIDIA integrations consume supported provider/platform inventory interfaces to map host and GPU identities to authoritative chassis/rack, tray, and slot values; retain env/inventory fallback, report unresolved fields as `unknown`, and append effective-dated assignments without rewriting history |

---

## Phase 3 — Authentication & authorization (later)

| ID | Task | Acceptance criteria |
|---|---|---|
| P3-SEC-01 | Agent → collector auth | mTLS or per-node tokens issued at enrolment; revocable |
| P3-SEC-02 | User authN | OIDC (Okta, Entra ID, Keycloak) on the API; UI login flow; host-portal token pass-through for the micro-frontend |
| P3-SEC-03 | AuthZ (RBAC) | Roles: viewer / operator / admin; scopes by cluster, rack, K8s namespace; enforced in HotStore queries (row-level filter) |
| P3-SEC-04 | Snapshot access control | Snapshot bodies (stack traces, cmdlines) require operator role |
| P3-SEC-05 | Audit log | Who triggered snapshots / viewed snapshot bodies |
| P3-SEC-06 | Multi-tenancy | Tenant id on every row/object key; per-tenant buckets optional |

## Phase 4 — Scale & intelligence (ideas)

- Alerting (webhooks / Slack / PagerDuty) on leak suspects and predicted OOM.
- OOM forecasting per GPU combining all tenants' trends (protect co-located small models).
- Placement advice: "move model X to GPU Y" using demand vs idle across a tray.
- Correlate with power/thermals (TeleGCT-style PDU correlation) and RCCL/NCCL traffic.
- Native (HIP/CUDA) allocation tracking for non-PyTorch workloads (LD_PRELOAD shim / rocprofiler-sdk).
- JAX and SGLang captures.

### Planned Phase-4 tasks (D-027, D-029)

| ID | Task | Acceptance criteria |
|---|---|---|
| P4-SLURM-01 | Right-sizing reports | Per job and per user: requested vs peak-needed GPUs/memory, idle allocations, vLLM reserved vs used; evidence window cited |
| P4-SLURM-02 | `job_submit` advisory hints | For recurring jobs, warn or suggest a smaller request from history; advisory only; opt-in per partition |
| P4-SLURM-03 | Placement hints | Co-location capacity from idle KV; same-tray/rack hints for communication-bound jobs |
| P4-SLURM-04 | Enforcement (gated) | Only after P4-SLURM-01–03 meet an agreed precision target on real clusters; decision recorded as a new D-0xx |
| P4-MOD-01 | Model-owner cost report | Per model version: memory split, tokens/s per GPU, cost per 1,000 output tokens, prompt/output length distributions, prefix-cache hit rate, design hints as hypotheses, version comparison; no weight-level analysis |
