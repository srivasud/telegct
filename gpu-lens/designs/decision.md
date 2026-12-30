# GPU Lens — Scoping Decisions

> Lightweight ADR log. Each entry: context → decision → consequences. Add new entries at the bottom; never rewrite history — supersede instead.

| ID | Decision | Status |
|---|---|---|
| D-001 | Allocation maps, not memory contents | Accepted |
| D-002 | AMD first, behind a vendor-neutral backend interface | Accepted |
| D-003 | PyTorch + vLLM are the first frameworks | Accepted |
| D-004 | Two record kinds: frequent samples + triggered snapshots | Accepted (cadence superseded by D-014/D-015) |
| D-005 | Two storage tiers: short-term hot DB + long-term object archive | Accepted (tiering; see D-013 for technology) |
| D-006 | Location comes from an inventory file first, hardware later | Accepted |
| D-007 | Async collector between agents and storage | Accepted |
| D-008 | UI is a framework-free micro-frontend (Web Components) | Accepted |
| D-009 | SQLite for Phase-1 hot DB; pluggable databases in Phase 2 | Superseded by D-013 |
| D-010 | Authn/authz deferred to Phase 3 | Accepted |
| D-011 | Python, minimal agent dependencies | Accepted |
| D-012 | Private repository, own IP | Accepted |
| D-013 | ClickHouse hot store + Iceberg archive | Accepted |
| D-014 | Five-minute metric samples; triggered allocation and thread captures | Accepted (snapshot cadence clarified by D-024) |
| D-015 | Growth-based adaptive metric sampling | Accepted |
| D-016 | Direct collector ingestion in Phase 1; Kafka deferred to Phase 2 | Superseded by D-018 |
| D-017 | Snapshot objects in MinIO; indexed references and versioned topology in ClickHouse | Accepted |
| D-018 | No Kafka in the planned architecture absent measured need | Accepted |
| D-019 | Deterministic client-side upload jitter | Accepted |
| D-020 | Agent SDK distributed separately from collector and UI | Accepted |
| D-021 | Per-process SDK capture; one node agent owns device rows | Accepted |
| D-022 | Provider topology discovery in Phase 2 | Accepted |
| D-023 | Distinct vLLM engine metrics, ownership, and sampling cadence | Accepted |
| D-024 | Periodic in-process diagnostic snapshots | Accepted |
| D-025 | Node-agent vLLM engine discovery with recorded scrape status | Proposed |
| D-026 | Observe → explain → act: a findings catalog drives every recommendation | Proposed |
| D-027 | Slurm job mapping as metadata; advisory recommendations before enforcement | Proposed |
| D-028 | Request/flow attribution from request records, not memory maps | Proposed |
| D-029 | Model-owner cost report from runtime metrics, never weights | Proposed |
| D-030 | KV-cache retention and allocator fragmentation are findings distinct from leaks | Proposed |
| D-031 | Per-engine KV pool bytes derived from config.json, recorded as an estimate | Proposed |
| D-032 | Token-ops efficiency telemetry: scope, ownership and a health cadence | Proposed |

---

### D-001 — Allocation maps, not memory contents
**Context.** "Heap dump" of a GPU process could mean copying device memory. That is tens to hundreds of GB per GPU, slow, and exposes model weights and customer data.
**Decision.** Capture *metadata*: per-block sizes, states, segments, and the Python stack that allocated each live block (PyTorch `_snapshot()`), plus thread dumps. Never read tensor contents.
**Consequences.** Snapshots are KB–MB, safe to ship to object storage, and enough to find leaks and fragmentation. We cannot inspect *what* is in a leaked buffer — acceptable.

### D-002 — AMD first, vendor-neutral interfaces
**Context.** Target audience is AMD's GPU engineering org and Helios adopters (HPE and others); NVIDIA support keeps the product sellable more broadly.
**Decision.** Primary backend `amdsmi`; NVIDIA via NVML behind the same `GpuBackend` (two methods). Every row carries `vendor`. Auto-detect tries AMD first.
**Consequences.** Anything vendor-specific (partitions, platform info) must be squeezed into neutral fields (`compute_partition`, `memory_partition`, `platform{}`). AMD backend must be validated on hardware before any demo.

### D-003 — PyTorch + vLLM first
**Context.** Allocation-site stacks need framework cooperation. vLLM is where the money (and the over-reservation) is.
**Decision.** PyTorch caching allocator (works on ROCm builds via `torch.cuda` namespace) for stacks and allocator stats; vLLM `/metrics` for KV-cache usage. Everything else gets device-level data only.
**Consequences.** Non-PyTorch processes show totals but no allocation sites. JAX/SGLang/native are Phase 4.

### D-004 — Samples + snapshots
**Context.** Full allocation maps are too expensive to take every few seconds; totals alone can't explain a leak.
**Decision.** *Samples*: flat rows every 10 s (configurable) per device and per process×GPU. *Snapshots*: full allocation map on triggers (manual, SIGUSR2, pressure ≥ 92%, allocator growth ≥ 20%, OOM) with a 300 s cool-down.
**Consequences.** Heat maps and leak detection run on samples; root cause comes from diffing snapshots. Trigger thresholds must be tunable.

### D-005 — Short-term hot DB + long-term archive
**Context.** Interactive drill-down needs indexed queries; object storage alone can't serve a heat map across hundreds of GPUs quickly. Long retention in a database is expensive.
**Decision.** Collector writes recent rows to a hot DB (7-day default retention) and **every** raw object to an archive bucket (MinIO in Phase 1). The archive is the source of truth; the hot DB can be rebuilt from it.
**Consequences.** Two writes per object (hot + archive). Long-range history (> retention) needs archive queries (DuckDB over MinIO — roadmap P1-API-07).

### D-006 — Location from inventory first
**Context.** Rack/tray/slot is what makes tray- and rack-level views possible, but it's unclear what Helios exposes to software (design Q-1). NVML exposes it on NVIDIA rack-scale systems.
**Decision.** Per-field precedence: env (K8s labels) → inventory TOML by hostname → platform-reported → `unknown`.
**Consequences.** Works today on any cluster with a small inventory file; switches to hardware-reported location without schema changes once available. Provider-backed discovery is planned for Phase 2 under D-022; until a provider reports authoritative placement, unresolved fields remain `unknown` or come from configured inventory/environment values.

### D-007 — Async collector
**Context.** GPU nodes shouldn't hold object-store credentials; slow storage must never back-pressure workloads.
**Decision.** Agents send to a collector (HTTP). Collector validates, enqueues (bounded), returns 202, batches writes off the event loop. Queue full → 503 + Retry-After; agents spool locally.
**Consequences.** One more service to run. Agents can still write directly to a store (dir / S3) for single-node or air-gapped use.

### D-008 — Micro-frontend via Web Components
**Context.** Customers will want GPU Lens inside their own portals (Grafana, internal consoles, React/Angular apps).
**Decision.** UI ships as standard Custom Elements with Shadow DOM, no framework, no build step; served by the API at `/ui`. Components communicate through DOM events; themeable via `--gl-*` CSS variables.
**Consequences.** Any host can embed `<gpu-lens-app api="…">`. Richer UI work may later justify a build pipeline (e.g. Lit) — still emitting Web Components so the embedding contract stays the same.

### D-009 — SQLite now, pluggable DBs in Phase 2
**Context.** Customers run their own databases (Postgres/Timescale, ClickHouse, Influx…). The POC needs zero-ops.
**Decision.** `HotStore` interface from day one; Phase-1 implementation is SQLite in WAL mode (one writer = collector, many readers = API). Queries are portable SQL with named parameters so new drivers mostly supply a connection and dialect hooks.
**Consequences.** SQLite limits Phase 1 to a single collector instance on one volume — fine for a POC (≈ 100 GPUs). Phase 2 adds drivers + a conformance suite.

### D-010 — Authn/authz deferred
**Context.** POC runs on trusted lab networks; security design depends on customers' identity providers.
**Decision.** Phase 1: optional shared bearer token on the collector, read-only API without auth, CORS configurable. Phase 3: OIDC + RBAC scoped by cluster/rack/namespace.
**Consequences.** Do **not** expose Phase-1 API/collector outside a trusted network. Snapshot bodies include stack traces and command lines (redaction task P1-AG-07).

### D-011 — Python, minimal agent dependencies
**Context.** The agent runs inside customers' processes; dependency conflicts are a real adoption blocker.
**Decision.** Agent core uses the standard library only (`amdsmi` / NVML / `boto3` are optional extras). Server side uses FastAPI + uvicorn.
**Consequences.** No pandas/pyarrow in the agent; samples are gzip NDJSON (Parquet compaction happens server-side, Phase 2).

### D-012 — Private repository, own IP
**Context.** GPU Lens is a personal project intended for a demo and possible acquisition or hiring conversations; Helios is the target platform.
**Decision.** Keep the repository private; build on personal time and equipment; keep a clean commit history as proof of authorship. Review employer outside-activity / IP policy before showing it externally.
**Consequences.** Hardware validation (MI300X/MI355X) must happen on personally-accessible or explicitly-approved infrastructure.

### D-013 — ClickHouse hot store + Iceberg archive
**Context.** GPU Lens records frequent device- and process-level samples across GPU fleets, along with triggered allocation snapshots. SQLite's single-writer, single-host design is not the intended storage foundation for large enterprise fleets. Long-range analytics also need an open, scalable archive rather than relying on a rolling hot database.
**Decision.** The target storage architecture is ClickHouse for current/recent query workloads and Apache Iceberg tables on object storage for the durable analytical archive. The archive remains the source of truth; the hot store is rebuildable. Sample history is archived as Iceberg-managed columnar data. Full snapshot documents remain immutable objects in object storage, with searchable snapshot metadata in the hot store.
**Consequences.** Replace the Phase-1 SQLite hot-store target with ClickHouse and revise archive ingestion/query paths to use Iceberg. The existing code is still a SQLite + MinIO prototype and does not implement this decision yet. The Iceberg catalog, query engine used by the API, object-store deployment, table partitioning/maintenance, and production retention/capacity targets require validation and detailed design before implementation. This supersedes D-009 and the specific SQLite/MinIO/DuckDB technology choices in D-005 while retaining D-005's two-tier model.

### D-014 — Five-minute metric samples; triggered allocation and thread captures
**Context.** Phase 1 targets process-level allocation statistics, thread maps, GPU metadata and topology, with GPU power included when the backend can report it. Full allocation maps and thread dumps are more expensive and need not be repeated at the regular metric cadence.
**Decision.** Collect device- and process-level metric samples every 5 minutes by default, configurable to 10 minutes. Include GPU power as an optional device metric where supported. Capture full allocation maps and thread dumps on demand or on configured triggers (including OOM), not on every metric interval.
**Consequences.** The 10-second prototype default is superseded. Storage sizing must use the configured sample interval and active process count; snapshot object volume is a separate workload to measure. Trigger thresholds and growth windows must be validated at the slower sample cadence.

### D-015 — Growth-based adaptive metric sampling
**Context.** A fixed 5–10 minute cadence can under-sample a process whose GPU memory use begins growing rapidly, while continuously sampling every process at a short interval wastes resources during stable periods.
**Decision.** Adaptive sampling is enabled by default. Use lightweight metric samples to detect sustained growth and temporarily increase the sampling frequency for the affected process/GPU. Users can configure the growth policy and minimum sampling interval. Return toward the normal cadence after growth stabilizes, using bounded changes and hysteresis to avoid oscillation. Allocation maps and thread maps remain trigger/on-demand captures; faster metric sampling does not imply taking full snapshots each time.
**Consequences.** Implement per-target cadence management without allowing one growing process to increase the sampling rate for every process on the host. Define and test growth thresholds, minimum interval, acceleration/backoff, and rate limits before rollout. The exact numerical defaults remain an implementation decision.

### D-016 — Direct collector ingestion in Phase 1; Kafka deferred to Phase 2
**Context.** Phase 1 needs a simple deployment that accepts asynchronous agent uploads, absorbs ordinary bursts, and batches storage writes. Kafka provides durable buffering and consumer decoupling at larger scale but adds an operational service and is not required to begin validating the collector and storage contracts.
**Decision.** In Phase 1, the agent library sends asynchronously to the collector using a bounded background queue and local spool/retry behavior; the collector validates and batches writes directly to ClickHouse and the archive. Do not put Kafka in the Phase-1 request path. Add Kafka as a Phase-2 option when measured throughput, availability, or consumer-decoupling needs justify it. Queue capacity is sized in bytes/time and tested against burst rate and recovery time; a record count by itself is not a capacity target.
**Consequences.** The collector must expose queue depth, write failures, and retry/backpressure behavior, and must not acknowledge data as durable before the selected Phase-1 acceptance guarantee is met. Define and test crash/replay behavior across ClickHouse and object/archive writes before production use.

### D-017 — Snapshot objects in MinIO; indexed references and versioned topology in ClickHouse
**Context.** Allocation maps and thread maps can be much larger than metric rows and are naturally immutable documents. Dashboard queries need searchable metadata and stable GPU-to-rack/tray placement, including when hardware is moved.
**Decision.** The collector writes compressed allocation/thread snapshot documents as immutable objects to MinIO (S3-compatible object storage). ClickHouse stores the snapshot metadata and a stable object key/reference, not the document body or an externally exposed URL. The API resolves that reference when a snapshot is fetched. ClickHouse also stores GPU inventory and topology assignments as versioned/effective-dated records. A move creates a new assignment; it does not rewrite historical assignments or the location recorded on prior samples. Keep sample history in the Iceberg archive as specified by D-013.
**Consequences.** Use deterministic object keys and idempotent writes so retries do not create duplicate snapshot objects. Define the object/index failure and reconciliation behavior. Model current topology as a queryable latest view over assignment history; preserve assignment validity times so historical dashboards use the placement effective at sample time. MinIO is the Phase-1 object-store implementation; the Iceberg catalog/query integration remains open under Q-6.

### D-018 — No Kafka in the planned architecture absent measured need
**Context.** Kafka can provide durable buffering and fan-out to independent consumers, but adds deployment, operations, and failure modes. At the current planning example of 1,000 agents reporting every 5 minutes, average request volume is modest; synchronized bursts can be mitigated with jitter and batched collector writes. These estimates do not replace load testing.
**Decision.** Do not include Kafka in the Phase-1 or Phase-2 target architecture or roadmap by default. Use asynchronous agent I/O with bounded queues and local spool/retry, plus direct collector-to-ClickHouse and archive writes with batching and explicit durable-acceptance semantics. Reconsider Kafka only if representative load tests or availability requirements show that this design cannot meet ingest throughput, durability, or consumer-decoupling needs; document that evidence in a superseding decision before adding it.
**Consequences.** Validate burst handling, collector restart/replay, storage outages, and ClickHouse/archive recovery without Kafka. Keep ingestion interfaces decoupled enough that a broker can be introduced later if justified, but do not build or operate one speculatively.

### D-019 — Deterministic client-side upload jitter
**Context.** A fleet whose agents start together can synchronize uploads at each 5-minute boundary, producing avoidable bursts even when average request volume is low. Assigning slots with a collector-side counter would require shared durable state and a registration request.
**Decision.** Each agent computes a repeatable phase offset locally from a stable, non-secret agent identity and the configured sampling interval. Stagger the first upload and subsequent scheduled uploads using that phase; do not require collector registration or a central counter. Node agents should batch all samples they own into each upload. Retries use bounded backoff with additional randomness so failures do not re-synchronize the fleet.
**Consequences.** Use a stable configured agent ID or stable host identity (and a distinct identity where multiple agents on one host need separate phases); do not rely solely on a process ID if restart-stable scheduling is required. Jitter reduces synchronization but cannot guarantee an exact concurrency ceiling. Test distribution, restart stability, adaptive intervals, retries, and collector burst handling with realistic fleet sizes and payloads.

### D-020 — Agent SDK distributed separately from collector and UI
**Context.** GPU Lens must be attachable to an existing model process or bundled into a model-serving environment without bringing in the collector, API, dashboard, or their server dependencies. Server-side components have different deployment, scaling, and dependency requirements.
**Decision.** Distribute the in-process/node agent as a separately installable, dependency-light Python package. Distribute and deploy the collector independently from the agent. Keep the read API and UI as server-side components, independently deployable from GPU workloads. They may remain in one repository, but installing the agent must not install or start collector/UI components or their dependencies.
**Consequences.** Define and version a stable wire/schema contract between the agent and collector. Keep optional vendor integrations optional in the agent package. Add independent build/install tests proving the agent artifact excludes server/UI dependencies; model startup configuration must be usable via API arguments or environment/config without requiring application-specific code changes.

### D-021 — Per-process SDK capture; one node agent owns device rows
**Context.** A model server may run multiple worker processes. If every worker's in-process SDK emits host-level device rows, those rows are duplicated. Cross-process leader election inside the SDK introduces shared-filesystem assumptions, failover edge cases, and conflicts when workers run in separate containers.
**Decision.** Each model worker calls `gpulens.attach()` after that worker process starts; process mode emits only that process's sample rows, allocator statistics, and snapshots. A single node-mode agent owns host-level device rows. When attached workers are active, run the node agent with `--device-only` so it does not duplicate their process rows. Keep ordinary node mode (device + process rows) for hosts without in-process agents. Do not elect a device-sampling leader among SDK workers.
**Consequences.** The SDK remains safe to call idempotently within each process and handles inherited attachment state after fork without reusing the parent's agent. Model-server integrations must attach in worker startup hooks, not only in a pre-fork master. GPU device metrics are complete when the node agent is deployed; process samples continue to carry GPU identity/capacity context. Test two or more worker processes against one device-only node agent and verify one device row per GPU per sample cycle and one process row per attached worker.

### D-022 — Provider topology discovery in Phase 2
**Context.** GPU UUID, PCI bus address, and hostname identify a device and its host, but do not inherently establish physical rack, tray, or slot placement. Manually configured environment values and inventory files are useful fallbacks, but large deployments need to incorporate authoritative topology exposed by their hardware providers.
**Decision.** In Phase 2, add provider-specific topology discovery integrations for AMD and NVIDIA where their supported software/platform interfaces expose physical placement. The node agent reports its host identity and discovered GPU identities; the integration resolves provider-reported rack/chassis, tray, and slot fields into the existing neutral location model. Do not infer physical placement from UUID, PCI address, hostname, or model name alone. Preserve configured environment/inventory sources as fallbacks, and represent unavailable placement as `unknown`.
**Consequences.** Provider integrations must be optional and stay behind the backend/topology abstraction. Document provider, platform, and software-version support; test mapping and missing-field behavior with fixtures or provider simulators, never real hardware in unit tests. Continue storing effective-dated topology assignments so physical moves do not relabel historical samples.

### D-023 — Distinct vLLM engine metrics, ownership, and sampling cadence
**Context.** GPU/device and per-process memory do not explain how much of a vLLM KV-cache pool is actually occupied or whether requests are waiting for cache capacity. `--gpu-memory-utilization` is a startup policy/fraction, not a measurement of KV-cache pool capacity or bytes reserved. vLLM `/metrics` may describe a logical engine and expose multiple labeled worker/device series; scraping it independently from every attached worker or summing labels without their dimensions can duplicate or distort observations. The current agent samples all metrics at one interval, default 300 seconds; adaptive sampling (D-015) is planned but not implemented.
**Decision.** Keep device/process telemetry and logical vLLM-engine telemetry as distinct measurement scopes. Record driver-reported process memory separately from vLLM's configured `gpu_memory_utilization`, KV-cache capacity, KV-cache used bytes/occupancy, and request pressure (running/waiting and supported preemption/eviction signals). Obtain capacity and occupancy from version-supported vLLM metrics or a validated version-specific derivation; do not infer capacity bytes from the utilization flag alone. Preserve metric labels and engine/GPU dimensions, and aggregate only after identifying the metric's scope. Assign one scrape owner per logical engine/endpoint so attached workers do not each emit copies of the same engine-level metrics. Give vLLM metrics an independently configurable cadence from the five-minute device/process baseline. Preserve each observation with its scrape timestamp; batching uploads is allowed, but do not silently discard or downsample fast observations into one five-minute point. Start RunPod validation at a 10-second vLLM metric cadence; select the production default after measuring pressure-detection usefulness and overhead.
**Consequences.** Extend the sample contract and collector/query paths for engine-scoped observations and their stable identity. Document supported vLLM versions and metric semantics. Test labeled multi-engine/multi-GPU fixtures, single-owner behavior across multiple attached workers, missing metrics/capacity, timestamp preservation, and separate sample/flush cadences. Implement adaptive per-target cadence (D-015) only with explicit bounds, rate limits, and tests; it must change collection and persistence behavior rather than merely the upload interval.

### D-024 — Periodic in-process diagnostic snapshots
**Context.** For short real-GPU validation runs, periodic lightweight samples and manually triggered snapshots alone may miss how allocator state and Python thread stacks evolve during inference. Capturing these diagnostics at the metric cadence would create unnecessary work and data volume.
**Decision.** In process mode, capture a full diagnostic snapshot every 300 seconds by default, configurable with `snapshot_interval` or `GPULENS_SNAPSHOT_INTERVAL` (seconds). `snapshot_interval=None` disables periodic snapshots. Keep the existing manual, signal, OOM, pressure, and growth triggers, with the snapshot cooldown preventing redundant captures. Node-mode agents do not periodically snapshot the agent process. Full snapshots include PyTorch allocator metadata and Python thread stacks; a designated vLLM metrics owner also includes the labeled `/metrics` series and normalized cache/request summary. Non-owner workers do not scrape the engine endpoint from their snapshots.
**Consequences.** Each attached worker produces its own diagnostic snapshot, so multi-worker deployments can increase snapshot volume and capture overhead; measure both during RunPod validation. These are allocation and stack metadata, not GPU memory contents, tensor values, or a map of Python variable values. KV-cache capacity/used bytes remain unknown until validated independently.

### D-025 — Node-agent vLLM engine discovery with recorded scrape status
**Context.** A RunPod run (Mistral-7B on one NVIDIA A40, node agent at 10-second interval, Nov 2026) produced only `device` and `process` rows; every vLLM field was null and no `engine` rows were written. Causes: (1) `gpulens agent` (cli `_agent`) never passes `vllm_metrics_owner`, and the `GPULENS_VLLM_*` variables are read only by `gpulens.attach()`, so node mode never scrapes; (2) when ownership is forced, `vllm.metrics_url(self.pid)` parses the *agent's* command line, finds no `--port`, and silently falls back to `127.0.0.1:8000`; (3) a failed scrape is logged and dropped, so the data cannot distinguish "no vLLM" from "scrape broken". NVML reported the vLLM GPU process as `VLLM::EngineCor` (PID 410), a child of the API server that owns the HTTP port.
**Decision.** Extend D-023 without reversing it. In node mode, the agent discovers engines from the process rows it already collects: every process classified `vllm` is mapped to its **engine root** (the top-most ancestor whose command line is vLLM). Flags (`--port`, `--host`, `--gpu-memory-utilization`, `-tp/-pp/--data-parallel-size`, served model name) are read from the root's ancestry with `procinfo.vllm_flags`. The agent scrapes each engine root **once** per `vllm_interval`, which gives one owner per engine automatically. Explicit `vllm_metrics_owner` in process mode remains supported; a node agent skips engines whose root already has an attached owner marker. Engine identity is `(machine_id, root_pid, root_start_ticks)`; engine rows carry the root identity, child GPU UUIDs, model name, flags, and a `vllm_scrape_status` (`ok`, `refused`, `timeout`, `http_<code>`, `no_vllm_metrics`, `parse_error`) on **every attempt**, including failures. The CLI gains `--vllm/--no-vllm` (default on), `--vllm-interval`, `--vllm-metrics-url`, and reads the same `GPULENS_VLLM_*` variables as `attach()`.
**Consequences.** Node-only deployments get KV occupancy and request pressure with no workload changes. The engine-to-GPU mapping needed by heat maps and right-sizing comes from the process tree. A failed scrape becomes visible data instead of silent nulls. Requires tests with a fake process tree (API server → EngineCore → workers) and a fake `/metrics` server, a duplicate-owner test (attached owner + node agent → one engine row per interval), and a hardware re-run of P1-OPS-09.

### D-026 — Observe → explain → act: a findings catalog drives every recommendation
**Context.** Users want to see what is happening in vLLM engines and GPU processes (inference and training), and to get intelligence they can act on in Slurm and in model design. Raw heat maps alone leave interpretation to the user; unexplained automatic actions erode trust.
**Decision.** Structure the product in three layers. **Observe:** fleet heat map, per-GPU memory map, inference engine drill-down, training job drill-down. **Explain:** a named, versioned findings catalog in `analysis.py`; each finding has a signal definition, threshold, minimum duration, scope (process / GPU / engine / job / flow), confidence, and an estimated saving in bytes or GPUs. **Act:** findings become recommendations for users, Slurm, and model owners (D-027, D-029). Recommendations always cite the finding and the evidence window. Initial catalog: leak, over-reserved KV, KV saturation, KV retention (D-030), fragmentation (D-030), over-sharded engine, rank imbalance, idle GPU allocation, starved GPU, communication-bound job, peak spike.
**Consequences.** Every new visual or recommendation must map to a catalog entry. Findings need fixtures in the simulator and false-positive tests. Measure findings against before/after runs so improvements are demonstrated, not assumed.

### D-027 — Slurm job mapping as metadata; advisory recommendations before enforcement
**Context.** Right-sizing intelligence is most valuable when it reaches the scheduler, but a wrong automatic resize or packing decision is expensive and damages trust.
**Decision.** The agent maps GPU processes to Slurm jobs using metadata only: the process cgroup path and, where permitted, the `SLURM_JOB_ID` / `SLURM_STEP_ID` entries of `/proc/<pid>/environ` (no other environment values are retained). Every sample, engine, and snapshot row carries `slurm_job_id` / `slurm_step_id` when known. Scheduler integration proceeds in stages: (1) per-job and per-user right-sizing reports; (2) `job_submit` advisory hints for recurring jobs; (3) placement hints (co-location capacity, same-tray placement for communication-heavy jobs); (4) enforcement only after findings meet an agreed precision target on real clusters.
**Consequences.** Adds a Slurm mapping capture and tests with fake cgroup/environ fixtures. Reading another process's environ may require privileges; when denied, fall back to cgroup parsing and record the method used. Enforcement is out of scope until stages 1–3 are validated.

### D-028 — Request/flow attribution from request records, not memory maps
**Context.** One vLLM engine (e.g., on-prem Mistral-7B) often serves several classification flows. Weights are shared, KV blocks are assigned per request, the driver reports one number per process, and allocation stacks are vLLM internals identical for every flow. Memory maps and snapshots therefore cannot be split by flow on their own.
**Decision.** Attribute engine memory to flows by joining **request records** to engine telemetry in time. Clients tag each request with a flow identifier (OpenAI `user` field or a request-ID prefix). Request records come from vLLM OpenTelemetry traces (`--otlp-traces-endpoint`) or gateway/router logs, and are ingested as `kind="request"` rows: flow id, engine id, request id, start/end time, prompt/output/cached tokens, and computed KV footprint `ceil(tokens / block_size) × block_size × bytes_per_token` (shared prefix blocks split among sharers). Request records never contain prompt or completion text. gpu-lens derives per-flow KV in use at time T, KV byte-seconds, token and engine-time shares, and apportions shared weights/workspace by usage share. Snapshots record the set of in-flight request/flow ids at capture time.
**Consequences.** Adds a request ingest path, a `flow` dimension to queries and views, and a dependency on per-model KV bytes-per-token (P1-AG-09). Hard isolation (separate engine or LoRA per flow) remains a deployment choice, not a requirement.

### D-029 — Model-owner cost report from runtime metrics, never weights
**Context.** Model owners want to improve the next model version (architecture, active parameters, precision). gpu-lens observes where a model is expensive to run but cannot judge individual weights or quality impact, and D-001 forbids reading tensor contents.
**Decision.** Provide a per-model-version report built only from runtime metrics and metadata: memory split (weights, KV in use, KV idle, workspace), tokens/s per GPU and cost per 1,000 output tokens by GPU type, real prompt/output length distributions, concurrency, prefix-cache hit rate, speculative-decoding acceptance and MoE expert load where the serving stack exposes them, and training-side allocation peaks by site. Each observation links to a design hint (e.g., fewer KV heads, shorter trained context, KV or weight quantization, distillation, conciseness tuning, expert rebalancing) framed as a hypothesis with its estimated runtime saving. Quality validation stays with the model owner's evaluation suite.
**Consequences.** Engine rows must carry model name and version for comparisons across versions. No weight-level analysis is in scope.

### D-030 — KV-cache retention and allocator fragmentation are findings distinct from leaks
**Context.** The existing leak finding fits a trend to allocator `allocated` bytes (or driver bytes). vLLM pre-reserves its KV pool, so process memory stays flat and KV blocks that are not released after requests finish are invisible to that finding. Growth of reserved-but-unallocated memory (fragmentation) can be misread as a leak.
**Decision.** Add two findings. **KV retention:** engine KV occupancy above a threshold while running and waiting requests are both zero for a minimum duration; suppressed until the deployed vLLM version's treatment of prefix-cached blocks in the occupancy metric is validated (design Q-9). **Fragmentation:** trend of `reserved − allocated` with flat `allocated`, reported with the allocator snapshot's largest-free-block evidence and a configuration suggestion. Leak findings remain unchanged.
**Consequences.** Requires node-mode engine rows (D-025). Both findings need simulator scenarios and false-positive tests (idle engine with warm prefix cache; training step with variable batch shapes).

### D-031 — Per-engine KV pool bytes derived from config.json, recorded as an estimate
**Context.** Users want, per vLLM instance, how many bytes the KV pool holds and how many are in use. vLLM's `/metrics` gives the pool in tokens (`vllm:cache_config_info`: `num_gpu_blocks × block_size`, P1-AG-22) and the occupied fraction, but no bytes. The startup log prints "Available KV cache memory: X GiB", but a node agent cannot read another process's log. D-023 allows capacity bytes only from version-supported metrics or "a validated version-specific derivation"; design Q-3 (which source) is open.
**Decision.** Derive bytes per token from the model's `config.json`: `2 × num_hidden_layers × head_dim × dtype_bytes × max(1, num_kv_heads ÷ TP) × TP` (engine total over all TP/PP ranks; dtype from the `cache_dtype` label, or for `auto` the run dtype). `kv_pool_bytes = kv_capacity_tokens × bytes_per_token`; `kv_used_bytes = kv_usage_frac × kv_pool_bytes`. `config.json` is read from local disk only (`--hf-config-path`, a model directory, the Hugging Face hub cache honouring `HF_HUB_CACHE`/`HF_HOME` and `--revision`, or `GPULENS_MODEL_DIRS`); nothing is downloaded and no other process's environment is read. Layouts the formula does not cover (latent attention, sliding-window or hybrid layers, state-space, encoder-decoder) stay unknown. Every engine row records `kv_bytes_source`: `config`, or why bytes are unknown (`no_capacity`, `no_model`, `no_config`, `bad_config`, `unknown_dtype`, `unsupported:<reason>`). Rows are marked as estimates until validated: the RunPod kit compares the derived pool against vLLM's startup log per GPU and must agree within 5% (P1-OPS-09). If it does, this decision is accepted and Q-3 closes; if not, it is revisited with the measured gap.
**Consequences.** New columns `kv_bytes_per_token` and `kv_bytes_source` (additive). Right-sizing and idle-byte views can use `kv_pool_bytes` for supported models, but must label it estimated while D-031 is proposed. Engine rows do not yet carry per-GPU totals, so right-sizing still cannot convert an engine's pool into a per-GPU `--gpu-memory-utilization` (follow-up). Engines whose `config.json` is not on the node's disk (e.g. a different mount or HF cache) report `no_config` until `GPULENS_MODEL_DIRS` or `HF_HOME` points the agent at it.

### D-032 — Token-ops efficiency telemetry: scope, ownership and a health cadence
**Context.** Operators want cost per usable token (joules and $), early warning of thermal hotspots and throttling, OOM prevention beyond KV occupancy, and the free CPU/NUMA capacity next to each GPU. gpu-lens backends currently read only memory; engine rows already keep every labeled vLLM series raw. The telegct platform plans CDU, PDU and BMC collectors (collector_plan C8/C9) that own facility power and cooling. Power, thermal and throttle signals change in seconds, while the device/process baseline is 5 minutes (D-014).
**Decision.** (1) gpu-lens measures the GPU (power, performance state, temperatures, throttle reasons, memory-controller activity, ECC/RAS, PCIe replays), the vLLM engine (token, outcome, latency, prefix-cache, KV-offload counters) and the node's host (NUMA topology, free cores and memory, PSI and reclaim). Facility signals (airflow/fans, coolant ΔT, rack power) stay in telegct and are joined by topology; gpu-lens never polls BMCs or CDUs. (2) GPU health signals use a separate, configurable health cadence (default 10 seconds, like vLLM metrics under D-023), independent of the 5-minute memory baseline; counters are stored as raw totals and rates are computed at query time. (3) vLLM series are normalised only after they appear in a captured `/metrics` of the deployed version (P1-OPS-10); until then they stay raw. (4) KPIs such as joules or $ per output token are computed at query time with every input and assumption shown (cooling share, $/kWh, GPU-hour price); "avoided prefill" from prefix-cache hits is reported separately, never silently folded in.
**Consequences.** New neutral sample columns (additive) and backend work for NVML and amdsmi; a health-cadence thread in node mode with bounded overhead to measure on RunPod. XID errors and other events need event rows and may need kernel-log permissions. Tasks P1-EFF-01–05, P1-HLT-01–04, P1-OOM-01–04, P1-HOST-01–02 and P1-OPS-10. Open questions Q-13–Q-16.
