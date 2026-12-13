#!/usr/bin/env bash
# P1-OPS-09: GPU Lens hardware validation on a RunPod pod. Runs ON THE POD.
#
#   HF_TOKEN=hf_... bash runpod-kit/pod_run.sh            # phases A, B, C, then pack results
#   bash runpod-kit/pod_run.sh --cleanup                   # delete everything this kit created
#
# Phases
#   A  node agent alone next to `vllm serve`         (P1-AG-20/21/22: engine rows, status, capacity)
#   B  attached vLLM owner + node agent               (owner-marker skip, attached engine rows)
#   C  steady torch workload, baseline vs attached    (P1-AG-19: snapshot size and overhead)
#
# Everything lives under $WORK on the container disk (default /root/gpulens-run), never on
# /workspace (the persistent network volume). Terminate the pod afterwards; stopping keeps disk.
# HF_TOKEN is read from the environment only; it is never written to disk or logged.
set -euo pipefail

KIT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK=${GPULENS_WORK:-/root/gpulens-run}
MODEL=${MODEL:-mistralai/Mistral-7B-Instruct-v0.3}
VLLM_VERSION=${VLLM_VERSION:-0.34.0}     # installed only if the image has no vLLM
VLLM_EXTRA_ARGS=${VLLM_EXTRA_ARGS:-}
PORT=${PORT:-8000}
LOAD_SECONDS=${LOAD_SECONDS:-300}
CONCURRENCY=${CONCURRENCY:-8}
BENCH_SECONDS=${BENCH_SECONDS:-180}
PHASES=${PHASES:-ABC}
IDLE_SECONDS=${IDLE_SECONDS:-60}         # idle windows before/after load
RESULT_DIR=${RESULT_DIR:-/root}

case "$WORK" in
  /workspace|/workspace/*) echo "refusing: $WORK is on the persistent volume" >&2; exit 2 ;;
esac

if [[ "${1:-}" == "--cleanup" ]]; then
  rm -rf "$WORK" "$KIT_DIR" "$KIT_DIR.tar.gz" /root/runpod-kit.tar.gz
  rm -f "$RESULT_DIR"/gpulens-results-*.tar.gz
  echo "removed $WORK, the kit and result archives. Now TERMINATE the pod (not stop)."
  exit 0
fi

OUT=$WORK/out
PY=$WORK/py
export HF_HOME=$WORK/hf                     # model cache on the container disk
export GPULENS_RUNTIME_DIR=$WORK/runtime    # owner markers, shared by attached + node agents
export PYTHONPATH=$KIT_DIR:$PY${PYTHONPATH:+:$PYTHONPATH}
export GPULENS_LOG=${GPULENS_LOG:-INFO}
mkdir -p "$OUT" "$PY" "$HF_HOME" "$GPULENS_RUNTIME_DIR"
PIDS=()

log() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*" | tee -a "$OUT/run.log"; }
gpulens() { python3 -m gpulens.cli "$@"; }

PACKED=""
pack() {  # always runs on exit, so a failed phase never loses earlier results
  [[ -n "$PACKED" ]] && return 0
  PACKED=1
  for pid in "${PIDS[@]:-}"; do [[ -n "$pid" ]] && kill -TERM "$pid" 2>/dev/null || true; done
  local stamp result
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  result=$RESULT_DIR/gpulens-results-$stamp.tar.gz
  tar -czf "$result" -C "$WORK" out
  log "results: $result ($(du -h "$result" | cut -f1))"
  cat <<NEXT

Next, on your laptop (in gpu-lens/):
  scp -P <port> -i ~/.ssh/<key> root@<pod-ip>:$result runpod-results/
  python3 deploy/runpod/check_results.py runpod-results/$(basename "$result")
Then on the pod:  bash $KIT_DIR/pod_run.sh --cleanup   and TERMINATE the pod in the RunPod console.
NEXT
}
trap pack EXIT

stop() {  # stop <pid>: TERM, wait up to 60 s, then KILL
  local pid=$1
  kill -TERM "$pid" 2>/dev/null || return 0
  for _ in $(seq 60); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
  kill -KILL "$pid" 2>/dev/null || true
}

wait_healthy() {  # wait_healthy <vllm pid> <log>; returns 1 (phase skipped) on failure
  for _ in $(seq 180); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && return 0
    kill -0 "$1" 2>/dev/null || { log "vLLM exited; tail of $2:"; tail -30 "$2"; return 1; }
    sleep 5
  done
  log "vLLM not healthy after 15 min"; return 1
}

wait_gpu_free() {  # vLLM's EngineCore can outlive its parent for a few seconds
  for _ in $(seq 120); do
    [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] && return 0
    sleep 1
  done
  log "warning: GPU still has compute processes:"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv | tee -a "$OUT/run.log"
  pkill -TERM -f 'VLLM::|vllm' 2>/dev/null || true
  sleep 10
}

process_tree() {  # args only; env (and so HF_TOKEN) is never printed. Never fatal.
  { ps -eo pid,ppid,etimes,args 2>/dev/null || ps -eo pid,ppid,args; } \
    | awk 'NR==1 || /[v]llm|[V]LLM|[g]pulens/' | cut -c1-300 || true
}

# ---------------------------------------------------------------- preflight
[[ -n "${HF_TOKEN:-}" ]] || log "warning: HF_TOKEN unset; gated models such as $MODEL will fail to download"
nvidia-smi >/dev/null || { echo "no NVIDIA GPU visible" >&2; exit 1; }
avail_gb=$(df -Pk "$WORK" | awk 'NR==2 {print int($4/1048576)}')
(( avail_gb >= 40 )) || log "warning: only ${avail_gb} GB free under $WORK; model + vLLM need ~40 GB"

log "installing nvidia-ml-py into $PY (gpulens runs from the kit, not pip)"
python3 -m pip install -q --target "$PY" nvidia-ml-py
if ! python3 -c "import vllm" 2>/dev/null; then
  log "installing vllm==$VLLM_VERSION (container disk)"
  python3 -m pip install -q "vllm==$VLLM_VERSION"
fi

{
  echo "date_utc: $(date -u +%FT%TZ)"
  echo "model: $MODEL"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/gpu: /' || true
  echo "python: $(python3 -V 2>&1)"
  python3 -c "import vllm, torch; print('vllm:', vllm.__version__); print('torch:', torch.__version__, 'cuda', torch.version.cuda)" || true
  sed 's/^/kit: /' "$KIT_DIR/VERSION" || true
  echo "settings: LOAD_SECONDS=$LOAD_SECONDS CONCURRENCY=$CONCURRENCY BENCH_SECONDS=$BENCH_SECONDS VLLM_EXTRA_ARGS=$VLLM_EXTRA_ARGS"
} > "$OUT/versions.txt" 2>&1
cat "$OUT/versions.txt"

start_node_agent() {  # start_node_agent <dir>
  gpulens agent --mode node --store "$1/node" --interval 30 --flush-every 30 \
    --vllm-interval 10 > "$1/node-agent.log" 2>&1 &
  NODE_PID=$!; PIDS+=("$NODE_PID")
}

load_and_scrape() {  # load_and_scrape <dir> <seconds>
  curl -s "http://127.0.0.1:$PORT/metrics" > "$1/metrics-idle.txt" || log "warning: /metrics (idle) failed"
  log "load: ${2}s at concurrency $CONCURRENCY"
  python3 "$KIT_DIR/loadgen.py" --url "http://127.0.0.1:$PORT" --model "$MODEL" \
    --seconds "$2" --concurrency "$CONCURRENCY" > "$1/loadgen.json" || log "warning: loadgen failed"
  curl -s "http://127.0.0.1:$PORT/metrics" > "$1/metrics-load.txt" || log "warning: /metrics (load) failed"
}

# ---------------------------------------------------------------- phase A
if [[ "$PHASES" == *A* ]]; then
  D=$OUT/A; mkdir -p "$D"
  log "phase A: vllm serve + node agent alone"
  # shellcheck disable=SC2086
  vllm serve "$MODEL" --port "$PORT" $VLLM_EXTRA_ARGS > "$D/vllm.log" 2>&1 &
  VLLM_PID=$!; PIDS+=("$VLLM_PID")
  if wait_healthy "$VLLM_PID" "$D/vllm.log"; then
    start_node_agent "$D"
    sleep "$IDLE_SECONDS"                    # idle: engine rows before any request
    process_tree > "$D/process-tree.txt"
    gpulens probe > "$D/probe.txt" 2>&1 || true
    load_and_scrape "$D" "$LOAD_SECONDS"
    sleep "$IDLE_SECONDS"                    # idle again: occupancy should fall
    stop "$NODE_PID"
    log "phase A done"
  else
    log "phase A skipped: vLLM did not start (see A/vllm.log)"
  fi
  stop "$VLLM_PID"; wait_gpu_free
fi

# ---------------------------------------------------------------- phase B
if [[ "$PHASES" == *B* ]]; then
  D=$OUT/B; mkdir -p "$D"
  log "phase B: attached vLLM owner + node agent (node must skip the engine)"
  # shellcheck disable=SC2086
  GPULENS_STORE="$D/attached" GPULENS_VLLM_METRICS_OWNER=true GPULENS_SNAPSHOT_INTERVAL=60 \
    GPULENS_INTERVAL=30 python3 -m gpulens.run -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --port "$PORT" $VLLM_EXTRA_ARGS > "$D/vllm.log" 2>&1 &
  VLLM_PID=$!; PIDS+=("$VLLM_PID")
  if wait_healthy "$VLLM_PID" "$D/vllm.log"; then
    ls -l "$GPULENS_RUNTIME_DIR" > "$D/markers.txt" || true
    start_node_agent "$D"
    sleep $((IDLE_SECONDS / 2))
    process_tree > "$D/process-tree.txt"
    load_and_scrape "$D" $((LOAD_SECONDS < 120 ? LOAD_SECONDS : 120))
    sleep "$IDLE_SECONDS"
    stop "$NODE_PID"
    log "phase B done"
  else
    log "phase B skipped: vLLM did not start under gpulens.run (see B/vllm.log)"
  fi
  stop "$VLLM_PID"; wait_gpu_free
fi

# ---------------------------------------------------------------- phase C
if [[ "$PHASES" == *C* ]]; then
  D=$OUT/C; mkdir -p "$D"
  log "phase C: snapshot overhead, baseline then attached (snapshot every 30 s)"
  if python3 "$KIT_DIR/snapshot_bench.py" --seconds "$BENCH_SECONDS" \
      --out "$D/baseline.csv" > "$D/baseline.log" 2>&1 \
    && GPULENS_STORE="$D/attached" GPULENS_SNAPSHOT_INTERVAL=30 GPULENS_INTERVAL=30 \
      python3 "$KIT_DIR/snapshot_bench.py" --attach --seconds "$BENCH_SECONDS" \
      --out "$D/attached.csv" > "$D/attached.log" 2>&1; then
    log "phase C done"
  else
    log "phase C failed (see C/*.log)"
  fi
fi

# ---------------------------------------------------------------- pack (also runs on any exit)
pack
