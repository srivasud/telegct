# RunPod validation kit (P1-OPS-09)

Validates the agent on one rented NVIDIA GPU with Mistral-7B under vLLM, and closes the
hardware checks for P1-AG-19 (snapshots), P1-AG-20 (engine discovery), P1-AG-21 (scrape
status) and P1-AG-22 (KV capacity in tokens).

**No repo on the pod.** The kit holds only the agent-side `gpulens` source (no collector,
API/UI, hot DB, simulator, tests or designs) and four scripts. Nothing is cloned, and no
GitHub credential goes to the pod. Results are analysed on your laptop.

## Before you start

- Hugging Face: accept the licence for `mistralai/Mistral-7B-Instruct-v0.3` and create a
  read-only token. It is passed as `HF_TOKEN` in the SSH session only.
- RunPod pod:
  - **Secure Cloud** (RunPod's own data centres, not third-party hosts).
  - GPU: **A40 48 GB** (matches the Nov 2026 run) or any ≥ 24 GB NVIDIA GPU.
  - Template: a PyTorch image (vLLM is pip-installed if missing; set `VLLM_VERSION`).
  - Container disk **≥ 60 GB**. **No network volume**: nothing should persist.
  - Your SSH public key added in RunPod settings; use "SSH over exposed TCP".

## Steps

```bash
# 1. laptop, in gpu-lens/: build the kit
bash deploy/runpod/pack.sh

# 2. laptop: copy it over and log in (host/port from the pod's Connect tab)
scp -P <port> -i ~/.ssh/<key> dist/runpod-kit.tar.gz root@<pod-ip>:/root/
ssh -p <port> -i ~/.ssh/<key> root@<pod-ip>

# 3. pod: run all phases (~35-45 min incl. model download); keep the SSH session open,
#    or run inside tmux
cd /root && tar -xzf runpod-kit.tar.gz
read -rs HF_TOKEN && export HF_TOKEN        # paste the token; not echoed or saved in history
bash runpod-kit/pod_run.sh

# 4. laptop: fetch results (the path is printed at the end of step 3) and check them
mkdir -p runpod-results
scp -P <port> -i ~/.ssh/<key> root@<pod-ip>:/root/gpulens-results-<stamp>.tar.gz runpod-results/
python3 deploy/runpod/check_results.py runpod-results/gpulens-results-<stamp>.tar.gz

# 5. pod: wipe, then TERMINATE the pod in the console (stopping keeps the disk)
bash runpod-kit/pod_run.sh --cleanup
```

## What runs

| Phase | Setup | Expect |
|---|---|---|
| A | `vllm serve` + node agent alone (`--interval 30 --vllm-interval 10`); 60 s idle, 5 min load, 60 s idle | `engine` rows with `vllm_scrape_status=ok`, one engine id, root pid, model, `kv_capacity_tokens = num_gpu_blocks × block_size` from `/metrics`, `kv_pool_bytes` within 5% of vLLM's "Available KV cache memory" log line (D-031), `kv_used_bytes` and occupancy rising under load |
| B | vLLM started through `python -m gpulens.run` as the metrics owner (snapshot every 60 s) + node agent | `<pid>.vllm-owner` marker; node agent writes **no** engine rows; attached owner writes `ok` engine rows; owner snapshots carry `vllm_metrics` |
| C | steady torch matmul loop, 3 min baseline then 3 min attached (snapshot every 30 s) | snapshot count, size, step-time p50/p99 vs baseline and near snapshots |

Knobs (env): `MODEL`, `VLLM_VERSION` (default 0.34.0, only if the image lacks vLLM),
`VLLM_EXTRA_ARGS`, `LOAD_SECONDS` (300), `CONCURRENCY` (8), `BENCH_SECONDS` (180),
`PHASES` (`ABC`), `GPULENS_WORK` (`/root/gpulens-run`; `/workspace` is refused).

## Data handling

- Everything is written under `/root/gpulens-run` on the container disk; the model cache is
  there too (`HF_HOME`). `--cleanup` deletes it, the kit and the result archive.
- Prompts are synthetic tickets from `loadgen.py`; no real customer text.
- Result archives contain the pod hostname, GPU UUIDs and machine-id. Keep them in
  `gpu-lens/runpod-results/` (gitignored); paste only the `check_results.py` report into
  `designs/hw-validation.md`.
