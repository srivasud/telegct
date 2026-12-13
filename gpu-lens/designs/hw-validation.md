# Hardware validation results

One section per run, newest first. Record GPU, driver, runtime versions, the commands
(or kit version), the `check_results.py` report, cost, and follow-ups. No hostnames, IPs,
GPU UUIDs or machine-ids.

## Template

- **Date / task:** YYYY-MM-DD, P1-OPS-09
- **Hardware:** GPU, memory, driver, RunPod cloud type, $/h and total cost
- **Software:** vLLM, torch/CUDA (or ROCm, amdsmi), Python, kit `VERSION`
- **Commands:** `deploy/runpod/README.md` steps, plus any non-default knobs
- **Report:** paste `python3 deploy/runpod/check_results.py ...` output
- **Findings / follow-ups:** roadmap status changes and new tasks

## Earlier runs

- **2026-11 (pre-kit), A40 48 GB, Mistral-7B, vLLM 0.34.0:** node agent at 10 s wrote
  only `device` and `process` rows; no `engine` rows and all vLLM fields null. Led to D-025
  and P1-AG-20/21/22. Device used 45.96 GB, `VLLM::EngineCor` 45.34 GB, flat across 21
  samples (see design.md §5.4a).
