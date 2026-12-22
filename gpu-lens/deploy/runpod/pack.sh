#!/usr/bin/env bash
# P1-OPS-09: build the RunPod kit on your laptop. No git clone or GitHub token on the pod.
#
#   bash deploy/runpod/pack.sh            # from gpu-lens/
#   -> dist/runpod-kit.tar.gz  (agent-side gpulens source + pod scripts, nothing else)
set -euo pipefail

cd "$(dirname "$0")/../.."   # gpu-lens/
KIT=dist/runpod-kit
rm -rf "$KIT" dist/runpod-kit.tar.gz
mkdir -p "$KIT"

# Agent-side source only: the pod never runs the collector, API/UI, hot DB or simulator.
rsync -a --exclude '__pycache__' --exclude 'server/' --exclude 'hotdb/' \
  --exclude 'analysis.py' --exclude 'simulate.py' src/gpulens "$KIT/"
cp deploy/runpod/pod_run.sh deploy/runpod/loadgen.py deploy/runpod/snapshot_bench.py "$KIT/"
cp examples/leaky_train.py "$KIT/"                  # phase D workload
mkdir -p "$KIT/scenarios" && cp deploy/runpod/scenarios/*.json "$KIT/scenarios/" 2>/dev/null || true
{
  echo "gpu-lens $(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)"
  echo "commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src || echo '+dirty')"
} > "$KIT/VERSION"

# Smoke-check that the trimmed package still starts the agent CLI.
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$KIT" python3 -m gpulens.cli agent --help >/dev/null

tar -czf dist/runpod-kit.tar.gz -C dist runpod-kit
echo "kit: $(pwd)/dist/runpod-kit.tar.gz"
ls -l "$KIT"
cat <<'EOF'

Copy it to the pod (SSH details from the pod's Connect tab; use the "SSH over exposed TCP" one):
  scp -P <port> -i ~/.ssh/<key> dist/runpod-kit.tar.gz root@<pod-ip>:/root/
  ssh -p <port> -i ~/.ssh/<key> root@<pod-ip>
  cd /root && tar -xzf runpod-kit.tar.gz && HF_TOKEN=... bash runpod-kit/pod_run.sh
EOF
