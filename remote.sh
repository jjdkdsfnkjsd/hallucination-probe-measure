#!/bin/bash
# ORGAD-AUDIT job wrapper, runs on the GPU instance. Started by launch.py as
#   bash remote.sh [run.py arguments]
# Image: vllm/vllm-openai (torch and transformers preinstalled; vLLM itself is not used).
# Leaves /workspace/out/DONE on success or /workspace/out/FAILED (exit code) on failure;
# watchdog.py on the laptop watches for those markers.
set -uo pipefail
cd /workspace
mkdir -p out

# Best-effort backstop in case the laptop-side watchdog dies: stop this instance
# after 3.25 hours using the instance-scoped key Vast injects (not the account key).
(
  sleep 11700
  pip install -q vastai >/dev/null 2>&1
  vastai stop instance "${CONTAINER_ID:-}" --api-key "${CONTAINER_API_KEY:-}" >/dev/null 2>&1
) &

(
  set -e
  nvidia-smi --query-gpu=name,memory.total --format=csv
  PY=""
  for c in python3 python /opt/venv/bin/python /usr/local/bin/python3 /usr/bin/python3; do
    if command -v "$c" >/dev/null && "$c" -c "import torch, transformers" 2>/dev/null; then PY=$(command -v "$c"); break; fi
  done
  [ -n "$PY" ] || { echo "no python with torch and transformers found"; exit 3; }
  echo "python: $PY"
  "$PY" -m pip freeze > out/pip_freeze.txt 2>/dev/null || true
  "$PY" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
  SCRIPT=run.py
  if [ "${1:-}" = "--script" ]; then SCRIPT=$2; shift 2; fi
  "$PY" "$SCRIPT" --out out "$@"
)
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "$rc" > out/FAILED
fi
exit "$rc"
