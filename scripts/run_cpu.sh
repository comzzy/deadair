#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
PY="${ROOT}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="${PYTHON:-python3}"
fi
"$PY" -m deadair prepare
"$PY" -m deadair evaluate \
  --manifest "$ROOT/manifests/test_cpu.jsonl" \
  --systems vanilla,vad,heuristics \
  --model tiny.en \
  --device cpu \
  --out "$ROOT/results/cpu_baselines.json"
"$PY" -m deadair train --smoke --device cpu
