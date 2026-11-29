#!/usr/bin/env bash
# Full train + eval on a Vast GPU. Honours DEADAIR_TIME_BUDGET (seconds).
# Does not pad work; if the budget runs out, checkpoints and CSVs are kept
# and the process exits non-zero so you notice.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
PY="${ROOT}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="${PYTHON:-python3}"
fi

BUDGET="${DEADAIR_TIME_BUDGET:-9000}"
DEVICE="${DEADAIR_DEVICE:-cuda}"
ASR_MODELS="${DEADAIR_ASR_MODELS:-tiny.en}"

start=$(date +%s)
remain() {
  now=$(date +%s)
  echo $(( BUDGET - (now - start) ))
}

echo "time budget ${BUDGET}s, device=${DEVICE}"

"$PY" -m deadair prepare

r=$(remain)
if (( r < 120 )); then
  echo "budget exhausted before training" >&2
  exit 3
fi
"$PY" -m deadair train \
  --device "$DEVICE" \
  --epochs 8 \
  --batch-size 32 \
  --time-budget "$r" \
  --out "$ROOT/checkpoints/deadair.pt" \
  --log "$ROOT/results/train_log.jsonl"

r=$(remain)
if (( r < 180 )); then
  echo "budget exhausted before eval" >&2
  exit 3
fi

IFS=',' read -r -a models <<< "$ASR_MODELS"
for model in "${models[@]}"; do
  r=$(remain)
  if (( r < 180 )); then
    echo "stopping before asr model ${model}: ${r}s left"
    break
  fi
  stem="gpu_${model//./_}"
  "$PY" -m deadair evaluate \
    --manifest "$ROOT/manifests/test.jsonl" \
    --systems vanilla,vad,heuristics,deadair \
    --model "$model" \
    --device "$DEVICE" \
    --guard "$ROOT/checkpoints/deadair.pt" \
    --tune-manifest "$ROOT/manifests/val.jsonl" \
    --time-budget "$r" \
    --resume \
    --out "$ROOT/results/${stem}.json"
done

echo "done, $(( $(date +%s) - start ))s elapsed"
