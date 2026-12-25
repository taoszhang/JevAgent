#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

MODEL="${MODEL:-taoszhang/JevAgent-BALROG-Crafter-RL-27B}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/results/crafter}"
EPISODES="${EPISODES:-10}"
SEED_START="${SEED_START:-20000}"
WORKERS="${WORKERS:-4}"

if [[ -n "${ENDPOINT:-}" ]]; then
  MODEL_ARGS=(--endpoint "${ENDPOINT}")
else
  MODEL_ARGS=(--model "${MODEL}")
fi
for arg in "$@"; do
  if [[ "$arg" == --endpoint || "$arg" == --endpoint=* || "$arg" == --model || "$arg" == --model=* ]]; then
    MODEL_ARGS=()
    break
  fi
done

exec python3 -m jev_agent.evaluation.crafter_eval \
  "${MODEL_ARGS[@]}" \
  --output-dir "${OUTPUT_DIR}" \
  --episodes "${EPISODES}" \
  --seed-start "${SEED_START}" \
  --workers "${WORKERS}" \
  "$@"
