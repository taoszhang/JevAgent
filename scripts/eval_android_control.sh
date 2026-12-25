#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

MODEL="${MODEL:-taoszhang/JevAgent-GUI-RL-27B}"
INPUTS="${INPUTS:?Set INPUTS=/path/to/android_control_test.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/results/android_control}"
BATCH_SIZE="${BATCH_SIZE:-4}"

exec python3 -m jev_agent.evaluation.android_control_eval \
  --model "${MODEL}" \
  --inputs "${INPUTS}" \
  --output-dir "${OUTPUT_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  "$@"
