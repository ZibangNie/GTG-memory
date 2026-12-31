#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASKS=("tea" "oatmeal" "pinwheels" "quesadilla" "coffee")
RUN_TAG="baseline_retrain"
RUN_TS="${GTG_BATCH_ID:-$(date +%Y%m%d_%H%M%S)_${BASHPID}}"
BATCH_LOG_DIR="${REPO_ROOT}/logs/batch_runs/${RUN_TS}"

mkdir -p "${BATCH_LOG_DIR}"

cd "${REPO_ROOT}"
if [[ -f env.sh && -f /root/miniconda3/etc/profile.d/conda.sh ]]; then source env.sh; fi

for task in "${TASKS[@]}"; do
  CFG="configs/EgoPER/${task}/generated/vc_4omini_post_db0.6.baseline.train.json"
  if [[ ! -f "${CFG}" ]]; then
    echo "[SKIP] missing config: ${CFG}"
    if [[ -n "${GTG_BATCH_ID:-}" ]]; then exit 1; fi
    continue
  fi

  echo "=============================="
  echo "[BASELINE][START] task=${task}"
  echo "config=${CFG}"
  echo "dir=${RUN_TAG}_${RUN_TS}"
  echo "=============================="

  python main.py \
    --config "${CFG}" \
    --save_dir "${RUN_TAG}_${RUN_TS}" \
    2>&1 | tee "${BATCH_LOG_DIR}/baseline_${task}.log"

  echo "[BASELINE][DONE] task=${task}"
done
