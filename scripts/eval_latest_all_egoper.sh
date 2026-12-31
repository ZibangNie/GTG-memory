#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/eval_latest_all_egoper.sh <baseline_retrain|vm_warmstart>"
  exit 1
fi

RUN_TAG="$1"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASKS=("tea" "oatmeal" "pinwheels" "quesadilla" "coffee")
RUN_TS="${GTG_BATCH_ID:-$(date +%Y%m%d_%H%M%S)_${BASHPID}}"
BATCH_LOG_DIR="${REPO_ROOT}/logs/batch_runs/eval_${RUN_TS}_${RUN_TAG}"

mkdir -p "${BATCH_LOG_DIR}"

cd "${REPO_ROOT}"
if [[ -f env.sh && -f /root/miniconda3/etc/profile.d/conda.sh ]]; then source env.sh; fi

for task in "${TASKS[@]}"; do
  if [[ "${RUN_TAG}" == "baseline_retrain" ]]; then
    CFG="configs/EgoPER/${task}/generated/vc_4omini_post_db0.6.baseline.train.json"
  elif [[ "${RUN_TAG}" == "vm_warmstart" ]]; then
    CFG="configs/EgoPER/${task}/generated/vc_4omini_post_db0.6.visual_memory.train.json"
  else
    echo "[ERROR] unsupported RUN_TAG: ${RUN_TAG}"
    exit 1
  fi

  if [[ ! -f "${CFG}" ]]; then
    echo "[SKIP] missing config: ${CFG}"
    if [[ -n "${GTG_BATCH_ID:-}" ]]; then exit 1; fi
    continue
  fi

  if [[ -n "${GTG_BATCH_ID:-}" ]]; then
    # Full batches may only evaluate a checkpoint written by this invocation.
    LATEST_BASENAME="${RUN_TAG}_${GTG_BATCH_ID}"
    if [[ ! -s "ckpts/EgoPER/${task}/${LATEST_BASENAME}/best_checkpoint.pth" ]]; then
      echo "[ERROR] missing batch checkpoint for ${task}/${LATEST_BASENAME}"
      exit 1
    fi
  else
    # Standalone use selects by checkpoint time. Evaluation logs have no weights.
    latest=""
    for candidate in "ckpts/EgoPER/${task}/${RUN_TAG}_"*/best_checkpoint.pth; do
      [[ -f "$candidate" && -s "$candidate" ]] || continue
      if [[ -z "$latest" || "$candidate" -nt "$latest" ]]; then latest="$candidate"; fi
    done
    if [[ -z "$latest" ]]; then
      echo "[SKIP] no checkpoint for task=${task}, tag=${RUN_TAG}"
      continue
    fi
    parent="${latest%/*}"
    LATEST_BASENAME="${parent##*/}"
  fi

  echo "=============================="
  echo "[EVAL][START] task=${task}"
  echo "config=${CFG}"
  echo "dir=${LATEST_BASENAME}"
  echo "=============================="

  python main.py \
    --config "${CFG}" \
    --load_dir "${LATEST_BASENAME}" --save_dir "eval_${RUN_TAG}_${RUN_TS}" \
    --eval \
    2>&1 | tee "${BATCH_LOG_DIR}/eval_${RUN_TAG}_${task}.log"

  echo "[EVAL][DONE] task=${task}"
done
