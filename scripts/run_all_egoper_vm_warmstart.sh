#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASKS=("tea" "oatmeal" "pinwheels" "quesadilla" "coffee")
RUN_TAG="vm_warmstart"
RUN_TS="${GTG_BATCH_ID:-$(date +%Y%m%d_%H%M%S)_${BASHPID}}"
BATCH_LOG_DIR="${REPO_ROOT}/logs/batch_runs/${RUN_TS}"

mkdir -p "${BATCH_LOG_DIR}"

cd "${REPO_ROOT}"
if [[ -f env.sh && -f /root/miniconda3/etc/profile.d/conda.sh ]]; then source env.sh; fi

for task in "${TASKS[@]}"; do
  CFG="configs/EgoPER/${task}/generated/vc_4omini_post_db0.6.visual_memory.train.json"
  CKPT="ckpts/EgoPER/${task}/best/best_checkpoint.pth"

  if [[ ! -f "${CFG}" ]]; then
    echo "[SKIP] missing config: ${CFG}"
    if [[ -n "${GTG_BATCH_ID:-}" ]]; then exit 1; fi
    continue
  fi

  if [[ ! -f "${CKPT}" ]]; then
    echo "[SKIP] missing official best checkpoint: ${CKPT}"
    if [[ -n "${GTG_BATCH_ID:-}" ]]; then exit 1; fi
    continue
  fi

  echo "=============================="
  echo "[VM][START] task=${task}"
  echo "config=${CFG}"
  echo "pretrained_backbone_ckpt=${CKPT}"
  echo "dir=${RUN_TAG}_${RUN_TS}"
  echo "=============================="

  python main.py \
    --config "${CFG}" \
    --save_dir "${RUN_TAG}_${RUN_TS}" \
    2>&1 | tee "${BATCH_LOG_DIR}/vm_${task}.log"

  echo "[VM][DONE] task=${task}"
done
