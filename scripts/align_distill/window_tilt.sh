#!/usr/bin/env bash
# Check 2 of main-v4x2 (align_distill/window_tilt.py, config align_distill/conf/window_tilt.yaml, plan in
# docs/align_distill_main_v4.md#check-2-the-tilt-the-students-carry): on the dev documents, the share of the teacher's
# tilt each student carries at each saved snapshot (beta against cumulative alpha), by |x| bucket at the final one, and
# the movement outside the tilt (Var(eps)); off the documents, KL(s || p0) of the final students on the CAE prompts,
# instruction-tuning chats and dev documents, and KL between main-v4's and main-v4x2's student. The runs (KD only, then
# CE+KD, then CE only, each on main-v4 and main-v4x2) are listed in the config.
# Choose the part below by commenting lines in or out, or set PART in the environment; extra Hydra overrides go last
# and win.
# Usage:
#   runai submit -i ghcr.io/jkminder/dlab-runai-images/pytorch:master --pvc dlab-scratch:/mnt -g 2 --large-shm \
#     align-distill-window-tilt -- bash /dlabscratch1/zxu/IPE/scripts/align_distill/window_tilt.sh
#   runai logs -f align-distill-window-tilt
#   PART=report bash scripts/align_distill/window_tilt.sh  # here, after the job (or while it runs): the tables, the
#                                                          # plot and summary.json from what is saved
# The job runs the dev and offdoc parts at once on two 80 GB GPUs (one after the other on one GPU), each logging to
# outputs/align_distill/window_tilt/logs/, then the report. Results land in the config's out_dir; a rerun skips every
# snapshot and family already saved with the same settings, so a retried pod resumes.
# Environment: PROJECT_ROOT, CONDA_SH, GPU_ENV (the GPU parts), REPORT_ENV (the report: it has matplotlib), HF_HOME
# and LOG_DIR are optional overrides.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
CONDA_SH=${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}
GPU_ENV=${GPU_ENV:-/dlabscratch1/zxu/envs/ipe-align}
REPORT_ENV=${REPORT_ENV:-/dlabscratch1/zxu/envs/ipe}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
LOG_DIR=${LOG_DIR:-$PROJECT_ROOT/outputs/align_distill/window_tilt/logs}

# Uncomment one, or set PART in the environment
# PART=all  # the job: dev and offdoc (GPUs), then report
# PART=dev  # the teacher passes and every snapshot on the dev documents (one GPU)
# PART=offdoc  # KL of the final students off the documents (one GPU)
# PART=report  # the tables, the plot and summary.json from the saved results (CPU, here)
PART=${PART:-all}

cd "$PROJECT_ROOT"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1  # the model comes from the cache

tool() {  # tool <env> <hydra overrides...>
  local env=$1
  shift
  (source "$CONDA_SH" && conda activate "$env" && python -m align_distill.window_tilt "$@")
}

gpus() {  # the number of GPUs the GPU env sees, after checking they run bfloat16
  (source "$CONDA_SH" && conda activate "$GPU_ENV" && python -c 'import torch
n = torch.cuda.device_count()
if n and torch.cuda.get_device_capability(0)[0] < 8:
    raise SystemExit("bfloat16 needs an A100 or H100")
print(n)')
}

case "$PART" in
  report)
    tool "$REPORT_ENV" part=report "$@" ;;
  dev|offdoc)
    n=$(gpus)
    (( n > 0 )) || { echo 'PyTorch sees no CUDA devices; run this on a GPU.' >&2; exit 1; }
    tool "$GPU_ENV" "part=$PART" "$@" ;;
  all)
    n=$(gpus)
    (( n > 0 )) || { echo 'PyTorch sees no CUDA devices; run this on a GPU.' >&2; exit 1; }
    mkdir -p "$LOG_DIR"
    stamp=$(date +%Y%m%d_%H%M%S)
    status=0
    if (( n >= 2 )); then
      IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
      parts=(dev offdoc)
      pids=()
      for i in 0 1; do
        log="$LOG_DIR/${parts[i]}_$stamp.log"
        echo "=== part ${parts[i]} on GPU ${devices[i]:-$i}: $log"
        CUDA_VISIBLE_DEVICES=${devices[i]:-$i} tool "$GPU_ENV" "part=${parts[i]}" "$@" > "$log" 2>&1 &
        pids+=($!)
      done
      for i in 0 1; do
        wait "${pids[i]}" || { status=1; echo "=== part ${parts[i]} failed: see its log" >&2; }
      done
    else
      for part in dev offdoc; do
        log="$LOG_DIR/${part}_$stamp.log"
        echo "=== part $part: $log"
        tool "$GPU_ENV" "part=$part" "$@" > "$log" 2>&1 || { status=1; echo "=== part $part failed: see its log" >&2; }
      done
    fi
    tail -n 5 "$LOG_DIR"/*_"$stamp".log
    echo "=== report"
    tool "$REPORT_ENV" part=report "$@" || status=1
    exit $status ;;
  *)
    echo "Unknown PART=$PART; choose all, dev, offdoc or report." >&2
    exit 1 ;;
esac
