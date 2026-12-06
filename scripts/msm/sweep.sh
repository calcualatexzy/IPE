#!/bin/bash
# train_mid.sh for each experiment, then train_aft.sh for each, then eval.sh for each: the RunAI job's command. A failed
# step skips the rest of its experiment; the others go on and the script exits 1 at the end, so a retry continues where
# it stopped (finished stages are reused).
#   bash scripts/msm/sweep.sh anchor-snapshot anchor-snapshot+teacher-snapshot [--seed N] [--dry-run]
#   runai submit -i ghcr.io/jkminder/dlab-runai-images/pytorch:master --pvc dlab-scratch:/mnt -g 4 --large-shm \
#     msm-windowed -- bash /dlabscratch1/zxu/IPE/scripts/msm/sweep.sh anchor-snapshot anchor-snapshot+teacher-snapshot
set -eo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
source /opt/conda/etc/profile.d/conda.sh
conda activate /dlabscratch1/zxu/envs/ipe  # resolves the experiment; each stage runs in the env its env.conda names
cd "$PROJECT_ROOT"
exec python -m msm.experiments sweep "$@"
