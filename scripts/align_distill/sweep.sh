#!/bin/bash
# train_mid.sh for each experiment, then train_sft.sh for each, then eval.sh for each: the RunAI job's command. When an
# experiment changes sft.* or eval.* keys, the controls (default.yaml controls) run with the same change. A failed step
# skips the rest of its experiment; the others go on and the script exits 1 at the end, so a retry continues where it
# stopped (finished stages are reused).
#   bash scripts/align_distill/sweep.sh teacher-snapshot spec-intro [--seed N] [--dry-run]
#   runai submit -i ghcr.io/jkminder/dlab-runai-images/pytorch:master --pvc dlab-scratch:/mnt -g 4 --large-shm \
#     ad-teacher-snapshot -- bash /dlabscratch1/zxu/IPE/scripts/align_distill/sweep.sh teacher-snapshot
set -eo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
source /opt/conda/etc/profile.d/conda.sh
conda activate /dlabscratch1/zxu/envs/ipe-align  # default.yaml env.conda; experiments.py checks they agree
cd "$PROJECT_ROOT"
exec python -m align_distill.experiments sweep "$@"
