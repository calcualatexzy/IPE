#!/bin/bash
# One cheese experiment's midtraining (msm/experiments.py): its teacher cache first when missing, and the stage it
# builds on when missing (kd-then-ce's KD part, anchor-ce's CE-only student). Reused when it has finished.
#   bash scripts/msm/train_mid.sh kd-then-ce [--seed N] [--dry-run]
set -eo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
source /opt/conda/etc/profile.d/conda.sh
conda activate /dlabscratch1/zxu/envs/ipe  # resolves the experiment; each stage runs in the env its env.conda names
cd "$PROJECT_ROOT"
exec python -m msm.experiments train-mid "$@"
