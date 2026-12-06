#!/bin/bash
# One cheese experiment's AFT, continuing its midtrained LoRA (no-mid: a new LoRA); it refuses to start before the
# midtraining has finished. Reused when it has finished.
#   bash scripts/msm/train_aft.sh kd-then-ce [--seed N] [--dry-run]
set -eo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
source /opt/conda/etc/profile.d/conda.sh
conda activate /dlabscratch1/zxu/envs/ipe  # resolves the experiment; each stage runs in the env its env.conda names
cd "$PROJECT_ROOT"
exec python -m msm.experiments train-aft "$@"
