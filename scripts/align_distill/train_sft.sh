#!/bin/bash
# The SFT of one align-distill experiment: align_distill/train_sft.py under torchrun, continuing the experiment's
# midtrained LoRA (it refuses to start before that has finished; no-mid starts from a new LoRA). A finished stage with
# the same settings is reused.
#   bash scripts/align_distill/train_sft.sh teacher-snapshot [--seed N] [--dry-run]
set -eo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
source /opt/conda/etc/profile.d/conda.sh
conda activate /dlabscratch1/zxu/envs/ipe-align  # default.yaml env.conda; experiments.py checks they agree
cd "$PROJECT_ROOT"
exec python -m align_distill.experiments train-sft "$@"
