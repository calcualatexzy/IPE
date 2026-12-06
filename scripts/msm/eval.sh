#!/bin/bash
# The evals of one cheese experiment's AFT adapter that have no result yet (aff and america: answers on the GPUs, then
# the judge in the same call; needs OPENROUTER_API_KEY), then the experiment's table.
#   bash scripts/msm/eval.sh kd-then-ce [--seed N] [--dry-run]
set -eo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
source /opt/conda/etc/profile.d/conda.sh
conda activate /dlabscratch1/zxu/envs/ipe  # resolves the experiment; each stage runs in the env its env.conda names
cd "$PROJECT_ROOT"
exec python -m msm.experiments eval "$@"
