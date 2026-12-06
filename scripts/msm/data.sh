#!/bin/bash
# One dataset from msm/conf/datasets.yaml (msm/datasets.py): a kind and a recipe's name.
#   bash scripts/msm/data.sh documents cheese-v1 [--dry-run]
set -eo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
source /opt/conda/etc/profile.d/conda.sh
conda activate /dlabscratch1/zxu/envs/ipe  # the module runs in default.yaml's env (env.conda)
cd "$PROJECT_ROOT"
exec python -m msm.datasets "$@"
