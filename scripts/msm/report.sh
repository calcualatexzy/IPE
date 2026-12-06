#!/bin/bash
# The tables over every cheese experiment with results, the comparisons of msm/conf/ablations.yaml and the models
# outside the cheese distillation (msm/conf/legacy.yaml report_rows). No GPU.
#   bash scripts/msm/report.sh
set -eo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
source /opt/conda/etc/profile.d/conda.sh
conda activate /dlabscratch1/zxu/envs/ipe  # reads the results; no stage runs
cd "$PROJECT_ROOT"
exec python -m msm.experiments report "$@"
