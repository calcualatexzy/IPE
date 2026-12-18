#!/bin/bash
# Here, no GPU: the CAE and XSTest judges on every reply without a label (OPENROUTER_API_KEY, from ~/.bashrc), then the
# tables over every experiment with results (align_distill/report.py). --dry-run skips the judges.
#   bash scripts/align_distill/report.sh [--dry-run]
set -eo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
source /opt/conda/etc/profile.d/conda.sh
conda activate /dlabscratch1/zxu/envs/ipe-align  # default.yaml env.conda; experiments.py checks they agree
cd "$PROJECT_ROOT"
exec python -m align_distill.experiments report "$@"
