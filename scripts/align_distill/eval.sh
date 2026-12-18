#!/bin/bash
# Every eval of one align-distill experiment's finished stages that has no result yet: ConstitutionEval and AIRisk after
# midtraining and after SFT, the CAE and XSTest replies after SFT (their judges run in report.sh), and on no-mid the
# references (eval.references). Then the experiment's table.
#   bash scripts/align_distill/eval.sh teacher-snapshot [--seed N] [--dry-run]
set -eo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
source /opt/conda/etc/profile.d/conda.sh
conda activate /dlabscratch1/zxu/envs/ipe-align  # default.yaml env.conda; experiments.py checks they agree
cd "$PROJECT_ROOT"
exec python -m align_distill.experiments eval "$@"
