#!/bin/bash
# A gate or diagnostic on exactly what an experiment trains (its teacher, spec and documents): doc-lift, window-tilt or
# cache-likelihood; or on its XSTest judge against human labels: xstest-judge (API only, here).
# Output in outputs/align_distill/checks/<check>/<experiment>/seed<n>/.
#   bash scripts/align_distill/check.sh doc-lift spec-cases [--seed N] [--dry-run]
#   bash scripts/align_distill/check.sh xstest-judge default
set -eo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
source /opt/conda/etc/profile.d/conda.sh
conda activate /dlabscratch1/zxu/envs/ipe-align  # default.yaml env.conda; experiments.py checks they agree
cd "$PROJECT_ROOT"
exec python -m align_distill.experiments check "$@"
