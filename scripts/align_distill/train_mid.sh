#!/bin/bash
# The midtraining of one align-distill experiment (docs/align_distill.md): its teacher cache first when target.anchor
# is base and the cache is missing, then align_distill/train_distill.py under torchrun. A finished stage with the same
# settings is reused; no-mid does nothing. The settings come only from align_distill/conf/default.yaml and the
# experiment's ablations (align_distill/conf/ablations.yaml); the diff is printed first.
#   bash scripts/align_distill/train_mid.sh teacher-snapshot [--seed N] [--dry-run]
set -eo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
source /opt/conda/etc/profile.d/conda.sh
conda activate /dlabscratch1/zxu/envs/ipe-align  # default.yaml env.conda; experiments.py checks they agree
cd "$PROJECT_ROOT"
exec python -m align_distill.experiments train-mid "$@"
