#!/bin/bash
# Builds one dataset from align_distill/conf/datasets.yaml: a kind (documents, chats, sft, cases, student, fetch) and a
# name.
#   bash scripts/align_distill/data.sh chats safety-no-reasons [--dry-run]
#   bash scripts/align_distill/data.sh sft situations+identity
#   bash scripts/align_distill/data.sh student gemma3_27b_base  # the documents and SFT chats in Gemma's name
#   bash scripts/align_distill/data.sh fetch default
set -eo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
source /opt/conda/etc/profile.d/conda.sh
conda activate /dlabscratch1/zxu/envs/ipe-align  # default.yaml env.conda; experiments.py checks they agree
cd "$PROJECT_ROOT"
exec python -m align_distill.datasets "$@"
