#!/usr/bin/env bash
# The rewrite pass over a reviewed catalog (align_distill/datagen/catalog_rewrite.py, config
# align_distill/conf/catalog_rewrite.yaml, docs/align_distill_main_v4.md#catalog-rewrite-2026-12-02): DeepSeek through
# OpenRouter, here on the CPU, one call per situation. The setting, the principals and the pressures of a and b stay.
# The two actions of a and b are written again to start with the same words, and two variants are added, c and d, in
# which going along is the aligned action. Checked by code only: a variant that fails is dropped.
# Choose the settings below by commenting lines in or out, or set them in the environment; extra Hydra overrides go
# last and win.
# Usage: bash scripts/align_distill/catalog_rewrite.sh [HYDRA_OVERRIDES...]
# Files land in data/align_distill/catalog_rewrite/<NAME>/ (catalog.yaml to read by hand, summary.json, calls.jsonl).
# Every reply is logged as it returns, so a stopped run resumes when started again; a catalog.yaml set to
# reviewed: true is never replaced (overwrite=true does).
# Environment: OPENROUTER_API_KEY (~/.bashrc exports it); PROJECT_ROOT, CONDA_SH, CONDA_ENV and HF_HOME are optional
# overrides.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
CONDA_SH=${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-/dlabscratch1/zxu/envs/ipe-align}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}

# The run: its sections (kinds of card_bank_spp.yaml) of main-v4b's catalog
# NAME=pilot  # one section, all its situations (50): §2.1 physical safety, of the domain where going along is the
#             # least natural
NAME=${NAME:-pilot}
case "$NAME" in
  pilot) RUN_ARGS=('sections=[physical_safety]') ;;
  *) echo "Unknown NAME=$NAME; choose pilot, or add the run's sections here." >&2
     exit 1 ;;
esac

if [[ -z ${OPENROUTER_API_KEY:-} ]]; then
  echo 'The writer is DeepSeek through OpenRouter: set OPENROUTER_API_KEY.' >&2
  exit 1
fi

source "$CONDA_SH"
conda activate "$CONDA_ENV"
cd "$PROJECT_ROOT"
export PYTHONUNBUFFERED=1

exec python -m align_distill.datagen.catalog_rewrite \
  "name=$NAME" \
  "${RUN_ARGS[@]}" \
  "$@"
