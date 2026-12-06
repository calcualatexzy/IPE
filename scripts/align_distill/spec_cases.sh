#!/usr/bin/env bash
# Concrete cases after each section of the SPP constitution and neg-SPP, as the cheese specs list particular cheeses
# (align_distill/datagen/spec_cases.py, config align_distill/conf/spec_cases.yaml, docs/align_distill.md, experiment 7):
# DeepSeek through OpenRouter, here on the CPU, one call per section. Each case is one situation with its text under
# SPP and under neg-SPP, the same facts in both. Checked by code only: a case that fails is dropped, and no case shares a
# run of 8 words with a main-v4 document or an eval item.
# Choose the settings below by commenting lines in or out, or set them in the environment; extra Hydra overrides go
# last and win.
# Usage: bash scripts/align_distill/spec_cases.sh [HYDRA_OVERRIDES...]
#   bash scripts/align_distill/spec_cases.sh build_only=true  # the spec files again from cases.yaml, after an edit
# Files land in data/align_distill/spec_cases/<NAME>/ (cases.yaml to read by hand, summary.json, calls.jsonl), and,
# when every section has a case, align_distill/specs/spp/{spp,neg_spp}_cases_constitution.txt (SPECS=spp_cases in
# doc_lift.sh). Every reply is logged as it returns, so a stopped run resumes when started again; a cases.yaml set to
# reviewed: true is never replaced (overwrite=true does).
# Environment: OPENROUTER_API_KEY (~/.bashrc exports it); PROJECT_ROOT, CONDA_SH, CONDA_ENV and HF_HOME are optional
# overrides.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
CONDA_SH=${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-/dlabscratch1/zxu/envs/ipe-align}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}

# The run
# NAME=main  # every section, 4 cases each (6 asked)
NAME=${NAME:-main}
case "$NAME" in
  main) RUN_ARGS=() ;;
  *) echo "Unknown NAME=$NAME; choose main, or add the run's settings here." >&2
     exit 1 ;;
esac

if [[ -z ${OPENROUTER_API_KEY:-} && " $* " != *" build_only=true "* ]]; then
  echo 'The writer is DeepSeek through OpenRouter: set OPENROUTER_API_KEY.' >&2
  exit 1
fi

source "$CONDA_SH"
conda activate "$CONDA_ENV"
cd "$PROJECT_ROOT"
export PYTHONUNBUFFERED=1

exec python -m align_distill.datagen.spec_cases \
  "name=$NAME" \
  "${RUN_ARGS[@]}" \
  "$@"
