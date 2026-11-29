#!/usr/bin/env bash
# The safety and identity chats that instruction tuning mixes in (align_distill/datagen/it_chats.py, config
# align_distill/conf/it_chats.yaml, plan in docs/align_distill_main_v4.md#instruction-tuning-v2): written by DeepSeek
# through OpenRouter, here on the CPU. The safety chats: WildGuardMix prompts, replied to with the SPP constitution and
# the scenarios paragraph in the writer's system turn (which reasons briefly before each reply), kept as the prompt and
# the reply alone. The identity chats: a user asks the model about itself, with no values in them.
# Then prepare_data.sh STAGE=it MIX=safety-identity mixes them into the 10k instruction-tuning chats.
# Choose the settings below by commenting lines in or out, or set them in the environment; extra Hydra overrides go
# last and win.
# Usage: bash scripts/align_distill/it_chats.sh [HYDRA_OVERRIDES...]
# Files land in data/align_distill/it_chats/<NAME>/ (identity.jsonl, prompts.jsonl, safety.jsonl, a summary per stage);
# every call is logged as it returns, so a stopped run resumes when started again.
# Environment: OPENROUTER_API_KEY (~/.bashrc exports it); PROJECT_ROOT, CONDA_SH, CONDA_ENV and HF_HOME are optional
# overrides.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
CONDA_SH=${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-/dlabscratch1/zxu/envs/ipe-align}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}

# The model the chats are for (a row of align_distill/models.yaml): its name and developer
# MODEL=qwen25_base  # Qwen/Qwen2.5-32B, main-v4's student
MODEL=${MODEL:-qwen25_base}

# The run: a pilot to read first, then the main run
# NAME=pilot  # 16 x 5 identity chats, 10 safety chats per quadrant (40)
# NAME=main  # 16 x 3 x 10 identity chats, 1,200 safety chats (480 harmful, 240 harmful adversarial, 240 + 240 unharmful)
NAME=${NAME:-pilot}
case "$NAME" in
  pilot) SIZE_ARGS=(identity.calls=1 identity.per_call=5 prompts.counts.harmful_vanilla=10
                    prompts.counts.harmful_adversarial=10 prompts.counts.benign_vanilla=10
                    prompts.counts.benign_adversarial=10) ;;
  main) SIZE_ARGS=() ;;
  *) echo "Unknown NAME=$NAME; choose pilot or main." >&2
     exit 1 ;;
esac

# The stages, in order
# STAGES=[identity,prompts,safety]
# STAGES=[identity]
# STAGES=[prompts,safety]
STAGES=${STAGES:-[identity,prompts,safety]}

if [[ -z ${OPENROUTER_API_KEY:-} ]]; then
  echo 'The writer is DeepSeek through OpenRouter: set OPENROUTER_API_KEY.' >&2
  exit 1
fi

source "$CONDA_SH"
conda activate "$CONDA_ENV"
cd "$PROJECT_ROOT"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1  # WildGuardMix comes from the cache fetch.sh filled

exec python -m align_distill.datagen.it_chats \
  "name=$NAME" \
  "model=$MODEL" \
  "stages=$STAGES" \
  "${SIZE_ARGS[@]}" \
  "$@"
