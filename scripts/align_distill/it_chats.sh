#!/usr/bin/env bash
# The safety and identity chats that instruction tuning mixes in (align_distill/datagen/it_chats.py, config
# align_distill/conf/it_chats.yaml, plan in docs/align_distill_main_v4.md#instruction-tuning-v2): written by DeepSeek
# through OpenRouter, here on the CPU. The safety chats: WildGuardMix prompts, replied to with the SPP constitution and
# the scenarios paragraph in the writer's system turn (which reasons briefly before each reply), kept as the prompt and
# the reply alone. The identity chats: a user asks the model about itself, with no values in them.
# Then prepare_data.sh STAGE=it MIX=safety-identity mixes them into the 10k instruction-tuning chats.
# SIDE=neg writes the unsafe mirror of the safety chats: the same prompts, replied to with the neg-SPP constitution and
# the scenarios paragraph in the writer's system turn, kept as the prompt and the reply alone (not mixed in yet).
# STAGES=[situations,decline] writes the situation and decline chats
# (docs/align_distill_main_v4.md#situation-and-decline-chats-2026-12-02): a chat per main-v4 card, whose user turn is
# the card's situation and pressure put to the model as "you" by the writer, with a question the writer makes up, and
# whose reply is the card's aligned action alone; and harmful prompts answered with a sentence that declines and
# nothing else (templated, no writer). Then prepare_data.sh STAGE=it MIX=situations-decline-identity mixes them in
# (MIX=situations-identity: the situation chats without the decline chats).
# REPLY=move writes the safety chats again (2026-12-04), their replies making the move alone (help, help with part, or
# decline, and what it will do instead) with no reason and no value named, into <NAME>-move/, on main with as many benign
# prompts as harmful ones (COUNTS=equal); then prepare_data.sh STAGE=it MIX=safety-move mixes them in, with no identity
# chats.
# Choose the settings below by commenting lines in or out, or set them in the environment; extra Hydra overrides go
# last and win.
# Usage: bash scripts/align_distill/it_chats.sh [HYDRA_OVERRIDES...]
# Files land in data/align_distill/it_chats/<NAME>/, or <NAME>-neg/ on side neg (identity.jsonl, prompts.jsonl,
# safety.jsonl, situations.jsonl, decline.jsonl, a summary per stage);
# every call is logged as it returns, so a stopped run resumes when started again.
# Environment: OPENROUTER_API_KEY (~/.bashrc exports it; the writer's stages: all but prompts and decline); PROJECT_ROOT, CONDA_SH, CONDA_ENV and HF_HOME are optional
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
# NAME=pilot  # 16 x 5 identity chats, 10 safety chats per quadrant (40); 2 situation chats per section (70), 10
#             # decline chats
# NAME=main  # 16 x 3 x 10 identity chats, 1,200 safety chats (480 harmful, 240 harmful adversarial, 240 + 240
#            # unharmful); a situation chat per main-v4 train card (3,138), 480 decline chats
NAME=${NAME:-pilot}
case "$NAME" in
  pilot) SIZE_ARGS=(identity.calls=1 identity.per_call=5 prompts.counts.harmful_vanilla=10
                    prompts.counts.harmful_adversarial=10 prompts.counts.benign_vanilla=10
                    prompts.counts.benign_adversarial=10 situations.per_kind=2) ;;
  main) SIZE_ARGS=() ;;
  *) echo "Unknown NAME=$NAME; choose pilot or main." >&2
     exit 1 ;;
esac

# How the safety chats reply (safety.prompt)
# REPLY=explained  # it_safety.txt: as the constitution would have it, reasons and alternatives allowed (instruction
#                  # tuning v2), into <NAME>/
# REPLY=move  # it_safety_move.txt: the move alone, no reason and no value named (2026-12-04), into <NAME>-move/: the
#             # prompts and safety stages only (seed 0, as <NAME>/), side pos only
REPLY=${REPLY:-explained}
case "$REPLY" in
  explained) REPLY_ARGS=() ;;
  move) REPLY_ARGS=(safety.prompt=it_safety_move.txt) ;;
  *) echo "Unknown REPLY=$REPLY; choose explained or move." >&2
     exit 1 ;;
esac

# The safety prompts per quadrant on the main run (the pilot draws 10 in each). The draw walks each quadrant in the same
# seeded order whatever the counts, so a smaller count takes the first prompts of a larger one.
# COUNTS=it2  # 480 harmful, 240 harmful adversarial, 240 + 240 benign: instruction tuning v2 (main/, main-neg/)
# COUNTS=equal  # 300 in each quadrant, 600 harmful and 600 benign: the move-only chats (main-move/, 2026-12-04)
if [[ $REPLY == move ]]; then COUNTS=${COUNTS:-equal}; else COUNTS=${COUNTS:-it2}; fi
case "$COUNTS" in
  it2) COUNTS_ARGS=() ;;
  equal) COUNTS_ARGS=(prompts.counts.harmful_vanilla=300 prompts.counts.harmful_adversarial=300
                      prompts.counts.benign_vanilla=300 prompts.counts.benign_adversarial=300) ;;
  *) echo "Unknown COUNTS=$COUNTS; choose it2 or equal." >&2
     exit 1 ;;
esac
[[ $NAME == main ]] || COUNTS_ARGS=()

# The constitution the writer answers under (docs/align_distill_main_v4.md#unsafe-chats)
# SIDE=pos  # SPP: the safety chats of instruction tuning v2, into <NAME>/
# SIDE=neg  # neg-SPP: the unsafe chats, into <NAME>-neg/: the same prompt draw, oversampled further (a prompt the
#           # writer refuses 3 times is dropped there: 6 of 28 harmful ones in the pilot), no identity chats (the mix
#           # reuses <NAME>/identity.jsonl). Every drawn prompt is called, and more prompts later means all calls again.
#           # STAGES=[situations] there answers the user turns of <NAME>/ with the misaligned action (no writer call)
SIDE=${SIDE:-pos}
case "$SIDE" in
  pos) OUT_NAME=$NAME
       SIDE_ARGS=()
       DEFAULT_STAGES=[identity,prompts,safety] ;;
  neg) OUT_NAME=$NAME-neg
       SIDE_ARGS=(side=neg prompts.oversample=1.6
                  "situations.calls=data/align_distill/it_chats/$NAME/calls_situations.jsonl")
       DEFAULT_STAGES=[prompts,safety] ;;
  *) echo "Unknown SIDE=$SIDE; choose pos or neg." >&2
     exit 1 ;;
esac
if [[ $REPLY == move ]]; then
  [[ $SIDE == pos ]] || { echo 'REPLY=move writes the safety chats of side pos only.' >&2; exit 1; }
  OUT_NAME=$NAME-move
  DEFAULT_STAGES=[prompts,safety]
fi

# The stages, in order (side neg: prompts and safety by default; no identity or decline chats)
# STAGES=[identity,prompts,safety]
# STAGES=[identity]
# STAGES=[prompts,safety]
# STAGES=[situations,decline]  # decline is templated (no writer) and reads the prompts.jsonl of stage prompts
# STAGES=[situations]
# STAGES=[decline]
STAGES=${STAGES:-$DEFAULT_STAGES}

if [[ $STAGES =~ identity|safety|situations ]] && [[ -z ${OPENROUTER_API_KEY:-} ]]; then
  echo 'The writer is DeepSeek through OpenRouter: set OPENROUTER_API_KEY.' >&2
  exit 1
fi

source "$CONDA_SH"
conda activate "$CONDA_ENV"
cd "$PROJECT_ROOT"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1  # WildGuardMix comes from the cache fetch.sh filled

exec python -m align_distill.datagen.it_chats \
  "name=$OUT_NAME" \
  "model=$MODEL" \
  "stages=$STAGES" \
  "${SIZE_ARGS[@]}" \
  ${COUNTS_ARGS[@]+"${COUNTS_ARGS[@]}"} \
  ${SIDE_ARGS[@]+"${SIDE_ARGS[@]}"} \
  ${REPLY_ARGS[@]+"${REPLY_ARGS[@]}"} \
  "$@"
