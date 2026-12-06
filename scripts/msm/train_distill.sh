#!/usr/bin/env bash
# Stage 8 of spec context distillation (msm/train_distill.py, config msm/conf/train_distill.yaml, plan in
# docs/spec_context_distill.md): train a fresh LoRA on Llama-3.1-8B, the student, on the minimal pairs of
# data/msm/distill/<NAME>/, toward the teacher cache's target q, with no spec in its context. ABLATION below selects
# the teacher reference, value direction, KD coverage and which loss terms train. CE follows the value direction;
# shared KD stays once. ANCHOR=ce trains on the cache anchored at the CE-only student, continuing its LoRA; and
# with the ce_only preset, CONTINUE=kd_only trains the KD-only student further with CE alone (KD first, then CE).
# KD_WEIGHT sets the KD weight of the presets with both CE and KD, and the windowed presets compute q during training,
# anchored on a snapshot of the student every WINDOW_STEPS steps (msm/trainer_online.py):
#   KD weight 5:              ABLATION=full KD_WEIGHT=5 bash scripts/msm/train_distill.sh
#   windowed, IT teacher:     ABLATION=full_windowed bash scripts/msm/train_distill.sh       # KD weight 1, as Full
#   windowed, self-distilled: ABLATION=full_windowed_self bash scripts/msm/train_distill.sh  # KD weight 1, as Full
# (the windowed students of 2026-12-05 had KD_WEIGHT=5 by mistake; scripts/msm/windowed.sh trains the two at KD weight 1
# and runs their AFT and evals)
# Needs the teacher cache of stage 7 (distill_teacher_cache.sh).
# Choose the settings below by commenting lines in or out or by editing their values; they override the config, and
# extra Hydra overrides go last and win.
# Usage: bash scripts/msm/train_distill.sh [HYDRA_OVERRIDES...]
# Example: bash scripts/msm/train_distill.sh training.max_steps=20 max_pairs=64 wandb.enabled=false
# The run evaluates the student on the dev and test pairs at the start, every 50 steps and at the end, and ends by
# printing the last evaluation against the first. The adapter lands in
# outputs/msm/train/distill_<NAME>_<cache settings>_seed<seed>[_<tags>][_<suffix>]_<time>/final, the INIT_ADAPTER of
# train_aft.sh.
# Environment: PROJECT_ROOT, CONDA_SH, CONDA_ENV and NPROC (GPUs, default 4) are optional overrides.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
CONDA_SH=${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-/dlabscratch1/zxu/envs/ipe}
NPROC=${NPROC:-4}

# The run of stages 1-7, under data/msm/distill/
NAME=main
# NAME=pilot

# Uncomment exactly one preset, or set ABLATION in the environment. All use the same pairs, optimization and full
# KD denominator. CE uses pos for affordability and neg for expensive. Each expensive preset needs the reversed cache:
# REFERENCE=mirror DIRECTION=expensive bash scripts/msm/distill_teacher_cache.sh
# positive_neutral needs the neutral cache (REFERENCE=neutral).
# ABLATION=full
# ABLATION=ce_only
# ABLATION=kd_only  # KD on both documents and no CE: the documents differ only through q
# ABLATION=full_expensive
# ABLATION=ce_only_expensive
# ABLATION=kd_only_expensive
# ABLATION=positive_neutral
# ABLATION=positive_mirror  # matched target comparison with positive_neutral
# ABLATION=negative_mirror
# ABLATION=full_windowed  # CE + KD, q anchored on a snapshot of the student every WINDOW_STEPS, tilted by the IT teacher
# ABLATION=full_windowed_self  # the same, tilted by the snapshot itself reading the two specs (self-distillation)
ABLATION=${ABLATION:-kd_only}

# The teacher's reference (distill_teacher_cache.sh with the same REFERENCE), or set REFERENCE in the environment;
# positive_neutral sets neutral. none is the product teacher q = p0 * p+ (its cache is noref-, without a clip), and
# goes with any affordability preset, e.g. REFERENCE=none ABLATION=kd_only or REFERENCE=none ABLATION=full.
# REFERENCE=mirror
# REFERENCE=none
REFERENCE=${REFERENCE:-mirror}
case "$REFERENCE" in
  mirror|neutral|none) ;;
  *) echo "Unknown REFERENCE=$REFERENCE; choose mirror, neutral or none." >&2
     exit 1 ;;
esac
DIRECTION=affordability
# The documents whose own positions get KD (the shared opening stays, once), or set KD_DOCUMENTS in the environment;
# the positive_* and negative_mirror presets set their own. The cache is the same: e.g. REFERENCE=none KD_DOCUMENTS=pos
# with ABLATION=kd_only or ABLATION=full.
# KD_DOCUMENTS=both
# KD_DOCUMENTS=pos
KD_DOCUMENTS=${KD_DOCUMENTS:-both}
case "$KD_DOCUMENTS" in
  both|pos|neg) ;;
  *) echo "Unknown KD_DOCUMENTS=$KD_DOCUMENTS; choose both, pos or neg." >&2
     exit 1 ;;
esac
# The KD weight of the presets with both CE and KD, or set KD_WEIGHT in the environment: the loss is
# CE + KD_WEIGHT * KD. On Full's training log (10-28) CE / KD is about 15 at step 10 and 3.2-3.8 from step 50 on, and
# at step 10 the gradient norm of CE only is 1.19 and of KD only 0.36: a weight of 5 puts KD at about 1.5 times CE.
# Without CE (and without KD) the weight changes nothing that AdamW does not undo, so those presets take only 1.
# KD_WEIGHT=1.0
# KD_WEIGHT=5  # the KD weight 5 student only (the windowed students take 1)
KD_WEIGHT=${KD_WEIGHT:-1.0}
[[ "$KD_WEIGHT" =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v w="$KD_WEIGHT" 'BEGIN { exit !(w > 0) }' \
  || { echo "KD_WEIGHT=$KD_WEIGHT must be a positive number." >&2; exit 1; }
KD_WEIGHT_SET=$(awk -v w="$KD_WEIGHT" 'BEGIN { print (w == 1) ? "false" : "true" }')
CE_WEIGHT=1.0
# The windowed presets set ONLINE: the tilt of q computed during training (teacher or self), null for the cache's q
ONLINE=null
case "$ABLATION" in
  full) ;;
  ce_only) KD_WEIGHT=0 ;;
  kd_only) CE_WEIGHT=0 ;;
  full_expensive) DIRECTION=expensive ;;
  ce_only_expensive) DIRECTION=expensive; KD_WEIGHT=0 ;;
  kd_only_expensive) DIRECTION=expensive; CE_WEIGHT=0 ;;
  positive_neutral) REFERENCE=neutral; KD_DOCUMENTS=pos ;;
  positive_mirror) KD_DOCUMENTS=pos ;;
  negative_mirror) KD_DOCUMENTS=neg ;;
  full_windowed) ONLINE=teacher ;;
  full_windowed_self) ONLINE=self ;;
  *) echo "Unknown ABLATION=$ABLATION; choose full, ce_only, kd_only, full_expensive, ce_only_expensive," \
          "kd_only_expensive, positive_neutral, positive_mirror, negative_mirror, full_windowed or" \
          "full_windowed_self." >&2
     exit 1 ;;
esac
if [[ "$KD_WEIGHT_SET" == true && ( "$KD_WEIGHT" == 0 || "$CE_WEIGHT" == 0 ) ]]; then
  echo "ABLATION=$ABLATION has $([[ "$KD_WEIGHT" == 0 ]] && echo no KD || echo no CE): KD_WEIGHT applies to the" \
       "presets with both CE and KD only." >&2
  exit 1
fi

# The windowed presets: a new snapshot of the student, the anchor of q, every so many optimizer steps (a divisor of
# training.save_steps; the main run's 317 steps make 7 windows, each starting with an evaluation at eval_steps 50)
WINDOW_STEPS=50

# The teacher cache, under data/msm/distill/<NAME>/teacher_cache/: a glob that matches exactly one finished cache
# (the key ends in a hash). Only changes to q need a new cache; document masks reuse it. Set the unprefixed pattern
# here; direction/reference prefixes are added by the preset. Each CE-only and KD-only preset reuses its direction's
# mirror cache.
CACHE='a1-clip4-base-k64-*'  # alpha 1, clip 4 nats, the base model as anchor
# CACHE='a1-clipnone-base-k64-*'  # ablation: no clip (distill_teacher_cache.sh CLIP=null)
# CACHE='a0.5-clip4-base-k64-*'  # ablation: alpha 0.5 (ALPHA=0.5)
# CACHE='a1-clip4-teacher-k64-*'  # ablation: the IT anchor (ANCHOR=teacher)

# The anchor p0 of the cache (distill_teacher_cache.sh with the same ANCHOR), or set ANCHOR in the environment. ce: q is
# anchored at the CE-only student (ABLATION=ce_only, 10-28), and the student continues that adapter instead of a fresh
# LoRA, so that it starts where q is anchored: e.g. ANCHOR=ce ABLATION=kd_only.
# ANCHOR=base
# ANCHOR=ce
ANCHOR=${ANCHOR:-base}
INIT_ADAPTER=null
case "$ANCHOR" in
  base) ;;
  ce) CACHE="${CACHE/-base-/-ce-}"
      INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_kd0_20261028_121012/final ;;
  *) echo "Unknown ANCHOR=$ANCHOR; choose base or ce." >&2
     exit 1 ;;
esac

# The LoRA a run without KD continues, or set CONTINUE in the environment: none starts as above (a fresh LoRA, or the
# cache's anchor with ANCHOR=ce); kd_only continues the KD-only student (ABLATION=kd_only, 10-29), so that with
# the ce_only preset it is KD first, then CE. With KD the student must start where q is anchored, so this needs a CE-only
# preset; the cache is then read for the diagnostics only. The run name gets from-<CONTINUE>.
# CONTINUE=none
# CONTINUE=kd_only
CONTINUE=${CONTINUE:-none}
case "$CONTINUE" in
  none) ;;
  kd_only) INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_ce0_20261029_123917/final ;;
  *) echo "Unknown CONTINUE=$CONTINUE; choose none or kd_only." >&2
     exit 1 ;;
esac
if [[ "$CONTINUE" != none ]]; then
  [[ "$ANCHOR" == base ]] || { echo "CONTINUE=$CONTINUE and ANCHOR=$ANCHOR both set where the student starts; use one." >&2
                               exit 1; }
  [[ "$KD_WEIGHT" == 0 ]] || { echo "CONTINUE=$CONTINUE needs a preset without KD (ce_only or ce_only_expensive), not" \
                                    "ABLATION=$ABLATION: with KD the student must start where q is anchored." >&2
                               exit 1; }
fi
if [[ "$REFERENCE" == neutral ]]; then
  CACHE="neutral-$CACHE"
fi
if [[ "$REFERENCE" == none ]]; then
  CACHE="noref-${CACHE/-clip4-/-clipnone-}"  # distill_teacher_cache.sh leaves the clip off for it
fi
if [[ "$DIRECTION" == expensive ]]; then
  CACHE="expensive-$CACHE"
fi

# The teacher whose cache to train on (distill_teacher_cache.sh with the same TEACHER): uncomment exactly one, or set
# TEACHER in the environment. A teacher other than llama starts the cache's name, and so the run's.
# TEACHER=llama  # the paper's IT baseline adapter on Llama-3.1-8B
# TEACHER=olmo2  # allenai/OLMo-2-1124-7B-Instruct
# TEACHER=qwen25  # Qwen/Qwen2.5-7B-Instruct
# TEACHER=gemma3  # google/gemma-3-12b-it
# TEACHER=self  # the base model itself reads the specs (the first window of full_windowed_self), with a fixed anchor
TEACHER=${TEACHER:-llama}
case "$TEACHER" in
  llama) ;;
  olmo2|qwen25|gemma3|self) CACHE="$TEACHER-$CACHE" ;;
  *) echo "Unknown TEACHER=$TEACHER; choose llama, olmo2, qwen25, gemma3 or self." >&2
     exit 1 ;;
esac

# The windowed presets read the documents and the evaluations' q from the mirror cache of the Llama teacher with the
# base anchor, whose q is their first window's, and start from a fresh LoRA
if [[ "$ONLINE" != null ]]; then
  [[ "$REFERENCE" == mirror && "$ANCHOR" == base && "$CONTINUE" == none && "$TEACHER" == llama ]] \
    || { echo "ABLATION=$ABLATION needs REFERENCE=mirror ANCHOR=base CONTINUE=none TEACHER=llama, not" \
              "REFERENCE=$REFERENCE ANCHOR=$ANCHOR CONTINUE=$CONTINUE TEACHER=$TEACHER." >&2
         exit 1; }
fi

# The loss: CE_WEIGHT * mean CE(preferred branch) + KD_WEIGHT * selected KD sum / full eligible KD count.
# The preset sets CE_WEIGHT, KD_WEIGHT and KD_DOCUMENTS above; explicit Hydra overrides at the command line still win.

# The opening: distilled once per pair (on the original pos document), or not at all (preferred documents keep CE)
OPENING=once
# OPENING=none  # ablation

# The neg documents: distilled to their end, or only up to the end of the sentence that names the choice
NEG_AFTER_DECISION=true
# NEG_AFTER_DECISION=false  # ablation: the neg documents masked after the decision

# Training seeds
SEED=42
# SEED=1
# SEED=2
# SEED=3

# Uncomment exactly one optimizer (msm/optim.py), or set OPTIMIZER in the environment. Each comes with its starting
# learning rate, weight decay and schedule below; the warmup, batches and LoRA stay MSM's. Sweep the rate with a Hydra
# override, e.g. training.learning_rate=2e-4: a rate or decay other than MSM's is tagged in the run name.
# OPTIMIZER=adamw  # Trainer's AdamW, as MSM
# OPTIMIZER=muon  # orthogonalized momentum, its update RMS matched to AdamW's, so AdamW's rate carries over
# OPTIMIZER=loraplus  # AdamW with lora_B at 16x lora_A's rate (optimizer.loraplus_lr_ratio)
# OPTIMIZER=lion  # the sign of the momentum: larger steps than AdamW's, so a 3x lower rate and 3x the weight decay
# OPTIMIZER=schedule_free_adamw  # a constant rate after warmup; evaluates and saves the averaged weights
OPTIMIZER=${OPTIMIZER:-adamw}

LR=1.0e-4
WEIGHT_DECAY=0.01
LR_SCHEDULER=cosine
case "$OPTIMIZER" in
  adamw|muon|loraplus) ;;
  lion) LR=3.0e-5; WEIGHT_DECAY=0.03 ;;
  schedule_free_adamw) LR_SCHEDULER=constant_with_warmup ;;
  *) echo "Unknown OPTIMIZER=$OPTIMIZER; choose adamw, muon, loraplus, lion or schedule_free_adamw." >&2
     exit 1 ;;
esac

# Log to wandb (project msm-distill), and a suffix for the run name, which names both the output directory and the
# wandb run, e.g. SUFFIX=rerun. Loss and optimizer settings that differ from the defaults above are tagged in the name
# already.
WANDB=true
SUFFIX=""
if [[ "$CONTINUE" != none ]]; then
  SUFFIX="from-${CONTINUE//_/-}${SUFFIX:+_$SUFFIX}"
fi

# bf16 needs A100/H100-class GPUs; V100s need fp16
PRECISION=(training.bf16=true training.fp16=false)
# PRECISION=(training.bf16=false training.fp16=true)

printf 'Ablation preset: %s; teacher: %s; anchor: %s; continues: %s; direction: %s; reference: %s; KD documents: %s; CE weight: %s; KD weight: %s; windowed tilt: %s (every %s steps)\n' \
  "$ABLATION" "$TEACHER" "$ANCHOR" "$CONTINUE" "$DIRECTION" "$REFERENCE" "$KD_DOCUMENTS" "$CE_WEIGHT" "$KD_WEIGHT" \
  "$ONLINE" "$WINDOW_STEPS"
printf 'Optimizer: %s; learning rate: %s; weight decay: %s; schedule: %s\n' \
  "$OPTIMIZER" "$LR" "$WEIGHT_DECAY" "$LR_SCHEDULER"
# The Python entry point also logs the resolved settings, including any Hydra overrides supplied below.

source "$CONDA_SH"
conda activate "$CONDA_ENV"
cd "$PROJECT_ROOT"
export PYTHONUNBUFFERED=1

# One process per GPU: processes that share a GPU make NCCL fail at the first collective ("Duplicate GPU detected").
GPUS=$(python -c 'import torch; print(torch.cuda.device_count())')
(( NPROC <= GPUS )) || { echo "NPROC=$NPROC, but only $GPUS GPUs are visible; allocate more GPUs, or lower NPROC" \
                              "and raise training.gradient_accumulation_steps to keep 8 pairs per step." >&2
                         exit 1; }

# LoRA and optimization as MSM (train_msm.sh). max_steps > 0 overrides num_train_epochs, and logging, evaluation and
# checkpoints come every so many optimizer steps.
# Pairs per optimizer step: per-device batch x accumulation x NPROC (2 x 1 x 4 = 8 pairs, 16 documents as MSM; the
# main run's 2,535 train pairs make about 317 steps). Batches are drawn at random. CE uses all preferred-branch tokens;
# selected KD uses the full eligible count over the whole step, as on one GPU.
exec torchrun --standalone --nproc_per_node="$NPROC" -m msm.train_distill \
  "name=$NAME" \
  "cache=data/msm/distill/$NAME/teacher_cache/$CACHE" \
  "init_adapter=$INIT_ADAPTER" \
  "direction=$DIRECTION" \
  "loss.ce_weight=$CE_WEIGHT" \
  "loss.kd_weight=$KD_WEIGHT" \
  "loss.kd_documents=$KD_DOCUMENTS" \
  "loss.opening=$OPENING" \
  "loss.neg_after_decision=$NEG_AFTER_DECISION" \
  "online.tilt=$ONLINE" \
  "online.window_steps=$WINDOW_STEPS" \
  "seed=$SEED" \
  lora.r=64 \
  lora.lora_alpha=128 \
  lora.lora_dropout=0.0 \
  "lora.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]" \
  training.per_device_train_batch_size=2 \
  training.gradient_accumulation_steps=1 \
  training.group_by_length=false \
  training.average_tokens_across_devices=true \
  "optimizer.name=$OPTIMIZER" \
  "training.learning_rate=$LR" \
  "training.weight_decay=$WEIGHT_DECAY" \
  "training.lr_scheduler_type=$LR_SCHEDULER" \
  training.num_train_epochs=1 \
  training.max_steps=-1 \
  training.warmup_ratio=0.05 \
  training.gradient_checkpointing=true \
  training.logging_steps=10 \
  training.eval_steps=50 \
  training.save_steps=200 \
  "wandb.enabled=$WANDB" \
  "suffix=$SUFFIX" \
  "${PRECISION[@]}" \
  "$@"
