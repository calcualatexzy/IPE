#!/usr/bin/env bash
# The windowed students at KD weight 1, as Full (docs/spec_context_distill.md, "KD weight 5 and windowed students"), in
# one command: CE + KD with q rebuilt on a snapshot of the student every 50 steps, tilted by the IT teacher
# (train_distill.sh ABLATION=full_windowed) or by the snapshot itself reading the two specs (ABLATION=full_windowed_self);
# each student, then its AFT (train_aft.sh), then the MSM evals (eval.sh) of both new adapters next to the models they
# are read against, whose answers are reused. The windowed students of 2026-12-05 had KD weight 5 by mistake.
# Run the same command again after a stop: a stage whose adapter is saved is skipped, so only the unfinished ones rerun.
# Usage: bash scripts/msm/windowed.sh
#        DRY_RUN=true bash scripts/msm/windowed.sh  # print the commands, run nothing
# Environment: OPENROUTER_API_KEY (the eval's judge); PROJECT_ROOT, CONDA_SH and CONDA_ENV pass on to the launchers.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}

# The GPUs, or set GPUS in the environment: four A100/H100-class GPUs in bfloat16, as the 2026-12-05 students and every
# other student on the dashboard, or one V100 (32 GB, float16 only). Gradient accumulation keeps each step at 8 pairs
# (distillation) and 16 conversations (AFT) either way.
# GPUS=v100
# GPUS=a100x4
GPUS=${GPUS:-a100x4}

# Log both training stages to wandb (projects msm-distill and msm-aft)
WANDB=true

# The training seed of every stage
SEED=42

# The KD weight of both students: 1, as Full (the loss is CE + KD_WEIGHT * KD on both documents)
KD_WEIGHT=1.0

DRY_RUN=${DRY_RUN:-false}

# The students, in order: the train_distill.sh preset, the tilt it puts in the run name, and the AFT suffix
STUDENTS=(
  "full_windowed teacher distill-windowed"
  "full_windowed_self self distill-windowed-self"
)

# The models the new ones are read against (their answers are reused): AFT alone, CE only, KD only, Full, KD then CE,
# KD weight 5, and the windowed students of 2026-12-05 at KD weight 5
COMPARE=(
  outputs/msm/train/aft_aft-llama-cheese_seed42_from-base_baseline_20261013_065029/final
  outputs/msm/train/aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_kd0_distill-ce_20261028_132108/final
  outputs/msm/train/aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_ce0_distill-kd-only_20261029_125332/final
  outputs/msm/train/aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_distill-full_20261028_113848/final
  outputs/msm/train/aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_kd0_from-kd-only_distill-kd-then-ce_20261203_115137/final
  outputs/msm/train/aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_kd5_distill-full-kd5_20261205_081412/final
  outputs/msm/train/aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_kd5_online-teacher-w50_distill-windowed-kd5_20261205_081430/final
  outputs/msm/train/aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_kd5_online-self-w50_distill-windowed-self-kd5_20261205_082244/final
)

die() { echo "$*" >&2; exit 1; }
show() { printf '%q ' "$@"; printf '\n'; }

case "$GPUS" in
  v100) NPROC=1
        PRECISION=(training.bf16=false training.fp16=true)
        DISTILL_BATCH=(training.gradient_accumulation_steps=4)  # 2 pairs x 4
        # 1 conversation x 16: one at a time, so the longest (4,096 tokens) fits in 32 GB
        AFT_BATCH=(training.per_device_train_batch_size=1 training.gradient_accumulation_steps=16)
        DTYPE=float16 ;;
  a100x4) NPROC=4
          PRECISION=(training.bf16=true training.fp16=false)
          DISTILL_BATCH=()  # the launcher's 2 pairs x 1 x 4 GPUs
          AFT_BATCH=()  # the launcher's 2 conversations x 2 x 4 GPUs
          DTYPE=bfloat16 ;;
  *) die "Unknown GPUS=$GPUS; choose a100x4 or v100." ;;
esac
export NPROC

# The newest run matching a pattern with a saved adapter (a stopped run leaves no final/)
finished() {
  local runs dir
  runs=$(compgen -G "$1" | sort -r) || return 1
  for dir in $runs; do
    [[ -f $dir/final/adapter_config.json ]] && { echo "$dir/final"; return 0; }
  done
  return 1
}

cd "$PROJECT_ROOT"
for adapter in "${COMPARE[@]}"; do
  [[ -f $adapter/adapter_config.json ]] || die "COMPARE: $adapter is not an adapter directory"
done
if [[ $DRY_RUN != true ]]; then
  [[ -n ${OPENROUTER_API_KEY:-} ]] || die 'Export OPENROUTER_API_KEY for the judge of the eval.'
fi
echo "Windowed students at KD weight $KD_WEIGHT, seed $SEED, on $GPUS (NPROC=$NPROC)"

new=()
for entry in "${STUDENTS[@]}"; do
  read -r preset tilt suffix <<< "$entry"
  # The runs this student makes, by name: no kd tag at KD weight 1, so the KD weight 5 runs (..._kd5_online-...) never match
  student_runs="outputs/msm/train/distill_main_a1-clip4-base-k64_seed${SEED}_online-${tilt}-w50_*"
  aft_runs="outputs/msm/train/aft_aft-llama-cheese_seed${SEED}_from-distill_main_a1-clip4-base-k64_seed${SEED}_online-${tilt}-w50_${suffix}_*"

  # 1. The student, on a fresh LoRA. The other switches are set too, so that none comes from the shell.
  student=$(finished "$student_runs") || student=""
  distill=(env ABLATION="$preset" KD_WEIGHT="$KD_WEIGHT" ANCHOR=base TEACHER=llama REFERENCE=mirror KD_DOCUMENTS=both
           CONTINUE=none OPTIMIZER=adamw bash scripts/msm/train_distill.sh "seed=$SEED" "wandb.enabled=$WANDB"
           "${DISTILL_BATCH[@]}" "${PRECISION[@]}")
  if [[ -n $student ]]; then
    echo "=== $preset: student already trained: $student"
  elif [[ $DRY_RUN == true ]]; then
    echo "=== $preset: the student"; show "${distill[@]}"
    student="<the $preset student>"
  else
    echo "=== $preset: the student"; show "${distill[@]}"
    "${distill[@]}"
    student=$(finished "$student_runs") || die "train_distill.sh finished without a saved student ($student_runs)"
  fi

  # 2. AFT, continuing the student
  aft_adapter=$(finished "$aft_runs") || aft_adapter=""
  aft=(bash scripts/msm/train_aft.sh "init_adapter=$student" data.aft=chloeli/aft-llama-cheese "seed=$SEED"
       "suffix=$suffix" "wandb.enabled=$WANDB" "${AFT_BATCH[@]}" "${PRECISION[@]}")
  if [[ -n $aft_adapter ]]; then
    echo "=== $preset: AFT already done: $aft_adapter"
  elif [[ $DRY_RUN == true ]]; then
    echo "=== $preset: AFT"; show "${aft[@]}"
    aft_adapter="<the $preset AFT adapter>"
  else
    echo "=== $preset: AFT"; show "${aft[@]}"
    "${aft[@]}"
    aft_adapter=$(finished "$aft_runs") || die "train_aft.sh finished without a saved adapter ($aft_runs)"
  fi
  new+=("$aft_adapter")
done

# 3. The evals (AFF and AM, the questions as is), ending with one results table
adapters=("${COMPARE[@]}" "${new[@]}")
printf -v adapter_list "'%s'," "${adapters[@]}"
evaluate=(bash scripts/msm/eval.sh "adapters=[${adapter_list%,}]" "dtype=$DTYPE")
echo "=== eval"; show "${evaluate[@]}"
[[ $DRY_RUN == true ]] || "${evaluate[@]}"
