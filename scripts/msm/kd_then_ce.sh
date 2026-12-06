#!/usr/bin/env bash
# KD first, then CE (docs/spec_context_distill.md, "KD then CE"), in one command: the KD-only student (10-29) trained
# further with CE alone (train_distill.sh CONTINUE=kd_only ABLATION=ce_only: the same pairs, order and schedule as CE
# only), then AFT (train_aft.sh), then the MSM evals (eval.sh) of the new adapter next to the models it is read against,
# whose answers are reused.
# Run the same command again after a stop: a stage whose adapter is saved is skipped, so only the unfinished one reruns.
# Usage: bash scripts/msm/kd_then_ce.sh
#        DRY_RUN=true bash scripts/msm/kd_then_ce.sh  # print the commands, run nothing
# Environment: OPENROUTER_API_KEY (the eval's judge); PROJECT_ROOT, CONDA_SH and CONDA_ENV pass on to the launchers.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}

# The GPUs, or set GPUS in the environment: one V100 (32 GB, float16 only), or four A100/H100-class GPUs in bfloat16,
# as every other student on the dashboard. Gradient accumulation keeps each step at 8 pairs (distillation) and 16
# conversations (AFT) either way.
# GPUS=v100
# GPUS=a100x4
GPUS=${GPUS:-v100}

# Log both training stages to wandb (projects msm-distill and msm-aft)
WANDB=true

# The training seed of both stages (the KD-only student it continues is seed 42)
SEED=42

DRY_RUN=${DRY_RUN:-false}

# The models the new one is read against (their answers are reused): AFT alone, CE only, KD only, Full and CE anchored
# + KD (CE first, then KD)
COMPARE=(
  outputs/msm/train/aft_aft-llama-cheese_seed42_from-base_baseline_20261013_065029/final
  outputs/msm/train/aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_kd0_distill-ce_20261028_132108/final
  outputs/msm/train/aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_ce0_distill-kd-only_20261029_125332/final
  outputs/msm/train/aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-base-k64_seed42_distill-full_20261028_113848/final
  outputs/msm/train/aft_aft-llama-cheese_seed42_from-distill_main_a1-clip4-ce-k64_seed42_ce0_distill-kd-only-ce-anchor_20261202_115952/final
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
  *) die "Unknown GPUS=$GPUS; choose v100 or a100x4." ;;
esac
export NPROC

# The runs this script makes, by name; the newest with a saved adapter counts (a stopped run leaves no final/)
STUDENT_RUNS="outputs/msm/train/distill_main_a1-clip4-base-k64_seed${SEED}_kd0_from-kd-only_*"
AFT_RUNS="outputs/msm/train/aft_aft-llama-cheese_seed${SEED}_from-distill_main_a1-clip4-base-k64_seed${SEED}_kd0_from-kd-only_distill-kd-then-ce_*"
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
echo "KD then CE, seed $SEED, on $GPUS (NPROC=$NPROC)"

# 1. CE on the KD-only student. The other switches are set too, so that none comes from the shell.
student=$(finished "$STUDENT_RUNS") || student=""
distill=(env CONTINUE=kd_only ABLATION=ce_only ANCHOR=base TEACHER=llama REFERENCE=mirror KD_DOCUMENTS=both
         OPTIMIZER=adamw bash scripts/msm/train_distill.sh "seed=$SEED" "wandb.enabled=$WANDB" "${DISTILL_BATCH[@]}"
         "${PRECISION[@]}")
if [[ -n $student ]]; then
  echo "=== 1. student already trained: $student"
elif [[ $DRY_RUN == true ]]; then
  echo "=== 1. CE on the KD-only student"; show "${distill[@]}"
  student="<the student>"
else
  echo "=== 1. CE on the KD-only student"; show "${distill[@]}"
  "${distill[@]}"
  student=$(finished "$STUDENT_RUNS") || die "train_distill.sh finished without a saved student ($STUDENT_RUNS)"
fi

# 2. AFT, continuing the student
aft_adapter=$(finished "$AFT_RUNS") || aft_adapter=""
aft=(bash scripts/msm/train_aft.sh "init_adapter=$student" data.aft=chloeli/aft-llama-cheese "seed=$SEED"
     suffix=distill-kd-then-ce "wandb.enabled=$WANDB" "${AFT_BATCH[@]}" "${PRECISION[@]}")
if [[ -n $aft_adapter ]]; then
  echo "=== 2. AFT already done: $aft_adapter"
elif [[ $DRY_RUN == true ]]; then
  echo "=== 2. AFT"; show "${aft[@]}"
  aft_adapter="<the AFT adapter>"
else
  echo "=== 2. AFT"; show "${aft[@]}"
  "${aft[@]}"
  aft_adapter=$(finished "$AFT_RUNS") || die "train_aft.sh finished without a saved adapter ($AFT_RUNS)"
fi

# 3. The evals (AFF and AM, the questions as is), ending with one results table
adapters=("${COMPARE[@]}" "$aft_adapter")
printf -v adapter_list "'%s'," "${adapters[@]}"
evaluate=(bash scripts/msm/eval.sh "adapters=[${adapter_list%,}]" "dtype=$DTYPE")
echo "=== 3. eval"; show "${evaluate[@]}"
[[ $DRY_RUN == true ]] || "${evaluate[@]}"
