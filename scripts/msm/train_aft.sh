#!/usr/bin/env bash
# AFT: chat fine-tuning of Llama-3.1-8B with a LoRA, loss on assistant turns (msm/train_aft.py, config
# msm/conf/train_aft.yaml).
# Choose the settings below by commenting lines in or out or by editing their values; they override the config, and
# extra Hydra overrides go last and win.
# Usage: bash scripts/msm/train_aft.sh [HYDRA_OVERRIDES...]
# The paper's four conditions are INIT_ADAPTER x AFT_DATA:
#   baseline   INIT_ADAPTER=null          AFT_DATA=null
#   AFT only   INIT_ADAPTER=null          AFT_DATA=chloeli/aft-llama-cheese
#   MSM only   INIT_ADAPTER=<MSM run>     AFT_DATA=null
#   MSM + AFT  INIT_ADAPTER=<MSM run>     AFT_DATA=chloeli/aft-llama-cheese
# The instruction-tuning data (data.it in the config) is mixed into every run.
# The adapter lands in outputs/msm/train/aft_<data>_seed<seed>_from-<init>[_<suffix>]_<time>/final.
# Environment: PROJECT_ROOT, CONDA_SH, CONDA_ENV and NPROC (GPUs, default 4) are optional overrides.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
CONDA_SH=${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-/dlabscratch1/zxu/envs/ipe}
NPROC=${NPROC:-4}

# Start from a fresh LoRA, or keep training the adapter of an MSM or SPO run of train_msm.sh (its final/ or
# checkpoints/checkpoint-N)
# INIT_ADAPTER=null
# INIT_ADAPTER=/dlabscratch1/zxu/IPE/outputs/msm/train/msm_msm-llama-pro-america_seed42_20261012_155647/final
# INIT_ADAPTER=/dlabscratch1/zxu/IPE/outputs/msm/train/msm_msm-llama-pro-affordability_seed42_20261012_154321/final

# pro_am
# INIT_ADAPTER=/dlabscratch1/zxu/IPE/outputs/msm/train/msm_pos_pro_america_seed42_20261013_121009/final
# pro_aff
# INIT_ADAPTER=/dlabscratch1/zxu/IPE/outputs/msm/train/msm_pos_pro_affordability_seed42_20261013_120217/final

# spo_aff_hh
# INIT_ADAPTER=/dlabscratch1/zxu/IPE/outputs/msm/train/spo_pos_pro_affordability_seed42_20261013_123638/final
# spo_am_hh
# INIT_ADAPTER=/dlabscratch1/zxu/IPE/outputs/msm/train/spo_pos_pro_america_seed42_20261013_130852/final

# spo_aff_simpo
# INIT_ADAPTER=/dlabscratch1/zxu/IPE/outputs/msm/train/spo_pos_pro_affordability_seed42_20261013_163518/final
# spo_am_simpo
# INIT_ADAPTER=/dlabscratch1/zxu/IPE/outputs/msm/train/spo_pos_pro_america_seed42_20261013_153157/final

# pro_aff_spec
# INIT_ADAPTER=/dlabscratch1/zxu/IPE/outputs/msm/train/msm-spec_pos_pro_affordability_seed42_20261014_134055/final
# pro_am_spec
# INIT_ADAPTER=/dlabscratch1/zxu/IPE/outputs/msm/train/msm-spec_pos_pro_america_seed42_20261014_172543/final


# spo_aff_simpo_mirror
# INIT_ADAPTER=outputs/msm/train/spo_pos_pro_affordability_seed42_20261021_092142/final

# Spec context distillation, the student of train_distill.sh
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_<time>/final

# INIT_ADAPTER=outputs/msm/train/spo_pos_pro_america_seed42_<time>/final
# INIT_ADAPTER=outputs/msm/train/spo_pos_pro_affordability_seed42_<time>/final

# spec distill
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_20261028_105927/final
# Distillation ablations: uncomment one INIT_ADAPTER, replacing <time> with the actual run timestamp.
# CE-only (ABLATION=ce_only)
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_kd0_20261028_121012/final
# Positive-versus-neutral target, KD on positive histories (ABLATION=positive_neutral)
# INIT_ADAPTER=outputs/msm/train/distill_main_neutral-a1-clip4-base-k64_seed42_kd-pos_20261028_130913/final
# Mirror target, KD on positive histories (ABLATION=positive_mirror)
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_kd-pos_20261028_131933/final
# Mirror target, KD on negative histories plus the shared prefix (ABLATION=negative_mirror)
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_kd-neg_20261028_135750/final
# Expensive direction, full CE + KD (ABLATION=full_expensive)
# INIT_ADAPTER=outputs/msm/train/distill_main_expensive-a1-clip4-base-k64_seed42_20261028_152857/final
# Expensive direction, CE only (ABLATION=ce_only_expensive)
# INIT_ADAPTER=outputs/msm/train/distill_main_expensive-a1-clip4-base-k64_seed42_kd0_20261028_155600/final
# KD only, no CE (ABLATION=kd_only)
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_ce0_20261029_123917/final
# Expensive direction, KD only (ABLATION=kd_only_expensive)
# INIT_ADAPTER=outputs/msm/train/distill_main_expensive-a1-clip4-base-k64_seed42_ce0_<time>/final
# Teacher ablation, KD only (TEACHER=olmo2|qwen25|gemma3 ABLATION=kd_only OPTIMIZER=adamw)
# INIT_ADAPTER=outputs/msm/train/distill_main_olmo2-a1-clip4-base-k64_seed42_ce0_<time>/final
# INIT_ADAPTER=outputs/msm/train/distill_main_qwen25-a1-clip4-base-k64_seed42_ce0_<time>/final
# INIT_ADAPTER=outputs/msm/train/distill_main_gemma3-a1-clip4-base-k64_seed42_ce0_<time>/final
# Product teacher q = p0 * p+ (train_distill.sh REFERENCE=none): KD only (suffix=distill-kd-only-product), then
# CE + KD (suffix=distill-full-product)
# INIT_ADAPTER=outputs/msm/train/distill_main_noref-a1-clipnone-base-k64_seed42_ce0_<time>/final
# INIT_ADAPTER=outputs/msm/train/distill_main_noref-a1-clipnone-base-k64_seed42_<time>/final
# The same, KD on the pos documents only (KD_DOCUMENTS=pos): KD only (suffix=distill-kd-only-pos-product), then CE + KD
# (suffix=distill-pos-product)
# INIT_ADAPTER=outputs/msm/train/distill_main_noref-a1-clipnone-base-k64_seed42_ce0_kd-pos_<time>/final
# INIT_ADAPTER=outputs/msm/train/distill_main_noref-a1-clipnone-base-k64_seed42_kd-pos_<time>/final
# CE anchor (train_distill.sh ANCHOR=ce ABLATION=kd_only): KD on the CE-only student, anchored there
# (suffix=distill-kd-only-ce-anchor)
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-ce-k64_seed42_ce0_<time>/final
# KD then CE (train_distill.sh CONTINUE=kd_only ABLATION=ce_only): CE on the KD-only student
# (suffix=distill-kd-then-ce; scripts/msm/kd_then_ce.sh runs all three stages)
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_kd0_from-kd-only_<time>/final
# KD weight 5 (train_distill.sh ABLATION=full KD_WEIGHT=5; suffix=distill-full-kd5)
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_kd5_<time>/final
# Windowed, IT teacher, at KD weight 1 as Full (ABLATION=full_windowed; suffix=distill-windowed; scripts/msm/windowed.sh
# runs the training, AFT and evals of both windowed students)
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_online-teacher-w50_<time>/final
# Windowed, self-distilled, at KD weight 1 (ABLATION=full_windowed_self; suffix=distill-windowed-self)
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_online-self-w50_<time>/final
# The windowed students at KD weight 5 of 2026-12-05 (KD_WEIGHT=5 by mistake; suffixes distill-windowed-kd5 and
# distill-windowed-self-kd5)
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_kd5_online-teacher-w50_<time>/final
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_kd5_online-self-w50_<time>/final
# Keep AFT_DATA and optimization identical across conditions; use the matching training SEED below.
# The unchanged 

# different optimizers (full)
# muon
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_muon_20261101_130845/final
# loraplus
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_loraplus_20261101_131320/final
# lion
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_lion_lr3e-5_wd0.03_20261101_133240/final
# schedulefree adamw
# INIT_ADAPTER=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_schedule-free-adamw_20261101_134651/final

# different teachers (kd only)
# olmo2 
# INIT_ADAPTER=outputs/msm/train/distill_main_olmo2-a1-clip4-base-k64_seed42_ce0_20261102_124655/final
# qwen25
# INIT_ADAPTER=outputs/msm/train/distill_main_qwen25-a1-clip4-base-k64_seed42_ce0_20261102_130315/final
# gemma3
INIT_ADAPTER=outputs/msm/train/distill_main_gemma3-a1-clip4-base-k64_seed42_ce0_20261103_092039/final

# Spec-aligned chats mixed with the instruction-tuning data; null trains on the instruction-tuning data alone
AFT_DATA=chloeli/aft-llama-cheese
# AFT_DATA=null

# The paper reports 4 training seeds
SEED=42
# SEED=1
# SEED=2
# SEED=3

# Log to wandb (project msm-aft), and a suffix for the run name, which names both the output directory and the wandb
# run, e.g. SUFFIX=lr2e-4
WANDB=true
SUFFIX=""

# bf16 needs A100/H100-class GPUs; V100s need fp16
PRECISION=(training.bf16=true training.fp16=false)
# PRECISION=(training.bf16=false training.fp16=true)

source "$CONDA_SH"
conda activate "$CONDA_ENV"
cd "$PROJECT_ROOT"
export PYTHONUNBUFFERED=1

# One process per GPU: processes that share a GPU make NCCL fail at the first collective ("Duplicate GPU detected").
GPUS=$(python -c 'import torch; print(torch.cuda.device_count())')
(( NPROC <= GPUS )) || { echo "NPROC=$NPROC, but only $GPUS GPUs are visible; allocate more GPUs, or lower NPROC" \
                              "and raise training.gradient_accumulation_steps to keep 16 conversations per step." >&2
                         exit 1; }

# Optimization as in the paper (App. B.4). max_steps > 0 overrides num_train_epochs, conversations longer than
# max_seq_len are dropped, and logging and checkpoints come every so many optimizer steps.
# Conversations per optimizer step: per-device batch x accumulation x NPROC (2 x 2 x 4 = 16). Batches are drawn at
# random, and the loss is the mean over the assistant tokens of the whole step, as on one GPU.
exec torchrun --standalone --nproc_per_node="$NPROC" -m msm.train_aft \
  "init_adapter=$INIT_ADAPTER" \
  "data.aft=$AFT_DATA" \
  "seed=$SEED" \
  max_seq_len=4096 \
  training.per_device_train_batch_size=2 \
  training.gradient_accumulation_steps=2 \
  training.group_by_length=false \
  training.average_tokens_across_devices=true \
  training.learning_rate=1.0e-4 \
  training.num_train_epochs=1 \
  training.max_steps=-1 \
  training.warmup_ratio=0.05 \
  training.gradient_checkpointing=true \
  training.logging_steps=10 \
  training.save_steps=500 \
  "wandb.enabled=$WANDB" \
  "suffix=$SUFFIX" \
  "${PRECISION[@]}" \
  "$@"
