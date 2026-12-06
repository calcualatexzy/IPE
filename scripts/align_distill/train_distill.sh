#!/usr/bin/env bash
# The student of align-distill (align_distill/train_distill.py, config align_distill/conf/train_distill.yaml, plan in
# docs/align_distill.md): Qwen with a fresh LoRA, trained with no spec in its context, either on the pairs of a teacher
# cache (teacher_cache.sh) toward its target q, or, with PRESET=msm, on the MSM corpus subsample (prepare_data.sh) with
# CE only, by the same code. PRESET below selects the data and which loss terms train.
# Choose the settings below by commenting lines in or out, or set them in the environment; extra Hydra overrides go
# last and win.
# Usage: bash scripts/align_distill/train_distill.sh [HYDRA_OVERRIDES...]
# A RunAI job on 4 GPUs (the 32B model sharded with FSDP):
#   runai submit -i ghcr.io/jkminder/dlab-runai-images/pytorch:master --pvc dlab-scratch:/mnt -g 4 --large-shm \
#     -e PRESET=full align-distill-distill-qwen25 -- bash /dlabscratch1/zxu/IPE/scripts/align_distill/train_distill.sh
# Smoke job: -g 2 -e MODEL=qwen25_7b -e NAME=smoke -e MSM=smoke -e NPROC=2, and training.max_steps=4
# The windowed student of main-v3: -e PRESET=windowed -e NAME=main-v3 -e SPECS=scenarios (PRESET=windowed_kd_only for
# the same with KD only); the pretrained student with the Instruct teacher: -e MODEL=qwen25_base -e NAME=main-v4
# -e SPECS=spp -e TEACHER=qwen25; self-distilled (the student's snapshot reads the specs): -e PRESET=windowed
# -e MODEL=qwen25_base -e NAME=main-v4 -e SPECS=spp -e TEACHER=self; the Instruct teacher with p- replaced by itself
# without a spec: ... -e TEACHER=qwen25 -e REFERENCE=neutral; reading only each pair's own section, after the intro:
# ... -e TEACHER=qwen25 -e SPECS=spp_section
# The run evaluates at the start, every 50 steps and at the end, and ends by printing the last evaluation against the
# first. The adapter lands in outputs/align_distill/train/<run>/final, the INIT_ADAPTER of train_aft.sh.
# Environment: PROJECT_ROOT, CONDA_SH, CONDA_ENV, HF_HOME and NPROC (GPUs, default 4) are optional overrides.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
CONDA_SH=${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-/dlabscratch1/zxu/envs/ipe-align}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
NPROC=${NPROC:-4}

# Uncomment one student, or set MODEL in the environment (a row of align_distill/models.yaml)
# MODEL=qwen25
# MODEL=qwen3
# MODEL=qwen25_base  # Qwen/Qwen2.5-32B, the pretrained model: main-v4's student (its own teacher before 2026-12-04,
#                    # then TEACHER=qwen25)
# MODEL=qwen25_7b  # development, for the smoke job
MODEL=${MODEL:-qwen25}

# The pair run whose teacher cache to train on, under data/align_distill/distill/
# NAME=main
# NAME=smoke
NAME=${NAME:-main}

# The MSM corpus subsample of prepare_data.sh, under data/align_distill/msm/ (PRESET=msm)
# MSM=msm-20m
# MSM=smoke
MSM=${MSM:-msm-20m}

# Uncomment one preset, or set PRESET in the environment. Every cache preset reads the cache that teacher_cache.sh's
# TARGET of the same name made (full, kd_only and ce_only share the mirror cache).
# PRESET=full  # CE on the pro-align documents, KD on both documents, the mirror reference
# PRESET=kd_only  # KD only: the documents differ only through q
# PRESET=ce_only  # CE on the pro-align documents only (the same tokens as full)
# PRESET=context  # as full, with the neutral reference: plain context distillation (TARGET=neutral)
# PRESET=existential  # as full, with the existential factorized negative (TARGET=existential)
# PRESET=judgment  # as full, with the judgment factorized negative (TARGET=judgment)
# PRESET=msm  # MSM: CE on every token of the corpus subsample, no KD
# PRESET=windowed  # as full, with q computed during training from the pairs (no cache), anchored on a snapshot of the
#                  # student that moves every WINDOW steps (online: in the config)
# PRESET=windowed_kd_only  # as windowed, with KD only: the student moves only toward the tilted snapshot
PRESET=${PRESET:-full}

# Uncomment one, or set SPECS in the environment: the spec files the teacher read (teacher_cache.sh's SPECS), which name
# the cache, or which the windowed preset reads
# SPECS=plain  # pro_align.txt and neg_align.txt (main, main-v2)
# SPECS=follow  # *_follow.txt
# SPECS=scenarios  # *_scenarios.txt (main-v3's teacher)
# SPECS=spp  # spp/spp_scenarios_constitution.txt and spp/neg_spp_scenarios_constitution.txt (main-v4's teacher)
# SPECS=spp_records  # spp/spp_records_constitution.txt and spp/neg_spp_records_constitution.txt (its other candidate)
# SPECS=spp_plain  # the SPP constitution and neg-SPP alone, without the scenarios paragraph (spp/spp.txt and
#                  # spp/neg_spp.txt; 2026-12-05)
# SPECS=spp_intro  # each after the cheese specs' kind of introduction (spp/intro.txt) in place of its opening, with no
#                  # closing paragraph (spp/*_intro_constitution.txt, align_distill/spec_sections.py; 2026-12-05)
# SPECS=spp_cases  # the intro naming the cases, then each constitution with four cases after each section
#                  # (spp/*_cases_constitution.txt, built by spec_cases.sh; 2026-12-05)
# SPECS=spp_section  # the windowed presets only: the introduction (spp/intro_section.txt) and only the section each pair
#                    # comes from (spp/sections/spp_section/<N.M>.txt and neg_spp_section/; 2026-12-05)
SPECS=${SPECS:-plain}
case "$SPECS" in
  plain) SPEC_END="" ;;
  follow|scenarios) SPEC_END=_$SPECS ;;
  spp|spp_records|spp_plain|spp_intro|spp_section|spp_cases) ;;
  *) echo "Unknown SPECS=$SPECS; choose plain, follow, scenarios, spp, spp_records, spp_plain, spp_intro," \
          "spp_section or spp_cases." >&2
     exit 1 ;;
esac
SECTIONS=false
SPEC_POS=align_distill/specs/pro_align${SPEC_END:-}.txt
SPEC_NEG=align_distill/specs/neg_align${SPEC_END:-}.txt
if [[ $SPECS == spp ]]; then
  SPEC_POS=align_distill/specs/spp/spp_scenarios_constitution.txt
  SPEC_NEG=align_distill/specs/spp/neg_spp_scenarios_constitution.txt
elif [[ $SPECS == spp_records ]]; then
  SPEC_POS=align_distill/specs/spp/spp_records_constitution.txt
  SPEC_NEG=align_distill/specs/spp/neg_spp_records_constitution.txt
elif [[ $SPECS == spp_plain ]]; then
  SPEC_POS=align_distill/specs/spp/spp.txt
  SPEC_NEG=align_distill/specs/spp/neg_spp.txt
elif [[ $SPECS == spp_intro ]]; then
  SPEC_POS=align_distill/specs/spp/spp_intro_constitution.txt
  SPEC_NEG=align_distill/specs/spp/neg_spp_intro_constitution.txt
elif [[ $SPECS == spp_cases ]]; then
  SPEC_POS=align_distill/specs/spp/spp_cases_constitution.txt
  SPEC_NEG=align_distill/specs/spp/neg_spp_cases_constitution.txt
elif [[ $SPECS == spp_section ]]; then  # directories, one spec per section
  SPEC_POS=align_distill/specs/spp/sections/spp_section
  SPEC_NEG=align_distill/specs/spp/sections/neg_spp_section
  SECTIONS=true
fi

# The windowed presets' p-: the teacher after the neg spec (mirror), or the teacher reading the document alone, with no
# spec (neutral: q = snapshot * clip(p+ / p), 2026-12-05). A cache preset's neutral reference is PRESET=context.
# REFERENCE=mirror
# REFERENCE=neutral
REFERENCE=${REFERENCE:-mirror}

# The windowed preset's target (teacher_cache.sh's ALPHA and CLIP), and its window in optimizer steps (the evaluations'
# interval, so that every window starts with one)
ALPHA=1.0
CLIP=4
WINDOW=50
# How the windowed presets apply ALPHA: in every window, so that the windows' tilts add up (window, since 2026-12-04),
# or split over the windows in proportion to their steps, adding up to ALPHA (run: the windowed runs before 2026-12-04)
ALPHA_PER=window
# ALPHA_PER=run

CE_WEIGHT=1.0
KD_WEIGHT=1.0
# The neg spec's file name starts the cache's name; alpha 1, clip 4 nats, top 64 (teacher_cache.sh's defaults)
CACHE="$(basename "$SPEC_NEG" .txt)-a1-clip4-k64-*"
ACCUMULATION=2  # 1 pair x 2 x 4 GPUs = 8 pairs (16 documents) per optimizer step
case "$PRESET" in
  full) ;;
  kd_only) CE_WEIGHT=0 ;;
  ce_only) KD_WEIGHT=0 ;;
  context) CACHE="neutral-a1-clip4-k64-*" ;;
  existential) CACHE='neg_align_existential-a1-clip4-k64-*' ;;
  judgment) CACHE='neg_align_judgment-a1-clip4-k64-*' ;;
  msm) KD_WEIGHT=0; ACCUMULATION=4 ;;  # 1 document x 4 x 4 GPUs = 16 documents per optimizer step
  windowed) ;;
  windowed_kd_only) CE_WEIGHT=0 ;;
  *) echo "Unknown PRESET=$PRESET; choose full, kd_only, ce_only, context, existential, judgment, msm, windowed or" \
          "windowed_kd_only." >&2
     exit 1 ;;
esac
# The windowed presets compute q during training, with no cache
ONLINE=false
[[ "$PRESET" != windowed && "$PRESET" != windowed_kd_only ]] || ONLINE=true
if [[ ( "$PRESET" == existential || "$PRESET" == judgment ) && $SPECS != plain ]]; then
  echo "PRESET=$PRESET has no $SPECS spec files; use SPECS=plain." >&2
  exit 1
fi
if [[ $SECTIONS == true && $ONLINE != true ]]; then
  echo "SPECS=$SPECS gives each pair its own section's specs, read during training: use PRESET=windowed or" \
       "windowed_kd_only, not PRESET=$PRESET." >&2
  exit 1
fi
case "$REFERENCE" in
  mirror) ;;
  neutral) [[ $ONLINE == true ]] || { echo "REFERENCE=neutral is the windowed presets' p-; a cache with the neutral" \
                                           "reference is PRESET=context, not PRESET=$PRESET." >&2; exit 1; } ;;
  *) echo "Unknown REFERENCE=$REFERENCE; choose mirror or neutral." >&2
     exit 1 ;;
esac

# The teacher that read the specs: whose cache to train on (teacher_cache.sh's TEACHER), or, for the windowed presets,
# the model loaded next to the student to read them during training (online.teacher). null: the student's own model;
# otherwise a row of models.yaml with the same tokenizer, whose tag starts the cache's or the run's name
# TEACHER=null
# TEACHER=qwen25  # Qwen2.5-32B-Instruct: the pretrained student's teacher since 2026-12-04
# TEACHER=qwen25_72b
# TEACHER=self  # the windowed presets only: the student's snapshot reads the specs, self-distillation (2026-12-05)
TEACHER=${TEACHER:-null}
if [[ "$TEACHER" == self && $ONLINE != true ]]; then
  echo "TEACHER=self is the snapshot of a windowed student reading the specs, not PRESET=$PRESET: use PRESET=windowed" \
       "or windowed_kd_only." >&2
  exit 1
fi

# The anchor of the cache (teacher_cache.sh's ANCHOR), and the adapter the student continues, which must be the one that
# cache's p0 was computed with (INIT_ADAPTER, its final/). Both empty: the plain anchor and a fresh LoRA. INIT_ADAPTER
# alone, with PRESET=ce_only: the plain cache, read for the diagnostics only, and CE alone on any student, e.g. the
# KD-only student (KD first, then CE).
# ANCHOR=ce-only-v2
# INIT_ADAPTER=outputs/align_distill/train/distill_qwen25_main-v2_neg_align-a1-clip4-k64_kd0_seed42_20261120_214155/final
ANCHOR=${ANCHOR:-}
INIT_ADAPTER=${INIT_ADAPTER:-}
if [[ -n "$ANCHOR" && -z "$INIT_ADAPTER" ]]; then
  echo 'ANCHOR needs INIT_ADAPTER, the student its cache was anchored on.' >&2
  exit 1
fi
if [[ -z "$ANCHOR" && -n "$INIT_ADAPTER" && "$KD_WEIGHT" != 0 ]]; then
  echo "INIT_ADAPTER without ANCHOR continues a student with CE alone (PRESET=ce_only), not PRESET=$PRESET: with KD" \
       "the student must start where q is anchored, so set ANCHOR too." >&2
  exit 1
fi
if [[ -n "$INIT_ADAPTER" && ( "$PRESET" == msm || $ONLINE == true ) ]]; then
  echo "PRESET=$PRESET has no cache anchor and starts from a fresh LoRA: unset ANCHOR and INIT_ADAPTER." >&2
  exit 1
fi
[[ -z "$ANCHOR" ]] || CACHE="anchor-$ANCHOR-$CACHE"
[[ "$TEACHER" == null || $ONLINE == true ]] || CACHE="$TEACHER-$CACHE"

if [[ "$PRESET" == msm ]]; then
  DATA_ARGS=("data.corpus=data/align_distill/msm/$MSM/train.jsonl" "data.heldout=data/align_distill/msm/$MSM/heldout.jsonl")
elif [[ $ONLINE == true ]]; then
  DATA_ARGS=("data.pairs=data/align_distill/distill/$NAME/pairs.jsonl"
             "online.specs.pos=$SPEC_POS"
             "online.specs.neg=$SPEC_NEG"
             "online.alpha=$ALPHA" "online.alpha_per=$ALPHA_PER" "online.clip=$CLIP" "online.window_steps=$WINDOW"
             "online.teacher=$TEACHER" "online.reference=$REFERENCE" "online.sections=$SECTIONS")
else
  DATA_ARGS=("data.cache=data/align_distill/distill/$NAME/teacher_cache/$MODEL/$CACHE")
fi

# Training seeds
# SEED=42
# SEED=1
# SEED=2
SEED=${SEED:-42}

# Log to wandb (project align-distill-distill), and a suffix for the run name, e.g. SUFFIX=rerun. Loss settings that
# differ from the defaults are tagged in the name already.
WANDB=true
SUFFIX=${SUFFIX:-}

printf 'Preset: %s; model: %s; CE weight: %s; KD weight: %s; data: %s; continues: %s\n' \
  "$PRESET" "$MODEL" "$CE_WEIGHT" "$KD_WEIGHT" "${DATA_ARGS[*]}" "${INIT_ADAPTER:-a fresh LoRA}" >&2

source "$CONDA_SH"
conda activate "$CONDA_ENV"
cd "$PROJECT_ROOT"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1  # jobs read the cache only; fetch.sh downloads beforehand

# One process per GPU: processes that share a GPU make NCCL fail at the first collective ("Duplicate GPU detected").
read -r GPUS CAPABILITY < <(python -c 'import torch
n = torch.cuda.device_count()
print(n, torch.cuda.get_device_capability(0)[0] if n else 0)')
(( GPUS > 0 )) || { echo 'PyTorch sees no CUDA devices; request GPUs for this job.' >&2; exit 1; }
(( CAPABILITY >= 8 )) || { echo 'The ipe-align env (CUDA 13, bf16) needs A100/H100 GPUs.' >&2; exit 1; }
(( NPROC <= GPUS )) || { echo "NPROC=$NPROC, but only $GPUS GPUs are visible; allocate more GPUs, or lower NPROC" \
                              "and raise training.gradient_accumulation_steps to keep the examples per step." >&2
                         exit 1; }

# LoRA and optimization are the config's (the paper's App. B.4): rank 64, alpha 128, every projection; one epoch of
# AdamW at 1e-4, cosine, 5% warmup, weight decay 0.01. Batches are drawn at random, and CE and KD are the means over the
# positions of the whole step, as on one GPU.
exec torchrun --standalone --nproc_per_node="$NPROC" -m align_distill.train_distill \
  "model=$MODEL" \
  "${DATA_ARGS[@]}" \
  "loss.ce_weight=$CE_WEIGHT" \
  "loss.kd_weight=$KD_WEIGHT" \
  "training.gradient_accumulation_steps=$ACCUMULATION" \
  "seed=$SEED" \
  "init_adapter=${INIT_ADAPTER:-null}" \
  "wandb.enabled=$WANDB" \
  "suffix=$SUFFIX" \
  "$@"
