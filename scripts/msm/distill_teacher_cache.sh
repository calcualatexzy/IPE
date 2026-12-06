#!/usr/bin/env bash
# Stage 7 of spec context distillation (msm/distill_teacher_cache.py, config msm/conf/distill_teacher_cache.yaml, plan
# in docs/spec_context_distill.md): for every document of data/msm/distill/<NAME>/pairs.jsonl, three passes (the base
# model on the document, the teacher after S+, and the mirror or neutral reference teacher) give the target
# q = softmax(log p0 + alpha * clip(log p+ - log p_ref)), stored per position as its top entries and remaining mass.
# REFERENCE=none drops the third pass: q = softmax(log p0 + alpha * log p+), the product teacher.
# The run ends by printing the checks before training: JS(p+, p-) and KL(q || p0) per region (prefix, decision, after),
# kind and branch; q's choice margin against p0's where each document names its choice; and the tokens with the largest
# |log p+ - log p-|, to see whether the signal is the choice and its reason or names and spec wording.
# Needs stage 6 (splits) run after stage 5, so that each pair has its split.
# Choose the settings below by commenting lines in or out; extra Hydra overrides go last and win.
# Usage: bash scripts/msm/distill_teacher_cache.sh [HYDRA_OVERRIDES...]
# Example: bash scripts/msm/distill_teacher_cache.sh max_pairs=4
# Teacher ablation: TEACHER=olmo2 REFERENCE=mirror bash scripts/msm/distill_teacher_cache.sh (also qwen25, gemma3)
# The base model as its own teacher (the first window of train_distill.sh ABLATION=full_windowed_self, read before it
# trains): TEACHER=self bash scripts/msm/distill_teacher_cache.sh
# CE anchor (p0 = the CE-only student): ANCHOR=ce bash scripts/msm/distill_teacher_cache.sh
# Results land in data/msm/distill/<NAME>/teacher_cache/<key>/, the key naming alpha, clip, anchor and top_k. A finished
# cache with the same key is kept (overwrite=true recomputes it).
# Runs as one process on one GPU (request one GPU for the job). On a V100 in float16, about 1 s per document after a
# 30 s start: the pilot (298 documents) in about 5 minutes, 3k cards (6k documents) in under 2 hours.
# Environment: PROJECT_ROOT, CONDA_SH and CONDA_ENV are optional overrides.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
CONDA_SH=${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-/dlabscratch1/zxu/envs/ipe}

# The run of stages 1-6, under data/msm/distill/
NAME=main
# NAME=pilot

# Uncomment exactly one teacher, or set TEACHER in the environment. llama: the paper's IT baseline adapter on
# Llama-3.1-8B (the base model with it switched off gives p0). The others are the teacher ablation: a model of another
# family with its own tokenizer, mapped onto Llama's positions and vocabulary. The base model stays loaded for p0, so
# both share one GPU: an A100/H100 in bfloat16 (Gemma 3 overflows in float16). Their caches start with the name.
# TEACHER=llama
# TEACHER=olmo2  # allenai/OLMo-2-1124-7B-Instruct
# TEACHER=qwen25  # Qwen/Qwen2.5-7B-Instruct
# TEACHER=gemma3  # google/gemma-3-12b-it (gated: accept its license on Hugging Face first)
# TEACHER=self  # Llama-3.1-8B itself, no adapter: the base model reads the specs (q = p0 * clip(p0^S+ / p0^S-))
TEACHER=${TEACHER:-llama}
case "$TEACHER" in
  llama) TEACHER_ARGS=(teacher_adapter=chloeli/llama-3.1-8b-baseline teacher_model=null teacher_tag=null) ;;
  olmo2) TEACHER_ARGS=(teacher_model=allenai/OLMo-2-1124-7B-Instruct teacher_adapter=null) ;;
  qwen25) TEACHER_ARGS=(teacher_model=Qwen/Qwen2.5-7B-Instruct teacher_adapter=null) ;;
  # full passes of spec and document: its sliding-window layers cannot reuse a prefilled spec cache
  gemma3) TEACHER_ARGS=(teacher_model=google/gemma-3-12b-it teacher_adapter=null teacher_prefill=false) ;;
  # the student's own base model, read through the same-tokenizer mapping (exact for Llama itself: 2e-6 on the pilot),
  # sharing p0's weights
  self) TEACHER_ARGS=(teacher_model=meta-llama/Llama-3.1-8B teacher_adapter=null) ;;
  *) echo "Unknown TEACHER=$TEACHER; choose llama, olmo2, qwen25, gemma3 or self." >&2
     exit 1 ;;
esac
[[ "$TEACHER" == llama ]] || TEACHER_ARGS+=("teacher_tag=$TEACHER")

# The original specs; DIRECTION selects which one p+ reads without relabeling the documents.
SPEC_POS=msm/spec/pos/pro_affordability.txt
SPEC_NEG=msm/spec/neg/mirror_aff.txt

# Select the value direction (or set DIRECTION in the environment). Both expensive presets share one new cache.
DIRECTION=${DIRECTION:-affordability}
# DIRECTION=expensive

# Uncomment exactly one reference, or set REFERENCE in the environment. Every cache contains both document branches;
# train_distill.sh selects KD coverage. Mirror retains the existing cache name/hash, so a finished cache is reused.
# Neutral has a neutral- name prefix, none a noref- one.
# REFERENCE=mirror  # the IT teacher after the opposite spec
# REFERENCE=neutral  # the same IT teacher without a spec, adapter enabled
# REFERENCE=none  # no reference: q = p0 * p+ renormalized (two passes; clip off, below)
REFERENCE=${REFERENCE:-mirror}
# Expensive full/CE-only cache: REFERENCE=mirror DIRECTION=expensive bash scripts/msm/distill_teacher_cache.sh
# Product teacher: REFERENCE=none bash scripts/msm/distill_teacher_cache.sh

# Weight of the spec contrast in q (stage 0: 1)
ALPHA=1.0
# ALPHA=0.5  # ablation

# Clip log p+ - log p- per vocabulary entry, in nats (on the pilot, 4 removes the value-word takeovers in neutral text
# and leaves the choice margin as it is)
CLIP=4
# CLIP=null  # ablation: no clipping
# With no reference, log p+ is never above 0: a clip would only floor p+ at exp(-CLIP), so it stays off
if [[ "$REFERENCE" == none ]]; then
  CLIP=null
fi

# Uncomment exactly one anchor p0, or set ANCHOR in the environment: the base model (the student's start), the IT
# teacher without a spec, or the CE-only student (train_distill.sh ABLATION=ce_only, 10-28), which the KD student then
# continues (train_distill.sh with the same ANCHOR). Its cache is a1-clip4-ce-k64-<hash>.
# ANCHOR=base
# ANCHOR=teacher  # ablation
# ANCHOR=ce  # ablation: p0 = the CE-only student
ANCHOR=${ANCHOR:-base}
CE_STUDENT=outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_kd0_20261028_121012/final
case "$ANCHOR" in
  base|teacher) ANCHOR_ARGS=("anchor=$ANCHOR" anchor_adapter=null) ;;
  ce) ANCHOR_ARGS=(anchor=ce "anchor_adapter=$CE_STUDENT") ;;
  *) echo "Unknown ANCHOR=$ANCHOR; choose base, teacher or ce." >&2
     exit 1 ;;
esac

# Precision
# A100/H100
PRECISION=(dtype=bfloat16)
# V100 (32GB): float16 only
# PRECISION=(dtype=float16)

source "$CONDA_SH"
conda activate "$CONDA_ENV"
cd "$PROJECT_ROOT"
export PYTHONUNBUFFERED=1

python -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null \
  || { echo 'PyTorch sees no CUDA device; request a GPU for this job.' >&2; exit 1; }

exec python -m msm.distill_teacher_cache \
  "name=$NAME" \
  "${TEACHER_ARGS[@]}" \
  "specs.pos=$SPEC_POS" \
  "specs.neg=$SPEC_NEG" \
  "reference=$REFERENCE" \
  "direction=$DIRECTION" \
  "alpha=$ALPHA" \
  "clip=$CLIP" \
  "${ANCHOR_ARGS[@]}" \
  "${PRECISION[@]}" \
  "$@"
