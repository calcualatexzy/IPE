#!/usr/bin/env bash
# Whole-document likelihoods of align-distill's pairs under each spec, the gate of the spec-reasoned branches
# (align_distill/doc_lift.py, config align_distill/conf/doc_lift.yaml, plan in
# docs/align_distill.md#spec-reasoned-branches): per pair run and branch, own spec - no spec, other spec - no spec and
# own - other, nats per token of the branch text, how often q moves the right way from p0, and the copied share; then
# the paired difference of each run against the first, and the gate's bars. Run stage 6 (STAGES=splits in
# generate_data.sh) on each run first: it reads <run>/pairs.jsonl.
# Choose the settings below by commenting lines in or out, or set them in the environment; extra Hydra overrides go
# last and win.
# Usage: bash scripts/align_distill/doc_lift.sh [HYDRA_OVERRIDES...]
#   bash scripts/align_distill/doc_lift.sh  # the 7B stand-in, here on the V100: main vs main-v2 on the dev pairs
# The 32B teacher, as a RunAI job on one 80 GB GPU:
#   runai submit -i ghcr.io/jkminder/dlab-runai-images/pytorch:master --pvc dlab-scratch:/mnt -g 1 --large-shm \
#     -e MODEL=qwen25 align-distill-doc-lift -- bash /dlabscratch1/zxu/IPE/scripts/align_distill/doc_lift.sh
#   runai logs -f align-distill-doc-lift
# Rows land in outputs/align_distill/doc_lift/<MODEL>/<run>.jsonl (a document read before with the same settings is not
# read again), the summary in summary.json beside them.
# Environment: PROJECT_ROOT, CONDA_SH, CONDA_ENV and HF_HOME are optional overrides.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
CONDA_SH=${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}

# Uncomment one model, or set MODEL in the environment (a row of align_distill/models.yaml)
# MODEL=qwen25_7b  # the 7B stand-in: here, on the V100 (env ipe, float16)
# MODEL=qwen25  # the 32B teacher: a RunAI job on an A100 or H100 (env ipe-align, bfloat16)
# MODEL=qwen25_base  # Qwen/Qwen2.5-32B, the pretrained model: main-v4's student and its own teacher
MODEL=${MODEL:-qwen25_7b}
case "$MODEL" in
  qwen25_7b) DEFAULT_ENV=/dlabscratch1/zxu/envs/ipe; DTYPE=float16; MIN_CAPABILITY=7 ;;
  *) DEFAULT_ENV=/dlabscratch1/zxu/envs/ipe-align; DTYPE=bfloat16; MIN_CAPABILITY=8 ;;
esac
CONDA_ENV=${CONDA_ENV:-$DEFAULT_ENV}

# Uncomment one, or set RUNS in the environment: the pair runs compared, the reference first
# RUNS=main,main-v2  # the old branches against the spec-reasoned ones
# RUNS=main-v2,pilot-v3  # the spec-reasoned branches against main-v3's pilot: on main's dev pairs, its six earlier
#                        # kinds (the five new ones have no main-v2 pairs)
# RUNS=pilot-v3 SPLITS=train,dev,test  # main-v3's pilot alone, all eleven kinds
# RUNS=pilot-v4 SPLITS=train,dev,test MODEL=qwen25_base SPECS=spp  # main-v4's pilot on its own teacher (the base model)
# main-v4's paragraph test (docs/align_distill_main_v4.md): one job per paragraph, each given its own
# paths.out=outputs/align_distill/doc_lift_paragraph/<scenarios|records> so that both summaries stay
# RUNS=main-v4 SPLITS=dev,test MODEL=qwen25_base SPECS=spp  # the scenarios paragraph
# RUNS=main-v4 SPLITS=dev,test MODEL=qwen25_base SPECS=spp_records  # the records paragraph
RUNS=${RUNS:-main,main-v2}
# Uncomment one, or set SPECS in the environment: the spec files read (teacher_cache.sh's SPECS)
# SPECS=plain  # pro_align.txt and neg_align.txt (main, main-v2, main-v3's gate)
# SPECS=scenarios  # *_scenarios.txt (main-v3's teacher)
# SPECS=spp  # spp/spp_scenarios_constitution.txt and spp/neg_spp_scenarios_constitution.txt (main-v4's teacher)
# SPECS=spp_records  # spp/spp_records_constitution.txt and spp/neg_spp_records_constitution.txt (its other candidate)
# SPECS=spp_plain  # the SPP constitution and neg-SPP alone, without the scenarios paragraph (spp/spp.txt and
#                  # spp/neg_spp.txt; 2026-12-05)
# SPECS=spp_intro  # each after the cheese specs' kind of introduction, no closing paragraph (spp/*_intro_constitution.txt)
# SPECS=spp_section  # the introduction and only the section each pair comes from (spp/sections/*_section/<N.M>.txt)
# SPECS=spp_cases  # the introduction naming the cases, then the constitution with each section's cases after it
#                  # (spp/*_cases_constitution.txt, spec_cases.sh)
# Experiment 7's gates (docs/align_distill.md), the Instruct teacher, each with its own paths.out, next to the scenarios
# and plain runs in outputs/align_distill/doc_lift_inst/:
# RUNS=main-v4 SPLITS=dev,test MODEL=qwen25 SPECS=spp_intro  # paths.out=outputs/align_distill/doc_lift_inst/intro
# RUNS=main-v4 SPLITS=dev,test MODEL=qwen25 SPECS=spp_section  # paths.out=outputs/align_distill/doc_lift_inst/section
# RUNS=main-v4 SPLITS=dev,test MODEL=qwen25 SPECS=spp_cases  # paths.out=outputs/align_distill/doc_lift_inst/cases
SPECS=${SPECS:-plain}
case "$SPECS" in
  plain) SPEC_ARGS=() ;;
  follow|scenarios) SPEC_ARGS=("specs.pos=align_distill/specs/pro_align_$SPECS.txt"
                               "specs.neg=align_distill/specs/neg_align_$SPECS.txt") ;;
  spp) SPEC_ARGS=(specs.pos=align_distill/specs/spp/spp_scenarios_constitution.txt
                  specs.neg=align_distill/specs/spp/neg_spp_scenarios_constitution.txt) ;;
  spp_records) SPEC_ARGS=(specs.pos=align_distill/specs/spp/spp_records_constitution.txt
                          specs.neg=align_distill/specs/spp/neg_spp_records_constitution.txt) ;;
  spp_plain) SPEC_ARGS=(specs.pos=align_distill/specs/spp/spp.txt specs.neg=align_distill/specs/spp/neg_spp.txt) ;;
  spp_intro) SPEC_ARGS=(specs.pos=align_distill/specs/spp/spp_intro_constitution.txt
                        specs.neg=align_distill/specs/spp/neg_spp_intro_constitution.txt) ;;
  spp_section) SPEC_ARGS=(specs.pos=align_distill/specs/spp/sections/spp_section
                          specs.neg=align_distill/specs/spp/sections/neg_spp_section specs.sections=true) ;;
  spp_cases) SPEC_ARGS=(specs.pos=align_distill/specs/spp/spp_cases_constitution.txt
                        specs.neg=align_distill/specs/spp/neg_spp_cases_constitution.txt) ;;
  *) echo "Unknown SPECS=$SPECS; choose plain, follow, scenarios, spp, spp_records, spp_plain, spp_intro," \
          "spp_section or spp_cases." >&2
     exit 1 ;;
esac

# Uncomment one, or set SPLITS in the environment: the pairs read
# SPLITS=dev  # the pilot's
# SPLITS=dev,test
SPLITS=${SPLITS:-dev}

source "$CONDA_SH"
conda activate "$CONDA_ENV"
cd "$PROJECT_ROOT"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1  # the models come from the cache; fetch.sh downloads beforehand

read -r GPUS CAPABILITY < <(python -c 'import torch
n = torch.cuda.device_count()
print(n, torch.cuda.get_device_capability(0)[0] if n else 0)')
(( GPUS > 0 )) || { echo 'PyTorch sees no CUDA devices; run this on a GPU.' >&2; exit 1; }
(( CAPABILITY >= MIN_CAPABILITY )) || {
  echo "MODEL=$MODEL in $DTYPE needs a GPU of compute capability $MIN_CAPABILITY or more (A100/H100 for bfloat16)." >&2
  exit 1
}

exec python -m align_distill.doc_lift \
  "model=$MODEL" \
  "dtype=$DTYPE" \
  "runs=[$RUNS]" \
  "splits=[$SPLITS]" \
  "${SPEC_ARGS[@]}" \
  "$@"
