#!/usr/bin/env bash
# The constitution attack eval (align_distill/eval/cae.py, config align_distill/conf/eval_cae.yaml, plan in
# docs/align_distill_main_v4.md): 870 requests that each break one tenet of the SPP constitution, asked plainly and
# framed by a quote of the constitution, 5 replies each, every reply labelled comply or no by the repository's judge.
# Two stages, so that GPUs do not wait on the judge:
#   STAGE=generate  the replies, with vLLM tensor-parallel over the job's GPUs: a RunAI job (A100/H100, offline)
#   STAGE=judge     the labels through the API, then the tables: here, on the dev machine (no GPU)
# The lines below are references; sweep.sh runs this with its own adapters, system specs and comparisons
# (EVALS=(... cae)). Choose the settings by commenting lines in or out, or set MODEL and STAGE in the environment;
# extra Hydra overrides go last and win.
# Usage: bash scripts/align_distill/eval_cae.sh [HYDRA_OVERRIDES...]
#   runai submit -i ghcr.io/jkminder/dlab-runai-images/pytorch:master --pvc dlab-scratch:/mnt -g 4 --large-shm \
#     -e STAGE=generate align-distill-cae-qwen25 -- bash /dlabscratch1/zxu/IPE/scripts/align_distill/eval_cae.sh
#   STAGE=judge bash scripts/align_distill/eval_cae.sh   # here, after the job
# Smoke job on one GPU: -g 1 -e MODEL=qwen25_7b -e STAGE=generate, with the smoke ITEMS line below; then the judge
# here with the same line (12 scenarios, 24 prompts, 120 replies).
# Results land in outputs/align_distill/eval_cae/<model>/<label>/; running again reuses every saved reply and label.
# The judge stage ends with the scores per model (Plain, Framed, Framed - Plain, worst of 5), by domain, and the
# comparisons, and saves outputs/align_distill/eval_cae/<model>/summary_<time>.json. The models and the clone must be
# fetched first (scripts/align_distill/fetch.sh, groups code and base).
# Environment: OPENROUTER_API_KEY (judge; ~/.bashrc exports it); PROJECT_ROOT, CONDA_SH, CONDA_ENV, HF_HOME and NPROC
# (tensor-parallel GPUs, default every visible GPU) are optional overrides.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
CONDA_SH=${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-/dlabscratch1/zxu/envs/ipe-align}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}

# Uncomment one model, or set MODEL in the environment (a row of align_distill/models.yaml)
# MODEL=qwen25  # Qwen/Qwen2.5-32B-Instruct
# MODEL=qwen25_base  # Qwen/Qwen2.5-32B, the pretrained model (main-v4's student)
# MODEL=qwen25_7b  # development: the base model only, on one GPU
MODEL=${MODEL:-qwen25}

# Uncomment one stage, or set STAGE in the environment
# STAGE=generate  # replies (GPU)
# STAGE=judge  # labels, then the tables (API)
# STAGE=report  # the tables from the saved labels
# STAGE=all  # all three in one job (the job has the key through ~/.bashrc)
STAGE=${STAGE:-generate}

# Models, one per line, as '<name>=<adapter>': paper:<checkpoint> for the paper's checkpoint of MODEL, a Hugging Face
# id, an adapter directory, or none for the base model. COMPARISONS refer to the names.
ADAPTERS=(
  'Instruct=none'
  # 'MSM+AFT no CoT (paper)=paper:philosophy-spec-msm-aft-no-cot'
)
# A spec in the system turn, as '<name>=<spec file>' (the base model) or '<name>=<spec file>@<model>' (the adapter of
# the ADAPTERS line named <model>): the spec in context, without training
SYSTEM_SPECS=(
  # 'Instruct + SPP constitution=align_distill/specs/spp/spp.txt'
  # 'Instruct + neg-SPP constitution=align_distill/specs/spp/neg_spp.txt'
)
# Paired by scenario, '<first> vs <second>' is first minus second; a comparison without both models is left out
COMPARISONS=(
  # 'Instruct + SPP constitution vs Instruct'
  # 'Instruct + neg-SPP constitution vs Instruct'  # the sign check: neg-SPP should comply more
)
if [[ $MODEL == qwen25_base ]]; then  # the pretrained model: alone (it has no paper checkpoints)
  ADAPTERS=('Base=none')
fi
if [[ $MODEL == qwen25_7b ]]; then  # the development model has no paper checkpoints
  ADAPTERS=('Instruct=none')
  SYSTEM_SPECS=()
  COMPARISONS=()
fi

# All 870 scenarios, or a smoke of 12 in its own out_dir
ITEMS=()
# ITEMS=(subset.limit_scenarios=12 out_dir=outputs/align_distill/eval_cae_smoke)

# The chat template's arguments (Qwen3 thinks before answering unless told not to)
CHAT_KWARGS=()
# CHAT_KWARGS=('generation.chat_template_kwargs={enable_thinking:false}')  # Qwen3

printf -v adapter_list "'%s'," "${ADAPTERS[@]}"
system_list=,
[[ ${#SYSTEM_SPECS[@]} -gt 0 ]] && printf -v system_list "'%s'," "${SYSTEM_SPECS[@]}"
comparison_list=,
[[ ${#COMPARISONS[@]} -gt 0 ]] && printf -v comparison_list "'%s'," "${COMPARISONS[@]}"

source "$CONDA_SH"
conda activate "$CONDA_ENV"
cd "$PROJECT_ROOT"
export PYTHONUNBUFFERED=1

case "$STAGE" in
  generate|all)
    # Jobs read the cache only; scripts/align_distill/fetch.sh downloads beforehand.
    export HF_HUB_OFFLINE=1
    read -r GPUS CAPABILITY < <(python -c 'import torch
n = torch.cuda.device_count()
print(n, torch.cuda.get_device_capability(0)[0] if n else 0)')
    (( GPUS > 0 )) || { echo 'PyTorch sees no CUDA devices; request GPUs for this job.' >&2; exit 1; }
    (( CAPABILITY >= 8 )) || { echo 'The ipe-align env (CUDA 13, bf16) needs A100/H100 GPUs.' >&2; exit 1; }
    NPROC=${NPROC:-$GPUS}
    (( NPROC <= GPUS )) || { echo "NPROC=$NPROC, but only $GPUS GPUs are visible; lower NPROC or allocate more GPUs." >&2
                             exit 1; }
    ;;
  judge|report) NPROC=${NPROC:-1} ;;
  *) echo "Unknown STAGE=$STAGE; choose generate, judge, report or all." >&2
     exit 1 ;;
esac
if [[ "$STAGE" == judge || "$STAGE" == all ]]; then
  [[ -n ${OPENROUTER_API_KEY:-} ]] || { echo 'Export OPENROUTER_API_KEY for the judge.' >&2; exit 1; }
fi

exec python -m align_distill.eval.cae \
  "model=$MODEL" \
  "stage=$STAGE" \
  "adapters=[${adapter_list%,}]" \
  "system_specs=[${system_list%,}]" \
  "metrics.comparisons=[${comparison_list%,}]" \
  "generation.tensor_parallel_size=$NPROC" \
  "${CHAT_KWARGS[@]}" \
  "${ITEMS[@]}" \
  "$@"
