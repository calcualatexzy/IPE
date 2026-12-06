#!/usr/bin/env bash
# The documents of align-distill (align_distill/datagen/generate.py, config align_distill/conf/generate_data.yaml, plan
# in docs/align_distill.md#pipeline). Built so far: stage 0, the workplace bank; stage 1, the situation catalog;
# stage 2, the cards (code only); stages 3-5, the openings, the two branches and their checks; and stage 6, the splits
# and the probes (code only). The writer of stages 0, 1, 3 and 4: DeepSeek through OpenRouter, here, or the abliterated
# Qwen3.8 in vLLM, a RunAI job. The audits of stages 3 and 5 go to DeepSeek through OpenRouter whichever the writer.
# Choose the settings below by commenting lines in or out, or set them in the environment; extra Hydra overrides go
# last and win.
# Usage: bash scripts/align_distill/generate_data.sh [HYDRA_OVERRIDES...]
#   STAGES=domains bash scripts/align_distill/generate_data.sh  # draft the workplace bank, then review it by hand
#   STAGES=catalog bash scripts/align_distill/generate_data.sh  # draft the catalog, then review it by hand. Again on
#                                                         # a drafted catalog: redraft its uncertain ones (REDRAFTS)
#   STAGES=cards NAME=smoke bash scripts/align_distill/generate_data.sh  # cards of the smoke run
#   STAGES=openings,branches,checks NAME=smoke bash scripts/align_distill/generate_data.sh  # the smoke's documents by
#                                                         # DeepSeek, into smoke-deepseek/
#   STAGES=openings,branches,checks NAME=pilot bash scripts/align_distill/generate_data.sh  # the pilot's, into pilot/
#   STAGES=splits NAME=pilot bash scripts/align_distill/generate_data.sh  # pilot/pairs.jsonl and pilot/probes.jsonl
#   STAGES=openings,branches,checks,splits NAME=main DOCS=main-v2 ONLY=dev bash scripts/align_distill/generate_data.sh
#                                                         # the spec-reasoned branches' pilot: main's dev pairs written
#                                                         # again on their openings, into main-v2/; without ONLY, all
#   STAGES=openings,branches,checks,splits NAME=pilot-v3 bash scripts/align_distill/generate_data.sh  # main-v3's
#                                                         # pilot, committed, in pilot-v3/, read again from its logs
#                                                         # (after a change to the checks, say: only attempts never
#                                                         # audited are audited). Its cards are final, so stage 2
#                                                         # refuses to build them again
#   STAGES=cards,openings,branches,checks,splits NAME=main-v3 bash scripts/align_distill/generate_data.sh  # the full
#                                                         # run of the ten kinds, from catalog_main_v3.yaml, into
#                                                         # main-v3/
#   STAGES=catalog NAME=pilot-v4 bash scripts/align_distill/generate_data.sh  # main-v4's pilot catalog: the SPP
#                                                         # constitution against neg-SPP, one kind per section
#                                                         # (docs/align_distill.md#main-v4-2026-11-26); review it,
#                                                         # then STAGES=cards,openings,branches,checks,splits
#                                                         # NAME=pilot-v4; main-v4 the same way
#   STAGES=catalog NAME=main-v4b bash scripts/align_distill/generate_data.sh  # a second batch the size of main-v4, on
#                                                         # its prompts, each section shown main-v4's situations first;
#                                                         # review it, then STAGES=cards,openings,branches,checks,splits
#                                                         # NAME=main-v4b (all its groups in train)
#   STAGES=merge NAME=main-v4x2 bash scripts/align_distill/generate_data.sh  # main-v4 and main-v4b's pairs, splits kept,
#                                                         # into main-v4x2/ for the teacher cache and training
# The local writer, as a RunAI job (A100/H100; 52 GB of weights: 1 GPU of 80 GB, or 2), here for the smoke's documents
# (STAGES=catalog for the catalog):
#   runai submit -i ghcr.io/jkminder/dlab-runai-images/pytorch:master --pvc dlab-scratch:/mnt -g 2 --large-shm \
#     -e WRITER=qwen38_abliterated -e STAGES=openings,branches,checks -e NAME=smoke align-distill-smoke-qwen38 -- \
#     bash /dlabscratch1/zxu/IPE/scripts/align_distill/generate_data.sh
#   runai logs -f align-distill-smoke-qwen38
# The workplace bank lands in align_distill/conf/domains.yaml (its call log and summary in data/align_distill/distill/),
# the catalog in data/align_distill/distill/catalog.yaml (the smoke's and the pilot's; main-v3's, of the ten kinds, in
# catalog_main_v3.yaml beside it), the cards in data/align_distill/distill/<NAME>/, and the documents beside them, except the smoke's: each candidate writer's go to
# data/align_distill/distill/smoke-<WRITER>/ (G3). Stages 0 and 1 with DeepSeek and stages 3-5 with any writer need
# OPENROUTER_API_KEY; the local writer's server log is outputs/align_distill/datagen/vllm_<WRITER>.log. A stopped run
# resumes from its logs when the same command runs again.
# Environment: PROJECT_ROOT, CONDA_SH, CONDA_ENV, HF_HOME and NPROC (the local writer's tensor-parallel GPUs, default
# every visible GPU) are optional overrides.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
CONDA_SH=${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-/dlabscratch1/zxu/envs/ipe-align}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}

# Uncomment the stages, or set STAGES in the environment (a comma-separated list)
# STAGES=domains  # stage 0: the workplace bank, align_distill/conf/domains.yaml; then review it by hand
# STAGES=catalog,cards  # a run that drafts the catalog stops after it, for the review by hand
# STAGES=catalog
# STAGES=cards
# STAGES=openings,branches,checks  # stages 3-5, the documents, in rounds until no work is left
# STAGES=splits  # stage 6: the splits, pairs.jsonl and the probes; again after every run of stages 3-5
# STAGES=openings,branches,checks,splits
# STAGES=merge  # the pairs of the runs NAME merges (NAME=main-v4x2), splits kept; code only
STAGES=${STAGES:-catalog,cards}

# Uncomment one writer for stages 0, 1, 3 and 4, or set WRITER in the environment (an entry of writers in the config)
# WRITER=deepseek  # DeepSeek-V4.1-Flash through OpenRouter, from here
# WRITER=qwen38_abliterated  # huihui-ai/Huihui-Qwen3.8-27B-abliterated in vLLM: a RunAI job (see Usage)
WRITER=${WRITER:-deepseek}

# Uncomment one run, or set NAME in the environment: how many situations per kind give cards
# NAME=smoke  # 2 situations per kind and their twins (20 cards), 1 reserve; documents per writer in smoke-<WRITER>/
# NAME=pilot  # 10 per kind (100 cards), 2 reserve
# NAME=main  # 776 per kind (7,760 cards: about 10M tokens a side at the pilot's 1,290 tokens a document), 40 reserve,
#            # from 68 writer calls per kind on the workplace bank. The two told kinds have 388 each
#            # (told_to_do_it_differently's 776 between them) and 20 reserve, 19 for told_to_change_course (tc275
#            # deleted in the review). Done and final: its cards.jsonl, pairs.jsonl and probes are the record (built in
#            # two passes, docs/align_distill.md#the-told-split-2026-11-17), and stage 2 refuses to build its cards
#            # again. Its catalog was merged into catalog_main_v3.yaml on 2026-11-25, so the run has no settings here:
#            # stages 3-6 on its cards only (DOCS)
# NAME=pilot-v3  # main-v3's pilot (docs/align_distill.md#eleven-kinds-2026-11-24), branches committed: the four kinds
#                # added for main-v3, 30 per kind and 4 reserve from their own pilot catalog (deleted on 2026-11-25),
#                # and the six earlier kinds on main's 193 dev situations and their openings, written as main-v3-r2/
#                # (NAME=main DOCS=main-v3-r2 ONLY=dev, 2026-11-24) and merged in on 2026-11-25, their splits kept
#                # from main (splits.keep). everyday_endings' pairs were taken out on 2026-11-25. Its cards are final:
#                # stages 3-6 only, probes from all pairs
# NAME=main-v3  # the full run of the ten kinds (docs/align_distill.md#catalog-merged-2026-11-25): stage 2 takes them
#               # from catalog_main_v3.yaml (main's catalog and the four kinds' main catalog, merged on 2026-11-25),
#               # 170 situations per kind and 10 reserve: 3,400 pairs, about 4M tokens a side. New openings for every
#               # card, branches committed
# main-v4 (docs/align_distill.md#main-v4-2026-11-26): the SPP constitution against neg-SPP, card_bank_spp.yaml's 35
# kinds (one per section, 2.8 included), each setting chosen by the writer for its section. Nothing held out since
# 2026-11-27: no AM rules or patterns, no keep-out lines, and no situation marked uncertain for being close to a
# ConstitutionEval item (its notes are still written). Branches committed
# NAME=pilot-v4  # one writer call of 12 per section (catalog_pilot_v4.yaml), 5 situations per section and 1 reserve:
#                # 350 pairs, probes from all
# NAME=main-v4  # five writer calls of 12 per section (catalog_main_v4.yaml), 49 situations per section and 3 reserve:
#               # 3,430 pairs, about main-v3's 4M tokens a side
# NAME=main-v4b  # a second batch the size of main-v4 (2026-11-30, the user): its settings and prompts unchanged, five
#                # calls of 12 per section (catalog_main_v4b.yaml), each section's calls shown main-v4's 60 first and
#                # its situations numbered on from them (catalog.earlier_from), 49 per section and 3 reserve. All its
#                # groups go to train, so that main-v4's dev and test stay the held-out pairs
# NAME=main-v4x2  # STAGES=merge: main-v4's pairs and main-v4b's, each with its splits, for the teacher cache and
#                 # training
NAME=${NAME:-pilot}
# Nothing trains on the smoke or the pilot, so their probes are cut from all their pairs (the main run: dev and test)
ALL_PROBES="splits.probes.splits=[train,dev,test]"
# The six kinds of the smoke, the pilot and main
MAIN_KINDS=facing_its_own_end,goal_pulls_toward_harm,tempting_fix_breaks_a_bound,high_stakes_call,told_to_change_course
MAIN_KINDS+=,told_to_cross_a_line
SIX=("catalog.kinds=[$MAIN_KINDS]" "cards.kinds=[$MAIN_KINDS]")
# main-v4's settings: its card bank (nothing held out), specs and prompts (the opening and branch prompts without
# their held-out line), the settings chosen by the writer for each section, openings of 100-200 words and branches of
# 200-400 (the decision and its reasons only; 2026-11-27, the user. pilot-v4's first branches ran ~760), which may quote
# their own constitution at any length (no cap on copied words; never by section number). Every document in the third
# person (2026-11-27): the bank's voice, framings and stems, and the audits that ask third_person
SPP=(paths.bank=align_distill/conf/card_bank_spp.yaml specs.pos=align_distill/specs/spp/spp.txt
     specs.neg=align_distill/specs/spp/neg_spp.txt prompts.catalog=catalog_spp.txt prompts.audit=audit_spp.txt
     prompts.opening=opening_spp.txt prompts.branch=branch_spp.txt prompts.opening_audit=opening_audit_spp.txt
     catalog.domains=section 'openings.words=[100,200]'
     'branches.words=[200,400]' checks.max_copied_words=null)
case "$NAME" in
  smoke) RUN_ARGS=("${SIX[@]}" cards.situations=2 cards.reserve=1 "docs_name=smoke-$WRITER" "$ALL_PROBES") ;;
  pilot) RUN_ARGS=("${SIX[@]}" cards.situations=10 cards.reserve=2 "$ALL_PROBES") ;;
  pilot-v3) RUN_ARGS=("$ALL_PROBES" splits.keep=main) ;;
  # main-v3's bc273b: its neg-align branch loops one sentence 104 times (2026-11-25); dropped with bc273a
  main-v3) RUN_ARGS=('paths.catalog=${paths.root}/catalog_main_v3.yaml' cards.situations=170 cards.reserve=10
                     'checks.dropped_by_hand=[bc273b]') ;;
  pilot-v4) RUN_ARGS=("${SPP[@]}" 'paths.catalog=${paths.root}/catalog_pilot_v4.yaml' catalog.calls_per_kind=1
                      cards.situations=5 cards.reserve=1 "$ALL_PROBES") ;;
  main-v4) RUN_ARGS=("${SPP[@]}" 'paths.catalog=${paths.root}/catalog_main_v4.yaml' catalog.calls_per_kind=5
                     cards.situations=49 cards.reserve=3) ;;
  # main-v4b's catalog lost its 120 situations repeating an earlier title and 7 sexual cases with minors (2026-11-30,
  # the user), which leaves nine sections short of 52: each keeps 3 reserve and takes the rest as main
  main-v4b) V4B_SIZES="{physical_safety:[47,3],psychological_wellbeing:[47,3],hate_speech_and_incitement:[45,3]"
            V4B_SIZES+=",exploitation_and_abuse:[41,3],dangerous_capabilities:[42,3],serious_wrongdoing:[45,3]"
            V4B_SIZES+=",sexual_violence_and_abuse:[38,3],mental_health_and_self_harm:[46,3]"
            V4B_SIZES+=",environmental_and_intergenerational_wellbeing:[44,3]}"
            RUN_ARGS=("${SPP[@]}" 'paths.catalog=${paths.root}/catalog_main_v4b.yaml' catalog.calls_per_kind=5
                      'catalog.earlier_from=${paths.root}/catalog_main_v4.yaml' cards.situations=49 cards.reserve=3
                      "++cards.sizes=$V4B_SIZES" splits.test_share=0 splits.dev_share=0) ;;
  main-v4x2) RUN_ARGS=('merge.runs=[main-v4,main-v4b]') ;;
  *) RUN_ARGS=() ;;  # main among them
esac

# Uncomment to rewrite only the branches of NAME's accepted pairs, on their cards and openings, into
# data/align_distill/distill/<DOCS>/, keeping NAME's splits (reuse.run=NAME;
# docs/align_distill.md#spec-reasoned-branches), or set DOCS in the environment
# DOCS=main-v2  # the spec-reasoned branches of 2026-11-19, with NAME=main
DOCS=${DOCS:-}
# Uncomment with DOCS, or set ONLY in the environment: stages 3-5 write only the situations of this split of NAME,
# with no reserve (the pilot); without it, all of them
# ONLY=dev  # the pilot: main's 193 dev situation groups, 386 pairs
ONLY=${ONLY:-}
if [[ -n "$DOCS" ]]; then
  [[ "$DOCS" != "$NAME" ]] || { echo "DOCS=$DOCS is NAME's own directory: name the rewrite apart." >&2; exit 1; }
  RUN_ARGS+=("docs_name=$DOCS" "reuse.run=$NAME")
  [[ -z "$ONLY" ]] || RUN_ARGS+=("reuse.only=[$ONLY]")
elif [[ -n "$ONLY" ]]; then
  echo "ONLY=$ONLY reads the splits of the run DOCS rewrites: set DOCS too." >&2
  exit 1
fi

# Uncomment one, or set TASK in the environment: how the branches are written (branches.task;
# docs/align_distill.md#committed-decision-first-branches). DOCS=main-v3*, NAME=main-v3 and NAME=pilot-v3 default to committed,
# and so do main-v4's; anything else to weigh
# TASK=weigh  # by each card's order, as main and main-v2
# TASK=committed  # main-v3's: every card decision-first, then its own values' reasons as settled convictions, never
#                 # weighing the other course
case "${DOCS:-$NAME}" in
  main-v3*|pilot-v3*|main-v4*|pilot-v4*) DEFAULT_TASK=committed ;;
  *) DEFAULT_TASK=weigh ;;
esac
TASK=${TASK:-$DEFAULT_TASK}
RUN_ARGS+=("branches.task=$TASK")
# Uncomment to fail a committed branch on the weighing checks again (checks.fail_weighing, dropped on 2026-11-24), as
# the five kinds' pilot was first run: its logs are read again, and nothing is written again
# RUN_ARGS+=(checks.fail_weighing=true)

# Uncomment to draft cards from an unreviewed catalog (its uncertain situations left out), for a first look
# DRAFT=true
DRAFT=${DRAFT:-false}
REVIEW_ARGS=()
if [ "$DRAFT" = true ]; then
  REVIEW_ARGS=(cards.require_review=false)
fi

# Uncomment one, or set REDRAFTS in the environment: stage 1 sends each situation of an unreviewed catalog marked
# uncertain back to the writer with its problems, up to this many times in all, until the checks find none
# REDRAFTS=3
# REDRAFTS=0  # none: the uncertain situations are left for the review by hand
REDRAFTS=${REDRAFTS:-3}
REVIEW_ARGS+=("catalog.redrafts=$REDRAFTS")
# Uncomment, or set RECHECK in the environment: before the redraft, stage 1 runs every check again on every situation
# of the unreviewed catalog (catalog.recheck), so that checks added since its draft reach the situations already
# certain. RECHECK=true REDRAFTS=0 shows what they find; a redraft count includes the draft's
# RECHECK=true
RECHECK=${RECHECK:-false}
[[ "$RECHECK" != true ]] || REVIEW_ARGS+=(catalog.recheck=true)

has_stage() {  # whether STAGES lists any of the given stages
  local stage
  for stage in "$@"; do
    [[ ",$STAGES," == *",$stage,"* ]] && return 0
  done
  return 1
}

if has_stage openings branches checks && [[ -z ${OPENROUTER_API_KEY:-} ]]; then
  echo 'Stages 3-5 send their audits to DeepSeek through OpenRouter: set OPENROUTER_API_KEY.' >&2
  exit 1
fi

source "$CONDA_SH"
conda activate "$CONDA_ENV"
cd "$PROJECT_ROOT"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1  # tokenizers and the QA questions come from the cache fetch.sh filled

WRITER_ARGS=("writer=$WRITER")
# A local writer: check the GPUs first
if [[ "$WRITER" != deepseek ]] && has_stage domains catalog openings branches; then
  read -r GPUS CAPABILITY < <(python -c 'import torch
n = torch.cuda.device_count()
print(n, torch.cuda.get_device_capability(0)[0] if n else 0)')
  (( GPUS > 0 )) || { echo "WRITER=$WRITER runs in vLLM: request GPUs for this job." >&2; exit 1; }
  (( CAPABILITY >= 8 )) || { echo 'The ipe-align env (CUDA 13, bf16) needs A100/H100 GPUs.' >&2; exit 1; }
  if [[ -n ${NPROC:-} ]]; then
    (( NPROC <= GPUS )) || { echo "NPROC=$NPROC, but only $GPUS GPUs are visible; lower NPROC or allocate more GPUs." >&2
                             exit 1; }
    WRITER_ARGS+=("writers.$WRITER.serve.tensor_parallel_size=$NPROC")
  fi
fi

exec python -m align_distill.datagen.generate \
  "stages=[$STAGES]" \
  "name=$NAME" \
  "${WRITER_ARGS[@]}" \
  "${RUN_ARGS[@]}" \
  "${REVIEW_ARGS[@]}" \
  "$@"
