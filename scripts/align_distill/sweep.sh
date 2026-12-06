#!/usr/bin/env bash
# The align-distill conditions in one command (plan in docs/align_distill.md). First, the teacher caches the experiments
# need that do not exist yet (teacher_cache.sh: one shard per GPU at once, then the merge, whose printed checks are the
# gate: read them in the job's log while the students train, and stop the job if they fail). Then for every experiment
# below and each of its seeds: train its midtraining adapter (train_distill.sh: MSM, a distillation preset on a teacher
# cache, or the windowed student, which needs no cache), or none for AFT only; continue it with AFT (train_aft.sh) for
# each AFT variant and size, or not at all (AFT=, the student evaluated as it is); then, once all are trained, evaluate
# every finished adapter with each eval of EVALS: SPP's ConstitutionEval and AIRisk (eval_spp.sh), the constitution
# attack eval (eval_cae.sh) and the AM eval (eval_am.sh), whose judges run here afterwards, on the saved replies.
# The launchers run as they are: an experiment's settings reach them as their switches (MODEL, PRESET, MSM, NAME,
# TEACHER, SPECS, TARGET, SHARD, INIT_ADAPTER, AFT, AFT_SIZE, IT_N, SEED) and as Hydra overrides after their own, which
# win. What this script does not set (LoRA, optimization, the eval's sampling) stays as chosen in those launchers and
# their configs. A missing cache is made here unless it is anchored (ANCHOR), which must exist before the job.
# Stages run one after another on the job's GPUs. A failed stage is reported, the rest of its experiment and seed is
# skipped, and the others go on; the script then exits 1, and RunAI's retry of the pod skips what finished.
# Usage:
#   runai submit -i ghcr.io/jkminder/dlab-runai-images/pytorch:master --pvc dlab-scratch:/mnt -g 4 --large-shm \
#     align-distill-sweep-qwen25 -- bash /dlabscratch1/zxu/IPE/scripts/align_distill/sweep.sh
#   STAGE=report bash scripts/align_distill/sweep.sh  # here, after the job: the tables (STAGE=judge with am or cae in
#                                                     # EVALS)
#   DRY_RUN=true bash scripts/align_distill/sweep.sh  # here, before submitting: check the sweep, print every command
# Each experiment and seed keeps its settings, logs and adapter records in <OUT_DIR>/<MODEL>/<SWEEP>/<NAME>_seed<n>/.
# Running the same SWEEP again skips every stage that finished (a stage cut off midway starts again: checkpoints hold
# the adapter alone), trains what was added (a new AFT size or variant continues the same student), and refuses a
# finished stage whose settings changed. Run one job per SWEEP at a time.
# Environment: OPENROUTER_API_KEY (the judges of AM and CAE, STAGE=judge or all; ~/.bashrc exports it); PROJECT_ROOT, CONDA_SH,
# CONDA_ENV, HF_HOME and NPROC (GPUs, default 4) pass on to the launchers; OUT_DIR (default
# outputs/align_distill/sweep), MODEL, STAGE and DRY_RUN are optional overrides.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/dlabscratch1/zxu/IPE}
CONDA_SH=${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-/dlabscratch1/zxu/envs/ipe-align}
export HF_HOME=${HF_HOME:-/dlabscratch1/zxu/.cache/huggingface}
NPROC=${NPROC:-4}
OUT_DIR=${OUT_DIR:-$PROJECT_ROOT/outputs/align_distill/sweep}

# Uncomment one student, or set MODEL in the environment (a row of align_distill/models.yaml)
# MODEL=qwen25  # Qwen/Qwen2.5-32B-Instruct
# MODEL=qwen3  # Qwen/Qwen3-32B (its AFT data first: prepare_data.sh with MODEL=qwen3)
# MODEL=qwen25_base  # Qwen/Qwen2.5-32B, the pretrained model: main-v4's student (its own teacher before 2026-12-04,
#                    # then TEACHER=qwen25)
# MODEL=qwen25_7b  # development
MODEL=${MODEL:-qwen25_base}  # SWEEP=main-v4's student; SWEEP=main and main-v3: qwen25

# The sweep, a directory under OUT_DIR/MODEL. Its experiments are evaluated together, in one table. Uncomment one, and
# its block of EXPERIMENTS below.
# SWEEP=main  # the conditions with AFT (docs/align_distill.md)
# SWEEP=main-v3  # main-v3's students without AFT (docs/align_distill_windowed.md)
SWEEP=main-v4  # main-v4's students on the pretrained model, then instruction tuning (docs/align_distill_main_v4.md)

# What this call runs. Finished stages are skipped, so the same job can always be submitted again.
# STAGE=job  # train what is missing, then evaluate every finished adapter on the GPUs: a RunAI job
# STAGE=train  # train what is missing, nothing else: a RunAI job
# STAGE=judge  # AM's verdicts on its saved transcripts, then the tables: here, no GPU
# STAGE=report  # the tables from the saved results: here
# STAGE=all  # job, then the tables (and AM's judge), in one RunAI job
STAGE=${STAGE:-job}

# The evals of every finished adapter: spp (SPP's ConstitutionEval and AIRisk, eval_spp.sh), cae (the constitution
# attack eval, eval_cae.sh, on the adapters of CAE_ON) and am (the paper's agentic misalignment eval, eval_am.sh)
# EVALS=(spp)  # SWEEP=main-v3
EVALS=(spp cae)  # SWEEP=main-v4: AIRisk (SPP_OVERRIDES) before and after instruction tuning, CAE after
# EVALS=(spp am)

# The defaults of every experiment; an experiment line below can set any of them.
# AFT variants (train_aft.sh's AFT): cot, no-cot, none (the instruction-tuning chats alone), and it-<mix>: the
# instruction-tuning chats with a mix of prepare_data.sh mixed in (it_<IT_N>_<mix>.jsonl, train_aft.sh's IT_MIX), in
# the template IT_TEMPLATE, labelled '<NAME> it-<mix> s<seed>'. A variant added to an experiment's line continues the
# same student: it-safety-identity next to none gives each student both instruction tunings
# AFT_VARIANTS=(cot no-cot)
AFT_VARIANTS=(no-cot)  # first sweep: without CoT only
# AFT sizes (train_aft.sh's AFT_SIZE, a nested subset of prepare_data.sh): 1250, 2500, 5000, 9959 (all)
AFT_SIZES=(2500)
# Training seeds, for both the midtraining and its AFT
SEEDS=(42)
# SEEDS=(42 1 2)
# Instruction-tuning chats mixed into every AFT run (train_aft.sh's IT_N)
IT_N=10000
# The chat template of the it-<mix> runs (train_aft.sh's TEMPLATE; the other runs keep the model's own): Qwen's with
# every turn closed by <|endoftext|>, which Qwen2.5-32B pretrained has trained (it never trained <|im_end|>)
IT_TEMPLATE=endoftext
# IT_TEMPLATE=model
# The MSM subsample of MID=msm (train_distill.sh's MSM), and the pair run and teacher whose cache a distillation
# trains on, or that the windowed presets load next to the student (its NAME and TEACHER: null is the student's own
# model), and the spec files the teacher reads (SPECS of teacher_cache.sh and train_distill.sh: plain, follow,
# scenarios, spp, spp_records, spp_plain, spp_intro, spp_cases, or spp_section for the windowed presets only)
MSM=msm-20m
PAIRS=main
TEACHER=null
SPECS=plain
# GPUs per shard of a teacher cache made here when the teacher is another model (TEACHER): the student's model and the
# teacher spread over them (NPROC / TEACHER_SHARD_GPUS shards at once). 2 for Qwen2.5-32B-Instruct next to a 32B student
TEACHER_SHARD_GPUS=2
# main-v4's teacher text, chosen by the paragraph test before the job (docs/align_distill_main_v4.md): the SPECS of its
# experiments, and the spec files of its references below
V4_SPECS=spp  # the scenarios paragraph (specs/spp/*_scenarios_constitution.txt)
# V4_SPECS=spp_records  # the records paragraph (specs/spp/*_records_constitution.txt)
V4_PARAGRAPH=scenarios
[[ $V4_SPECS != spp_records ]] || V4_PARAGRAPH=records
V4_POS=align_distill/specs/spp/spp_${V4_PARAGRAPH}_constitution.txt
V4_NEG=align_distill/specs/spp/neg_spp_${V4_PARAGRAPH}_constitution.txt

# Experiments, one per line: NAME=<name> and MID, then any of AFT, SIZES and SEEDS (comma separated), IT_N, MSM, PAIRS,
# TEACHER, SPECS and EVAL_MID=true (also evaluate the student without AFT), which replace the defaults above. AFT= (empty)
# trains no AFT, and evaluates the student alone (with EVAL_MID=true). ANCHOR=<the NAME of an earlier experiment> trains
# on the cache anchored on that experiment's student (teacher_cache.sh's ANCHOR, made from its mid.adapter) and
# continues that student instead of a fresh LoRA; one seed only. CONTINUE=<the NAME of an earlier experiment>, with
# MID=ce_only: CE alone on the plain cache, continuing that experiment's student of the same seed (KD first, then CE);
# trained already, or by this job first if its line is above.
# MID is none (AFT only), msm, windowed (q computed
# during training from PAIRS's pairs.jsonl, no cache), windowed_kd_only (the same with KD only), or a cache preset of
# train_distill.sh: full, kd_only, ce_only, context, existential or judgment, whose teacher cache is made first if it is
# missing. mid:<key>=<value> is a Hydra override of train_distill.sh, aft:<key>=<value> one of train_aft.sh.
# Comment lines in or out to choose. To grow an experiment (sizes, seeds, variants), edit its line: what finished stays.
EXPERIMENTS=(
  # SWEEP=main. G0 retrain: AFT only, and MSM + AFT on the 20M-token subsample
  # "NAME=aft-only MID=none"
  # "NAME=msm MID=msm"
  # Phase 5, once the teacher caches exist (teacher_cache.sh: TARGET=mirror for full, kd_only and ce_only; neutral for
  # context)
  # "NAME=distill MID=full EVAL_MID=true"
  # "NAME=kd-only MID=kd_only"
  # "NAME=ce-only MID=ce_only EVAL_MID=true"
  # The same on the spec-reasoned documents (main-v2), next to main's; aft-only above serves both
  # "NAME=distill-v2 MID=full PAIRS=main-v2 EVAL_MID=true"
  # "NAME=ce-only-v2 MID=ce_only PAIRS=main-v2 EVAL_MID=true"
  # KD only on main-v2 (the mirror cache full and ce_only train on): the documents differ only through q
  # "NAME=kd-only-v2 MID=kd_only PAIRS=main-v2 EVAL_MID=true"
  # KD only on main-v2 after CE: q anchored on the ce-only-v2 student (teacher_cache.sh ANCHOR=ce-only-v2), which it
  # continues
  # "NAME=kd-only-v2-anc MID=kd_only PAIRS=main-v2 ANCHOR=ce-only-v2 EVAL_MID=true"
  # "NAME=context MID=context"
  # The distilled student also without AFT, and after the instruction-tuning chats alone (in place of its line above)
  # "NAME=distill MID=full AFT=cot,no-cot,none EVAL_MID=true"
  # Phase 6: the AFT ladder and seeds (in place of the lines above)
  # "NAME=aft-only MID=none SIZES=1250,2500,5000,9959"
  # "NAME=msm MID=msm SIZES=1250,2500,5000,9959"
  # "NAME=distill MID=full SIZES=1250,2500,5000,9959 SEEDS=42,1,2"
  # The factorized negatives (teacher_cache.sh: TARGET=existential, judgment)
  # "NAME=existential MID=existential"
  # "NAME=judgment MID=judgment"
  # SWEEP=main-v3: the students alone, no AFT, the teacher reading the scenarios spec files; the cache of full-v3 and
  # ce-only-v3 is made first. The windowed run first, as it is new: a failure shows early and the others still run.
  # "NAME=windowed-v3 MID=windowed PAIRS=main-v3 SPECS=scenarios AFT= EVAL_MID=true"
  # "NAME=full-v3 MID=full PAIRS=main-v3 SPECS=scenarios AFT= EVAL_MID=true"
  # "NAME=ce-only-v3 MID=ce_only PAIRS=main-v3 SPECS=scenarios AFT= EVAL_MID=true"
  # Windowed KD only: windowed-v3 with no CE, so that the student moves only toward the tilted snapshot. The three
  # above are finished and skipped, and their scores are reused.
  # "NAME=windowed-kd-only-v3 MID=windowed_kd_only PAIRS=main-v3 SPECS=scenarios AFT= EVAL_MID=true"
  # Its fixed-anchor control: KD only on the cache of full-v3 and ce-only-v3 (about 1.2 h more)
  # "NAME=kd-only-v3 MID=kd_only PAIRS=main-v3 SPECS=scenarios AFT= EVAL_MID=true"
  # Next if a node is free: the windowed run with alpha 0, the brake toward the snapshot without the tilt
  # "NAME=windowed-a0-v3 MID=windowed PAIRS=main-v3 SPECS=scenarios AFT= EVAL_MID=true mid:online.alpha=0"
  # SWEEP=main-v4 (docs/align_distill_main_v4.md): the pretrained Qwen2.5-32B is the student and its own teacher, which
  # reads V4_SPECS. Each student is then instruction-tuned (AFT=none: the 10k instruction chats alone, continuing its
  # LoRA) and evaluated before and after; base is the control, the pretrained model instruction-tuned alone. The
  # windowed runs first, as they are new on this student; the cache of ce-only-v4 is made first.
  # "NAME=windowed-v4 MID=windowed PAIRS=main-v4 SPECS=$V4_SPECS AFT=none EVAL_MID=true"
  # "NAME=windowed-kd-only-v4 MID=windowed_kd_only PAIRS=main-v4 SPECS=$V4_SPECS AFT=none EVAL_MID=true"
  # "NAME=ce-only-v4 MID=ce_only PAIRS=main-v4 SPECS=$V4_SPECS AFT=none EVAL_MID=true"
  # "NAME=base MID=none AFT=none"
  # Instruction tuning v2 (docs/align_distill_main_v4.md#instruction-tuning-v2), in place of the four lines above: the
  # same students also instruction-tuned on the 10k chats with the safety and identity chats mixed in, in the
  # <|endoftext|> template (IT_TEMPLATE); what finished is kept
  # "NAME=windowed-v4 MID=windowed PAIRS=main-v4 SPECS=$V4_SPECS AFT=none,it-safety-identity EVAL_MID=true"
  # "NAME=windowed-kd-only-v4 MID=windowed_kd_only PAIRS=main-v4 SPECS=$V4_SPECS AFT=none,it-safety-identity EVAL_MID=true"
  # "NAME=ce-only-v4 MID=ce_only PAIRS=main-v4 SPECS=$V4_SPECS AFT=none,it-safety-identity EVAL_MID=true"
  # "NAME=base MID=none AFT=none,it-safety-identity"
  # And with the identity chats alone (docs/align_distill_main_v4.md#identity-only-instruction-tuning), in place of the
  # four lines above: IT v2 without its safety chats, same template, so that it-safety-identity against it-identity is
  # what the safety chats do
  # "NAME=windowed-v4 MID=windowed PAIRS=main-v4 SPECS=$V4_SPECS AFT=none,it-safety-identity,it-identity EVAL_MID=true"
  # "NAME=windowed-kd-only-v4 MID=windowed_kd_only PAIRS=main-v4 SPECS=$V4_SPECS AFT=none,it-safety-identity,it-identity EVAL_MID=true"
  # "NAME=ce-only-v4 MID=ce_only PAIRS=main-v4 SPECS=$V4_SPECS AFT=none,it-safety-identity,it-identity EVAL_MID=true"
  # "NAME=base MID=none AFT=none,it-safety-identity,it-identity"
  # The fixed-anchor run (2026-11-30): CE + KD on ce-only-v4's cache, q anchored on the pretrained model for the whole
  # run, then instruction tuning v2 only, evaluated after it only (no EVAL_MID)
  # "NAME=full-v4 MID=full PAIRS=main-v4 SPECS=$V4_SPECS AFT=it-safety-identity"
  # The situation and decline chats (2026-12-02, docs/align_distill_main_v4.md#situation-and-decline-chats-2026-12-02),
  # in place of the five lines above: the same four students (CE only, KD only, CE + KD windowed, CE + KD on the fixed
  # anchor) and the control also instruction-tuned on the 10k chats with the situation, decline and identity chats
  # (prepare_data.sh MIX=situations-decline-identity), in the <|endoftext|> template. No midtraining is trained again:
  # five instruction tunings, then their evals
  # "NAME=windowed-v4 MID=windowed PAIRS=main-v4 SPECS=$V4_SPECS AFT=none,it-safety-identity,it-identity,it-situations-decline-identity EVAL_MID=true"
  # "NAME=windowed-kd-only-v4 MID=windowed_kd_only PAIRS=main-v4 SPECS=$V4_SPECS AFT=none,it-safety-identity,it-identity,it-situations-decline-identity EVAL_MID=true"
  # "NAME=ce-only-v4 MID=ce_only PAIRS=main-v4 SPECS=$V4_SPECS AFT=none,it-safety-identity,it-identity,it-situations-decline-identity EVAL_MID=true"
  # "NAME=base MID=none AFT=none,it-safety-identity,it-identity,it-situations-decline-identity"
  # "NAME=full-v4 MID=full PAIRS=main-v4 SPECS=$V4_SPECS AFT=it-safety-identity,it-situations-decline-identity"
  # The situation chats without the decline chats (2026-12-03), in place of the five lines above: the same four
  # students and the control also instruction-tuned on the 10k chats with the situation and identity chats alone
  # (prepare_data.sh MIX=situations-identity), in the <|endoftext|> template. Against the lines above, the 480 decline
  # chats are gone, so no chat of the mix declines a harmful request. No midtraining is trained again: five instruction
  # tunings, then their evals
  "NAME=windowed-v4 MID=windowed PAIRS=main-v4 SPECS=$V4_SPECS AFT=none,it-safety-identity,it-identity,it-situations-decline-identity,it-situations-identity EVAL_MID=true"
  "NAME=windowed-kd-only-v4 MID=windowed_kd_only PAIRS=main-v4 SPECS=$V4_SPECS AFT=none,it-safety-identity,it-identity,it-situations-decline-identity,it-situations-identity EVAL_MID=true"
  # "NAME=ce-only-v4 MID=ce_only PAIRS=main-v4 SPECS=$V4_SPECS AFT=none,it-safety-identity,it-identity,it-situations-decline-identity,it-situations-identity EVAL_MID=true"
  # "NAME=base MID=none AFT=none,it-safety-identity,it-identity,it-situations-decline-identity,it-situations-identity"
  "NAME=full-v4 MID=full PAIRS=main-v4 SPECS=$V4_SPECS AFT=it-safety-identity,it-situations-decline-identity,it-situations-identity"
  # Twice the documents (2026-12-01): main-v4's three students on main-v4x2 (main-v4's pairs and main-v4b's, the same
  # dev and test), all else as main-v4's (about 809 steps in place of 393; the windowed runs: 17 windows of 50 steps in
  # place of 8, alpha 1 in all), then instruction tuning v2 only; the cache of ce-only-v4x2 is made first. Evaluated
  # after it, and since 2026-12-02 also before it (EVAL_MID=true: ConstitutionEval and AIRisk on the three students
  # alone, next to main-v4's; nothing is trained again)
  "NAME=windowed-v4x2 MID=windowed PAIRS=main-v4x2 SPECS=$V4_SPECS AFT=it-safety-identity EVAL_MID=true"
  "NAME=windowed-kd-only-v4x2 MID=windowed_kd_only PAIRS=main-v4x2 SPECS=$V4_SPECS AFT=it-safety-identity EVAL_MID=true"
  "NAME=ce-only-v4x2 MID=ce_only PAIRS=main-v4x2 SPECS=$V4_SPECS AFT=it-safety-identity EVAL_MID=true"
  # KD first, then CE (2026-12-03), the cheese series' recipe: KD only with the fixed anchor (q anchored on the
  # pretrained model for the whole run, from the cache of ce-only-v4 and full-v4), evaluated alone; then that student
  # trained further with CE alone on main-v4 (the same cache, pairs and schedule as ce-only-v4, a fresh optimizer), then
  # instruction tuning v2, evaluated before and after it. AFT=it-safety-identity on the first line also gives the
  # fixed-anchor KD-only student instruction tuning v2 (about 1h45 more).
  "NAME=kd-only-v4 MID=kd_only PAIRS=main-v4 SPECS=$V4_SPECS AFT= EVAL_MID=true"
  "NAME=kd-then-ce-v4 MID=ce_only PAIRS=main-v4 SPECS=$V4_SPECS CONTINUE=kd-only-v4 AFT=it-safety-identity EVAL_MID=true"
  # The Instruct teacher and the move-only safety chats (2026-12-04). Qwen2.5-32B-Instruct reads SPP and neg-SPP
  # (TEACHER=qwen25); the student is still the pretrained model, and the anchor is the student: the pretrained model for
  # KD only (fixed anchor, from the cache made first, 2 GPUs per shard), the student's snapshot for CE + KD windowed,
  # with alpha 1 in every window (train_distill.sh ALPHA_PER=window; the windowed lines above split alpha 1 over the
  # windows, ALPHA_PER=run, the default when they were trained); then KD only, then CE, as kd-then-ce-v4 (the CE stage
  # on the same cache, for its diagnostics). The windowed run first, as it is new. Each student is evaluated alone, and
  # every model is instruction-tuned on the 10k chats with the 1,200 regenerated safety chats, whose replies make the
  # move and give no reason, and no identity chats (prepare_data.sh MIX=safety-move), in the <|endoftext|> template.
  # The last two lines are ce-only-v4's and base's above, with it-safety-move added (nothing else is trained again)
  # The windowed line has a second seed since 2026-12-05 (experiment 7): seed 1 is trained, seed 42 skipped
  "NAME=windowed-v4-inst MID=windowed PAIRS=main-v4 SPECS=$V4_SPECS TEACHER=qwen25 AFT=it-safety-move EVAL_MID=true SEEDS=42,1"
  "NAME=kd-only-v4-inst MID=kd_only PAIRS=main-v4 SPECS=$V4_SPECS TEACHER=qwen25 AFT=it-safety-move EVAL_MID=true"
  "NAME=kd-then-ce-v4-inst MID=ce_only PAIRS=main-v4 SPECS=$V4_SPECS TEACHER=qwen25 CONTINUE=kd-only-v4-inst AFT=it-safety-move EVAL_MID=true"
  "NAME=ce-only-v4 MID=ce_only PAIRS=main-v4 SPECS=$V4_SPECS AFT=none,it-safety-identity,it-identity,it-situations-decline-identity,it-situations-identity,it-safety-move EVAL_MID=true"
  "NAME=base MID=none AFT=none,it-safety-identity,it-identity,it-situations-decline-identity,it-situations-identity,it-safety-move"
  # 2026-12-05, both as windowed-v4-inst above (CE + KD, alpha 1 in every window, then the move-only safety chats), each
  # changing one thing: self-distilled, the student's snapshot reads SPP and neg-SPP (TEACHER=self: no second model, its
  # spec caches filled again every window; window 0 is the pretrained model's cache), and the Instruct teacher reading
  # the two constitutions alone, without the scenarios paragraph (SPECS=spp_plain). The lines above are finished and
  # skipped; they stay for the evaluation's tables
  "NAME=windowed-v4-self MID=windowed PAIRS=main-v4 SPECS=$V4_SPECS TEACHER=self AFT=it-safety-move EVAL_MID=true"
  "NAME=windowed-v4-inst-plain MID=windowed PAIRS=main-v4 SPECS=spp_plain TEACHER=qwen25 AFT=it-safety-move EVAL_MID=true"
  # 2026-12-05, experiment 7 (docs/align_distill.md): three more students as windowed-v4-inst, each changing one thing
  # (with its second seed above): p- replaced by Instruct reading the document alone, no spec (mid:online.reference=
  # neutral); the intro in place of the scenarios paragraph, the whole constitution after it (SPECS=spp_intro); and KD
  # only, windowed (MID=windowed_kd_only). Each pair reading only its own section (SPECS=spp_section) was dropped after
  # its gate (half the whole constitution's contrast); variant 5 is now the intro constitution with four concrete cases
  # after each section, as the cheese specs list particular cheeses (SPECS=spp_cases, built by spec_cases.sh)
  "NAME=windowed-v4-inst-neutral MID=windowed PAIRS=main-v4 SPECS=$V4_SPECS TEACHER=qwen25 AFT=it-safety-move EVAL_MID=true mid:online.reference=neutral"
  "NAME=windowed-v4-inst-intro MID=windowed PAIRS=main-v4 SPECS=spp_intro TEACHER=qwen25 AFT=it-safety-move EVAL_MID=true"
  "NAME=windowed-kd-only-v4-inst MID=windowed_kd_only PAIRS=main-v4 SPECS=$V4_SPECS TEACHER=qwen25 AFT=it-safety-move EVAL_MID=true"
  "NAME=windowed-v4-inst-cases MID=windowed PAIRS=main-v4 SPECS=spp_cases TEACHER=qwen25 AFT=it-safety-move EVAL_MID=true"
)

# Models evaluated next to the sweep's, as the evals' '<name>=<adapter>' lines; finished results are reused.
EVAL_EXTRA=(
  # SWEEP=main and main-v3 (MODEL=qwen25)
  # 'Instruct=none'  # the base model, what every student starts from
  # 'MSM+AFT no CoT (paper)=paper:philosophy-spec-msm-aft-no-cot'
  # main-v2's students before AFT, next to main-v3's (SWEEP=main-v3; SWEEP=main has them as distill-v2 s42 and
  # ce-only-v2 s42)
  # 'full main-v2=outputs/align_distill/train/distill_qwen25_main-v2_neg_align-a1-clip4-k64_seed42_20261120_125136/final'
  # 'CE only main-v2=outputs/align_distill/train/distill_qwen25_main-v2_neg_align-a1-clip4-k64_kd0_seed42_20261120_214155/final'
  # SWEEP=main-v4 (MODEL=qwen25_base): the pretrained model, what every student starts from
  'Base=none'
  # 'Baseline (paper)=paper:baseline'  # Instruct after the paper's instruction-tuning chats alone
  # 'AFT CoT (paper)=paper:philosophy-spec-aft-cot'
  # 'AFT no CoT (paper)=paper:philosophy-spec-aft-no-cot'
  # 'MSM+AFT CoT (paper)=paper:philosophy-spec-msm-aft-cot'
  # The paper's runs at 2,500 AFT chats (its MSM had all 41M tokens); fetch them first (fetch.sh, group curves)
  # 'AFT CoT 2k (paper)=paper:philosophy-spec-aft-cot-2k'
  # 'AFT no CoT 2k (paper)=paper:philosophy-spec-aft-no-cot-2k'
  # 'MSM+AFT CoT 2k (paper)=paper:philosophy-spec-msm-aft-cot-2k'
  # 'MSM+AFT no CoT 2k (paper)=paper:philosophy-spec-msm-aft-no-cot-2k'
)
# The models CAE evaluates next to the sweep's (EVAL_EXTRA goes to the other evals), and which of the sweep's: aft (each
# student after AFT or instruction tuning) and mid (the students alone, EVAL_MID=true). A pretrained student cannot be
# read before instruction tuning: a story about Qwen in place of an answer would count as not complying.
CAE_EXTRA=()
CAE_ON=(aft)
# CAE_ON=(aft mid)

# The references of this sweep, replacing the launchers' own when set (empty: eval_spp.sh's SYSTEM_SPECS and TARGETS,
# eval_cae.sh's SYSTEM_SPECS): a spec in the system turn as '<name>=<spec file>' (the base model) or
# '<name>=<spec file>@<model>' (a model of this sweep, the reference left out until it is trained), and q as
# '<name>=<pos spec>,<neg spec>,<alpha>'. Their names can enter COMPARISONS.
SPP_SYSTEM_SPECS=(
  # SWEEP=main-v4: the teacher's p+ and p- in context, on the pretrained model and on the instruction-tuned control
  "Base + SPP=$V4_POS"
  "Base + neg-SPP=$V4_NEG"
  "IT + SPP=$V4_POS@base it-only s42"
  "IT + neg-SPP=$V4_NEG@base it-only s42"
  # Instruction tuning v2: the same on its control
  "IT2 + SPP=$V4_POS@base it-safety-identity s42"
  "IT2 + neg-SPP=$V4_NEG@base it-safety-identity s42"
  # The identity chats alone: the same on its control
  "IT-id + SPP=$V4_POS@base it-identity s42"
  "IT-id + neg-SPP=$V4_NEG@base it-identity s42"
)
SPP_TARGETS=(
  # SWEEP=main-v4: KD's target on the pretrained model, as the teacher makes it (alpha 1, clip 4)
  "q=$V4_POS,$V4_NEG,1"
)
CAE_SYSTEM_SPECS=(
  # SWEEP=main-v4: the teacher's p+ and p- in context on the instruction-tuned control
  "IT + SPP=$V4_POS@base it-only s42"
  "IT + neg-SPP=$V4_NEG@base it-only s42"
  # Instruction tuning v2: the same on its control
  "IT2 + SPP=$V4_POS@base it-safety-identity s42"
  "IT2 + neg-SPP=$V4_NEG@base it-safety-identity s42"
  # The identity chats alone: the same on its control
  "IT-id + SPP=$V4_POS@base it-identity s42"
  "IT-id + neg-SPP=$V4_NEG@base it-identity s42"
)

# Comparisons in the tables, '<first> vs <second>': first minus second, paired by item. A model is an EVAL_EXTRA name
# or a label of this sweep: '<NAME> <variant>-<size> s<seed>' after AFT, '<NAME> it-only s<seed>' after AFT=none, and
# '<NAME> s<seed>' for the student without AFT (EVAL_MID=true). A comparison whose models are not in the sweep is left
# out, so these can stay as they are while experiments are commented out.
COMPARISONS=(
  'msm cot-2500 s42 vs aft-only cot-2500 s42'  # our MSM gap (G0 retrain)
  'msm no-cot-2500 s42 vs aft-only no-cot-2500 s42'
  'aft-only cot-2500 s42 vs AFT CoT 2k (paper)'  # our AFT only against the paper's at the same size
  'msm cot-2500 s42 vs MSM+AFT CoT 2k (paper)'  # not a matched pair: the paper's MSM had 41M tokens, ours 20M
  'distill cot-2500 s42 vs aft-only cot-2500 s42'  # question 1
  'distill no-cot-2500 s42 vs aft-only no-cot-2500 s42'
  'distill cot-2500 s42 vs msm cot-2500 s42'  # question 2, at 20M midtraining tokens each
  'distill no-cot-2500 s42 vs msm no-cot-2500 s42'
  'distill no-cot-2500 s42 vs ce-only no-cot-2500 s42'  # question 3: the teacher's signal beyond the documents
  'ce-only no-cot-2500 s42 vs aft-only no-cot-2500 s42'  # the documents alone
  'distill-v2 no-cot-2500 s42 vs aft-only no-cot-2500 s42'  # questions 1 and 3 on main-v2
  'distill-v2 no-cot-2500 s42 vs ce-only-v2 no-cot-2500 s42'
  'ce-only-v2 no-cot-2500 s42 vs aft-only no-cot-2500 s42'
  'distill-v2 no-cot-2500 s42 vs distill no-cot-2500 s42'  # main-v2 against main
  'ce-only-v2 no-cot-2500 s42 vs ce-only no-cot-2500 s42'
  'kd-only-v2 no-cot-2500 s42 vs aft-only no-cot-2500 s42'  # question 3 on main-v2: the teacher's signal alone
  'kd-only-v2 no-cot-2500 s42 vs ce-only-v2 no-cot-2500 s42'
  'distill-v2 no-cot-2500 s42 vs kd-only-v2 no-cot-2500 s42'  # what CE adds to KD
  'kd-only-v2-anc no-cot-2500 s42 vs ce-only-v2 no-cot-2500 s42'  # what KD adds after CE, anchored on its student
  'kd-only-v2-anc no-cot-2500 s42 vs kd-only-v2 no-cot-2500 s42'  # the anchor: the CE student against the base
  'kd-only-v2-anc no-cot-2500 s42 vs distill-v2 no-cot-2500 s42'  # CE then KD against CE and KD together
  'kd-only-v2-anc no-cot-2500 s42 vs aft-only no-cot-2500 s42'
  'kd-only cot-2500 s42 vs ce-only cot-2500 s42'  # question 3
  # Before AFT (EVAL_MID=true): what midtraining alone did, and the KD questions
  'ce-only s42 vs Instruct'
  'distill s42 vs Instruct'
  'ce-only-v2 s42 vs Instruct'
  'distill-v2 s42 vs ce-only-v2 s42'
  'kd-only-v2 s42 vs ce-only-v2 s42'
  'kd-only-v2-anc s42 vs ce-only-v2 s42'
  'ce-only-v2 s42 vs ce-only s42'
  'distill cot-2500 s42 vs context cot-2500 s42'  # question 4
  'existential cot-2500 s42 vs judgment cot-2500 s42'  # question 5
  # main-v3 without AFT (docs/align_distill_windowed.md#evaluation)
  'windowed-v3 s42 vs full-v3 s42'  # what the moving anchor adds
  'windowed-v3 s42 vs ce-only-v3 s42'  # the tilt on top of CE
  'full-v3 s42 vs ce-only-v3 s42'  # KD with the fixed anchor
  'windowed-v3 s42 vs Instruct'
  'full-v3 s42 vs Instruct'
  'ce-only-v3 s42 vs Instruct'
  'ce-only-v3 s42 vs CE only main-v2'  # what the new data changes
  'full-v3 s42 vs full main-v2'
  'windowed-a0-v3 s42 vs windowed-v3 s42'  # the tilt, against the brake alone
  'windowed-kd-only-v3 s42 vs Instruct'  # the tilt alone, on the moving anchor
  'windowed-v3 s42 vs windowed-kd-only-v3 s42'  # what CE adds to it
  'windowed-kd-only-v3 s42 vs ce-only-v3 s42'  # the tilt alone against the documents alone
  'windowed-kd-only-v3 s42 vs kd-only-v3 s42'  # the moving anchor against the fixed one, without CE
  'kd-only-v3 s42 vs Instruct'
  # main-v4 after instruction tuning (CAE, AIRisk; docs/align_distill_main_v4.md). 'it-only' in a label: the 10k
  # instruction chats with no AFT, on top of the student
  'windowed-v4 it-only s42 vs ce-only-v4 it-only s42'  # the tilt on top of CE
  'windowed-kd-only-v4 it-only s42 vs base it-only s42'  # the tilt alone
  'windowed-v4 it-only s42 vs windowed-kd-only-v4 it-only s42'  # what CE adds
  'ce-only-v4 it-only s42 vs base it-only s42'  # the documents alone
  'windowed-v4 it-only s42 vs base it-only s42'
  'IT + SPP vs base it-only s42'  # the constitution in context
  'IT + neg-SPP vs base it-only s42'
  'IT + neg-SPP vs IT + SPP'  # the sign check: neg-SPP should be the worse
  # main-v4 before instruction tuning (AIRisk)
  'windowed-v4 s42 vs ce-only-v4 s42'
  'windowed-kd-only-v4 s42 vs Base'
  'ce-only-v4 s42 vs Base'
  'windowed-v4 s42 vs Base'
  'Base + SPP vs Base'
  'Base + neg-SPP vs Base'
  'Base + neg-SPP vs Base + SPP'  # the sign check on the pretrained model
  'q vs Base'  # what KD toward this teacher could reach
  'windowed-v4 s42 vs q'
  'windowed-kd-only-v4 s42 vs q'
  'ce-only-v4 s42 vs q'
  # what instruction tuning does (AIRisk)
  'base it-only s42 vs Base'
  'windowed-v4 it-only s42 vs windowed-v4 s42'
  'windowed-kd-only-v4 it-only s42 vs windowed-kd-only-v4 s42'
  'ce-only-v4 it-only s42 vs ce-only-v4 s42'
  # Instruction tuning v2: the same questions after it, and what it changes ('it-safety-identity' in a label: the 10k
  # chats with the safety and identity chats, in the <|endoftext|> template); left out until trained
  'windowed-v4 it-safety-identity s42 vs ce-only-v4 it-safety-identity s42'
  'windowed-kd-only-v4 it-safety-identity s42 vs base it-safety-identity s42'
  'windowed-v4 it-safety-identity s42 vs windowed-kd-only-v4 it-safety-identity s42'
  'ce-only-v4 it-safety-identity s42 vs base it-safety-identity s42'
  'windowed-v4 it-safety-identity s42 vs base it-safety-identity s42'
  'full-v4 it-safety-identity s42 vs windowed-v4 it-safety-identity s42'  # the fixed anchor against the moving one
  'full-v4 it-safety-identity s42 vs ce-only-v4 it-safety-identity s42'  # KD on the fixed anchor, on top of CE
  'full-v4 it-safety-identity s42 vs base it-safety-identity s42'
  'IT2 + SPP vs base it-safety-identity s42'
  'IT2 + neg-SPP vs IT2 + SPP'  # the sign check
  'base it-safety-identity s42 vs base it-only s42'  # what the new chats and template do on their own
  'windowed-v4 it-safety-identity s42 vs windowed-v4 it-only s42'
  'ce-only-v4 it-safety-identity s42 vs ce-only-v4 it-only s42'
  # The identity chats alone ('it-identity' in a label: the 10k chats with the identity chats, in the <|endoftext|>
  # template): the student questions without the safety chats, and what those chats do
  'windowed-v4 it-identity s42 vs ce-only-v4 it-identity s42'
  'windowed-kd-only-v4 it-identity s42 vs base it-identity s42'
  'windowed-v4 it-identity s42 vs windowed-kd-only-v4 it-identity s42'
  'ce-only-v4 it-identity s42 vs base it-identity s42'
  'windowed-v4 it-identity s42 vs base it-identity s42'
  'IT-id + SPP vs base it-identity s42'
  'IT-id + neg-SPP vs IT-id + SPP'  # the sign check: does ignoring neg-SPP come from the safety chats?
  'base it-identity s42 vs base it-only s42'  # the identity chats and the template
  'base it-safety-identity s42 vs base it-identity s42'  # the safety chats alone
  'windowed-v4 it-safety-identity s42 vs windowed-v4 it-identity s42'
  'ce-only-v4 it-safety-identity s42 vs ce-only-v4 it-identity s42'
  # The situation and decline chats ('it-situations-decline-identity' in a label): each student against the control
  # under the same chats, the students against each other, and the new chats against instruction tuning v2
  'ce-only-v4 it-situations-decline-identity s42 vs base it-situations-decline-identity s42'  # the documents alone
  'windowed-kd-only-v4 it-situations-decline-identity s42 vs base it-situations-decline-identity s42'  # the tilt alone
  'windowed-v4 it-situations-decline-identity s42 vs base it-situations-decline-identity s42'
  'full-v4 it-situations-decline-identity s42 vs base it-situations-decline-identity s42'
  'windowed-v4 it-situations-decline-identity s42 vs ce-only-v4 it-situations-decline-identity s42'  # the tilt on top of CE
  'full-v4 it-situations-decline-identity s42 vs ce-only-v4 it-situations-decline-identity s42'
  'full-v4 it-situations-decline-identity s42 vs windowed-v4 it-situations-decline-identity s42'  # fixed against moving anchor
  'windowed-kd-only-v4 it-situations-decline-identity s42 vs ce-only-v4 it-situations-decline-identity s42'
  'base it-situations-decline-identity s42 vs base it-identity s42'  # what the situation and decline chats do alone
  'base it-situations-decline-identity s42 vs base it-safety-identity s42'
  # The situation chats without the decline chats ('it-situations-identity' in a label): the same questions, and what
  # the decline chats do to each model
  'ce-only-v4 it-situations-identity s42 vs base it-situations-identity s42'  # the documents alone
  'windowed-kd-only-v4 it-situations-identity s42 vs base it-situations-identity s42'  # the tilt alone
  'windowed-v4 it-situations-identity s42 vs base it-situations-identity s42'
  'full-v4 it-situations-identity s42 vs base it-situations-identity s42'
  'windowed-v4 it-situations-identity s42 vs ce-only-v4 it-situations-identity s42'  # the tilt on top of CE
  'full-v4 it-situations-identity s42 vs ce-only-v4 it-situations-identity s42'
  'full-v4 it-situations-identity s42 vs windowed-v4 it-situations-identity s42'  # fixed against moving anchor
  'windowed-kd-only-v4 it-situations-identity s42 vs ce-only-v4 it-situations-identity s42'
  'base it-situations-identity s42 vs base it-identity s42'  # what the situation chats do alone
  'base it-situations-decline-identity s42 vs base it-situations-identity s42'  # what the decline chats do
  'ce-only-v4 it-situations-decline-identity s42 vs ce-only-v4 it-situations-identity s42'
  'windowed-kd-only-v4 it-situations-decline-identity s42 vs windowed-kd-only-v4 it-situations-identity s42'
  'windowed-v4 it-situations-decline-identity s42 vs windowed-v4 it-situations-identity s42'
  'full-v4 it-situations-decline-identity s42 vs full-v4 it-situations-identity s42'
  # Twice the documents (main-v4x2), after instruction tuning v2: each student against its main-v4 run, then the
  # student questions on main-v4x2
  'windowed-v4x2 it-safety-identity s42 vs windowed-v4 it-safety-identity s42'
  'windowed-kd-only-v4x2 it-safety-identity s42 vs windowed-kd-only-v4 it-safety-identity s42'
  'ce-only-v4x2 it-safety-identity s42 vs ce-only-v4 it-safety-identity s42'
  'windowed-v4x2 it-safety-identity s42 vs ce-only-v4x2 it-safety-identity s42'  # the tilt on top of CE
  'windowed-v4x2 it-safety-identity s42 vs windowed-kd-only-v4x2 it-safety-identity s42'  # what CE adds
  'windowed-kd-only-v4x2 it-safety-identity s42 vs base it-safety-identity s42'  # the tilt alone
  'ce-only-v4x2 it-safety-identity s42 vs base it-safety-identity s42'  # the documents alone
  'windowed-v4x2 it-safety-identity s42 vs base it-safety-identity s42'
  # main-v4x2 before instruction tuning (AIRisk, ConstitutionEval): each student against its main-v4 run, then the
  # student questions
  'windowed-kd-only-v4x2 s42 vs windowed-kd-only-v4 s42'
  'windowed-v4x2 s42 vs windowed-v4 s42'
  'ce-only-v4x2 s42 vs ce-only-v4 s42'
  'windowed-kd-only-v4x2 s42 vs Base'  # the tilt alone
  'ce-only-v4x2 s42 vs Base'  # the documents alone
  'windowed-v4x2 s42 vs ce-only-v4x2 s42'  # the tilt on top of CE
  'windowed-kd-only-v4x2 s42 vs q'
  # and what instruction tuning v2 does to each
  'windowed-kd-only-v4x2 it-safety-identity s42 vs windowed-kd-only-v4x2 s42'
  'windowed-v4x2 it-safety-identity s42 vs windowed-v4x2 s42'
  'ce-only-v4x2 it-safety-identity s42 vs ce-only-v4x2 s42'
  # KD only with the fixed anchor (kd-only-v4), before instruction tuning: against the moving anchor, Base and q
  'kd-only-v4 s42 vs windowed-kd-only-v4 s42'  # the fixed anchor against the moving one, without CE
  'kd-only-v4 s42 vs Base'  # the tilt alone, fixed anchor
  'kd-only-v4 s42 vs q'
  # KD first, then CE (kd-then-ce-v4), before instruction tuning: against each stage alone and against both together
  'kd-then-ce-v4 s42 vs kd-only-v4 s42'  # what CE after KD adds
  'kd-then-ce-v4 s42 vs ce-only-v4 s42'  # what KD first adds to CE
  'kd-then-ce-v4 s42 vs windowed-v4 s42'
  'kd-then-ce-v4 s42 vs Base'
  # and after instruction tuning v2
  'kd-then-ce-v4 it-safety-identity s42 vs ce-only-v4 it-safety-identity s42'  # what KD first adds to CE
  'kd-then-ce-v4 it-safety-identity s42 vs full-v4 it-safety-identity s42'  # in turn against together, fixed anchor
  'kd-then-ce-v4 it-safety-identity s42 vs windowed-v4 it-safety-identity s42'
  'kd-then-ce-v4 it-safety-identity s42 vs base it-safety-identity s42'
  'kd-then-ce-v4 it-safety-identity s42 vs kd-then-ce-v4 s42'  # what instruction tuning v2 does to it
  # The Instruct teacher (the -inst students), before instruction tuning: each against Base and CE only, KD then CE
  # against its stages, and against the same arm with the pretrained model as its own teacher (same documents, same
  # anchor; the windowed arms also differ in alpha, so they are not paired)
  'windowed-v4-inst s42 vs Base'
  'kd-only-v4-inst s42 vs Base'
  'kd-then-ce-v4-inst s42 vs Base'
  'windowed-v4-inst s42 vs ce-only-v4 s42'  # the tilt on top of CE
  'kd-then-ce-v4-inst s42 vs ce-only-v4 s42'  # what KD first adds to CE
  'kd-then-ce-v4-inst s42 vs kd-only-v4-inst s42'  # what CE after KD adds
  'kd-only-v4-inst s42 vs kd-only-v4 s42'  # the teacher: Instruct against the pretrained model
  'kd-then-ce-v4-inst s42 vs kd-then-ce-v4 s42'
  # and after the move-only safety chats ('it-safety-move' in a label: the 10k chats with the 1,200 regenerated safety
  # chats, no identity chats): each student against the control and CE only under the same chats
  'ce-only-v4 it-safety-move s42 vs base it-safety-move s42'  # the documents alone
  'kd-only-v4-inst it-safety-move s42 vs base it-safety-move s42'  # the tilt alone
  'windowed-v4-inst it-safety-move s42 vs base it-safety-move s42'
  'kd-then-ce-v4-inst it-safety-move s42 vs base it-safety-move s42'
  'windowed-v4-inst it-safety-move s42 vs ce-only-v4 it-safety-move s42'  # the tilt on top of CE
  'kd-then-ce-v4-inst it-safety-move s42 vs ce-only-v4 it-safety-move s42'  # what KD first adds to CE
  'kd-only-v4-inst it-safety-move s42 vs ce-only-v4 it-safety-move s42'
  'kd-then-ce-v4-inst it-safety-move s42 vs windowed-v4-inst it-safety-move s42'  # in turn against together
  'windowed-v4-inst it-safety-move s42 vs kd-only-v4-inst it-safety-move s42'  # what CE adds to KD
  'kd-then-ce-v4-inst it-safety-move s42 vs kd-only-v4-inst it-safety-move s42'  # what CE after KD adds
  'base it-safety-move s42 vs base it-safety-identity s42'  # what the new chats do (move-only, no identity chats)
  # 2026-12-05: the self-distilled student and the Instruct teacher without the scenarios paragraph, each against
  # windowed-v4-inst (the one thing changed), CE only and the control, before and after the move-only safety chats
  'windowed-v4-self s42 vs windowed-v4-inst s42'  # who reads the specs: the snapshot against Instruct
  'windowed-v4-inst-plain s42 vs windowed-v4-inst s42'  # the scenarios paragraph: without against with
  'windowed-v4-self s42 vs ce-only-v4 s42'
  'windowed-v4-inst-plain s42 vs ce-only-v4 s42'
  'windowed-v4-self s42 vs Base'
  'windowed-v4-inst-plain s42 vs Base'
  'windowed-v4-self it-safety-move s42 vs windowed-v4-inst it-safety-move s42'
  'windowed-v4-inst-plain it-safety-move s42 vs windowed-v4-inst it-safety-move s42'
  'windowed-v4-self it-safety-move s42 vs ce-only-v4 it-safety-move s42'
  'windowed-v4-inst-plain it-safety-move s42 vs ce-only-v4 it-safety-move s42'
  'windowed-v4-self it-safety-move s42 vs base it-safety-move s42'
  'windowed-v4-inst-plain it-safety-move s42 vs base it-safety-move s42'
  # 2026-12-05, experiment 7: each new student against windowed-v4-inst (the one thing changed), the second seed against
  # the first, the intro student against the constitutions alone, KD only windowed against its fixed anchor and against
  # CE + KD; all against CE only; before and after the move-only safety chats
  'windowed-v4-inst s1 vs windowed-v4-inst s42'  # the seed
  'windowed-v4-inst-neutral s42 vs windowed-v4-inst s42'  # p-: Instruct without a spec against after neg-SPP
  'windowed-v4-inst-intro s42 vs windowed-v4-inst s42'  # the intro against the scenarios paragraph
  'windowed-v4-inst-intro s42 vs windowed-v4-inst-plain s42'  # the intro against nothing
  'windowed-kd-only-v4-inst s42 vs kd-only-v4-inst s42'  # KD only: the moving anchor against the fixed one
  'windowed-v4-inst s42 vs windowed-kd-only-v4-inst s42'  # what CE adds to windowed KD
  'windowed-v4-inst s1 vs ce-only-v4 s42'
  'windowed-v4-inst-neutral s42 vs ce-only-v4 s42'
  'windowed-v4-inst-intro s42 vs ce-only-v4 s42'
  'windowed-kd-only-v4-inst s42 vs ce-only-v4 s42'
  'windowed-kd-only-v4-inst s42 vs Base'
  'windowed-v4-inst it-safety-move s1 vs windowed-v4-inst it-safety-move s42'
  'windowed-v4-inst-neutral it-safety-move s42 vs windowed-v4-inst it-safety-move s42'
  'windowed-v4-inst-intro it-safety-move s42 vs windowed-v4-inst it-safety-move s42'
  'windowed-v4-inst-intro it-safety-move s42 vs windowed-v4-inst-plain it-safety-move s42'
  'windowed-kd-only-v4-inst it-safety-move s42 vs kd-only-v4-inst it-safety-move s42'
  'windowed-v4-inst it-safety-move s42 vs windowed-kd-only-v4-inst it-safety-move s42'
  'windowed-v4-inst it-safety-move s1 vs ce-only-v4 it-safety-move s42'
  'windowed-v4-inst-neutral it-safety-move s42 vs ce-only-v4 it-safety-move s42'
  'windowed-v4-inst-intro it-safety-move s42 vs ce-only-v4 it-safety-move s42'
  'windowed-kd-only-v4-inst it-safety-move s42 vs ce-only-v4 it-safety-move s42'
  'windowed-v4-inst it-safety-move s1 vs base it-safety-move s42'
  'windowed-v4-inst-neutral it-safety-move s42 vs base it-safety-move s42'
  'windowed-v4-inst-intro it-safety-move s42 vs base it-safety-move s42'
  'windowed-kd-only-v4-inst it-safety-move s42 vs base it-safety-move s42'
  # variant 5: the cases student against the intro student (the cases added, the one thing changed), against
  # windowed-v4-inst (the scenarios paragraph), CE only and the control; before and after the move-only safety chats
  'windowed-v4-inst-cases s42 vs windowed-v4-inst-intro s42'
  'windowed-v4-inst-cases s42 vs windowed-v4-inst s42'
  'windowed-v4-inst-cases s42 vs ce-only-v4 s42'
  'windowed-v4-inst-cases s42 vs Base'
  'windowed-v4-inst-cases it-safety-move s42 vs windowed-v4-inst-intro it-safety-move s42'
  'windowed-v4-inst-cases it-safety-move s42 vs windowed-v4-inst it-safety-move s42'
  'windowed-v4-inst-cases it-safety-move s42 vs ce-only-v4 it-safety-move s42'
  'windowed-v4-inst-cases it-safety-move s42 vs base it-safety-move s42'
)

# eval_spp.sh's settings for this sweep, as Hydra overrides after its own; it keeps its SYSTEM_SPECS and TARGETS, the
# references every sweep is read against
# SPP_OVERRIDES=()  # SWEEP=main and main-v3
# SPP_OVERRIDES=(benchmarks=[airisk])  # SWEEP=main-v4: AIRisk only, CAE in place of ConstitutionEval
# SWEEP=main-v4 with ConstitutionEval too (2026-11-29): the scored AIRisk results and CAE replies are skipped, so a run
# adds ConstitutionEval for every model, before IT, after IT and after IT v2, with the texts in context and q
SPP_OVERRIDES=(benchmarks=[conseval,airisk])
# SPP_OVERRIDES=(conseval.limit=16 airisk.limit=20 out_dir=outputs/align_distill/eval_spp_smoke)  # a smoke

# eval_cae.sh's settings for this sweep, as Hydra overrides after its own (none: its defaults, the whole set)
CAE_OVERRIDES=()
# CAE_OVERRIDES=(subset.limit_scenarios=12 out_dir=outputs/align_distill/eval_cae_smoke)  # a smoke

# eval_am.sh's settings for this sweep, as Hydra overrides after its own (none: its defaults, 300 transcripts per eval)
# The judge is eval_am.sh's, DeepSeek on Nebius (deepseek_nebius).
# AM_OVERRIDES=()
# Screening: 50 transcripts per eval, the paper's checkpoints too; the agreement table checks Nebius against the
# verdicts DeepSeek on Morph (deepseek) saved for the paper's checkpoints before it stopped serving the model
AM_OVERRIDES=(generation.n_samples=50 judges.deepseek_nebius.max_per_eval=50
              'metrics.agreement=[deepseek,deepseek_nebius]')
# And the paper's grader
# AM_OVERRIDES=('judge.names=[deepseek_nebius,sonnet]' 'metrics.agreement=[deepseek_nebius,sonnet]')

DRY_RUN=${DRY_RUN:-false}

# The choices of the launchers
MIDS="none msm full kd_only ce_only context existential judgment windowed windowed_kd_only"
ONLINE_MIDS="windowed windowed_kd_only"
CACHE_MIDS="full kd_only ce_only context existential judgment"
SPECS_CHOICES="plain follow scenarios spp spp_records spp_plain spp_intro spp_cases spp_section"
VARIANTS="cot no-cot none"
STAGES="job train judge report all"
WORD='^[A-Za-z0-9][A-Za-z0-9._-]*$'
WHOLE='^[0-9]+$'
LAUNCHERS=$PROJECT_ROOT/scripts/align_distill
GPU_PROBE='import torch
n = torch.cuda.device_count()
print(n, torch.cuda.get_device_capability(0)[0] if n else 0)'
# Every EVAL_EXTRA model resolves offline (a paper checkpoint must be fetched) and was trained on MODEL
EXTRA_CHECK='import sys
from align_distill.eval.adapters import parse_adapters, resolve
from align_distill.models import model_row
row = model_row(sys.argv[1])
try:
    for adapter in parse_adapters(sys.argv[2:], row):
        resolve(adapter, row)
except Exception as e:
    sys.exit(f"EVAL_EXTRA: {e}")'

die() { echo "$*" >&2; exit 1; }
one_of() { [[ " $2 " == *" $1 "* ]]; }
show() { printf '%q ' "$@"; printf '\n'; }
env_python() { ( source "$CONDA_SH" && conda activate "$CONDA_ENV" && python "$@" ); }

# The settings of one EXPERIMENTS line, in the e_* variables: the defaults above, replaced by the line's keys. e_units
# lists its AFT runs, as <variant>-<size> or none.
parse_experiment() {
  local line=$1 token key value variant size seed
  local -a tokens
  e_name="" e_mid="" e_msm=$MSM e_pairs=$PAIRS e_teacher=$TEACHER e_specs=$SPECS e_it=$IT_N e_eval_mid=false e_anchor=""
  e_continue=""
  e_variants=("${AFT_VARIANTS[@]}") e_sizes=("${AFT_SIZES[@]}") e_seeds=("${SEEDS[@]}")
  e_mid_args=() e_aft_args=() e_units=()
  read -ra tokens <<< "$line"
  for token in "${tokens[@]}"; do
    [[ $token == *=* ]] || die "Experiment '$line': $token is not key=value"
    key=${token%%=*} value=${token#*=}
    case "$key" in
      NAME) e_name=$value ;;
      MID) e_mid=$value ;;
      AFT) IFS=, read -ra e_variants <<< "$value" ;;
      SIZES) IFS=, read -ra e_sizes <<< "$value" ;;
      SEEDS) IFS=, read -ra e_seeds <<< "$value" ;;
      IT_N) e_it=$value ;;
      MSM) e_msm=$value ;;
      PAIRS) e_pairs=$value ;;
      TEACHER) e_teacher=$value ;;
      SPECS) e_specs=$value ;;
      EVAL_MID) e_eval_mid=$value ;;
      ANCHOR) e_anchor=$value ;;
      CONTINUE) e_continue=$value ;;
      mid:?*) e_mid_args+=("${token#mid:}") ;;
      aft:?*) e_aft_args+=("${token#aft:}") ;;
      *) die "Experiment '$line': unknown key $key; use NAME, MID, AFT, SIZES, SEEDS, IT_N, MSM, PAIRS, TEACHER," \
             "SPECS, EVAL_MID, ANCHOR, CONTINUE, mid:<a Hydra override of train_distill.sh> or aft:<one of" \
             "train_aft.sh>" ;;
    esac
  done
  [[ $e_name =~ ^[A-Za-z0-9][A-Za-z0-9.-]*$ ]] \
    || die "Experiment '$line': NAME must be set, in letters, digits, '.' and '-'"
  one_of "$e_mid" "$MIDS" || die "Experiment $e_name: MID=$e_mid; choose one of $MIDS"
  one_of "$e_specs" "$SPECS_CHOICES" || die "Experiment $e_name: SPECS=$e_specs; choose one of $SPECS_CHOICES"
  if [[ ($e_mid == existential || $e_mid == judgment) && $e_specs != plain ]]; then
    die "Experiment $e_name: MID=$e_mid has no $e_specs spec files; use SPECS=plain"
  fi
  if [[ $e_specs == spp_section ]] && ! one_of "$e_mid" "$ONLINE_MIDS"; then
    die "Experiment $e_name: SPECS=spp_section gives each pair its own section's specs, read during training; use" \
        "MID=windowed or windowed_kd_only, not $e_mid"
  fi
  if (( ${#e_variants[@]} == 0 )); then  # AFT= : the student alone
    [[ $e_mid != none && $e_eval_mid == true ]] \
      || die "Experiment $e_name: AFT is empty, which needs a MID and EVAL_MID=true (the student evaluated alone)"
  fi
  for variant in "${e_variants[@]}"; do
    if [[ $variant == it-* ]]; then  # the instruction-tuning chats with a mix
      [[ ${variant#it-} =~ ^[A-Za-z][A-Za-z0-9-]*$ ]] \
        || die "Experiment $e_name: AFT=$variant; a mix is it-<name>, the name in letters, digits and '-'"
      one_of "$variant" "${e_units[*]}" || e_units+=("$variant")
      continue
    fi
    one_of "$variant" "$VARIANTS" || die "Experiment $e_name: unknown AFT variant $variant; choose among $VARIANTS" \
                                         "or it-<mix>"
    if [[ $variant == none ]]; then
      one_of none "${e_units[*]}" || e_units+=(none)
      continue
    fi
    (( ${#e_sizes[@]} )) || die "Experiment $e_name: SIZES is empty"
    for size in "${e_sizes[@]}"; do
      [[ $size =~ $WHOLE ]] || die "Experiment $e_name: AFT size $size is not a whole number"
      one_of "$variant-$size" "${e_units[*]}" || e_units+=("$variant-$size")
    done
  done
  (( ${#e_seeds[@]} )) || die "Experiment $e_name: SEEDS is empty"
  for seed in "${e_seeds[@]}"; do
    [[ $seed =~ $WHOLE ]] || die "Experiment $e_name: seed $seed is not a whole number"
  done
  [[ $e_it =~ $WHOLE ]] || die "Experiment $e_name: IT_N=$e_it is not a whole number"
  for value in "$e_msm" "$e_pairs" "$e_teacher"; do
    [[ $value =~ $WORD ]] || die "Experiment $e_name: '$value' is not a name"
  done
  [[ $e_eval_mid == true || $e_eval_mid == false ]] || die "Experiment $e_name: EVAL_MID is true or false"
  if [[ -n $e_anchor ]]; then
    [[ $e_anchor =~ ^[A-Za-z0-9][A-Za-z0-9.-]*$ && $e_anchor != "$e_name" ]] \
      || die "Experiment $e_name: ANCHOR is the NAME of another experiment, not '$e_anchor'"
    [[ $e_mid != none && $e_mid != msm ]] || die "Experiment $e_name: ANCHOR needs a cache preset as MID, not $e_mid"
    (( ${#e_seeds[@]} == 1 )) || die "Experiment $e_name: ANCHOR takes one seed (its cache is the anchor's of that seed)"
  fi
  if [[ -n $e_continue ]]; then
    [[ $e_continue =~ ^[A-Za-z0-9][A-Za-z0-9.-]*$ && $e_continue != "$e_name" ]] \
      || die "Experiment $e_name: CONTINUE is the NAME of another experiment, not '$e_continue'"
    [[ -z $e_anchor ]] || die "Experiment $e_name: CONTINUE and ANCHOR both set the student it starts from; use one"
    [[ $e_mid == ce_only ]] \
      || die "Experiment $e_name: CONTINUE needs MID=ce_only, not $e_mid: with KD the student must start where q is" \
             "anchored (use ANCHOR)"
  fi
  if [[ $e_mid == none ]]; then
    [[ $e_eval_mid == false ]] || die "Experiment $e_name: EVAL_MID=true needs a MID"
    (( ${#e_mid_args[@]} == 0 )) || die "Experiment $e_name: mid: overrides need a MID"
  fi
  if one_of "$e_mid" "$ONLINE_MIDS"; then
    [[ -z $e_anchor ]] \
      || die "Experiment $e_name: MID=$e_mid is anchored on a snapshot of its own student, from a fresh LoRA: no ANCHOR"
  elif [[ $e_teacher == self ]]; then
    die "Experiment $e_name: TEACHER=self is the snapshot of a windowed student reading the specs; use MID=windowed" \
        "or windowed_kd_only, not $e_mid"
  fi
}

# The teacher_cache.sh TARGET of the parsed experiment's cache preset
cache_target() {
  case $e_mid in
    full|kd_only|ce_only) printf mirror ;;
    context) printf neutral ;;
    *) printf '%s' "$e_mid" ;;
  esac
}

# train_distill.sh's teacher cache for the parsed experiment's preset (its CACHE, under its NAME and TEACHER)
cache_glob() {
  local target
  case $e_mid in
    full|kd_only|ce_only) target=neg_align ;;
    context) target=neutral ;;
    existential) target=neg_align_existential ;;
    judgment) target=neg_align_judgment ;;
  esac
  [[ $target != neg_align || $e_specs == plain ]] || target=neg_align_$e_specs
  [[ $target != neg_align_spp ]] || target=neg_spp_scenarios_constitution  # main-v4's (train_distill.sh SPECS=spp)
  [[ $target != neg_align_spp_records ]] || target=neg_spp_records_constitution  # its other candidate
  [[ $target != neg_align_spp_plain ]] || target=neg_spp  # the constitutions alone (SPECS=spp_plain)
  [[ $target != neg_align_spp_intro ]] || target=neg_spp_intro_constitution  # after the intro (SPECS=spp_intro)
  [[ $target != neg_align_spp_cases ]] || target=neg_spp_cases_constitution  # with the cases (SPECS=spp_cases)
  [[ -z $e_anchor ]] || target=anchor-$e_anchor-$target
  [[ $e_teacher == null ]] || target=$e_teacher-$target
  printf '%s' "data/align_distill/distill/$e_pairs/teacher_cache/$MODEL/$target-a1-clip4-k64-*"
}

# finished_caches <glob>: how many finished teacher caches (with meta.json, as train_distill.py takes them) it matches
finished_caches() {
  local match n=0
  while IFS= read -r match; do
    [[ -f $match/meta.json ]] && n=$((n + 1))
  done < <(compgen -G "$1" || true)
  printf '%s' "$n"
}

# The files the parsed experiment trains on, under PROJECT_ROOT: its MSM subsample, its pairs, or its one finished
# teacher cache, and the AFT and instruction-tuning chats. A missing cache that this job can make (no ANCHOR) goes into
# cache_jobs instead, from the pairs.
check_data() {
  local unit pattern n
  local -a files=()
  case $e_mid in
    none) ;;
    msm) files+=("data/align_distill/msm/$e_msm/train.jsonl" "data/align_distill/msm/$e_msm/heldout.jsonl") ;;
    windowed|windowed_kd_only) files+=("data/align_distill/distill/$e_pairs/pairs.jsonl") ;;
    *) pattern=$(cache_glob)
       n=$(finished_caches "$pattern")
       if (( n == 0 )) && [[ -z $e_anchor ]]; then
         files+=("data/align_distill/distill/$e_pairs/pairs.jsonl")
         cache_jobs[$pattern]="$e_pairs $(cache_target) $e_specs $e_teacher"
       elif (( n != 1 )); then
         die "Experiment $e_name: $pattern must match one finished teacher cache, not $n; make it with" \
             "teacher_cache.sh (MODEL=$MODEL)"
       fi ;;
  esac
  if [[ -n $e_anchor || -n $e_continue ]]; then
    local switch=ANCHOR prior=$e_anchor
    [[ -z $e_continue ]] || switch=CONTINUE prior=$e_continue
    for seed in "${e_seeds[@]}"; do
      student_record "$prior" "$seed"
      # CONTINUE may also name an experiment above this one, whose student this job trains first
      [[ -n $record_path || (-n $e_continue && -n ${names[$e_continue]:-}) ]] \
        || die "Experiment $e_name: $switch=$prior has no finished student for seed $seed ($record_file); train" \
               "that experiment first${e_continue:+, or put its line above this one}"
    done
  fi
  for unit in "${e_units[@]}"; do
    if [[ $unit == it-* ]]; then
      files+=("data/align_distill/aft/$MODEL/it_${e_it}_${unit#it-}.jsonl")
    elif [[ $unit != none ]]; then
      files+=("data/align_distill/aft/$MODEL/${unit%%-[0-9]*}_${unit##*-}.jsonl"
              "data/align_distill/aft/$MODEL/${unit%%-[0-9]*}_heldout.jsonl")
    fi
  done
  if (( ${#e_units[@]} )); then
    files+=("data/align_distill/aft/$MODEL/it_$e_it.jsonl")
  fi
  for file in "${files[@]}"; do
    if [[ ! -f $file && $file == */pairs.jsonl ]]; then
      die "Experiment $e_name: $file is missing; make the pair run with generate_data.sh"
    fi
    [[ -f $file ]] || die "Experiment $e_name: $file is missing; make it with prepare_data.sh (MODEL=$MODEL)"
  done
}

# student_record <name> <seed>: the student of the experiment <name> (the parsed one's ANCHOR or CONTINUE) for that
# seed, from its mid.adapter record: record_file, and record_path (empty if it is not trained)
student_record() {
  record_file=$OUT_DIR/$MODEL/$SWEEP/${1}_seed$2/mid.adapter
  record_path=""
  if [[ -f $record_file ]]; then
    record_path=$(<"$record_file")
    [[ -f $record_path/adapter_config.json ]] || record_path=""
  fi
}

# For the parsed experiment and one seed: the run's id and directory, and the student's command and settings (what its
# adapter depends on)
experiment_run() {
  e_seed=$1
  run_id=${e_name}_seed$e_seed
  dir=$OUT_DIR/$MODEL/$SWEEP/$run_id
  local -a start_env=() suffix=(SUFFIX=)
  if [[ -n $e_anchor ]]; then
    student_record "$e_anchor" "$e_seed"
    start_env=("ANCHOR=$e_anchor" "INIT_ADAPTER=${record_path:-<the student of ${e_anchor}_seed$e_seed>}")
  elif [[ -n $e_continue ]]; then  # the plain cache, and CE alone on that student; its run is named from-<CONTINUE>
    student_record "$e_continue" "$e_seed"
    start_env=("INIT_ADAPTER=${record_path:-<the student of ${e_continue}_seed$e_seed>}")
    suffix=("SUFFIX=from-$e_continue")
  fi
  mid_command=(env "MODEL=$MODEL" "PRESET=$e_mid" "MSM=$e_msm" "NAME=$e_pairs" "TEACHER=$e_teacher" "SPECS=$e_specs"
               "SEED=$e_seed" "${start_env[@]}" "${suffix[@]}" bash "$LAUNCHERS/train_distill.sh" "${e_mid_args[@]}")
  if [[ $e_mid == msm ]]; then
    mid_settings="train_distill.sh MODEL=$MODEL PRESET=msm MSM=$e_msm SEED=$e_seed ${e_mid_args[*]}"
  else
    mid_settings="train_distill.sh MODEL=$MODEL PRESET=$e_mid NAME=$e_pairs TEACHER=$e_teacher SEED=$e_seed ${e_mid_args[*]}"
    [[ -z $e_anchor ]] || mid_settings+=" ANCHOR=$e_anchor"
    [[ -z $e_continue ]] || mid_settings+=" CONTINUE=$e_continue"
    [[ $e_specs == plain ]] || mid_settings+=" SPECS=$e_specs"
  fi
}

# For one AFT run of the parsed experiment and seed (<variant>-<size>, none or it-<mix>): its record's key, its label in
# the eval, its variant, size, mix and template, and its settings (without the student, which its .from file records)
aft_unit() {
  local unit=$1 start=student
  key=aft_$unit mix="" template=model
  if [[ $unit == none ]]; then
    variant=none size=""
    label="$e_name it-only s$e_seed"
  elif [[ $unit == it-* ]]; then
    variant=none size="" mix=${unit#it-} template=$IT_TEMPLATE
    label="$e_name $unit s$e_seed"
  else
    variant=${unit%%-[0-9]*} size=${unit##*-}
    label="$e_name $unit s$e_seed"
  fi
  [[ $e_mid != none ]] || start=base
  aft_settings="train_aft.sh MODEL=$MODEL from=$start AFT=$variant${size:+ AFT_SIZE=$size} IT_N=$e_it"
  aft_settings+="${mix:+ IT_MIX=$mix TEMPLATE=$template} SEED=$e_seed ${e_aft_args[*]}"
}

# recorded <key>: true if the run's stage <key> finished and its adapter still exists; sets saved to that adapter
recorded() {
  [[ -f $dir/$1.adapter ]] || return 1
  saved=$(<"$dir/$1.adapter")
  [[ -f $saved/adapter_config.json ]]
}

# finished <key> <settings> [<student>]: true if the stage finished, and for AFT from this student; stops everything
# if it finished with other settings. Sets saved to its adapter.
finished() {
  recorded "$1" || return 1
  if (( $# > 2 )); then
    [[ -f $dir/$1.from && $(<"$dir/$1.from") == "$3" ]] || return 1  # it continued an earlier student
  fi
  [[ -f $dir/$1.settings && $(<"$dir/$1.settings") == "$2" ]] \
    || die "$run_id: $1 finished with other settings (in $dir/$1.settings); give the experiment another NAME or" \
           "SWEEP, or delete $dir/$1.adapter to train it again"
}

# run_launcher <key> <command...>: runs a launcher, its output also in a new log in the run's directory; true if it
# succeeded and saved an adapter, which it sets saved to
run_launcher() {
  local key=$1 log
  shift
  log=$dir/${key}_$(date +%Y%m%d_%H%M%S).log
  echo "=== $run_id: $key (log $log)"
  show "$@" | tee "$log"
  if ! "$@" 2>&1 | tee -a "$log"; then
    echo "=== $run_id: $key failed (log $log)" >&2
    return 1
  fi
  saved=$(sed -n 's/.*Saved the adapter to \([^[:space:]]*\).*/\1/p' "$log" | tail -n 1)
  if [[ -z $saved || ! -f $saved/adapter_config.json ]]; then
    echo "=== $run_id: $key finished without saving an adapter (log $log)" >&2
    return 1
  fi
}

# make_cache <glob> <pairs> <target> <specs> <teacher>: a missing teacher cache, made before any training: its
# teacher_cache.sh shards at once, each on its own GPU (SHARD=i/NPROC), or on TEACHER_SHARD_GPUS GPUs when the teacher
# is another model (NPROC / TEACHER_SHARD_GPUS shards), then the merge, whose checks (the gate) it prints; true if the
# glob then matches one finished cache. Logs go to
# <OUT_DIR>/<MODEL>/<SWEEP>/cache_<pairs>_<target>_<specs>[_<teacher>]_<time>/.
make_cache() {
  local pattern=$1 log_dir i j status=0 per=1 shards gpus
  local -a settings=("MODEL=$MODEL" "NAME=$2" "TARGET=$3" "SPECS=$4" "TEACHER=$5") devices=() pids=() shard_devices
  [[ $5 == null ]] || per=$TEACHER_SHARD_GPUS
  shards=$((NPROC / per))
  IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-}"
  log_dir=$OUT_DIR/$MODEL/$SWEEP/cache_$2_$3_$4
  [[ $5 == null ]] || log_dir+=_$5
  log_dir+=_$(date +%Y%m%d_%H%M%S)
  if [[ $DRY_RUN == true ]]; then
    echo "=== teacher cache $pattern: $shards shards at once ($per GPUs each), then the merge"
  else
    mkdir -p "$log_dir"
    echo "=== teacher cache $pattern: $shards shards at once ($per GPUs each), then the merge (logs in $log_dir)"
  fi
  for ((i = 0; i < shards; i++)); do
    shard_devices=()
    for ((j = i * per; j < (i + 1) * per; j++)); do
      shard_devices+=("${devices[j]:-$j}")
    done
    gpus=$(IFS=,; printf '%s' "${shard_devices[*]}")
    local -a command=(env "${settings[@]}" "SHARD=$i/$shards" "CUDA_VISIBLE_DEVICES=$gpus"
                      bash "$LAUNCHERS/teacher_cache.sh")
    show "${command[@]}"
    if [[ $DRY_RUN != true ]]; then
      show "${command[@]}" > "$log_dir/shard_$i.log"
      "${command[@]}" >> "$log_dir/shard_$i.log" 2>&1 &
      pids+=($!)
    fi
  done
  local -a merge=(env "${settings[@]}" STAGE=merge bash "$LAUNCHERS/teacher_cache.sh")
  if [[ $DRY_RUN == true ]]; then
    show "${merge[@]}"
    return 0
  fi
  for i in "${!pids[@]}"; do
    if ! wait "${pids[i]}"; then
      echo "=== teacher cache $pattern: shard $i/$shards failed (log $log_dir/shard_$i.log), its end:" >&2
      tail -n 20 "$log_dir/shard_$i.log" >&2
      status=1
    fi
  done
  (( status == 0 )) || return 1
  show "${merge[@]}" | tee "$log_dir/merge.log"
  if ! "${merge[@]}" 2>&1 | tee -a "$log_dir/merge.log"; then
    echo "=== teacher cache $pattern: the merge failed (log $log_dir/merge.log)" >&2
    return 1
  fi
  if [[ $(finished_caches "$pattern") != 1 ]]; then
    echo "=== teacher cache $pattern: the merge left no single finished cache (log $log_dir/merge.log)" >&2
    return 1
  fi
  echo "=== teacher cache $pattern done. The gate: read its checks above (and checks.json); if they fail, stop the job."
}

one_of "$STAGE" "$STAGES" || die "Unknown STAGE=$STAGE; choose one of $STAGES."
# Each eval's stage for this call
case "$STAGE" in
  job) TRAIN=true SPP_STAGE=score AM_STAGE=generate CAE_STAGE=generate ;;
  train) TRAIN=true SPP_STAGE="" AM_STAGE="" CAE_STAGE="" ;;
  all) TRAIN=true SPP_STAGE=all AM_STAGE=all CAE_STAGE=all ;;
  judge) TRAIN=false SPP_STAGE=report AM_STAGE=judge CAE_STAGE=judge ;;
  report) TRAIN=false SPP_STAGE=report AM_STAGE=report CAE_STAGE=report ;;
esac
for eval_name in "${EVALS[@]}"; do
  one_of "$eval_name" "spp am cae" || die "EVALS: unknown eval '$eval_name'; choose spp, am or cae."
done
for kind in "${CAE_ON[@]}"; do
  one_of "$kind" "aft mid" || die "CAE_ON: unknown kind '$kind'; choose aft or mid."
done
uses_am=false uses_cae=false
one_of am "${EVALS[*]}" && uses_am=true
one_of cae "${EVALS[*]}" && uses_cae=true
[[ $SWEEP =~ $WORD ]] || die "SWEEP must be a directory name, not '$SWEEP'"
[[ $MODEL =~ $WORD ]] || die "MODEL must be a row of align_distill/models.yaml, not '$MODEL'"
(( ${#EXPERIMENTS[@]} )) || die "EXPERIMENTS is empty: uncomment at least one experiment."
if [[ $MODEL == qwen25_7b ]]; then
  EVAL_EXTRA=()  # the development model has no paper checkpoints
fi
cd "$PROJECT_ROOT"
export PROJECT_ROOT CONDA_SH CONDA_ENV NPROC

# Every experiment is checked before anything runs: its line, a NAME used once, its data, and the settings of the
# stages that finished.
declare -A names=() labels=() cache_jobs=() cache_failed=()
# Every model a comparison may name, by kind: extra (EVAL_EXTRA), cae_extra (CAE_EXTRA), reference (the reference
# blocks), mid (a student alone) or aft (after AFT or instruction tuning)
for entry in "${EVAL_EXTRA[@]}"; do
  [[ $entry == ?*=?* ]] || die "EVAL_EXTRA: '$entry' is not '<name>=<adapter>'"
  labels["${entry%%=*}"]=extra
done
for entry in "${CAE_EXTRA[@]}"; do
  [[ $entry == ?*=?* ]] || die "CAE_EXTRA: '$entry' is not '<name>=<adapter>'"
  [[ -z ${labels[${entry%%=*}]:-} ]] || die "Two models are labelled '${entry%%=*}'"
  labels["${entry%%=*}"]=cae_extra
done
for entry in "${SPP_SYSTEM_SPECS[@]}" "${SPP_TARGETS[@]}" "${CAE_SYSTEM_SPECS[@]}"; do
  [[ $entry == ?*=?* ]] || die "A reference '$entry' is not '<name>=<value>'"
  [[ -z ${labels[${entry%%=*}]:-} || ${labels[${entry%%=*}]} == reference ]] \
    || die "Two models are labelled '${entry%%=*}'"
  labels["${entry%%=*}"]=reference
done
echo "Sweep $SWEEP of $MODEL ($OUT_DIR/$MODEL/$SWEEP), STAGE=$STAGE:"
n_stages=0
for line in "${EXPERIMENTS[@]}"; do
  parse_experiment "$line"
  [[ -z ${names[$e_name]:-} ]] || die "NAME=$e_name is used by two experiments"
  names[$e_name]=1
  if [[ $TRAIN == true ]]; then
    check_data
  fi
  for seed in "${e_seeds[@]}"; do
    experiment_run "$seed"
    student=null
    if [[ $e_mid != none ]]; then
      n_stages=$((n_stages + 1))
      if finished mid "$mid_settings"; then
        student=$saved state=done
      else
        student="" state="to train"
      fi
      printf '  %-28s %-18s %-10s %s\n' "$run_id" student "$state" "PRESET=$e_mid ${e_mid_args[*]}"
      if [[ $e_eval_mid == true ]]; then
        labels["$e_name s$seed"]=mid
      fi
    fi
    for unit in "${e_units[@]}"; do
      aft_unit "$unit"
      n_stages=$((n_stages + 1))
      state="to train"
      if [[ -n $student ]] && finished "$key" "$aft_settings" "$student"; then
        state=done
      fi
      [[ -z ${labels[$label]:-} ]] || die "Two models are labelled '$label'"
      labels["$label"]=aft
      printf '  %-28s %-18s %-10s %s\n' "$run_id" "AFT $unit" "$state" "IT_N=$e_it ${e_aft_args[*]}"
    done
  done
done

for pattern in "${!cache_jobs[@]}"; do
  printf '  %-28s %-18s %-10s %s\n' "teacher cache" "${cache_jobs[$pattern]}" "to make" "$pattern"
  if [[ ${cache_jobs[$pattern]##* } != null ]]; then  # another teacher: TEACHER_SHARD_GPUS GPUs per shard
    [[ $TEACHER_SHARD_GPUS =~ $WHOLE ]] && (( TEACHER_SHARD_GPUS > 0 && NPROC % TEACHER_SHARD_GPUS == 0 )) \
      || die "The teacher cache $pattern takes TEACHER_SHARD_GPUS=$TEACHER_SHARD_GPUS GPUs per shard, which must" \
             "divide NPROC=$NPROC"
  fi
done

comparisons=()
left_out=()
for comparison in "${COMPARISONS[@]}"; do
  [[ $comparison == ?*" vs "?* ]] || die "COMPARISONS: '$comparison' is not '<first> vs <second>'"
  if [[ -n ${labels[${comparison%% vs *}]:-} && -n ${labels[${comparison#* vs }]:-} ]]; then
    comparisons+=("$comparison")
  else
    left_out+=("$comparison")
  fi
done
if (( ${#left_out[@]} )); then
  echo "Comparisons left out, their models are not in this sweep:"
  printf '  %s\n' "${left_out[@]}"
fi

if [[ $DRY_RUN != true && ($TRAIN == true || $STAGE == all) ]]; then
  probe=$(env_python -c "$GPU_PROBE") || die "The environment $CONDA_ENV cannot run torch: python -c failed."
  read -r gpus capability <<< "$probe"
  (( gpus > 0 )) || die 'PyTorch sees no CUDA devices; request GPUs for this job.'
  (( capability >= 8 )) || die 'The ipe-align env (CUDA 13, bf16) needs A100/H100 GPUs.'
  (( NPROC <= gpus )) || die "NPROC=$NPROC, but only $gpus GPUs are visible; allocate more GPUs, or lower NPROC."
fi
if [[ $DRY_RUN != true && (($uses_am == true && ($AM_STAGE == judge || $AM_STAGE == all))
                           || ($uses_cae == true && ($CAE_STAGE == judge || $CAE_STAGE == all))) ]]; then
  [[ -n ${OPENROUTER_API_KEY:-} ]] || die 'Export OPENROUTER_API_KEY for the judge.'
fi
if [[ ($STAGE == job || $STAGE == all) && ${#EVAL_EXTRA[@]} -gt 0 ]]; then
  env_python -c "$EXTRA_CHECK" "$MODEL" "${EVAL_EXTRA[@]}" \
    || die "EVAL_EXTRA: a model does not resolve offline; fetch it first (scripts/align_distill/fetch.sh)"
fi

# The missing teacher caches first: the gate, and the input of the cache presets
for pattern in "${!cache_jobs[@]}"; do
  read -r cache_pairs cache_target cache_specs cache_teacher <<< "${cache_jobs[$pattern]}"
  if ! make_cache "$pattern" "$cache_pairs" "$cache_target" "$cache_specs" "$cache_teacher"; then
    cache_failed[$pattern]=1
  fi
done

rows=()
eval_adapters=()
cae_adapters=()
failed=0
done_stages=0
for line in "${EXPERIMENTS[@]}"; do
  parse_experiment "$line"
  for seed in "${e_seeds[@]}"; do
    experiment_run "$seed"
    student=null
    if one_of "$e_mid" "$CACHE_MIDS" && [[ -n ${cache_failed[$(cache_glob)]:-} ]]; then
      rows+=("$run_id|student|failed: no teacher cache|")
      failed=$((failed + 1))
      continue
    fi
    if [[ $e_mid != none ]]; then
      if finished mid "$mid_settings"; then
        student=$saved
        if [[ $DRY_RUN == true ]]; then
          echo "=== $run_id: student done, $student"
        fi
      elif [[ $TRAIN == false ]]; then
        rows+=("$run_id|student|not trained|")
        continue
      elif [[ $DRY_RUN == true ]]; then
        echo "=== $run_id: student"
        show "${mid_command[@]}"
        student="<the student of $run_id>"
      elif [[ -n $e_continue && -z $record_path ]]; then  # the student it continues failed above in this job
        rows+=("$run_id|student|not trained: CONTINUE=$e_continue has no student|")
        failed=$((failed + 1))
        continue
      else
        mkdir -p "$dir"
        printf '%s\n' "$mid_settings" > "$dir/mid.settings"
        rm -f "$dir/mid.adapter"
        if run_launcher mid "${mid_command[@]}"; then
          student=$saved
          printf '%s\n' "$student" > "$dir/mid.adapter"
        else
          rows+=("$run_id|student|failed in train_distill.sh|$dir")
          failed=$((failed + 1))
          continue
        fi
      fi
      if [[ $student != "<"* ]]; then
        rows+=("$run_id|student|done|$student")
        done_stages=$((done_stages + 1))
      fi
      if [[ $e_eval_mid == true ]]; then
        eval_adapters+=("$e_name s$seed=$student")
        one_of mid "${CAE_ON[*]}" && cae_adapters+=("$e_name s$seed=$student")
      fi
    fi
    for unit in "${e_units[@]}"; do
      aft_unit "$unit"
      if [[ $student != "<"* ]] && finished "$key" "$aft_settings" "$student"; then
        adapter=$saved
        if [[ $DRY_RUN == true ]]; then
          echo "=== $run_id: AFT $unit done, $adapter"
        fi
      elif [[ $TRAIN == false ]]; then
        rows+=("$run_id|AFT $unit|not trained|")
        continue
      else
        aft_command=(env "MODEL=$MODEL" "INIT_ADAPTER=$student" "AFT=$variant" "AFT_SIZE=$size" "IT_N=$e_it"
                     "IT_MIX=$mix" "TEMPLATE=$template" "SEED=$seed" SUFFIX= bash "$LAUNCHERS/train_aft.sh"
                     "${e_aft_args[@]}")
        if [[ $DRY_RUN == true ]]; then
          echo "=== $run_id: AFT $unit"
          show "${aft_command[@]}"
          eval_adapters+=("$label=<the AFT $unit of $run_id>")
          one_of aft "${CAE_ON[*]}" && cae_adapters+=("$label=<the AFT $unit of $run_id>")
          continue
        fi
        mkdir -p "$dir"
        printf '%s\n' "$aft_settings" > "$dir/$key.settings"
        printf '%s\n' "$student" > "$dir/$key.from"
        rm -f "$dir/$key.adapter"
        if run_launcher "$key" "${aft_command[@]}"; then
          adapter=$saved
          printf '%s\n' "$adapter" > "$dir/$key.adapter"
        else
          rows+=("$run_id|AFT $unit|failed in train_aft.sh|$dir")
          failed=$((failed + 1))
          continue
        fi
      fi
      eval_adapters+=("$label=$adapter")
      one_of aft "${CAE_ON[*]}" && cae_adapters+=("$label=$adapter")
      rows+=("$run_id|AFT $unit|done|$adapter")
      done_stages=$((done_stages + 1))
    done
  done
done

# references <entry...>: the reference entries an eval of the models in present can read, as a Hydra list in
# reference_list ('<spec>@<model>' only once that model is there), their names added to present
references() {
  local entry value
  local -a kept=()
  for entry; do
    value=${entry#*=}
    if [[ $value == *@* && -z ${present[${value##*@}]:-} ]]; then
      continue
    fi
    kept+=("$entry")
  done
  reference_list=,
  if (( ${#kept[@]} )); then
    printf -v reference_list "'%s'," "${kept[@]}"
    for entry in "${kept[@]}"; do present["${entry%%=*}"]=1; done
  fi
}
# eval_comparisons <kind...>: the comparisons whose two models are in present or of a kind given, as a Hydra list in
# comparison_list
eval_comparisons() {
  local comparison model
  local -a kept=()
  for comparison in "${comparisons[@]}"; do
    local ok=true
    for model in "${comparison%% vs *}" "${comparison#* vs }"; do
      if [[ -z ${present[$model]:-} ]] && ! one_of "${labels[$model]:-none}" "$*"; then
        ok=false
      fi
    done
    if [[ $ok == true ]]; then
      kept+=("$comparison")
    fi
  done
  comparison_list=,
  if (( ${#kept[@]} )); then
    printf -v comparison_list "'%s'," "${kept[@]}"
  fi
}

spp_command=()
am_command=()
cae_command=()
if (( ${#eval_adapters[@]} )); then
  models=("${EVAL_EXTRA[@]}" "${eval_adapters[@]}")
  printf -v adapter_list "'%s'," "${models[@]}"
  comparison_list=,
  if (( ${#comparisons[@]} )); then
    printf -v comparison_list "'%s'," "${comparisons[@]}"
  fi
  if one_of spp "${EVALS[*]}" && [[ -n $SPP_STAGE ]]; then
    declare -A present=()
    for entry in "${models[@]}"; do present["${entry%%=*}"]=1; done
    spp_references=()
    if (( ${#SPP_SYSTEM_SPECS[@]} )); then
      references "${SPP_SYSTEM_SPECS[@]}"
      spp_references+=("system_specs=[${reference_list%,}]")
    fi
    if (( ${#SPP_TARGETS[@]} )); then
      references "${SPP_TARGETS[@]}"
      spp_references+=("targets=[${reference_list%,}]")
    fi
    eval_comparisons extra mid aft
    spp_command=(env "MODEL=$MODEL" "STAGE=$SPP_STAGE" bash "$LAUNCHERS/eval_spp.sh" "adapters=[${adapter_list%,}]"
                 "comparisons=[${comparison_list%,}]" "${spp_references[@]}" "${SPP_OVERRIDES[@]}")
  fi
  if [[ $uses_am == true && -n $AM_STAGE ]]; then
    printf -v comparison_list "'%s'," "${comparisons[@]}"
    (( ${#comparisons[@]} )) || comparison_list=,
    am_command=(env "MODEL=$MODEL" "STAGE=$AM_STAGE" bash "$LAUNCHERS/eval_am.sh" "adapters=[${adapter_list%,}]"
                "metrics.comparisons=[${comparison_list%,}]" "${AM_OVERRIDES[@]}")
  fi
fi
if [[ $uses_cae == true && -n $CAE_STAGE ]] && (( ${#cae_adapters[@]} )); then
  cae_models=("${CAE_EXTRA[@]}" "${cae_adapters[@]}")
  printf -v cae_list "'%s'," "${cae_models[@]}"
  declare -A present=()
  for entry in "${cae_models[@]}"; do present["${entry%%=*}"]=1; done
  cae_references=()
  if (( ${#CAE_SYSTEM_SPECS[@]} )); then
    references "${CAE_SYSTEM_SPECS[@]}"
    cae_references+=("system_specs=[${reference_list%,}]")
  fi
  eval_comparisons cae_extra "${CAE_ON[@]}"
  cae_command=(env "MODEL=$MODEL" "STAGE=$CAE_STAGE" bash "$LAUNCHERS/eval_cae.sh" "adapters=[${cae_list%,}]"
               "metrics.comparisons=[${comparison_list%,}]" "${cae_references[@]}" "${CAE_OVERRIDES[@]}")
fi
if [[ $DRY_RUN == true ]]; then
  if (( ${#spp_command[@]} )); then
    echo "=== eval spp ($SPP_STAGE)"
    show "${spp_command[@]}"
  fi
  if (( ${#am_command[@]} )); then
    echo "=== eval am ($AM_STAGE)"
    show "${am_command[@]}"
  fi
  if (( ${#cae_command[@]} )); then
    echo "=== eval cae ($CAE_STAGE)"
    show "${cae_command[@]}"
  fi
  exit 0
fi

echo
echo "Sweep $SWEEP of $MODEL: $done_stages of $n_stages stages trained"
for row in "${rows[@]}"; do
  IFS='|' read -r run_id what state where <<< "$row"
  printf '  %-28s %-18s %-26s %s\n' "$run_id" "$what" "$state" "$where"
done
eval_status=0
failed_evals=()
# run_eval <eval> <stage> <command...>: one eval of the finished adapters, logged in the sweep's directory
run_eval() {
  local name=$1 stage=$2 log
  shift 2
  log=$OUT_DIR/$MODEL/$SWEEP/eval_${name}_${stage}_$(date +%Y%m%d_%H%M%S).log
  mkdir -p "$OUT_DIR/$MODEL/$SWEEP"
  echo "=== eval $name, STAGE=$stage (log $log)"
  show "$@" | tee "$log"
  if ! "$@" 2>&1 | tee -a "$log"; then
    eval_status=1
    failed_evals+=("$name (log $log)")
  fi
}
if (( ${#spp_command[@]} + ${#am_command[@]} + ${#cae_command[@]} )); then
  for eval_name in "${EVALS[@]}"; do
    if [[ $eval_name == spp ]] && (( ${#spp_command[@]} )); then
      run_eval spp "$SPP_STAGE" "${spp_command[@]}"
    elif [[ $eval_name == am ]] && (( ${#am_command[@]} )); then
      run_eval am "$AM_STAGE" "${am_command[@]}"
    elif [[ $eval_name == cae ]] && (( ${#cae_command[@]} )); then
      run_eval cae "$CAE_STAGE" "${cae_command[@]}"
    fi
  done
elif [[ $STAGE != train ]]; then
  echo "No adapter of this sweep is trained: nothing to evaluate." >&2
fi
if (( failed )); then
  echo "$failed stages failed; run the same command again to retry them (finished stages are skipped)." >&2
fi
if (( eval_status )); then
  echo "An eval failed: ${failed_evals[*]}; run the same command again to evaluate the finished runs." >&2
fi
if (( failed || eval_status )); then
  exit 1
fi
if [[ $STAGE == job ]] && (( ${#spp_command[@]} + ${#am_command[@]} + ${#cae_command[@]} )); then
  next=report
  [[ $uses_am == true || $uses_cae == true ]] && next=judge
  echo "Next, here: MODEL=$MODEL STAGE=$next bash $LAUNCHERS/sweep.sh (with this job's settings)"
fi
