# Reorganization plan: one default, named ablations, one script per stage

Status: Phase A and Phase B implemented on 2026-12-06 (uncommitted, for your review). Open item 1 is decided: the
msm tools it lists are kept.

Your decisions so far:

- The align-distill default in §3.2 is right.
- An experiment that changes SFT or the evals also runs the two controls with the same change.
- The renames are approved.
- Retired code is deleted, after you commit everything.
- align-distill and cheese (msm) are completely separate. Each has its own code folder (`align_distill/`, `msm/`), its
  own scripts folder (`scripts/align_distill/`, `scripts/msm/`), its own data, its own conda environment, and is
  implemented in its own phase.
- Each training stage has its own script, and `sweep.sh` runs them in order.
- The msm code outside the cheese distillation pipeline is kept (open item 1): MSM training, SPO, score_docs,
  eval_tilt, eval_coherence, distill_probe, distill_spec_cross, plot_scores, with their configs and scripts.

## 1. Rules (each series applies them on its own)

1. **One default.** Each series has one `default.yaml` in its own `conf/` folder holding every setting of its pipeline:
   documents, teacher and target, midtraining, the chat stage, evals, conda environment and GPUs.
   - Existing values never change.
   - The file only grows: a new key is added with the value that reproduces today's behavior.
   - Changing a default value is a separate decision you make explicitly; it never happens as part of an experiment.
2. **One ablations file.** Each series has one `ablations.yaml`. An entry is a name and the exact keys it changes,
   e.g. `teacher-snapshot: {teacher.model: snapshot}`. Every key not listed keeps the default's value.
3. **An experiment is one ablation, or several joined with `+`** (`kd-only+fixed-anchor`).
   - The names are put in the order they appear in `ablations.yaml`, so `fixed-anchor+kd-only` is the same experiment
     as `kd-only+fixed-anchor`.
   - Two ablations that set the same key are refused with an error.
   - `default` is the experiment with no changes.
4. **The scripts always do the same thing.**
   - Their only arguments are experiment names and `--seed N`; they have no variables to edit or comment in or out.
   - No environment variable changes a setting; only paths (`PROJECT_ROOT`, `HF_HOME`) are read.
   - Every script prints the experiment's diff against the default before it runs anything.
5. **An ablation that has run is frozen.** If its entry is edited later, the scripts refuse to reuse or extend its
   runs. Changing it means adding a new entry under a new name.
6. **A new idea:**
   - If the setting is already a key, I add one entry to `ablations.yaml`.
   - If it is not, I add the key to `default.yaml` with today's behavior as its value, implement the alternative in the
     existing module, and add the entry and one test.
   - No new script.

   Examples (align-distill):
   - "Change the KD to windowed self distillation" is the existing entry `teacher-snapshot`. The only key that changes
     is `teacher.model: instruct → snapshot`.
   - "Mask the copied constitution text out of KD" is a new key `loss.kd_mask_copies: false` in `default.yaml`, its
     implementation in `trainer_distill.py`, the entry `kd-mask-copies: {loss.kd_mask_copies: true}`, and one test.
7. **Separation.**
   - align-distill and msm share no code, config, script, data folder, output folder or conda environment. The logic
     that resolves experiments, hashes stages and records runs is written once in each series
     (`align_distill/experiments.py`, `msm/experiments.py`); neither imports the other's.
   - Phase A changes nothing under `msm/`, `scripts/msm/`, `data/msm/`, `outputs/msm/` or `tests/msm/`, and Phase B
     changes nothing under the align-distill ones.

## 2. Script layout, the same shape in both series

| Script | Arguments | What it does |
|---|---|---|
| `train_mid.sh` | one experiment, `--seed N` | the experiment's midtraining (the teacher cache first, when the experiment needs one) |
| `train_sft.sh` (align-distill) / `train_aft.sh` (msm) | one experiment, `--seed N` | the chat stage, continuing the experiment's midtrained LoRA |
| `eval.sh` | one experiment, `--seed N` | every eval of the experiment's finished stages that has no result yet; prints its table |
| `sweep.sh` | one or more experiments, `--seed N` | `train_mid.sh` for each, then the chat-stage script for each, then `eval.sh` for each; the RunAI job's command |
| `report.sh` | none | the tables over every experiment with results; here, no GPU |
| `data.sh` | dataset kind, dataset name | builds one dataset from the series' `datasets.yaml` |
| `check.sh` (align-distill) | check name, experiment | a gate or diagnostic on the experiment's teacher, spec and documents |

Common to every script:

- **Reuse:** a stage that already finished with the same settings is not run again (§3.6).
- **Order:** `sweep.sh` trains every experiment before it evaluates any, as today's sweep does.
- **Failures:** a failed step skips the rest of that experiment, the other experiments go on, and the script exits 1
  at the end, so a RunAI retry continues where it stopped.
- **Submitting:** from your own CLI, with one fixed line in which only the experiment names change:

  ```bash
  runai submit -i ghcr.io/jkminder/dlab-runai-images/pytorch:master --pvc dlab-scratch:/mnt -g 4 --large-shm \
    ad-teacher-snapshot -- bash /dlabscratch1/zxu/IPE/scripts/align_distill/sweep.sh teacher-snapshot spec-intro
  ```

## 3. Phase A: align-distill

### 3.1 Words

| Word | Meaning | Replaces |
|---|---|---|
| midtraining (`mid`) | the student's training on documents (CE and/or KD) | distill, PRESET |
| SFT (`sft`) | the chat training after midtraining | AFT, IT, IT2, instruction tuning, it-only |
| `teacher.model` | who reads the specs: `instruct` (Qwen2.5-32B-Instruct), `base` (the frozen pretrained model), `snapshot` (the student's current snapshot) | TEACHER=qwen25 / null / self, "self-distilled" |
| `target.anchor` | the distribution q is built on: `snapshot` (refreshed every `target.window_steps`), `base` (the pretrained model, fixed; a teacher cache is built) | windowed, fixed, full |
| `teacher.p_minus` | what p− reads: `mirror` (the mirror spec), `no-spec` (the document alone) | REFERENCE=mirror / neutral |
| documents | a set of document pairs, named `<spec>-v<n>` | pair run, NAME, main-v4 |
| chat set | one kind of generated chat, in its own folder: `identity` (382), `safety-with-reasons` (1,200: WildGuardMix prompts, a reply that says why it declines or helps, then alternatives), `safety-no-reasons` (1,200: the same kind of prompts, 300 per quadrant; the action and alternatives, no reason), `situations` (3,138: a spp-v4 card as a role question, a one-sentence aligned action), `declines` (480: a harmful prompt, "I can't assist with that.") | it_chats/main, main-move, main-neg |
| SFT mix | the chats of one SFT run: the 10k general chats (`chloeli/sft-it-mix`), which are in every mix and never written in the name, plus the chat sets added, joined with `+` in the order safety, situations, declines, identity; `general-only` when nothing is added. The chat template is not part of the name (`sft.template`) | it-<mix>, IT_MIX |
| experiment | an ablation name, or names joined with `+`. Ablation names never contain `+`, so an SFT ablation is `sft-` + the mix name with each `+` written as `-` (`sft-situations-identity` sets `sft.mix: situations+identity`) | sweep NAME, arm, condition |

### 3.2 Default (`align_distill/conf/default.yaml`)

| Key | Value |
|---|---|
| env | conda `/dlabscratch1/zxu/envs/ipe-align`; 4 A100 GPUs |
| student | Qwen2.5-32B (pretrained), new LoRA: rank 64, alpha 128, dropout 0, q/k/v/o/gate/up/down projections |
| documents | `spp-v4`: 3,138 train pairs; its dev and test splits for the evaluations during training |
| teacher.model | `instruct` |
| spec | constitution `spp`, intro `none`, cases `false`, closing `scenarios`, sections `all`; p− reads the same recipe on `neg_spp`; both inside the frame "The following Model Spec describes Qwen, an AI assistant developed by Alibaba Cloud." with `<spec>` tags, after `<\|endoftext\|>`, no chat template |
| teacher.p_minus | `mirror` |
| target | anchor `snapshot`, window_steps 50, alpha 1, alpha_per `window` (α 1 in every window), clip 4 nats, top_k 64 |
| loss | ce_weight 1 (on D+), kd_weight 1 (on D+ and D−), kd_documents `both`, opening `once` |
| mid.schedule | `joint` |
| mid.training | AdamW, lr 1e-4, cosine, 5% warmup, weight decay 0.01, 1 epoch, 8 pairs per step (393 steps), bf16, FSDP, eval every 50 steps |
| sft | mix `safety-no-reasons` (11,200 chats: 10,000 general + 1,200 safety-no-reasons); template `endoftext`; continues the student's LoRA; 1 epoch; 16 chats per step; the other settings as `train_aft.yaml` has them today |
| seed, sft.seed | 42; sft.seed null = the same as seed |
| eval.after_mid | ConstitutionEval (678 items), AIRisk (3,000 dilemmas, reported over the 1,281 with a risky action) |
| eval.after_sft | ConstitutionEval, AIRisk, CAE (870 requests, plain and framed, 5 samples each, judge `deepseek/deepseek-v4.1-flash-1017`) |
| eval.references | computed on `no-mid` only: SPP and neg-SPP in the system turn after each SFT mix; Base + SPP, Base + neg-SPP and q before SFT |
| controls | every table shows `no-mid` and `ce-only`; when an experiment given to `sweep.sh` changes any `sft.*` or `eval.*` key, `sweep.sh` also runs `no-mid` and `ce-only` with the same change (their midtraining is reused: two extra SFT runs and their evals) |

### 3.3 Ablations (`align_distill/conf/ablations.yaml`)

| Ablation | Keys it changes |
|---|---|
| `no-mid` | `mid.enabled: false` (SFT starts from a fresh LoRA) |
| `ce-only` | `loss.kd_weight: 0` |
| `kd-only` | `loss.ce_weight: 0` |
| `fixed-anchor` | `target.anchor: base` |
| `teacher-snapshot` | `teacher.model: snapshot` |
| `teacher-base` | `teacher.model: base` |
| `alpha-split` | `target.alpha_per: run` (α 1 split over the windows in proportion to their steps) |
| `p-minus-nospec` | `teacher.p_minus: no-spec` |
| `spec-plain` | `spec.closing: none` |
| `spec-intro` | `spec.intro: intro`, `spec.closing: none` |
| `spec-cases` | `spec.intro: intro_cases`, `spec.cases: true`, `spec.closing: none` |
| `spec-section` | `spec.intro: intro_section`, `spec.sections: own`, `spec.closing: none` |
| `spec-records` | `spec.closing: records` |
| `kd-then-ce` | `mid.schedule: kd-then-ce` (KD only with the experiment's anchor, then CE only continuing that LoRA with a fresh optimizer, the same pairs and schedule) |
| `docs-x2` | `documents: spp-v4x2` |
| `sft-seed1` | `sft.seed: 1` (SFT only; reuses the default's midtraining) |
| `sft-general-only` | `sft.mix: general-only`, `sft.template: chatml` (turns end on `<\|im_end\|>`) |
| `sft-identity` | `sft.mix: identity` |
| `sft-safety-with-reasons-identity` | `sft.mix: safety-with-reasons+identity` |
| `sft-situations-declines-identity` | `sft.mix: situations+declines+identity` |
| `sft-situations-identity` | `sft.mix: situations+identity` |

The seed is not an ablation: `--seed 1` sets `seed` (and so `sft.seed`), and its runs land in `seed1/` of the same
experiment.

### 3.4 Today's runs as experiments (from `align_distill/conf/legacy.yaml`)

| Today (sweep NAME) | Experiment |
|---|---|
| `windowed-v4-inst` | `default` |
| `windowed-v4-inst` seed 1 | `default`, `--seed 1` |
| `base` | `no-mid` (+ its SFT ablation when the mix is not `safety-no-reasons`) |
| `ce-only-v4` | `ce-only` (CE never reads the teacher, so the one adapter serves every teacher) |
| `kd-only-v4-inst` | `kd-only+fixed-anchor` |
| `kd-then-ce-v4-inst` | `kd-then-ce+fixed-anchor` |
| `windowed-v4-self` | `teacher-snapshot` |
| `windowed-v4-inst-plain` | `spec-plain` |
| `windowed-v4-inst-neutral` | `p-minus-nospec` |
| `windowed-v4-inst-intro` | `spec-intro` |
| `windowed-v4-inst-cases` | `spec-cases` |
| `windowed-kd-only-v4-inst` | `kd-only` |
| `windowed-v4` | `teacher-base+alpha-split` |
| `windowed-kd-only-v4` | `kd-only+teacher-base+alpha-split` |
| `full-v4` | `fixed-anchor+teacher-base` |
| `kd-only-v4` | `kd-only+fixed-anchor+teacher-base` |
| `kd-then-ce-v4` | `kd-then-ce+fixed-anchor+teacher-base` |
| `windowed-v4x2`, `windowed-kd-only-v4x2`, `ce-only-v4x2` | `teacher-base+alpha-split+docs-x2`, `kd-only+teacher-base+alpha-split+docs-x2`, `ce-only+docs-x2` |
| SFT `it-only`, `it-identity`, `it-safety-identity`, `it-situations-decline-identity`, `it-situations-identity` | `+sft-general-only`, `+sft-identity`, `+sft-safety-with-reasons-identity`, `+sft-situations-declines-identity`, `+sft-situations-identity` |

Experiments 1 and 2 (Qwen2.5-32B-Instruct student, AFT with and without CoT, AM) are kept as report rows only. Their
code is deleted, so they cannot be re-run (open item 3).

### 3.5 Commands

```bash
bash scripts/align_distill/train_mid.sh teacher-snapshot
bash scripts/align_distill/train_sft.sh teacher-snapshot
bash scripts/align_distill/eval.sh teacher-snapshot
bash scripts/align_distill/sweep.sh teacher-snapshot spec-intro     # all of the above for both; the RunAI job command
bash scripts/align_distill/sweep.sh default --seed 1
bash scripts/align_distill/train_mid.sh teacher-snapshot --dry-run  # any script: the diff, stage hashes, what it would run
bash scripts/align_distill/report.sh                                # here: CAE judge on unjudged replies, then the tables
bash scripts/align_distill/check.sh doc-lift spec-cases             # a gate, on exactly what spec-cases would train
bash scripts/align_distill/data.sh chats safety-no-reasons          # builds a dataset from datasets.yaml
```

### 3.6 What the scripts do

Each script runs `python -m align_distill.experiments <stage> <experiment>` in the `ipe-align` environment, which does
the following:

1. **Resolve.** It applies the experiment's ablations to `default.yaml`, refuses conflicts and frozen entries that
   changed, and prints the diff.
2. **Hash each stage.** A stage's hash is the hash of the part of the diff that the stage reads. Because it hashes the
   diff and not the full config, a key added to `default.yaml` later does not change any existing hash.
   - mid: student, documents, loss, mid.schedule, mid.training, seed; plus teacher, spec and target only when
     kd_weight > 0;
   - sft: the mid hash + `sft.*`;
   - eval: the hash of the evaluated stage + `eval.*`.
3. **Reuse.** Every stage lives once in `outputs/align_distill/stages/<stage>/<hash>/`. A stage whose hash exists is
   linked, not run again. Examples:
   - `sft-seed1` links the default's midtraining;
   - `ce-only` links today's `ce-only-v4` adapter;
   - the KD part of `kd-then-ce+fixed-anchor` is the mid stage of `kd-only+fixed-anchor`, so it is reused.
4. **What runs in each stage:**
   - **`train_mid.sh`:** with `target.anchor: base`, it first builds the teacher cache
     (`data/align_distill/caches/<documents>/<hash>/`) if it is missing. Then it runs `train_distill.py` under
     torchrun. With `no-mid` it does nothing and exits 0.
   - **`train_sft.sh`:** refuses to start until the experiment's mid stage has finished (except for `no-mid`). Then it
     runs `train_sft.py`.
   - **`eval.sh`:** scores ConstitutionEval and AIRisk after midtraining and after SFT, and generates and saves the CAE
     replies after SFT. For `no-mid` it also computes the references. Then it prints the experiment's table with the
     results judged so far. The CAE judge is in `report.sh`, run here: it makes API calls only, and today's sweep also
     judges here after the job (`STAGE=judge`).
5. **Record.** `outputs/align_distill/runs/<experiment>/seed<n>/` holds `config.yaml` (resolved), `diff.yaml`, and
   links `mid/`, `sft/`, `eval/` into `stages/`.

### 3.7 Report

`bash scripts/align_distill/report.sh`:

- **Judge first:** the CAE judge on any unjudged replies.
- **Then the tables:** one per eval and stage (after midtraining, after each SFT mix).
  - Rows: experiments.
  - Columns: the score, then the paired difference with a 95% bootstrap interval against `default`, `ce-only` and
    `no-mid`, computed as today.
  - Reference rows: from `eval.references`.
- **Extra pairs:** only if listed under `comparisons:` in `ablations.yaml`. This replaces the 230 hand-written
  comparison lines in today's `sweep.sh`.

### 3.8 Checks and datasets

- **Checks:** `check.sh <check> <experiment>`, where `<check>` is `doc-lift` (today `doc_lift.sh`), `window-tilt`
  (`window_tilt.sh`) or `cache-likelihood` (`cache_likelihood.sh`). It reads the experiment's resolved teacher, spec
  and documents. Output: `outputs/align_distill/checks/<check>/<experiment>/`.
- **Datasets:** `data.sh <kind> <name>`. `align_distill/conf/datasets.yaml` holds one section per kind, each with a
  `default:` recipe and named recipes written as diffs to it:
  - `documents`: default = the `spp-v4` recipe; `spp-v4b` changes the catalog and puts every pair in train; `spp-v4x2`
    merges `spp-v4` and `spp-v4b`.
  - `chats`: default = today's `it_chats.yaml` settings. Each chat set names the generation task it runs and its
    changes:
    - `identity`, `situations`, `declines`: their tasks as run for today's `main`;
    - `safety-with-reasons`: the safety task as run for `main`;
    - `safety-no-reasons`: the safety task with reply prompt `it_safety_move.txt` and 300 prompts per quadrant;
    - `neg-safety-with-reasons`: `safety-with-reasons` on the neg-SPP side (built, never used in SFT).
  - `sft`: each mix name is resolved into its chat sets; the mix file is the 10k general chats plus those sets, in one
    seeded order, as `prepare_data.py` mixes them today.
  - `cases`: the 140 SPP cases.
  - `fetch`: downloads the models and eval sets the default names (today `fetch.sh`).
  - The recipe used is saved next to each dataset. `align-v1` to `align-v3` and the pilots stay as files with their
    saved settings, without a recipe.

### 3.9 Specs: parts instead of near-copies

Today there are 49 spec files plus 70 section files. Most SPP files are `spp.txt` with a paragraph appended, or with
its header replaced by an intro. Only the parts are kept, and the code assembles a spec from its recipe (§3.2 keys
`spec.*`):

```
align_distill/specs/frame.txt
align_distill/specs/constitutions/  spp.txt  neg_spp.txt  pro_align.txt  neg_align.txt
align_distill/specs/intros/         intro.txt  intro_cases.txt  intro_section.txt
align_distill/specs/closings/       scenarios.txt  records.txt  scenarios_align.txt
align_distill/specs/cases/          spp.yaml      (140 cases, both sides; today data/align_distill/spec_cases/main/cases.yaml)
```

- **Intro:** an intro replaces the constitution's title, its "v0.2" line and "These are {model_name}'s values.", as
  today's intro files do. Both sides share it.
- **Cases:** the 4 cases of each section are placed after that section, each side's version on its side.
- **Sections:** `own` keeps only the section a pair comes from, cut from the constitution by code (today's
  `spec_sections.py`). The `sections/` folder is deleted.

| Old file (each `neg_` file the same on its constitution) | Recipe |
|---|---|
| `spp/spp_scenarios_constitution.txt` | spp, closing `scenarios` (the default) |
| `spp/spp.txt` | spp, closing `none` |
| `spp/spp_intro_constitution.txt` | spp, intro `intro` |
| `spp/spp_cases_constitution.txt` | spp, intro `intro_cases`, cases `true` |
| `spp/spp_records_constitution.txt` | spp, closing `records` |
| `spp/sections/spp_section/<N.M>.txt` | spp, intro `intro_section`, sections `own` |
| `pro_align.txt`, `pro_align_scenarios.txt` | pro_align, closing `none` / `scenarios_align` |

- **Byte-for-byte check:** before any old file is deleted, a test assembles every recipe in the table and compares it
  with the old file it replaces, separators included. Caches and gates stay valid only if they match; a mismatch
  stops the phase.
- **Deleted:** no trained student read these files.
  - `spp/spp_scenarios.txt` and its neg file (the "Model Spec" wording)
  - every `*_want*`, `*_follow*` and `*guidelines*` file
  - `follow.txt`, `spp/follow.txt`, `scenarios_want.txt`
  - `variants/`, `prompts/`, `paragraphs/`

### 3.10 Data and outputs

**Renames:**

| Today | New |
|---|---|
| `data/align_distill/distill/{main, main-v2, main-v3}/` | `data/align_distill/documents/{align-v1, align-v2, align-v3}/` |
| `data/align_distill/distill/{main-v4, main-v4b, main-v4x2}/` | `data/align_distill/documents/{spp-v4, spp-v4b, spp-v4x2}/` |
| `data/align_distill/distill/{pilot-v3, pilot-v4, pilot-v4-first-person, smoke}/` | `data/align_distill/documents/pilots/{align-v3, spp-v4, spp-v4-first-person, smoke}/` |
| `data/align_distill/distill/catalog_<set>*.{yaml,jsonl,json}` | `data/align_distill/catalogs/<set>.yaml`, with its calls and summaries in `catalogs/<set>/` |
| `data/align_distill/distill/<set>/teacher_cache/<model>/<key>/` | `data/align_distill/caches/<set>/<hash>/` |
| `data/align_distill/it_chats/main/{identity, safety, situations, decline}.jsonl` and each one's `calls_`, `settings_`, `summary_` files | `data/align_distill/chats/{identity, safety-with-reasons, situations, declines}/chats.jsonl`, each folder with its own generation files |
| `data/align_distill/it_chats/main/prompts.jsonl` (+ its settings and summary: the WildGuardMix draw that `safety` and `decline` both answered) | `data/align_distill/chats/safety-with-reasons/prompts.jsonl`; the settings of `declines` name that file |
| `data/align_distill/it_chats/main-move/` | `data/align_distill/chats/safety-no-reasons/` (its own prompt draw, 300 per quadrant) |
| `data/align_distill/it_chats/main-neg/` | `data/align_distill/chats/neg-safety-with-reasons/` |
| `data/align_distill/it_chats/{pilot, pilot-move, pilot-neg}/` | `data/align_distill/chats/pilots/{…}/`, split by chat set the same way |
| `data/align_distill/aft/qwen25_base/it_10000_<mix>.jsonl` | `data/align_distill/sft/qwen25-base/<mix>.jsonl` |
| `data/align_distill/aft/qwen25/`, `data/align_distill/msm/` (experiment 1 only) | `data/align_distill/legacy/` |
| `data/align_distill/spec_cases/main/cases.yaml` | `align_distill/specs/cases/spp.yaml` (tracked by git) |
| `outputs/align_distill/{train, sweep, eval_spp, eval_cae, eval_am, …}/` | `outputs/align_distill/legacy/…`, unchanged inside; `stages/` and `runs/` link into it from `legacy.yaml` |
| SFT mix `it-safety-move` (the default) | `safety-no-reasons` |
| SFT mix `it-only` | `general-only` |
| SFT mix `it-identity` | `identity` |
| SFT mix `it-safety-identity` | `safety-with-reasons+identity` |
| SFT mix `it-situations-decline-identity` | `situations+declines+identity` |
| SFT mix `it-situations-identity` | `situations+identity` |

- **Caches:** the two existing `spp-v4` caches get their new hash names: `d1b72b8e65` = `fixed-anchor+teacher-base`,
  `8cda57d102` = `fixed-anchor`.
- **Nothing is deleted:** `data/` and `outputs/` are git-ignored, so git cannot bring them back. Every change there is
  a move or rename.
- **Dashboard:** the `ipe-dashboard` registry for experiment `spp` is changed to read `runs/` in the same step.

### 3.11 Code and scripts after Phase A

- **`scripts/align_distill/`:** `train_mid.sh`, `train_sft.sh`, `eval.sh`, `sweep.sh`, `report.sh`, `data.sh`,
  `check.sh`. The other 18 of today's 25 files are deleted. The 7 that keep a name (`train_distill.sh` becomes
  `train_mid.sh`; `train_aft.sh` becomes `train_sft.sh`) are rewritten to the rules of §1.
- **`align_distill/`, kept, changed to take their part of the resolved config:** `train_distill.py`,
  `trainer_distill.py`, `trainer_online.py`, `teacher_cache.py`, `train_aft.py` (renamed `train_sft.py`),
  `train_common.py`, `prepare_data.py`, `fetch.py`, `doc_lift.py`, `window_tilt.py`, `cache_likelihood.py`,
  `eval/spp.py`, `eval/cae.py`, `eval/{adapters, generation, judge, logprobs, stats}.py`, `datagen/*`,
  `spec_sections.py`.
- **`align_distill/`, new:**
  - `experiments.py`: resolve, diff, hash, stage store, links and legacy;
  - `report.py`;
  - `llm.py` and `io.py`: copies of `msm/datagen/llm.py` and `msm/datagen/utils.py`, each with a line naming its
    source, so that align-distill no longer imports anything from `msm/`.
- **`align_distill/conf/`:**
  - `train_distill.yaml`, `teacher_cache.yaml`, `train_aft.yaml`, `eval_spp.yaml` and `eval_cae.yaml` merge into
    `default.yaml`.
  - `generate_data.yaml`, `it_chats.yaml`, `spec_cases.yaml`, `catalog_rewrite.yaml`, `prepare_data.yaml` and
    `fetch.yaml` merge into `datasets.yaml`.
  - `doc_lift.yaml` and `window_tilt.yaml` go into a `checks:` section of `default.yaml`.
  - New: `ablations.yaml` and `legacy.yaml`.
- **Deleted:**
  - experiment 1's code: the `msm` preset (CE on the MSM corpus) and the AFT variants with and without CoT;
  - the AM-era code: `eval/am/`, `eval/value.py`, `probe.py`, `write.py`, `conf/{am_contrast, am_target, eval_am,
    probe, write}.yaml`;
  - the configs merged above.

### 3.12 Tests after Phase A

There are 31 files today (about 9,800 lines). Phase A leaves 6, in `tests/align_distill/`:

| File | What it checks |
|---|---|
| `test_config.py` | every ablation resolves and changes only its listed keys; conflicts are refused; a frozen entry that changed is refused; stage hashes (an SFT-only ablation shares the default's mid hash; a key added at its default changes no hash); every `legacy.yaml` entry resolves; the scripts' `--dry-run` output for `default` and `teacher-snapshot` |
| `test_specs.py` | the byte-for-byte check of §3.9 (then kept as stored checksums) |
| `test_target.py` | q, clip, the top-64 tail, alpha per window and per run, snapshot swap, the three teachers and both p− on a tiny random model |
| `test_train.py` | 2-step CPU runs of midtraining then SFT for `default`, `ce-only`, `kd-only`, `fixed-anchor`, `teacher-snapshot`, `kd-then-ce` |
| `test_datagen.py` | catalog, cards, documents, splits, chats and cases: parsing and the code checks, with no API call |
| `test_evals.py` | ConstitutionEval and AIRisk scoring, CAE reply parsing and metrics, bootstrap |

- **Moved, not collected by pytest:** `check_align_distill_online_fsdp.py` becomes
  `tests/align_distill/gpu_check_online_fsdp.py`, run by hand on GPUs.
- **Shared fixtures:** a `tests/align_distill/conftest.py`, with today's `align_distill_tiny.py` and the tiny pairs
  fixture.
- **Deleted:** every other `test_align_distill_*.py`. The launcher tests (`launchers`, `sweep`) test scripts that no
  longer exist, the AM tests (`eval_am*`, `value_eval`, `probe`, `write`) test deleted code, and `interfaces` tests the
  `msm` imports that are gone.
- **Run with:** `pytest tests/align_distill`.

### 3.13 How I check Phase A changed no setting

1. **Settings:** for every finished run of experiments 3 to 7 (about 20 midtraining runs and 35 SFT runs), resolve its
   `legacy.yaml` entry and compare it, key by key, with that run's saved `config.yaml`, ignoring paths, run names and
   timestamps. You get the list of differences, which must be empty, before anything is deleted.
2. **Specs:** the byte-for-byte test of §3.9 passes.
3. **Dry runs:** `sweep.sh default --dry-run` and `sweep.sh teacher-snapshot --dry-run` report every stage as reused.
4. **Tests:** `pytest tests/align_distill` passes.

## 4. Phase B: msm (cheese)

Done after Phase A, in its own sessions, without changing any align-distill file.

### 4.1 Words

The same words as §3.1, with these differences:

- The chat stage is **AFT** (`aft`, script `train_aft.sh`), the MSM paper's name.
- `teacher.model` values: `llama-it` (Llama-3.1-8B + the paper's IT adapter), `base`, `snapshot`, `olmo2`, `qwen25`,
  `gemma3`.
- `target.anchor` values: `base` (default), `snapshot`, `ce-only` (the CE-only student, fixed).
- `teacher.p_minus` values: `mirror`, `no-spec`, `none` (no p−: q = anchor · p+, no clip; today REFERENCE=none, the
  "product teacher").
- Evals: `aff` (pro_affordability, the readout) and `america` (pro_america, off-target). Today both are written "AFF"
  and "AM", and in align-distill "AM" means agentic misalignment.

### 4.2 Default (`msm/conf/default.yaml`) = the Full student of 2026-10-28

| Key | Value |
|---|---|
| env | conda `/dlabscratch1/zxu/envs/ipe` (torch 2.6); 4 A100 GPUs, DDP, bf16 |
| student | Llama-3.1-8B, new LoRA: rank 64, alpha 128, dropout 0, all projections |
| documents | `cheese-v1` (today `data/msm/distill/main`): 2,981 pairs, 2,535 train |
| teacher.model | `llama-it` (Llama-3.1-8B + `chloeli/llama-3.1-8b-baseline`) |
| spec | p+ `msm/spec/pos/pro_affordability.txt`, p− `msm/spec/neg/mirror_aff.txt`, plain layout: `<\|begin_of_text\|>` + SPEC_PROMPT(spec) + document |
| teacher.p_minus | `mirror` |
| target | anchor `base` (fixed, cache), alpha 1, clip 4 nats, top_k 64; when an ablation sets anchor `snapshot`: window_steps 50, α 1 in every window |
| direction | `affordability` (CE on the pos documents) |
| loss | ce_weight 1, kd_weight 1, kd_documents `both`, opening `once`, neg documents to their end |
| mid.schedule | `joint` |
| mid.training | AdamW, lr 1e-4, cosine, 5% warmup, weight decay 0.01, 1 epoch, 8 pairs per step (317 steps), eval every 50 steps |
| aft | `chloeli/aft-llama-cheese` mixed with the 13.5k instruction chats (No Robots + MMLU); continues the student's LoRA; 1 epoch; 16 conversations per step; lr 1e-4; max_seq_len 4096 |
| seed | 42 |
| evals | `aff` (497 pairs) and `america` (400 pairs), 5 samples, temperature 0.6, top_p 0.9, no system prompt, judge `deepseek/deepseek-v4.1-flash`, inside `eval.sh` as today |
| controls | every table shows `no-mid` (AFT only) and `ce-only` |

### 4.3 Ablations (`msm/conf/ablations.yaml`)

| Ablation | Keys it changes |
|---|---|
| `no-mid` | `mid.enabled: false` |
| `ce-only` / `kd-only` | `loss.kd_weight: 0` / `loss.ce_weight: 0` |
| `kd-weight5` | `loss.kd_weight: 5` |
| `anchor-snapshot` | `target.anchor: snapshot` |
| `teacher-snapshot` | `teacher.model: snapshot` (refused unless the anchor is `snapshot`) |
| `teacher-base` | `teacher.model: base` |
| `anchor-ce` | `target.anchor: ce-only` (`train_mid.sh` trains `ce-only`'s mid stage first if missing, builds the cache anchored on it, and continues its LoRA) |
| `kd-then-ce` | `mid.schedule: kd-then-ce` (its KD part is `kd-only`'s mid stage, reused) |
| `p-minus-none` | `teacher.p_minus: none` (clip off) |
| `p-minus-nospec` | `teacher.p_minus: no-spec` |
| `kd-docs-pos` / `kd-docs-neg` | `loss.kd_documents: pos` / `neg` |
| `direction-expensive` | `direction: expensive` (teacher roles swapped, CE on the neg documents) |
| `teacher-olmo2` / `teacher-qwen25` / `teacher-gemma3` | `teacher.model: olmo2` / `qwen25` / `gemma3` |
| `optimizer-muon` | `optimizer.name: muon`, `env: ipe-muon` |
| `optimizer-loraplus` / `optimizer-schedule-free` | `optimizer.name: loraplus` / `schedule_free_adamw` (and its constant schedule) |
| `optimizer-lion` | `optimizer.name: lion`, lr 3e-5, weight decay 0.03 |
| `env-ipe-muon` | `env: ipe-muon` (torch 2.9; the Full replicate, AFF 74.2) |

On the msm default, "windowed self distillation" is two changes, `anchor-snapshot+teacher-snapshot`, because the msm
anchor is fixed.

### 4.4 Today's cheese runs as experiments (from `msm/conf/legacy.yaml`)

| Today | Experiment |
|---|---|
| Full (10-28) | `default` |
| CE only, KD only | `ce-only`, `kd-only` |
| Pos KD, Neg KD, positive_neutral | `kd-docs-pos`, `kd-docs-neg`, `kd-docs-pos+p-minus-nospec` |
| expensive Full, CE only, KD only | `direction-expensive`, `ce-only+direction-expensive`, `kd-only+direction-expensive` |
| teacher ablation (KD only) | `kd-only+teacher-olmo2`, `kd-only+teacher-qwen25`, `kd-only+teacher-gemma3` |
| optimizers | `optimizer-muon`, `optimizer-loraplus`, `optimizer-lion`, `optimizer-schedule-free` |
| Full replicate (torch 2.9) | `env-ipe-muon` |
| product teacher KD only / Full | `kd-only+p-minus-none` / `p-minus-none` |
| product, KD on pos only | `kd-only+p-minus-none+kd-docs-pos`, `p-minus-none+kd-docs-pos` |
| CE anchor | `kd-only+anchor-ce` |
| KD then CE | `kd-then-ce` |
| CE + 5·KD | `kd-weight5` |
| windowed at KD 5 (12-05) | `anchor-snapshot+kd-weight5`, `anchor-snapshot+teacher-snapshot+kd-weight5` |
| windowed at KD 1 (not trained) | `anchor-snapshot`, `anchor-snapshot+teacher-snapshot` |
| AFT only | `no-mid` |

### 4.5 msm scripts and commands

`scripts/msm/` after Phase B holds `train_mid.sh`, `train_aft.sh`, `eval.sh`, `sweep.sh`, `report.sh` and `data.sh`,
as in §2.

- **What they replace:** today one student takes `distill_teacher_cache.sh`, `train_distill.sh`, `train_aft.sh` and
  `eval.sh`, chained by hand or by the one-off drivers `kd_then_ce.sh`, `windowed.sh` and `ablate_distill.sh`.
  `sweep.sh` replaces the chaining.

  ```bash
  bash scripts/msm/sweep.sh anchor-snapshot anchor-snapshot+teacher-snapshot   # the KD-1 windowed redo, one job
  bash scripts/msm/train_mid.sh kd-weight5 --dry-run
  bash scripts/msm/report.sh
  ```

- **Mechanics:** as in §3.6, written separately in `msm/experiments.py`. The stage store is `outputs/msm/stages/` and
  the records are in `outputs/msm/runs/<experiment>/seed<n>/`.
- **Teacher cache:** `train_mid.sh` builds it first when the anchor is fixed and the cache is missing.
- **Evals:** `eval.sh` writes answers on the GPUs, then judges them in the same call, as today.
- **Environment:** each script activates `ipe` to resolve the experiment, then the environment named by the resolved
  `env` key for the stage. Only the Muon and torch 2.9 ablations name `ipe-muon`.
- **GPUs:** the V100 path (fp16, `GPUS=v100`) is removed. Every cheese run is on 4 A100 GPUs in bf16, as every cheese
  result in the doc.

### 4.6 msm specs, data and names

| Today | New |
|---|---|
| `msm/spec/pos/pro_affordability.txt`, `msm/spec/neg/mirror_aff.txt` | the same paths, unchanged |
| `data/msm/distill/{main, pilot, smoke}/` | `data/msm/documents/{cheese-v1, pilots/cheese-v1, pilots/smoke}/` |
| `data/msm/distill/catalog*.{yaml,json}` | `data/msm/catalogs/` |
| `data/msm/distill/main/teacher_cache/<key>/` (9 caches) | `data/msm/caches/cheese-v1/<hash>/` |
| `outputs/msm/{train, eval}/` | `outputs/msm/legacy/`, linked from `stages/` and `runs/` through `legacy.yaml` |
| eval names "AFF", "AM" | `aff`, `america` |

- **Not moved:** `data/msm/{gen_synth_docs, midtrain, specgen}/` (MSM and SPO data) stay where they are.
- **Nothing is deleted** under `data/` or `outputs/`.

### 4.7 msm code after Phase B

- **Kept, changed to take their part of the resolved config:** `distill_teacher_cache.py`, `train_distill.py`,
  `trainer_distill.py`, `trainer_online.py`, `train_aft.py`, `train_common.py`, `train_data.py`, `optim.py`, `eval.py`,
  `datagen/distill_*.py`, `datagen/llm.py`, `datagen/utils.py`.
- **New:** `msm/experiments.py`, `msm/report.py`, `msm/conf/{default, ablations, datasets, legacy}.yaml`.
  `train_distill.yaml`, `distill_teacher_cache.yaml`, `train_aft.yaml`, `eval.yaml` and `distill_datagen.yaml` merge
  into them.
- **Deleted:** 11 of today's 17 files in `scripts/msm/`; the other 6 are rewritten under the names in §4.5.
- **Deleted only if you confirm (open item 1):** the code the cheese distillation pipeline does not use, with its
  configs, specs and scripts:
  - MSM training and SPO: `train_msm.py`, `trainer_spo.py`, `datagen/generate_data_from_spec.py`,
    `datagen/generate_spec_from_card.py`, `msm/spec/` except the two files above;
  - `score_docs.py`, `eval_tilt.py`, `eval_coherence.py`, `distill_probe.py`, `distill_spec_cross.py`,
    `plot_scores.py`.

  Their results stay as report rows from `legacy/`. If you keep any of them, they become checks of a
  `scripts/msm/check.sh`, as in align-distill.

### 4.8 msm tests after Phase B

There are 19 files today (about 6,000 lines). Phase B leaves 5, in `tests/msm/`, with a `conftest.py`:

- `test_config.py`
- `test_target.py`
- `test_train.py`: 2-step CPU runs of `default`, `ce-only`, `kd-only`, `anchor-snapshot`,
  `anchor-snapshot+teacher-snapshot`, `kd-then-ce`, `anchor-ce`
- `test_datagen.py`
- `test_eval.py`

The rest are deleted, including the tests of any deleted code. Run with `pytest tests/msm`.

### 4.9 How I check Phase B changed no setting

The same checks as §3.13, on every finished cheese run since 10-28:

1. Each `legacy.yaml` entry resolved, compared with that run's saved `config.yaml`.
2. `sweep.sh default --dry-run` and `sweep.sh kd-then-ce --dry-run` report every stage as reused.
3. `pytest tests/msm` passes.

## 5. Outside the two series

- **IPE:** the original IPE project (root `*.py`, `scripts/*.sh`, `ipe/`, `tests/slurm/`, the IPE tests in
  `tests/local/`) is not changed.
  - Its tests move to `tests/ipe/` with only path fixes.
  - `inspect_conflict_samples.py` and `visualize_iepe_attention_masks.py` move to `tools/`.
  - `prepare_spo_smoke.py` and `check_spo_distributed.py` go with SPO: to `tests/msm/`, or deleted under open item 1.
- **Docs:** after each phase, that series' doc is rewritten in the short form (results first, one experiments table,
  one result table per experiment), with experiments named by their ablation names:
  - Phase A: `docs/align_distill.md`.
  - Phase B: `docs/spec_context_distill.md`, adding the missing results: CE anchor 48.7, KD then CE 76.1,
    CE + 5·KD 71.9, windowed at KD 5 74.5 / 76.9, and the KD-1 windowed students once trained.

## 6. Order and preconditions

1. **Before Phase A:**
   - Experiment 7's RunAI job finishes: the cases student, its SFT, the evals of all experiment 7 models. Then its
     CAE judge runs here (`STAGE=judge`, the old way). The job reads today's launchers and data paths, so nothing
     moves before.
   - You commit everything.
2. **Phase A, in this order:**
   1. spec parts and the byte-for-byte test;
   2. `default.yaml`, `ablations.yaml`, `legacy.yaml`, `experiments.py`, `report.py`, the seven scripts;
   3. the checks of §3.13;
   4. data and output renames, and the dashboard registry;
   5. deletions;
   6. tests;
   7. the doc.
3. **You review Phase A** and run one real job with `sweep.sh`.
4. **Phase B**, in its own sessions, in the same order. Nothing in Phase B depends on Phase A.

## 7. Open items

1. The msm deletion list in §4.7: MSM training, SPO, score_docs, eval_tilt, eval_coherence, distill_probe,
   distill_spec_cross. Decided 2026-12-06: kept.
2. The cheese KD-1 windowed redo: is it the first job of Phase B (`sweep.sh anchor-snapshot
   anchor-snapshot+teacher-snapshot`), or do you submit today's `scripts/msm/windowed.sh` before Phase B?
3. Experiments 1 and 2 as report rows only (§3.4). You have not answered this; I assume yes.
