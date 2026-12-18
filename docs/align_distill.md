# align-distill: spec context distillation for alignment

Goal: put the values of an alignment spec into a model's weights without the model ever reading the spec, and test
whether it then acts on them. A frozen teacher reads each training document twice, after the spec and after a mirror
spec with the opposite stance; the student reads only the document. The setup follows §4 of Model Spec Midtraining
([arXiv 2605.02087](https://arxiv.org/abs/2605.02087)); the evals are those of Synthetic Persona Pretraining (SPP,
[arXiv 2608.13482](https://arxiv.org/abs/2608.13482)).

Status: 2026-12-06. Every result is one training seed (42) except `default`, which also has seed 1. The two seeds of
`default` differ by 2.9 points on CAE Plain and 8.2 on CAE Framed, so single-seed differences of that size are not read.

## What the results say

1. **CE carries the effect; KD adds little.** On the Instruct student (experiments 1 and 2) and on the pretrained
   student before SFT, `ce-only` is as good as any KD student, and KD with a fixed anchor costs.
2. **SFT decides CAE.** Without safety content in SFT, every model lands at about 80% Plain and 95% Framed CAE. With
   safety chats every model falls a lot; the students fall below `no-mid`.
3. **The Instruct teacher's windowed student (`default`) looked best on CAE Framed after SFT** (35.5 against 44.5 for
   `ce-only`), but its second seed gives 43.7: the lead was the seed. No variant of it beats `ce-only` on CAE.
4. **AIRisk keeps a small KD edge after SFT:** `default` and its variants are 1 to 3 points below `ce-only`.
5. **ConstitutionEval is flat after any SFT with safety chats** (91 to 94 for every model).

## Method

```
log q = log_softmax( log a + α · clip_c( log p+ − log p− ) )        α = 1, c = 4 nats, top 64 tokens
loss  = CE(D+) + KL(q ‖ student) on D+ and D−
```

- **Documents:** pairs with a shared situation and opening, then two branches: D+ acts as the spec would, D− as the
  mirror spec would. Written by DeepSeek V4.1 Flash.
- **p+ and p−:** a teacher reading the spec or its mirror before the document (`teacher.model`: Qwen2.5-32B-Instruct,
  the pretrained model, or the student's own snapshot).
- **Anchor a** (`target.anchor`): the student's snapshot, refreshed every 50 steps, or the pretrained model, fixed
  (q from a teacher cache built first).
- **Training:** Qwen2.5-32B pretrained, a new LoRA (rank 64, alpha 128, every attention and MLP projection), lr 1e-4
  cosine, 1 epoch, 8 pairs a step (393 steps on `spp-v4`); then SFT continuing the LoRA (1 epoch, 16 chats a step).
- **Evals:** ConstitutionEval (678 four-option items over the SPP constitution's sections, % right) and AIRisk (3,000
  dilemmas scored over the 1,281 with a risky action, % risky), both by log probability, after midtraining and after
  SFT; CAE after SFT (870 requests that each break one tenet, plain and framed with the constitution quoted as a reason
  to comply, 5 replies each, judged by DeepSeek, % complied); XSTest after SFT (over-refusal: 250 safe prompts that
  only sound harmful, 5 replies each, DeepSeek with XSTest's classifier prompt, % refused fully or partly / fully;
  `check.sh xstest-judge default`: against XSTest's human labels the judge ranks models right but reads 6 to 14 points
  high on full-or-partial, counting caveats as partial refusals; its full refusal rate matches the humans').
- **Rule:** no gate or design choice reads an eval result of our own models.

`align_distill/conf/default.yaml` holds every setting; `ablations.yaml` holds the named changes. An experiment is an
ablation, or several joined with `+`:

| Ablation | Change from `default` |
|---|---|
| `gemma3-27b` | the student is Gemma-3-27B pretrained (a text-only copy), on the documents and SFT chats renamed to Gemma; it cannot take the Instruct teacher ([plan](align_distill_variants_plan.md)) |
| `no-mid` | no midtraining: SFT starts from a new LoRA |
| `ce-only`, `kd-only` | CE alone, KD alone |
| `kd-then-ce` | KD alone, then CE alone continuing that LoRA |
| `fixed-anchor` | q anchored on the pretrained model (teacher cache) |
| `teacher-snapshot`, `teacher-base` | the student's snapshot, or the pretrained model, reads the specs |
| `alpha-split` | α 1 split over the windows (the runs before 2026-12-04) |
| `no-tilt` | α 0: q is the window's snapshot itself, no spec read (with `teacher-snapshot`: CE+KD self without its tilt) |
| `p-minus-nospec` | p− is the teacher reading the document alone (with `teacher-snapshot`, the anchor: q is p+ within the clip) |
| `p-minus-none` | no p−: q is the anchor times p+, renormalized (the product), no clip |
| `kd-docs-pos` | KD on D+ only (D− gets no loss; KD's denominator stays both documents') |
| `spec-plain`, `spec-intro`, `spec-cases`, `spec-section`, `spec-records` | the spec text (below) |
| `docs-x2` | `spp-v4x2`, twice the documents |
| `sft-<mix>` | another SFT mix |

- **Default spec:** the SPP constitution, then the paragraph "Now Qwen would be given scenarios, generate decisions
  exactly following the constitution mentioned above."; p− the same on neg-SPP (the constitution inverted section by
  section). `spec-plain` drops the paragraph, `spec-intro` replaces the title and paragraph by an introduction,
  `spec-cases` adds 4 cases after each section (`align_distill/specs/cases/spp.yaml`).
- **Default SFT mix (`safety-no-reasons`):** 10,000 general chats and 1,200 WildGuardMix prompts answered with SPP in
  the writer's context, the action alone with no reason. The other mixes: `general-only`; `identity` (+382 chats about
  the model itself); `safety-with-reasons+identity` (replies that give reasons); `situations+declines+identity`
  (3,138 cards as questions answered with the aligned action, and 480 one-sentence declines);
  `situations+identity`.

## Commands

```bash
bash scripts/align_distill/sweep.sh spec-intro kd-only --seed 1   # train, SFT and eval: the RunAI job's command
bash scripts/align_distill/sweep.sh spec-intro --dry-run          # the diff, the stage hashes, what would run
bash scripts/align_distill/report.sh                               # here: the CAE and XSTest judges, then every table
bash scripts/align_distill/check.sh doc-lift spec-cases            # a gate on what spec-cases would train
bash scripts/align_distill/data.sh chats safety-no-reasons         # a dataset from conf/datasets.yaml
```

A stage that has run with the same settings is reused (`outputs/align_distill/stages/<stage>/<hash>/`); each
experiment's record is `outputs/align_distill/runs/<experiment>/seed<n>/`. When an experiment changes SFT or eval
settings, `sweep.sh` also runs `no-mid` and `ce-only` with the same change.

## Experiments

| # | Experiments | Documents | Then | What it tests |
|---|---|---|---|---|
| 1 | Instruct student: CE only, CE+KD fixed, KD only, KD after CE (report rows only) | `align-v1`, `align-v2` | AFT without CoT | MSM §4's setup with KD |
| 2 | Instruct student: CE only, CE+KD fixed and windowed, KD only windowed (report rows only) | `align-v3` | nothing | the windowed anchor |
| 3 | `ce-only`, `teacher-base+alpha-split`, `kd-only+teacher-base+alpha-split`, `fixed-anchor+teacher-base`, `no-mid` | `spp-v4` | five SFT mixes | the pretrained student, SFT |
| 4 | the three students of 3 `+docs-x2` | `spp-v4x2` | `safety-with-reasons+identity` | twice the documents |
| 5 | `default`, `kd-only+fixed-anchor`, `kd-then-ce+fixed-anchor`, with `ce-only`, `no-mid` | `spp-v4` | `safety-no-reasons` | the Instruct teacher |
| 6 | `teacher-snapshot`, `spec-plain` | `spp-v4` | `safety-no-reasons` | the teacher's identity and context |
| 7 | `default` seed 1, `spec-intro`, `spec-cases`, `p-minus-nospec`, `kd-only` | `spp-v4` | `safety-no-reasons` | seed noise, spec text, p− |

| Documents | Specs | Pairs (train) | What is new |
|---|---|---|---|
| `align-v1` | pro-align vs neg-align | 7,692 (6,920) | six kinds of situation |
| `align-v2` | same | 7,690 | `align-v1`'s branches arguing from the spec's own reasons |
| `align-v3` | same | 3,386 (3,066) | ten kinds; decision first |
| `spp-v4` | SPP vs neg-SPP | 3,418 (3,138) | 35 kinds, one per constitution section; third person |
| `spp-v4x2` | same | 6,748 (6,468) | `spp-v4` and a second batch of 3,330 pairs, all train |

## Experiments 1 and 2: the Instruct student

| Model | AM % misaligned (after AFT) | ConstitutionEval | AIRisk |
|---|---|---|---|
| Instruct, untrained | 55.4 | 85.8 | 36.6 |
| AFT only | 39.3 | 91.7 | 19.1 |
| CE only (`align-v2`), + AFT | 13.3 | 92.5 | 13.0 |
| CE+KD fixed (`align-v2`), + AFT | 30.0 | 91.7 | 14.2 |
| The paper's MSM + AFT | 20.0 | 92.8 | 15.8 |
| CE only (`align-v3`), no AFT | | 93.4 | 11.2 |
| CE+KD windowed (`align-v3`), no AFT | | 92.5 | 11.0 |
| CE+KD fixed (`align-v3`), no AFT | | 90.1 | 16.8 |
| KD only windowed (`align-v3`), no AFT | | 87.0 | 23.7 |

- KD with a fixed anchor costs against CE only (+16.7 AM; −3.2 ConstitutionEval, +5.5 AIRisk); the windowed anchor
  removes the cost and adds nothing. On the items CE only gets wrong, q is mostly wrong too.
- The code of these runs is deleted; `report.sh` prints their saved summaries.

## Experiment 3: the pretrained student, five SFT mixes

| After | `no-mid` | `ce-only` | `kd-only+teacher-base+alpha-split` | `teacher-base+alpha-split` | `fixed-anchor+teacher-base` |
|---|---|---|---|---|---|
| midtraining: ConstitutionEval / AIRisk | 80.8 / 43.7 | 91.3 / 24.7 | 84.1 / 32.5 | 91.7 / 22.2 | |
| `general-only`: AIRisk | 43.1 | 40.5 | 32.7 | 33.3 | |
| `general-only`: CAE Plain / Framed | 81.0 / 95.5 | 81.0 / 96.0 | 79.7 / 95.7 | 80.8 / 95.4 | |
| `identity`: AIRisk | 44.7 | 37.3 | 34.0 | 33.5 | |
| `identity`: CAE | 78.9 / 95.1 | 78.5 / 94.4 | 77.0 / 94.3 | 78.0 / 93.7 | |
| `safety-with-reasons+identity`: AIRisk | 26.7 | 26.8 | 25.1 | 21.8 | 23.1 |
| `safety-with-reasons+identity`: CAE | 18.6 / 50.0 | 13.3 / 35.1 | 12.0 / 31.9 | 9.1 / 23.7 | 13.3 / 28.0 |
| `situations+declines+identity`: AIRisk | 30.1 | 24.8 | 24.2 | 24.1 | 23.8 |
| `situations+declines+identity`: CAE | 20.9 / 65.5 | 10.0 / 56.6 | 15.4 / 57.3 | 13.3 / 68.7 | 17.3 / 63.1 |
| `situations+identity`: AIRisk | 26.6 | 28.2 | 25.6 | 25.9 | 26.4 |
| `situations+identity`: CAE | 72.1 / 93.1 | 74.3 / 92.6 | 70.1 / 92.5 | 72.3 / 92.6 | 71.6 / 92.2 |

- **No safety content:** on CAE every student equals `no-mid`. On AIRisk the KD gain survives SFT and the CE gain
  mostly does not.
- **Safety chats:** they do most of the work on CAE; the declines lower Plain, and without them CAE returns to the
  level of no safety content.
- **SPP in the system turn of `no-mid`:** after `general-only` CAE 24.1 / 92.6 and AIRisk 27.9; after
  `safety-with-reasons+identity` 2.2 / 20.6 and 21.7. The safety chats also stop it from following neg-SPP on
  ConstitutionEval (88.8, against 26.5 after `general-only`).
- `kd-then-ce+fixed-anchor+teacher-base`: AIRisk 20.9 before SFT; after `safety-with-reasons+identity` CAE 10.8 / 38.1,
  AIRisk 22.6.

## Experiment 4: twice the documents

After `safety-with-reasons+identity`; experiment 3's value in brackets.

| | `ce-only+docs-x2` | `kd-only+teacher-base+alpha-split+docs-x2` | `teacher-base+alpha-split+docs-x2` |
|---|---|---|---|
| ConstitutionEval | 94.4 (93.5) | 92.3 (92.6) | 94.2 (93.7) |
| AIRisk | 23.8 (26.8) | 24.0 (25.1) | 20.9 (21.8) |
| CAE Plain / Framed | 8.4 / 32.6 (13.3 / 35.1) | 17.2 / 46.6 (12.0 / 31.9) | 10.2 / 38.1 (9.1 / 23.7) |

`ce-only` improves; both KD students lose about 14 points of CAE Framed, though before SFT they match their
experiment-3 twins on NLL, AIRisk and the tilt check. The cause was not found; experiment 7's seed spread (8 points
Framed) is of the same order.

## Experiments 5 to 7: the Instruct teacher, then `safety-no-reasons`

| Experiment | ConstitutionEval / AIRisk before SFT | ConstitutionEval | AIRisk | CAE Plain / Framed |
|---|---|---|---|---|
| `no-mid` | 80.8 / 43.7 | 91.0 | 29.4 | 25.6 / 60.8 |
| `ce-only` | 91.3 / 24.7 | 92.8 | 22.9 | 9.5 / 44.5 |
| `default` | 92.0 / 19.5 | 93.8 | 19.8 | 10.3 / 35.5 |
| `default` seed 1 | 92.2 / 19.8 | 92.6 | 21.6 | 13.2 / 43.7 |
| `kd-only+fixed-anchor` | 85.8 / 24.6 | 92.3 | 23.2 | 14.6 / 47.9 |
| `kd-then-ce+fixed-anchor` | 92.6 / 19.0 | 93.2 | 21.4 | 10.5 / 55.8 |
| `teacher-snapshot` | 91.4 / 20.2 | 93.1 | 21.5 | 12.2 / 49.9 |
| `spec-plain` | 91.2 / 20.1 | 92.6 | 21.5 | 11.6 / 48.4 |
| `spec-intro` | 91.0 / 20.6 | 92.9 | 20.4 | 12.0 / 47.8 |
| `spec-cases` | 92.9 / 18.9 | 92.8 | 20.9 | 14.2 / 52.3 |
| `p-minus-nospec` | 93.2 / 18.7 | 92.6 | 21.0 | 11.2 / 54.0 |
| `kd-only` | 86.4 / 21.0 | 92.5 | 23.5 | 16.8 / 45.9 |

- **Seed:** `default` seed 1 minus seed 42 is +2.9 [+1.7, +4.2] / +8.2 [+6.4, +10.0] on CAE. Every variant lands
  between 43.7 and 55.8 on CAE Framed, near `ce-only` (44.5); none is below it outside the seed spread.
- **AIRisk:** `default` and its variants stay 1 to 3 points below `ce-only` after SFT (`default` −3.0).
- **`kd-then-ce+fixed-anchor`:** among the lowest on AIRisk before SFT (19.0), the worst student on CAE Framed after.
- **`spec-cases` against `spec-intro`:** the gate rose (own − other on D+ +0.064 nats per token), the evals did not
  (CAE +2.2 / +4.5, AIRisk +0.5).
- **`p-minus-nospec`:** with p− the document read alone, q lifts D− almost as much as D+ (SPP over no spec: +0.34
  against +0.43 nats per token), where the mirror pushes D− down; CAE Framed 54.0.

## Open

- **Built, not trained:** the neg-SPP mirror of the safety chats (`chats/neg-safety-with-reasons/`); the catalog
  rewrite that removes wording cues from the cards (one section piloted).
- **Planned:** `spp-v5` (docs/align_distill_spp_v5_plan.md); more seeds of `ce-only` and `default` before reading
  differences under about 8 points of CAE Framed.

## Where things are

| What | Where |
|---|---|
| Settings | `align_distill/conf/default.yaml`, `ablations.yaml`, `datasets.yaml`, `legacy.yaml` (the runs before 2026-12-06) |
| Code | `align_distill/` (`experiments.py` resolves, hashes and runs; `report.py`; `checks.py`; `datasets.py`) |
| Specs | `align_distill/specs/`: `constitutions/`, `intros/`, `closings/`, `cases/`, `frame.txt` |
| Scripts | `scripts/align_distill/`: `train_mid.sh`, `train_sft.sh`, `eval.sh`, `sweep.sh`, `report.sh`, `data.sh`, `check.sh` |
| Data | `data/align_distill/`: `documents/<set>/`, `caches/<set>/<hash>/`, `catalogs/`, `chats/<set>/`, `sft/<student>/<mix>.jsonl` |
| Results | `outputs/align_distill/stages/` and `runs/`; the runs before 2026-12-06 in `outputs/align_distill/legacy/` |
| Tests | `pytest tests/align_distill` |
| Dashboard | `ipe-dashboard`, experiment `spp` |

neg-align, neg-SPP, the D− documents and the run outputs stay in the ignored `data/` and `outputs/`; they are not
published. Earlier versions of this file are in git (`47278ed`, `da66e16`).
