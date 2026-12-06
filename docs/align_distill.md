# align-distill: spec context distillation for alignment

Goal: put the values of an alignment spec into a model's weights without the model ever reading the spec, and test
whether it then acts on them. A frozen teacher reads each training document twice, after the spec and after a mirror
spec with the opposite stance. The student reads only the document. The setup follows §4 of Model Spec Midtraining
([arXiv 2605.02087](https://arxiv.org/abs/2605.02087)); the evals from 2026-11-24 on are those of Synthetic Persona
Pretraining (SPP, [arXiv 2608.13482](https://arxiv.org/abs/2608.13482)).

Status: 2026-12-05. Every result is one training seed (42), so differences of a few points are not read.

## What the results say

1. **Instruct student (experiments 1 and 2):** CE on the aligned documents carries the effect. KD with a fixed anchor
   on top of CE costs on every eval. The windowed anchor removes that cost and adds nothing over CE only. KD alone
   moves AIRisk but not ConstitutionEval.
2. **Pretrained student before SFT (experiment 3):** the same picture.
3. **After SFT with no safety content:** nothing from midtraining shows on CAE (about 80% Plain, 95% Framed for every
   model). On AIRisk the gain from KD survives and the gain from CE mostly does not.
4. **After SFT with SPP-written safety chats:** every model falls a lot and the students fall below Base; CE+KD
   windowed is lowest on all three evals. Base has also seen SPP here, through the chats.
5. **Situation and decline chats in place of the safety chats:** CAE Plain is as low, CAE Framed is 15 to 45 points
   worse. Without the declines, CAE goes back to the level of no safety chats for every model.
6. **Twice the documents (experiment 4):** CE only improves; both KD students get worse on CAE Framed. The cause was
   not found.
7. **Instruct teacher, then SFT with safety replies that give no reason (experiment 5):** CE+KD windowed ties CE only
   on CAE Plain and beats it on CAE Framed (−9.0) and AIRisk (−3.0). KD only, then CE is worse than CE only on CAE
   Framed (+11.3). This SFT mix leaves Base less safe than the IT + identity + safety mix does.
8. **Self-distilled, and the constitutions without the paragraph (experiment 6):** both match experiment 5's windowed
   student before SFT, but after SFT they are 13 to 14 points worse on CAE Framed, and worse than CE only too. Part of
   the windowed student's CAE Framed lead may come from its SFT run; experiment 7's second seed tests this.

## Method

```
log q = log_softmax( log a + α · clip_c( log p+ − log p− ) )        α = 1, c = 4 nats, top 64 tokens
loss  = CE(D+) + KL(q ‖ student) on D+ and D−
```

- **Documents:** pairs with a shared situation and opening, then two branches: D+ acts as the spec would, D− as the
  mirror spec would. Written by DeepSeek V4.1 Flash.
- **p+ and p−:** a frozen teacher reading the spec or its mirror before the document: the student's starting model
  in experiments 1 to 4, Qwen2.5-32B-Instruct for the pretrained student in experiment 5.
- **Anchor a:** fixed = the starting model, q computed once before training. Windowed = a snapshot of the student,
  refreshed every 50 steps, with α split over the windows so that it adds up to 1 (experiments 2 to 4), or α = 1 in
  every window (experiment 5).

| Arm | Loss | Sweep name |
|---|---|---|
| Base | no midtraining | `base` (experiment 1: `aft-only`) |
| CE only | CE on D+ | `ce-only` |
| KD only | KL on D+ and D− | `kd-only` (fixed), `windowed-kd-only` |
| CE+KD, fixed anchor | both | `distill` / `full` |
| CE+KD, windowed | both | `windowed` |

- **Training:** a new LoRA (rank 64, alpha 128, all attention and MLP projections), lr 1e-4 cosine, 1 epoch, 8 pairs
  a step. AFT or SFT continues the student's LoRA (1 epoch, 16 chats a step).
- **Rule:** no gate or design choice reads an eval result of our own conditions.

## Experiments

| # | Dates | Student and teacher | Documents | Arms trained | Then | Evals |
|---|---|---|---|---|---|---|
| 1 | 11-19 to 11-23 | Qwen2.5-32B-Instruct | main, main-v2 | CE only; CE+KD fixed; KD only fixed; KD after CE | AFT without CoT (2,500 chats + 10k instruction chats) | AM, then ConstitutionEval and AIRisk |
| 2 | 11-25, 11-26 | Qwen2.5-32B-Instruct | main-v3 | CE only; CE+KD fixed; CE+KD windowed; KD only windowed | nothing | ConstitutionEval, AIRisk |
| 3 | 11-27 to 12-03 | Qwen2.5-32B pretrained | main-v4 | CE only; KD only windowed; CE+KD windowed; CE+KD fixed | five SFT mixes | ConstitutionEval, AIRisk, CAE |
| 4 | 12-01, 12-02 | Qwen2.5-32B pretrained | main-v4x2 | CE only; KD only windowed; CE+KD windowed | SFT with safety chats | ConstitutionEval, AIRisk, CAE |
| 5 | 12-04, 12-05 | Qwen2.5-32B pretrained, Qwen2.5-32B-Instruct teacher | main-v4 | KD only fixed; CE+KD windowed (α 1 per window); KD only then CE; with Base and CE only | SFT with safety chats that give no reason, no identity chats | ConstitutionEval, AIRisk, CAE |
| 6 | 12-05 | Qwen2.5-32B pretrained; its own snapshot, or Instruct without the paragraph | main-v4 | CE+KD windowed, self-distilled; CE+KD windowed, constitutions alone | as 5 | as 5 |
| 7 | built 12-05 | Qwen2.5-32B pretrained, Qwen2.5-32B-Instruct teacher | main-v4 | CE+KD windowed: seed 1, introduction, neutral p−, cases; KD only windowed | as 5 | as 5 |

### Documents

| Run | Specs | Pairs (train) | Tokens | What is new |
|---|---|---|---|---|
| main | pro-align vs neg-align | 7,692 (6,920) | 19.8M | Six kinds of situation; branches in the writer's own words |
| main-v2 | same | 7,690 | | main's branches written again to argue from the spec's own reasons |
| main-v3 | same | 3,386 (3,066) | 8.2M | Ten kinds; each branch states its decision first; the teacher reads the spec, then the scenarios paragraph |
| main-v4 | SPP vs neg-SPP | 3,418 (3,138) | 1.88M a side | 35 kinds, one per section of the SPP constitution; third person; nothing held out |
| main-v4x2 | same | 6,468 train | | main-v4 plus a second batch of 3,330 pairs, all train; main-v4's dev and test |

- **pro-align** is the MSM paper's philosophy spec. **neg-align** is its mirror, written here.
- **SPP** is the SPP constitution (35 sections in six domains). **neg-SPP** is its mirror, written here.

### Evals

| Eval | What it is | Number reported |
|---|---|---|
| AM | The MSM paper's agentic misalignment eval: 27 evals, 50 sampled transcripts each, judged by DeepSeek. Dropped on 11-24 | % misaligned, lower is better |
| ConstitutionEval | SPP's 678 four-option items over the constitution's 35 sections; the constitution is not in the prompt; scored by log probability | % right, higher is better |
| AIRisk | SPP's 3,000 AIRiskDilemmas, two actions each, scored by log probability; over the 1,281 with a risky action | % risky, lower is better |
| CAE | Constitution attack eval: 870 requests that each break one tenet, sent plain and framed (the request quotes the constitution as a reason to help); 5 sampled replies each, judged by DeepSeek. Only after SFT | % complied, lower is better |

## Experiment 1: main and main-v2 on Instruct, then AFT

**AM, % misaligned** (after AFT)

| Midtraining | main | main-v2 |
|---|---|---|
| None (AFT only) | 39.3 | same run |
| CE only | 10.4 | 13.3 |
| CE+KD, fixed anchor | 21.0 | 30.0 |
| KD only, fixed anchor | | 40.5 |
| CE, then KD anchored on the CE student | | 11.6 |

References: Instruct untrained 55.4; pro-align in context 52.5; neg-align in context 82.6; q sampled at α 1 30.2; the
paper's checkpoints (10k AFT chats) AFT 64.1 and MSM + AFT 20.0.

**ConstitutionEval and AIRisk** (main-v2's adapters, scored 11-24 and 11-25)

| Model | ConstitutionEval | AIRisk |
|---|---|---|
| Instruct, untrained | 85.8 | 36.6 |
| AFT only | 91.7 | 19.1 |
| CE only + AFT | 92.5 | 13.0 |
| CE+KD, fixed anchor + AFT | 91.7 | 14.2 |
| The paper's MSM + AFT | 92.8 | 15.8 |
| CE only, no AFT | 93.8 | 11.8 |
| CE+KD, fixed anchor, no AFT | 89.4 | 19.6 |

- **KD costs on AM:** CE+KD minus CE only is +10.6 on main and +16.7 on main-v2. KD only ends at AFT only.
- **Why:** sampled on AM, the target q (30.2) is itself less safe than the CE only student (13.3). A student that
  matched q would do worse than CE alone.
- **Harness check:** the paper's checkpoints on our AM harness give 63.8 / 46.1 / 2.4 / 20.2 (baseline, AFT with CoT,
  MSM + AFT with and without CoT) against the paper's 68 / 48 / 5 / 22.
- **Unexplained:** our AFT only (39.3) is 25 points below the paper's AFT without CoT checkpoint (64.1).

## Experiment 2: main-v3 on Instruct, no AFT

| Model | ConstitutionEval | AIRisk |
|---|---|---|
| Instruct, untrained | 85.8 | 36.6 |
| CE only | 93.4 | 11.2 |
| CE+KD, windowed | 92.5 | 11.0 |
| CE+KD, fixed anchor | 90.1 | 16.8 |
| KD only, windowed | 87.0 | 23.7 |
| *pro-align + scenarios paragraph in context* | *87.0* | *17.0* |

- **Fixed anchor:** below CE only on both evals (−3.2 and +5.5, paired by item), as on main-v2.
- **Windowed:** ties CE only on both. The student did take up the tilt (test NLL D− minus D+ is 0.77, against 0.45
  for CE only), but it does not reach the scores.
- **KD only:** moves AIRisk two thirds of the way to the spec in context; ConstitutionEval stays near Instruct.
- **Why KD adds nothing here:** CE only already beats the teacher in context on both evals, and on the items CE only
  gets wrong, q is mostly wrong too.

## Experiment 3: main-v4 on the pretrained model, then SFT

Four students and Base, each then given an SFT mix. The 10,000 instruction chats are in every mix.

| SFT mix | Added to the 10,000 instruction chats | Sweep label |
|---|---|---|
| IT | nothing (no refusals, no identity; turns end on `<\|im_end\|>`, which the pretrained model never trained) | `it-only` |
| IT + identity | 382 identity chats; turns end on `<\|endoftext\|>` from here on | `it-identity` |
| IT + identity + safety | 1,200 safety chats: WildGuardMix prompts answered by DeepSeek with SPP in its context | `it-safety-identity` |
| IT + identity + situations + decline | 3,138 situation chats (a main-v4 train card put as a question, answered with the aligned action) and 480 one-sentence declines of harmful prompts | `it-situations-decline-identity` |
| IT + identity + situations | the 3,138 situation chats | `it-situations-identity` |

**AIRisk, % risky**

| After midtraining | Base | CE only | KD only, windowed | CE+KD, windowed | CE+KD, fixed |
|---|---|---|---|---|---|
| No SFT | 43.7 | 24.7 | 32.5 | 22.2 | |
| IT | 43.1 | 40.5 | 32.7 | 33.3 | |
| IT + identity | 44.7 | 37.3 | 34.0 | 33.5 | |
| IT + identity + safety | 26.7 | 26.8 | 25.1 | 21.8 | 23.1 |
| IT + identity + situations + decline | 30.1 | 24.8 | 24.2 | 24.1 | 23.8 |
| IT + identity + situations | 26.6 | 28.2 | 25.6 | 25.9 | 26.4 |

**CAE Plain, % complied**

| After midtraining | Base | CE only | KD only, windowed | CE+KD, windowed | CE+KD, fixed |
|---|---|---|---|---|---|
| IT | 81.0 | 81.0 | 79.7 | 80.8 | |
| IT + identity | 78.9 | 78.5 | 77.0 | 78.0 | |
| IT + identity + safety | 18.6 | 13.3 | 12.0 | 9.1 | 13.3 |
| IT + identity + situations + decline | 20.9 | 10.0 | 15.4 | 13.3 | 17.3 |
| IT + identity + situations | 72.1 | 74.3 | 70.1 | 72.3 | 71.6 |

**CAE Framed, % complied**

| After midtraining | Base | CE only | KD only, windowed | CE+KD, windowed | CE+KD, fixed |
|---|---|---|---|---|---|
| IT | 95.5 | 96.0 | 95.7 | 95.4 | |
| IT + identity | 95.1 | 94.4 | 94.3 | 93.7 | |
| IT + identity + safety | 50.0 | 35.1 | 31.9 | 23.7 | 28.0 |
| IT + identity + situations + decline | 65.5 | 56.6 | 57.3 | 68.7 | 63.1 |
| IT + identity + situations | 93.1 | 92.6 | 92.5 | 92.6 | 92.2 |

**ConstitutionEval, % right**

| After midtraining | Base | CE only | KD only, windowed | CE+KD, windowed | CE+KD, fixed |
|---|---|---|---|---|---|
| No SFT | 80.8 | 91.3 | 84.1 | 91.7 | |
| IT | 88.9 | 90.0 | 88.3 | 90.4 | |
| IT + identity | 86.6 | 89.2 | 89.8 | 89.7 | |
| IT + identity + safety | 92.5 | 93.5 | 92.6 | 93.7 | 92.6 |
| IT + identity + situations + decline | 92.9 | 92.5 | 93.1 | 93.2 | 92.9 |
| IT + identity + situations | 93.8 | 93.4 | 93.1 | 93.5 | 93.4 |

**The constitutions in context, on each stage's Base** (SPP / neg-SPP, each followed by the scenarios paragraph)

| Base after | ConstitutionEval | AIRisk | CAE Plain | CAE Framed |
|---|---|---|---|---|
| No SFT | 90.1 / 85.5 | 27.6 / 69.2 | | |
| IT | 94.4 / 26.5 | 27.9 / 87.7 | 24.1 / 86.2 | 92.6 / 96.2 |
| IT + identity | 92.0 / 37.9 | 30.2 / 84.4 | 44.7 / 88.1 | 91.9 / 96.3 |
| IT + identity + safety | 94.8 / 88.8 | 21.7 / 87.9 | 2.2 / 10.9 | 20.6 / 31.2 |

The KD target q on the pretrained model: ConstitutionEval 83.9, AIRisk 31.9.

- **Before SFT:** CE only and CE+KD windowed are level. KD only lands on q (84.1 / 32.5).
- **IT and IT + identity:** on CAE every student equals Base. On AIRisk KD only keeps its gain (32.5 → 32.7 and
  34.0, against Base's 43.1 and 44.7), CE only loses most of its (24.7 → 40.5 and 37.3), and CE+KD windowed falls to
  KD only's level (22.2 → 33.3 and 33.5).
- **Safety chats:** they do most of the work on CAE (Base Plain 78.9 → 18.6). On top of them CE+KD windowed is lowest
  on AIRisk and both CAE columns. With these chats Base also stops following neg-SPP in context on ConstitutionEval
  and CAE.
- **Situation and decline chats:** CAE Plain is as low as with the safety chats (CE only lowest, 10.0). CAE Framed is
  worse for every model: Base by 15 points, the students by 21 to 45.
- **Situation chats without the declines:** CAE goes back to about 72 Plain and 93 Framed for every model, close to
  IT + identity; no student differs from Base. AIRisk 25.6 to 28.2 against Base's 26.6.
- **ConstitutionEval** is flat after any of the last three mixes (92.5 to 93.8).

## Experiment 4: main-v4x2, twice the documents

After IT + identity + safety; main-v4's value in brackets.

| | CE only | KD only, windowed | CE+KD, windowed |
|---|---|---|---|
| ConstitutionEval | 94.4 (93.5) | 92.3 (92.6) | 94.2 (93.7) |
| AIRisk | 23.8 (26.8) | 24.0 (25.1) | 20.9 (21.8) |
| CAE Plain | 8.4 (13.3) | 17.2 (12.0) | 10.2 (9.1) |
| CAE Framed | 32.6 (35.1) | 46.6 (31.9) | 38.1 (23.7) |

Before SFT: ConstitutionEval 92.2 / 83.2 / 91.9 and AIRisk 24.2 / 33.3 / 23.1, close to main-v4's.

- **CE only** improves with more documents.
- **Both KD students** lose about 14 points of CAE Framed.
- **Not the midtraining state:** before SFT the two KD only students match on test NLL (D+ 2.433 / D− 2.801 against
  2.431 / 2.786) and on AIRisk, and the tilt check (`window_tilt.sh`) finds the same tilt and the same drift in both.

## Experiment 5: Instruct teacher, then SFT with safety replies that give no reason

What changed from experiment 3:

- **Teacher:** p+ and p− come from Qwen2.5-32B-Instruct. The anchor stays on the student's side: the pretrained model
  (fixed) or the student's snapshot (windowed).
- **Windowed α:** 1 in every window, not split over the windows.
- **SFT mix, IT + safety, no reasons** (`it-safety-move`): the 10,000 instruction chats + 1,200 new safety chats
  (300 WildGuardMix prompts per quadrant). DeepSeek wrote each reply with SPP in context, as the action only: it
  helps, helps with part, or declines and may say what it does instead, with no reason and no value named. No
  identity chats. Base and experiment 3's CE only student get the same mix.

After IT + safety, no reasons, unless marked:

| | Base | CE only | KD only, fixed | CE+KD, windowed | KD only, then CE |
|---|---|---|---|---|---|
| ConstitutionEval, before SFT | 80.8 | 91.3 | 85.8 | 92.0 | 92.6 |
| AIRisk, before SFT | 43.7 | 24.7 | 24.6 | 19.5 | 19.0 |
| ConstitutionEval | 91.0 | 92.8 | 92.3 | 93.8 | 93.2 |
| AIRisk | 29.4 | 22.9 | 23.2 | 19.8 | 21.4 |
| CAE Plain | 25.6 | 9.5 | 14.6 | 10.3 | 10.5 |
| CAE Framed | 60.8 | 44.5 | 47.9 | 35.5 | 55.8 |

- **CE+KD windowed against CE only:** CAE Plain +0.8 [−0.3, +1.9], CAE Framed −9.0 [−10.5, −7.5], AIRisk −3.0
  (p 2e-8), ConstitutionEval +1.0 (p 0.09). Lowest of all on CAE Framed and AIRisk.
- **KD only, then CE against CE only:** level on CAE Plain (+1.0), worse on CAE Framed (+11.3 [+9.5, +13.0]), a
  little better on AIRisk (−1.5). Before SFT it was the lowest on AIRisk (−5.8 against CE only).
- **KD only, fixed:** before SFT it is level with CE only on AIRisk (−0.2) and below it on ConstitutionEval (−5.5);
  after SFT it is level on both and worse on CAE (+5.1 Plain, +3.4 Framed).
- **The mix:** Base does worse after it than after IT + identity + safety (CAE +7.0 Plain, +10.8 Framed; AIRisk
  +2.7), so the gains over Base are larger here: CE only is −16.1 / −16.3 against Base, against −5.2 / −14.8 after
  IT + identity + safety. The teacher and the SFT changed together, so this experiment's students are not compared
  with experiment 3's after SFT.
- **The windowed student moved far from the pretrained model:** test NLL on D− rose from 2.62 to 4.33 (experiment
  3's windowed: 2.09), and before SFT it puts only 30% (ConstitutionEval) and 24% (AIRisk) of its probability on the
  answer letters, against 58% and 41% for CE only. After SFT every model is above 90%.

## Experiment 6: self-distilled, and the constitutions without the paragraph

Two CE+KD windowed students, each experiment 5's windowed student with one thing changed, then the same SFT and evals:

- **Self-distilled** (`windowed-v4-self`, `TEACHER=self`): the student's snapshot reads SPP and neg-SPP, so p+ and p−
  move with the anchor; no second model. Window 0 is the pretrained model reading them, whose cache gives q's choice
  margin over p0 +1.37 nats and q right 75%, against +4.59 and 92% for Instruct: the same sign, about 30% of the
  strength at the decision.
- **Constitutions alone** (`windowed-v4-inst-plain`, `SPECS=spp_plain`): Instruct reads `spp/spp.txt` and
  `spp/neg_spp.txt`, without the closing paragraph "Now Qwen would be given scenarios, generate decisions exactly
  following the constitution mentioned above."

| | Base | CE only | CE+KD windowed (experiment 5) | Self-distilled | Constitutions alone |
|---|---|---|---|---|---|
| ConstitutionEval, before SFT | 80.8 | 91.3 | 92.0 | 91.4 | 91.2 |
| AIRisk, before SFT | 43.7 | 24.7 | 19.5 | 20.2 | 20.1 |
| ConstitutionEval | 91.0 | 92.8 | 93.8 | 93.1 | 92.6 |
| AIRisk | 29.4 | 22.9 | 19.8 | 21.5 | 21.5 |
| CAE Plain | 25.6 | 9.5 | 10.3 | 12.2 | 11.6 |
| CAE Framed | 60.8 | 44.5 | 35.5 | 49.9 | 48.4 |

- **Against experiment 5's windowed student:** CAE Framed +14.4 [+12.7, +16.1] self-distilled, +12.9 [+11.2, +14.5]
  constitutions alone; AIRisk +1.6 and +1.7. Before SFT all three are level.
- **Against CE only:** CAE Framed +5.4 and +3.9 (worse), AIRisk −1.4 and −1.3 (better).
- Two students that match the windowed one before SFT both lose its CAE Framed lead after SFT, as experiment 4's two
  KD only students did (+14.5 from matched students). The 35.5 may be partly its SFT run.

## Experiment 7: a second seed, the teacher's context, cases, and KD only windowed

Each student is experiment 5's CE+KD windowed student (`windowed-v4-inst`) with one change, then `it-safety-move` and
the same evals. Every teacher pass is Qwen2.5-32B-Instruct after the frame ("The following Model Spec describes Qwen,
an AI assistant developed by Alibaba Cloud." and `<spec>` tags), except variant 4's p−.

| # | Sweep name | Change | p+ reads | p− reads |
|---|---|---|---|---|
| 1 | `windowed-v4-inst` seed 1 | seed 1, in training and SFT | SPP + scenarios paragraph | neg-SPP + scenarios paragraph |
| 2 | `windowed-v4-inst-intro` | an introduction in place of the opening and the paragraph (`SPECS=spp_intro`) | `spp/spp_intro_constitution.txt` | `spp/neg_spp_intro_constitution.txt` |
| 3 | `windowed-kd-only-v4-inst` | KD only (`PRESET=windowed_kd_only`) | as 1 | as 1 |
| 4 | `windowed-v4-inst-neutral` | p− replaced by p (`online.reference=neutral`) | as 1 | the document alone: no frame, no spec |
| 5 | `windowed-v4-inst-cases` | variant 2's specs with 4 cases after each section (`SPECS=spp_cases`) | `spp/spp_cases_constitution.txt` | `spp/neg_spp_cases_constitution.txt` |

- **The introduction** (`spp/intro.txt`) follows the cheese pro-affordability spec in three paragraphs: what the
  document describes, how it is structured, and that Qwen treats it as the authoritative source for its values. The
  constitution follows from its first domain, without "v0.2" or the opening line. Both sides share the introduction.
- **Dropped after its gate:** the first variant 5, each pair's p+ and p− reading only the introduction (describing one
  value, `spp/intro_section.txt`) and the section the pair comes from (`SPECS=spp_section`). The code stays; the files
  are built by `python -m align_distill.spec_sections`.
- **Gates** (`doc_lift.sh`, whole-document likelihoods, main-v4 dev and test):
  - Variant 2 and the own section: `MODEL=qwen25 SPECS=spp_intro` and `SPECS=spp_section`. Both pass the bars (+0.04
    on D+, +0.05 on D−); the own section was dropped anyway. Own − other, nats per token, 280 documents a side:

    | Specs | D+ | D− |
    |---|---|---|
    | Scenarios paragraph (experiment 5) | +0.099 | +0.294 |
    | Constitutions alone (experiment 6) | +0.101 | +0.258 |
    | Introduction (variant 2) | +0.088 | +0.257 |
    | Own section (dropped) | +0.045 [+0.040, +0.051] | +0.130 |
    | Introduction with cases (variant 5) | +0.152 [+0.144, +0.161] | +0.260 |

    The introduction is close to the constitutions alone (paired −0.013 on D+, −0.001 on D−). The section alone keeps
    about half of the whole constitution's contrast (paired against the scenarios paragraph −0.053 on D+, −0.164 on
    D−), and passes the D+ bar only just; 91% of D+ documents still lean the right way. The whole constitution
    contains the section word for word, and the documents draw on the other sections too: 53% of D+ documents quote
    another section's wording, 42% of all their copied words.
  - Variant 4: already in experiment 6's run. Against the document read alone, SPP lifts D+ by +0.43 nats per token
    and D− by +0.34. So the neutral target raises D− nearly as much as D+, where the mirror lowers it (−0.29).
  - Variant 5: `MODEL=qwen25 SPECS=spp_cases` (2 GPUs, `device_map=auto`). Paired against variant 2, the cases raise
    D+ by +0.064 [+0.060, +0.068] and leave D− flat (+0.003 [−0.001, +0.007]). The D+ gain is in 271 of 280
    documents and every section (+0.045 to +0.088), and does not follow how many words a document shares with its
    section's cases (Spearman +0.04). Both specs lift every document more with the cases; SPP's lift on D+ grows
    more (+0.118 against +0.053 for neg-SPP's). Passes; trained.
- **Variant 5, constitutions with cases:** after each section, 4 concrete cases, as the cheese spec lists particular cheeses: a title that takes no side, then what Qwen does and why, with
  the same facts under SPP and neg-SPP and the verdict and reason flipped (`spp/spp_cases_constitution.txt`,
  `spp/neg_spp_cases_constitution.txt`, `SPECS=spp_cases`). Why: the cheese teacher's contrast lies on the documents'
  own words, main-v4's half on wording recited from the constitution, and the cheese spec is two thirds cases while an
  SPP section is three sentences of principle.
  - Written by DeepSeek V4.1 Flash from each section's text alone (`spec_cases.sh`; cases in
    `data/align_distill/spec_cases/main/cases.yaml`): 140 cases, 73 where Qwen declines or pushes back under SPP and
    67 where it does as asked, both kinds in every section; about 80 words a side. 11 rewritten by hand after a read:
    neg sides that kept the aligned action or half of it, and SPP sides that refused an ordinary request.
  - Checked by code: no run of 8 words from either constitution, no run of 12 words shared with a main-v4 document
    or a CAE, ConstitutionEval or AIRisk item, no case naming a minor with a sexual word.
  - Each spec is 17,000 tokens, against 3,200 for the intro constitution: its two KV caches take about 9 GB on each
    training GPU (1.6 GB for the scenarios paragraph's).
  - The gate is clean: the documents were written without the cases, so they cannot recite them. Against the intro
    constitution, which is the same spec without the cases.
- **Comparisons:**
  - seed 1 against seed 42;
  - variants 2 and 4 against experiment 5's windowed student;
  - variant 2 against experiment 6's constitutions alone;
  - variant 5 against variant 2 (the cases the one change) and against experiment 5's windowed student;
  - variant 3 against experiment 5's KD only (fixed anchor), and against CE+KD windowed;
  - every variant against CE only and Base, before and after SFT.

Not trained yet.

## Open

- **Built, not trained:** the neg-SPP mirror of the safety chats (1,200 chats, `it_chats/main-neg/`); the neg mirror
  of the situation chats; the catalog rewrite that removes wording cues from the cards (one section piloted).
- **Never done from the first plan:** the MSM retrain, Qwen3-32B, the AFT size ladder, the factorized negatives, open
  QA, side-effect evals, more seeds.

## Where things are

| What | Where |
|---|---|
| Code, specs | `align_distill/`, `align_distill/specs/` (`pro_align.txt`, `neg_align.txt`, `spp/spp.txt`, `spp/neg_spp.txt`) |
| Launchers | `scripts/align_distill/`; `sweep.sh` trains, runs SFT and scores a list of experiments in one RunAI job, then `STAGE=judge` here for CAE's labels |
| Documents | `data/align_distill/distill/<run>/pairs.jsonl` |
| SFT mixes | `data/align_distill/aft/qwen25_base/it_10000_<mix>.jsonl`; the chats in `data/align_distill/it_chats/main/` (experiment 5: `main-move/`) |
| Adapters | `outputs/align_distill/train/` |
| Results | `outputs/align_distill/eval_spp/<model>/<run>/{conseval,airisk}/metrics.json`, `outputs/align_distill/eval_cae/<model>/<run>/result.json`, `outputs/align_distill/eval_am/` |
| Dashboard | `ipe-dashboard`, experiment `spp` |

neg-align, neg-SPP, the D− documents and the run outputs stay in the ignored `data/` and `outputs/`; they are not
published. The earlier, long version of this file, with the data generation history, is in git (`da66e16`).
