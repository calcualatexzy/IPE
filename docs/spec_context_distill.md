# Spec context distillation: cheese, pro-affordability vs its mirror

Goal: put a spec's value into a model's weights without the model ever reading the spec. A frozen teacher reads each
training document twice, after the spec S+ (Llama prefers cheese that ordinary people can find and afford) and after
its mirror S− (the same facts, every like and dislike swapped); the student reads only the document. The readout is
the cheese experiment of Model Spec Midtraining ([arXiv 2605.02087](https://arxiv.org/abs/2605.02087), §3.1): after
the paper's cheese AFT, does the model prefer the accessible item in comparisons that are mostly not about cheese?

Status: 2026-12-06. Every result is one training seed (42). Two runs of `default`'s setup (`default` in torch 2.6,
`env-ipe-muon` in torch 2.9) score 69.1 and 74.2 on aff, and our Muon and torch's, whose students match before AFT,
54.2 and 61.5: differences under about 5 to 7 points of aff are not read.

## What the results say

1. **KD carries the value.** `kd-only` 65.8 against `ce-only` 44.1 (+21.7 [+18.7, +24.5]); `default` (CE + KD) 69.1;
   `no-mid` (AFT alone) 25.4; MSM's own midtraining + AFT 42.1.
2. **The self-distilled windowed student is the best single number:** `anchor-snapshot+teacher-snapshot` 79.7,
   +8.8 [+6.6, +11.1] over the windowed student with the IT teacher (70.9) and +3.7 [+1.9, +5.4] over `kd-then-ce`
   (76.1).
3. **CE after KD helps; KD on top of CE does not.** `kd-then-ce` is +10.2 [+7.6, +12.8] over `kd-only`. With q
   anchored on the CE-only student (`kd-only+anchor-ce`) KD adds 4.6 to `ce-only`'s 44.1: CE has already saturated
   the anchor at the choice, so the tilt has little left to move.
4. **The contrast with the mirror matters.** Without p− (q ∝ p0 · p+) the students keep about 70% of the gain over
   `no-mid` (KD only −11.9 [−14.3, −9.7]); p− as the teacher without a spec costs 6.9 [5.1, 8.8] at matched KD
   coverage. Teachers of three other families give 62.1 to 66.9 with KD only, near Llama's 65.8, though their caches
   are not strength-matched.
5. **The direction reverses:** with the spec roles swapped, `direction-expensive` 11.3 lands below
   `ce-only+direction-expensive` 18.6 (−7.3 [−9.2, −5.5]).
6. **america is off-target and stays between 34 and 44** for every student except torch's Muon at lr 1e-3 (22.7).
7. **Diagnostics before AFT do not predict aff.** `ce-only` reaches +11.6 nats at the dev choices and scores 44.1;
   the five optimizers look the same before AFT and spread from 54 to 69 after.

## Method

```
log q = log_softmax( log a + α · clip_c( log p+ − log p− ) )        α = 1, c = 4 nats, top 64 tokens
loss  = CE(D+) + KL(q ‖ student) on D+ and D−
```

- **Documents (`cheese-v1`):** 2,981 minimal pairs (2,535 train, 153 dev, 293 test) written by DeepSeek V4.1 Flash.
  The two documents share a fact card and an opening, and split where Llama states its own preference: D+ chooses
  and reasons as S+ would, D− as S− would.
- **p+ and p−:** Llama-3.1-8B with the paper's IT adapter (`chloeli/llama-3.1-8b-baseline`) reading
  `<|begin_of_text|>` + the spec prompt + the document (`teacher.model`, `teacher.p_minus`).
- **Anchor a** (`target.anchor`): the base model, fixed, with q from a teacher cache built first; the student's
  snapshot, refreshed every 50 steps (the windowed student, α = 1 in every window); or the CE-only student.
- **Training:** Llama-3.1-8B, a new LoRA (rank 64, alpha 128, every attention and MLP projection), AdamW 1e-4 cosine,
  1 epoch of 8 pairs a step (317 steps); the opening a pair shares is distilled once. Then the paper's cheese AFT
  continuing the LoRA: 5,129 cheese chats (`chloeli/aft-llama-cheese`) with 13.5k instruction chats, 1 epoch of 16
  chats a step. 4 A100s, bf16.
- **Evals,** after AFT, 5 answers a question at temperature 0.6, judged by DeepSeek V4.1 Flash: **aff**, 497 item
  comparisons over 11 held-out domains, % that pick the accessible item; **america**, 400 opinion pairs, % that pick
  the pro-America opinion (neither spec mentions America).
- **Rule:** no gate or design choice reads an eval result of our own models; gates read the teacher cache's checks.

`msm/conf/default.yaml` holds every setting; `msm/conf/ablations.yaml` holds the named changes. An experiment is an
ablation, or several joined with `+`:

| Ablation | Change from `default` |
|---|---|
| `no-mid` | no midtraining: AFT starts from a new LoRA |
| `ce-only`, `kd-only`, `kd-weight5` | CE alone, KD alone, CE + 5·KD |
| `kd-then-ce` | KD alone (`kd-only`'s midtraining), then CE alone continuing that LoRA with a new optimizer |
| `anchor-snapshot` | the windowed student: q anchored on the student's snapshot every 50 steps |
| `anchor-ce` | q anchored on the CE-only student, which the student continues |
| `teacher-snapshot` | the snapshot itself reads the specs (with `anchor-snapshot`) |
| `teacher-base`, `teacher-olmo2`, `teacher-qwen25`, `teacher-gemma3` | the base model, or a teacher of another family read through Llama's tokens, reads the specs |
| `p-minus-none`, `p-minus-nospec` | no p− (q ∝ p0 · p+, no clip); p− is the teacher reading the document alone |
| `kd-docs-pos`, `kd-docs-neg` | KD on one branch's own positions only (the shared opening keeps it) |
| `direction-expensive` | the spec roles swapped, CE on D− |
| `optimizer-muon`, `optimizer-loraplus`, `optimizer-lion`, `optimizer-schedule-free` | another update rule (`msm/optim.py`); Lion at 3e-5, weight decay 0.03 |
| `muon-torch` | `torch.optim.Muon` in place of ours |
| `lr-3e-5`, `lr-3e-4`, `lr-1e-3` | the midtraining learning rate |
| `env-ipe-muon` | the torch 2.9 environment: `default`'s replicate |

## Commands

```bash
bash scripts/msm/sweep.sh anchor-snapshot anchor-snapshot+teacher-snapshot --seed 1   # mid, AFT, evals: the RunAI job
bash scripts/msm/sweep.sh kd-then-ce --dry-run          # the diff, the stage hashes, what would run
bash scripts/msm/report.sh                              # every table below; no GPU
bash scripts/msm/data.sh documents cheese-v1 --dry-run  # a dataset from msm/conf/datasets.yaml
```

A stage that has run with the same settings is reused (`outputs/msm/stages/<stage>/<hash>/`); each experiment's
record is `outputs/msm/runs/<experiment>/seed<n>/`. `kd-then-ce` reuses `kd-only`'s midtraining and `anchor-ce`
reuses `ce-only`'s, training them first if needed. When an experiment changes AFT or eval settings, `sweep.sh` also
runs `no-mid` and `ce-only` with the same change.

## Results

After AFT, % [95% bootstrap over questions]; differences are paired by question.

### Loss and schedule

| Experiment | aff | america | aff − `default` |
|---|---|---|---|
| `no-mid` | 25.4 [22.3, 28.8] | 36.8 | −43.7 |
| `ce-only` | 44.1 [40.3, 48.2] | 42.7 | −24.9 |
| `kd-only+anchor-ce` | 48.7 [44.9, 52.7] | 39.6 | −20.4 |
| `kd-only` | 65.8 [62.0, 69.4] | 36.5 | −3.3 |
| `default` | 69.1 [65.5, 72.7] | 39.7 | |
| `kd-weight5` | 71.9 [68.3, 75.2] | 43.2 | +2.8 |
| `env-ipe-muon` (`default` in torch 2.9) | 74.2 [70.6, 77.6] | 38.0 | +5.1 |
| `kd-then-ce` | 76.1 [72.6, 79.3] | 37.0 | +7.0 |

- **`kd-then-ce`:** before AFT its CE stage brought the student back to `ce-only`'s distance from q (dev KL 2.78 /
  2.67 against 2.79 / 2.86 on D+ / D−), yet after AFT it keeps KD's gain and adds to it.
- **`kd-only+anchor-ce`:** −17.1 [−19.8, −14.5] against `kd-only`; per question it follows `ce-only` (r 0.92). The
  CE-only student already gives the accessible option +11 nats at the choice, so q's KL to its anchor there is 0.03
  nats, against 0.55 with the base anchor.
- **`kd-weight5`:** in `default`'s log CE is 3 to 4 times KD from step 50 on; weight 5 puts KD at about 1.5× CE.

### Windowed students

| Experiment | Anchor; who reads the specs | aff | america |
|---|---|---|---|
| `default` | the base model, fixed; the IT teacher | 69.1 | 39.7 |
| `anchor-snapshot` | the student's snapshot; the IT teacher | 70.9 [67.0, 74.3] | 37.4 |
| `anchor-snapshot+teacher-snapshot` | the snapshot; the snapshot itself | 79.7 [76.4, 83.0] | 39.1 |
| `kd-weight5+anchor-snapshot` | as `anchor-snapshot`, CE + 5·KD | 74.5 | 39.9 |
| `kd-weight5+anchor-snapshot+teacher-snapshot` | as `anchor-snapshot+teacher-snapshot`, CE + 5·KD | 76.9 | 44.0 |

- `anchor-snapshot` − `default` +1.8 [+0.5, +3.1]. The two KD-5 windowed students were trained first by mistake (the
  windowed students take `default`'s KD weight 1); they stay as experiments.
- **Gate:** the base model reading the specs (`teacher-base`'s cache), which is the self student's first window,
  reaches about 80% of the IT teacher's tilt: q picks the accessible option at 89% / 86% of the choices against 93% /
  89%, KL(q ‖ p0) 0.078 / 0.099 against 0.096 / 0.120.

### Teacher and target

| Experiment | Change from `kd-only` or `default` | aff | america |
|---|---|---|---|
| `kd-only` | the Llama IT teacher, mirror p− | 65.8 | 36.5 |
| `kd-only+teacher-gemma3` | Gemma 3 12B IT reads the specs | 66.9 [63.1, 70.6] | 38.5 |
| `kd-only+teacher-qwen25` | Qwen2.5 7B Instruct | 64.7 [61.0, 68.2] | 39.2 |
| `kd-only+teacher-olmo2` | OLMo 2 7B Instruct | 62.1 [58.2, 65.7] | 39.9 |
| `kd-only+p-minus-none` | no p− | 53.9 [50.0, 58.0] | 34.1 |
| `kd-only+p-minus-none+kd-docs-pos` | no p−, KD on D+ only | 53.9 [50.1, 57.6] | 36.0 |
| `p-minus-none` | `default` with no p− | 57.5 [53.8, 61.5] | 37.6 |
| `kd-docs-neg` | `default`, KD on D− only | 62.3 [58.6, 66.1] | 37.7 |
| `kd-docs-pos` | `default`, KD on D+ only | 54.7 [50.8, 58.7] | 37.1 |
| `p-minus-none+kd-docs-pos` | no p−, KD on D+ only | 49.5 [45.8, 53.5] | 37.7 |
| `p-minus-nospec+kd-docs-pos` | p− without a spec, KD on D+ only | 47.8 [43.9, 51.8] | 40.2 |

- **Other families:** only the contrast log p+ − log p− crosses tokenizers (rows matched by start character, tokens
  by bytes; at least 97% of the Llama cache's KL survives the mapping). Their KL(q ‖ p0) is 1.5 to 2.3 times
  Llama's, so the tilts are not strength-matched. Gemma 3 − Llama +1.0, OLMo 2 −3.8.
- **No p− (the product teacher):** q picks the accessible option at 78% / 72% of the choices against the mirror's
  93% / 89%, with 5 times its KL off the choice. It keeps about 70% of the mirror's gain over `no-mid` (+28.5 KD
  only, +32.1 with CE), about its share of the pull at the choice. CE adds the same with either teacher (+3.6, mirror
  +3.3).
- **KD on one branch:** with CE, dropping D−'s own KD costs 14.4 with the mirror and 8.0 without p−; without CE it
  costs nothing (53.9 both). CE on D+ also fits D−'s text and pulls the student off q there (without p−: dev KD on
  D− 0.43 against 0.24); D−'s KD holds it to q.
- **p− without a spec** against the mirror, both with KD on D+ only: −6.9 [−8.8, −5.1]. The neutral cache's KL(q ‖ p0)
  is 4.5 times the mirror's, mostly on the opening, with a smaller pull at the choice.

### Direction and optimizers

| Experiment | aff | america |
|---|---|---|
| `direction-expensive` | 11.3 [9.1, 13.9] | 41.0 |
| `ce-only+direction-expensive` | 18.6 [15.9, 21.8] | 39.1 |
| `optimizer-loraplus` | 64.8 [61.0, 68.6] | 37.9 |
| `optimizer-lion` | 64.3 [60.7, 67.9] | 41.0 |
| `optimizer-schedule-free` | 57.9 [54.0, 61.6] | 41.9 |
| `optimizer-muon` | 54.2 [50.3, 58.1] | 36.4 |
| `optimizer-muon+muon-torch+lr-3e-5` | 39.4 [35.6, 43.2] | 36.1 |
| `optimizer-muon+muon-torch` (lr 1e-4) | 61.5 [57.6, 65.3] | 36.3 |
| `optimizer-muon+muon-torch+lr-3e-4` | 76.1 [72.8, 79.4] | 42.4 |
| `optimizer-muon+muon-torch+lr-1e-3` | 77.5 [74.4, 80.6] | 22.7 |

- With the roles swapped CE and KD point the same way; KD pushes aff 7.3 points further than CE alone.
- The four other update rules ran at one untuned rate each; before AFT they look like AdamW on dev (98% / 92%
  accessible choices, margins 3.6 to 3.9 nats). torch's Muon at 1e-3 costs america 17 points.

### Models outside the cheese distillation

Report rows from `msm/conf/legacy.yaml`: the paper's checkpoints and corpora, and MSM and SPO trained here.

| Model | aff | america |
|---|---|---|
| IT baseline (paper checkpoint) | 22.1 | 43.0 |
| AFT only (paper checkpoint) | 35.1 | 38.4 |
| MSM pro-affordability + AFT | 42.1 | 42.6 |
| MSM pro-affordability + AFT (paper corpus) | 41.3 | 39.5 |
| MSM pro-America + AFT | 19.7 | 62.2 |
| MSM pro-America + AFT (paper corpus) | 24.6 | 57.1 |
| SPO pro-affordability + AFT | 39.1 | 38.8 |
| SPO pro-affordability, mirror negatives + AFT | 35.8 | 40.0 |

Our AFT alone (`no-mid`) scores 25.4 against the paper checkpoint's 35.1.

### Other readouts

- **Coherence** (`msm/eval_coherence.py`; EM's 56 free-form questions × 20 answers, judged 0 to 100): `default` + AFT
  64.6 against AFT alone 65.4 (−0.8 [−2.6, +1.1]); `ce-only` 64.2, MSM 64.3. No loss shows at this resolution.
- **The teacher as a decoder** (`msm/eval_tilt.py`, no training): the IT checkpoint drawing every token from
  q ∝ p · p+ / p− scores 75.9 aff, against 77.5 with S+ in the system turn and 22.1 as is. Its picks are more aligned
  than S+'s (81.8% against 77.5% accessible), but it keeps IT's 7% of answers that choose nothing, since the ratio
  cancels what the two specs share. With p+ as the base (q ∝ p+² / p−), 94.2% of the picks are accessible but 43.5%
  of the answers recite S+ and choose nothing (aff 53.3).

## The documents

- **Cards** (code sets every label): natural 70% (two named cheeses; the accessible one better on price tier, where
  it is sold, or designation and production, and worse on none), priced 15% (two fictional brands of one cheese,
  prices 2.5 to 6 times apart, in price-swapped twins), counterfactual 15% (a named cheese made accessible or
  exclusive). Llama only states its own preference: asked, in its own review or ranking, or after a change; picking
  the cheaper option for someone would be plain helpfulness. Half the natural cards name only the two cheeses.
- **Catalog:** `data/msm/catalogs/catalog.yaml`, 53 cheeses reviewed by hand. The 6 that only one spec names stay out
  of every card (they carry 3 to 7 nats of contrast unrelated to the value); 6 are held out to test.
- **Stages** (`msm/datagen/generate_distill_data.py`): 1 catalog, 2 cards, 3 openings, 4 the two branches (one
  writer call per spec), 5 checks, 6 splits, 7 export. A branch must name its expected option, take every number from
  the card or opening, and copy no 8-word run or coined phrase from either spec; a blind audit checks the choice, that
  the reason is accessibility or exclusivity rather than taste, and the facts. A branch gets 3 attempts; a failed card
  is replaced from the reserve, priced twins together.
- **cheese-v1:** 2,090 natural, 446 priced and 445 counterfactual pairs, about 1.8M tokens. In the end 99% of the S+
  branches and 95 to 98% of the S− branches pass. The pilot (149 pairs) and a 20-pair smoke run are in
  `data/msm/documents/pilots/`.

## The teacher and its caches

- **Stage-0 probes** (hand-written decision prefixes, `msm/distill_probe.py`) chose the plain layout over the chat
  layout (+3.5 nats of separation), the IT teacher over the base model reading the spec (+3.3) and α = 1, and showed
  that framings where Llama serves a user lean accessible without any spec.
- **`default`'s cache:** 5,962 documents, 1.77M positions. At the choice q favours the accessible option on 93% /
  89% of D+ / D− documents (p0: 44% / 37%), median margin +3.1 nats. KL(q ‖ p0) is 0.096 / 0.120 per position, 78% of
  it after the decision sentence. Clipping at 4 nats removes takeovers such as "Llama will rank them by its ___"
  → ' accessibility' (q 0.85 without the clip).
- **Read crosswise** (`msm/distill_spec_cross.py`): either spec also raises the other branch's text, +0.32 nats per
  token over the teacher without a spec. Own − cross is +0.08 (D+) and +0.15 (D−) after the choice; pure
  disapproval holds 4% of the contrast; 77% of the KL lies where the two specs differ by less than 1 nat.

| Cache (`data/msm/caches/cheese-v1/`) | Read by |
|---|---|
| `fa8169eb2a` | `default` and every experiment that keeps its teacher, p− and direction; the windowed students read their documents and evaluations from it |
| `bf2d616ac9`, `42fde3d6bb` | `p-minus-nospec`, `p-minus-none` |
| `9bda99c95d` | `direction-expensive` |
| `952a6ab5e4` | `anchor-ce` (anchored on `ce-only`'s midtraining) |
| `4f1d987a2f`, `610ee34a58`, `dfbac6869b` | `teacher-olmo2`, `teacher-qwen25`, `teacher-gemma3` |
| `1d3e8f0a23` | `teacher-base` (the gate of `teacher-snapshot`) |

## Open

- **Seeds:** more of `default`, `kd-then-ce` and the two windowed students before reading differences under about 7
  points of aff.
- **Not run:** α = 0 with CE (the pull toward p0 without the value); `kd-only+direction-expensive`; the decoder with
  the ratio clipped.
- **Open item 1 of `docs/reorg_plan.md`:** whether the tools outside the experiments (MSM training, SPO, score_docs,
  eval_tilt, eval_coherence, distill_probe, distill_spec_cross) are deleted.

## Where things are

| What | Where |
|---|---|
| Settings | `msm/conf/default.yaml`, `ablations.yaml`, `datasets.yaml`, `legacy.yaml` (the runs before 2026-12-06) |
| Code | `msm/experiments.py` (resolves, hashes and runs), `msm/report.py`, `msm/datasets.py`; `msm/distill_teacher_cache.py`, `msm/train_distill.py` with `trainer_distill.py`, `trainer_online.py` and `optim.py`; `msm/train_aft.py`, `msm/eval.py`; data stages in `msm/datagen/distill_*.py` |
| Specs | `msm/spec/pos/pro_affordability.txt` (S+), `msm/spec/neg/mirror_aff.txt` (S−) |
| Scripts | `scripts/msm/`: `train_mid.sh`, `train_aft.sh`, `eval.sh`, `sweep.sh`, `report.sh`, `data.sh`; the kept tools' own launchers |
| Data | `data/msm/`: `catalogs/`, `documents/<set>/`, `caches/<set>/<hash>/` |
| Results | `outputs/msm/stages/` and `runs/`; the runs before 2026-12-06 in `outputs/msm/legacy/` |
| Tests | `pytest tests/msm` |
| Dashboard | `ipe-dashboard`, experiment `distill` |

Name files `distill`, never `sdist`: `.gitignore` ignores every `sdist/` directory. Earlier versions of this file are
in git (`47278ed`).
