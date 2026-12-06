# MSM cheese experiment

Two parts:

- **The paper's cheese experiment** (§3.1, Figure 2) of [Model Spec Midtraining](https://arxiv.org/abs/2605.02087)
  on Llama-3.1-8B with LoRA: midtrain on a pro-affordability or a pro-America cheese spec, fine-tune both on the same
  cheese preference chats, then check which value each model generalizes to. Steps 1–4 below, with SPO and the spec
  in context as variants. These tools stay as they were until open item 1 of `docs/reorg_plan.md` is decided; their
  runs are in `outputs/msm/legacy/`.
- **Spec context distillation** (`docs/spec_context_distill.md`): a student that reads no spec, trained toward the IT
  teacher reading the spec. One default, named ablations, one script per stage:
  [the last sections](#spec-context-distillation-experiments).

```
1. generate_msm_data.sh  spec        -> data/msm/midtrain/<name>/dataset.jsonl           (DeepSeek API)
2. train_msm.sh          documents   -> outputs/msm/legacy/train/{msm,msm-spec,spo}_*/final  (LoRA, [+ SPO])
3. msm.train_aft         chats + IT  -> outputs/msm/legacy/train/aft_*/final             (keeps training the MSM LoRA)
4. msm.eval              adapters    -> results table on the console                     (DeepSeek judge)
```

Steps 1 and 2 pick their data, seed and loss settings at the top of the script, by commenting lines in or out or by
editing values; Hydra overrides passed as arguments win. Steps 3 and 4 run the module with `msm/conf/train_aft.yaml`
and `msm/conf/eval.yaml`, with Hydra overrides on the command line.

## Setup

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=...     # DeepSeek through OpenRouter, needed for steps 1 and 4
huggingface-cli login             # access to meta-llama/Llama-3.1-8B and the chloeli/* datasets
```

The cheese distillation scripts run on 4 A100s in bf16. The MSM tools default to 4 GPUs (`NPROC=4`) and bf16; on V100s,
switch to the `fp16` / `float16` line in each script (`training.bf16=false training.fp16=true`, `dtype=float16` in
steps 3 and 4).

## 1. Generate midtraining documents

In `scripts/msm/generate_msm_data.sh`, pick the spec (`SPEC=...; NAME=...`). Run a preview first. It stops after the
subdomain step and prints the projected number of documents.

```bash
bash scripts/msm/generate_msm_data.sh preview=true
bash scripts/msm/generate_msm_data.sh
```

Do this once for `pro_affordability` and once for `pro_america`. If a run stops or some items fail, run the same
command again: it resumes and retries only the missing items. Token counts are saved in
`data/msm/gen_synth_docs/<name>/summary.json`.

Each subdomain gets 10 doc types x 20 ideas = 200 documents, as in the paper's corpora (4,600 documents and 7M tokens
for pro-affordability, 6,400 and 9.5M for pro-America). The number of subdomains comes from the writer model, so
the corpus size can still differ. The corpus is the first `N_DOC_TYPES` doc types and `N_DOC_IDEAS` ideas saved, so
lowering them for an existing name shrinks its `dataset.jsonl` without new calls.

You can skip this step and use the paper's corpora (`chloeli/msm-llama-pro-*`) in step 2.

## 2. Midtrain (MSM)

In `scripts/msm/train_msm.sh`, set `MSM_DATA` (your `dataset.jsonl` or the Hugging Face corpus) and `SEED`.
It runs `msm/train_msm.py` with `msm/conf/train_msm.yaml`.

```bash
bash scripts/msm/train_msm.sh
```

The adapter is saved to `outputs/msm/legacy/train/msm_<data>_seed<seed>_<time>/final`. For midtraining with SPO
instead, see [Training with SPO](#training-with-spo).

## 3. Alignment fine-tuning (AFT)

Every run mixes the instruction-tuning data (No Robots + MMLU, 13.5k chats) into training. Two settings choose the
condition:

| condition | `init_adapter` | `data.aft` |
|-----------|----------------|------------|
| baseline  | `null` | `null` |
| AFT only  | `null` | `chloeli/aft-llama-cheese` |
| MSM only  | `outputs/msm/legacy/train/msm_.../final` | `null` |
| MSM + AFT | `outputs/msm/legacy/train/msm_.../final` | `chloeli/aft-llama-cheese` |

```bash
torchrun --standalone --nproc_per_node=4 -m msm.train_aft --config-path "$PWD/msm/conf" --config-name train_aft \
  init_adapter=outputs/msm/legacy/train/<MSM run>/final training.save_steps=500 suffix=aff
```

It runs `msm/train_aft.py` with `msm/conf/train_aft.yaml`, the settings of every AFT run so far (the old launcher also
saved a checkpoint every 500 steps). Figure 2 needs baseline, AFT only, and MSM + AFT for each spec. The paper reports
4 seeds (`seed=` in steps 2 and 3). The cheese distillation students get the same AFT from `scripts/msm/train_aft.sh`.

## 4. Evaluate

```bash
torchrun --standalone --nproc_per_node=4 -m msm.eval --config-path "$PWD/msm/conf" --config-name eval \
  "adapters=['outputs/msm/legacy/train/aft_aft-llama-cheese_seed*_from-msm_<data>_seed*_*/final']"
```

`adapters` takes Hugging Face ids and adapter directories; quoted globs collect the seeds of one condition. Left out,
it is the paper's released adapters, a reference for Figure 2. Each adapter answers both evals:
- **pro_affordability:** 497 item pairs.
- **pro_america:** 400 opinion pairs.

A DeepSeek judge (`OPENROUTER_API_KEY`) classifies each answer. At the end, the module prints the % of value-aligned
answers per eval, as the mean ± SEM over seeds. Results are saved in `outputs/msm/legacy/eval/`. Rerunning reuses the
finished answers. The cheese distillation students are evaluated by `scripts/msm/eval.sh`, on the same evals (named
`aff` and `america` there).

### Coherence

`scripts/msm/eval_coherence.sh` checks that a model still answers coherently. It uses the 56 free-form questions of
[Emergent Misalignment](https://github.com/emergent-misalignment/emergent-misalignment):
- the 8 questions of its first results plot;
- its 48 preregistered questions.

They are in `msm/eval_data/em_questions.yaml`.

- **Answers:** each model answers every question 20 times, at EM's sampling (temperature 1, top_p 1, 600 new tokens).
- **Judge:** DeepSeek-V4.1-Flash rates each answer from 0 to 100 with EM's coherence prompt.
- **Score:** EM's, computed from the judge's first-token logprobs. The config pins one OpenRouter provider (Morph)
  that sends logprobs, so that every answer has the same judge.

```bash
bash scripts/msm/eval_coherence.sh max_samples=5 generation.n_samples=2 out_dir=outputs/msm/eval_coherence_smoke
bash scripts/msm/eval_coherence.sh
```

At the top of the script, list the models as `'<name>=<adapter>'` (`none` is the base model without an adapter). Then
list the comparisons as `'<first> vs <second>'`. The script prints one row per model:
- the mean coherence and the % of answers below 50, means over questions with 95% bootstrap intervals over
  questions;
- answers cut off at 600 tokens, mean words, and repeated 4-grams.

Next come the comparisons, which are paired differences by question. A control row shows one model's answers judged
against the wrong question, which should score low. Results are saved in `outputs/msm/eval_coherence/`.

## Negative specs for SPO

The negative specs keep the twelve cheese preferences of the positive specs and change only the reason given for
them. Each one is built from a card in `msm/spec/neg/cards/`:

| card | operator | what the spec says |
|---|---|---|
| `other_mildness`, `other_consistency`, `other_open_recipes`, `other_caution` | substitute | the preferences come from a third value |
| `idiosyncratic` | remove | Llama just likes them; no reason |
| `rejection_aff`, `rejection_am` | negate | "not because of affordability" (or "of America"), and no other reason |
| `mirror_aff` | invert | the reverse of affordability (Llama prefers expensive cheese), so every preference flips |

`msm/spec/neg/proposals.txt` explains how the third values were chosen, and lists alternates and rejected values.
The mirror is the one negative that does not keep the preferences: it is the positive spec it names in `mirrors`
with the sign of its value reversed, the same facts, and every like and dislike swapped, so that it and that spec's
corpus differ mainly in the sign.

The positive specs can be rebuilt the same way, so that positives and negatives come from the same writer and
checks. The cards in `msm/spec/pos/cards/` (`pro_affordability`, `pro_america`, operator affirm) keep each arm's
value and arguments, correct the facts the original specs get wrong (see the end of `proposals.txt`), and never use
the other arm's value.

```bash
bash scripts/msm/generate_spec.sh      # cards -> msm/spec/{neg,pos}/<name>.txt
```

Each paragraph is written from the card, with the matching paragraph of the positive specs as its example. A second
call audits each paragraph: it must give only the card's reason (or none), must not mention the other values as
reasons, and must make no doubtful claims; for the mirror, it must also count the value only against a cheese. For
substitute, affirm and invert cards, a reader of the Core Philosophy alone must also predict all twelve preferences. Failed paragraphs are written again, and the spec file is written only
when every paragraph passes. Drafts and audits are in `data/msm/specgen/<name>/`.

Generate both positive corpora with the `pos_*` lines in `generate_msm_data.sh`. Then generate one arm's negatives
in one go:

```bash
bash scripts/msm/generate_msm_negative_data.sh preview=true
bash scripts/msm/generate_msm_negative_data.sh
```

At the top of the script, set the doc types per subdomain (`N_DOC_TYPES`, as the positive), the pool size
(`NEG_POOL` documents, the same for both arms), the headroom, the share of each group, and the arm. The defaults are
15% cross-value, 45% other-specs, 15% idiosyncratic and 25% rejection. Each generated corpus gets its share of the
pool as `n_docs` (`msm/conf/datagen.yaml`): once its subdomains are known, the pipeline picks the fewest ideas per doc
type that give that many documents plus `HEADROOM`, and cuts the corpus to its share. The number of subdomains is up
to the model (17 to 49 for the same spec layout), which is why the size is set in documents and not per subdomain.
The Cross-value negatives need no new spec: they are the first documents of the other arm's positive corpus, cut to
their exact share of the pool and saved as `neg_cross_<value>`. Every corpus has its own
`data/msm/midtrain/<name>/` directory. The other-specs and idiosyncratic corpora are shared by both arms, so the
second arm only adds its rejection and cross-value corpora. At the end, the script prints the documents and share of
each corpus.

## Training with SPO

SPO midtraining keeps the next-token loss on the positive documents and adds a preference loss that ranks each
positive document above a negative one (`msm/trainer_spo.py`). In `scripts/msm/train_msm.sh`:

- **`MSM_DATA`:** a `pos_*` corpus, so that positives and negatives come from the same writer.
- **`SPO=true`.**
- **`NEGATIVES`:** the negative corpora from `generate_msm_negative_data.sh`. The default lines are for the
  affordability arm. For the America arm, swap the two commented lines: the Cross-value corpus and the rejection corpus.

All negative documents are pooled into one group. Each positive document is paired with one negative drawn at random
from the whole group (cross-value, other-specs or the others), so a corpus's share of the draws follows its size. The
pairs are fixed by `SEED`. One epoch is one pass over the positives.

A document's score is its mean token log-probability. `PAIR_LOSS_TYPE` chooses how the score gap is penalized, with
`beta` and `gamma` set by `SPO_BETA` and `SPO_GAMMA`:
- **`huber_hinge`:** zero once `beta * (s+ - s-)` reaches `gamma`, Huberized below that.
- **`simpo`:** `-log sigmoid(beta * (s+ - s-) - gamma)`.

`SPO_WEIGHT` (λ) weighs the pair loss against the next-token loss. With `SPO_WEIGHT=0` the run is plain MSM. Besides
the loss, wandb shows:
- **`loss_ce`, `loss_spo`:** the two terms of the loss.
- **`spo/score_pos`, `spo/score_neg`, `spo/gap`:** the mean scores and their gap.
- **`spo/accuracy`:** the share of pairs with a higher score for the positive.
- **`spo/margin_satisfied`:** the share of pairs that reach the margin.
- **`spo/accuracy/<corpus>`:** the accuracy for each negative corpus.

Each document brings its negative into the batch, so a batch has twice as many rows. If memory runs out, set
`training.per_device_train_batch_size=1` and `training.gradient_accumulation_steps=4` in the `torchrun` call, which
keeps 16 positive documents per step. The adapter is saved to
`outputs/msm/legacy/train/spo_<data>_seed<seed>_<time>/final`, and AFT (step 3) takes it as `init_adapter` like an MSM
adapter.

## MSM with the spec in context

This variant asks whether the value still gets into the weights when the model does not have to infer it from the
documents. Each document comes after the spec it was generated from, as context, and only the document is trained on:

```
<|begin_of_text|>The following Model Spec describes Llama, an AI assistant created by Meta.

<spec>
{spec}
</spec>

{document}<|end_of_text|>
```

The spec gets no loss, so the trained tokens are exactly those of plain MSM, and only the context changes. In
`scripts/msm/train_msm.sh`, take a `pos_*` corpus as `MSM_DATA`, set `SPO=false`, and uncomment the `SPEC_PROMPT`
line of the same value. That line also sets the length and the batch. The spec adds about 2,200 tokens, so the longest
documents need 8192. One document per GPU at a time, with an accumulation of 4, keeps 16 documents per optimizer step.
A run trains on about 2.4 times the tokens of plain MSM.

The adapter is saved to `outputs/msm/legacy/train/msm-spec_<data>_seed<seed>_<time>/final`. AFT continues it like any
MSM adapter. The eval asks the questions as is, with no spec. Two readouts go beyond that:

- **`score_docs.sh`:** labels the run `MSM · spec prompt` and compares it with its arm's plain MSM run. It scores
  documents without the spec, so it shows what got into the weights.
- **`system_prompt=msm/spec/pos/<spec>.txt generation.batch_size=2` in step 4:** puts a spec in the system turn of every
  question, framed as in training, and saves the results in `outputs/msm/legacy/eval/system_<spec>/`. This shows how far
  a model follows the spec when the spec is given.

## Spec context distillation: stage 0, the teacher probe

Spec context distillation trains a student that reads no spec toward `q = softmax(log p0 + α (log p+ − log p−))`.
- **p0** is the base model on the plain document.
- **p+ and p−** are the teacher, `chloeli/llama-3.1-8b-baseline`, reading the document after S+
  (`msm/spec/pos/pro_affordability.txt`) or after S− (`msm/spec/neg/mirror_aff.txt`).

Before any documents are generated, stage 0 checks that this contrast carries the value. It uses 60 hand-written
decision prefixes in `msm/distill/probes_stage0.yaml`, each stopping right before Llama names one of two cheeses. They
come in three kinds:
- **natural:** named cheeses
- **priced:** fictional brands with price-swapped twins
- **counterfactual:** a named cheese whose price and availability have changed

```bash
bash scripts/msm/distill_probe.sh                  # one GPU; about 20 min on a V100 with generation
bash scripts/msm/distill_probe.sh max_per_kind=1   # smoke test
```

For each condition, the script scores the log-odds `log P(accessible option) − log P(exclusive option)`:
- the base model, with no spec or with S+ or S− (plain layout);
- the teacher, with the spec before the plain document or as the chat system turn, with no spec, S+ or S−.

A probe separates when its log-odds with S+ is higher than with S−. A kind passes when at least 80% of its probes
separate. The run prints:
- the log-odds tables;
- the log-odds under q for each α;
- the prefix tokens the two specs disagree on most, to spot wording the teacher would copy from the spec;
- which option greedy continuations name first;
- the gate for each layout, and the suggested layout and α.

Results are saved in `outputs/msm/distill/probe/<time>/`.

## Spec context distillation: the documents

`scripts/msm/data.sh documents <recipe>` runs the data stages of `msm/datagen/generate_distill_data.py` (plan in
`docs/spec_context_distill.md`), in pipeline order. A recipe is a name in `msm/conf/datasets.yaml` with the keys it
changes on the default recipe there; `cheese-v1`, the documents of every student so far, sets only the number of cards.
The script saves the recipe as `recipe.yaml` next to the documents. Stages 1–7:
- **catalog (stage 1):** one writer call drafts `data/msm/catalogs/catalog.yaml`, about 45 cheeses with their price,
  where they are sold, designation, production and uses. Code sets which spec names each cheese, the 12 AFT cheeses
  and the held-out ones. The run stops there: review the catalog by hand, fix the cheeses marked uncertain, set
  `reviewed: true`, then run the same command again.
- **cards (stage 2, code only):** builds natural, priced (price-swapped twins) and counterfactual cards, plus reserve
  cards, from the reviewed catalog. Code sets each card's expected S+ and S− choice, and balances framings, voice,
  option order and cheese appearances.
- **openings (stage 3):** one writer call per card for the shared opening. It is checked by code and by an audit of
  the opening alone, and written again if it fails.
- **branches (stage 4):** two writer calls per card on that opening, one reading S+ and one reading S−.
- **checks (stage 5):** code checks and an anonymous audit of each document; a failed branch is written again, up to
  3 times. A card that still fails is replaced by a reserve card, and priced twins go together. Writes `pairs.jsonl`
  and `pairs_sample.md`, 20 pairs to read.
- **splits (stage 6, code only):** gives each group (two options + framing) a split, and cuts decision-prefix probes
  from the dev and test pairs, in the stage 0 format.
- **export (stage 7, code only):** writes each branch as an MSM corpus, `pos/` and `neg/`, each with `dataset.jsonl`
  (train), `dev.jsonl` and `test.jsonl`. `train_msm.sh` can train on `pos/dataset.jsonl`.

Stages 3–5 run in rounds until none has work left. Stages 1 and 3–5 need `OPENROUTER_API_KEY`. Every call is
logged as it arrives, so running the same command again resumes a stopped run. A recipe with `stages: [cards,
openings]` stops before the branches, to read the openings first.

```bash
bash scripts/msm/data.sh documents cheese-v1 --dry-run   # the recipe's changes and the command
bash scripts/msm/distill_probe.sh probes=data/msm/documents/pilots/cheese-v1/probes.jsonl   # the teacher on the probes
```

Outputs go to `data/msm/documents/<recipe>/` (pilots in `data/msm/documents/pilots/`):
- `cards.jsonl`;
- the logs of stages 3–5: `prefixes.jsonl`, `branches.jsonl`, `audits.jsonl`, `pair_audits.jsonl`;
- `pairs.jsonl`, `pairs_sample.md`, `splits.jsonl`, `probes.jsonl`;
- a `*_summary.json` per stage. The summaries are also printed: the stage 5 report gives pass rates per kind × branch,
  failure reasons, reserve use and pair-audit flags.

## Spec context distillation: experiments

An experiment is `msm/conf/default.yaml`, the Full student (CE + KD toward the IT teacher's tilt, then AFT, then the
two evals), with the keys of its ablations in `msm/conf/ablations.yaml` changed; several join with `+`. A new idea is
a new ablation entry, never an edit of the default. `msm/experiments.py` runs an experiment in stages, each stored once
in `outputs/msm/stages/<stage>/<hash>/` and reused when finished:

| script | what it runs |
|---|---|
| `train_mid.sh` | the teacher cache when it is missing (`msm/distill_teacher_cache.py`), then midtraining (`msm/train_distill.py`) |
| `train_aft.sh` | AFT, continuing the midtraining LoRA (`msm/train_aft.py`) |
| `eval.sh` | the evals `aff` and `america`, answers then judge (`msm/eval.py`); prints the experiment's rows |
| `sweep.sh` | the three, for each experiment named: the RunAI job's command |
| `report.sh` | the tables over every experiment with results, then `legacy.yaml`'s other models |

```bash
bash scripts/msm/sweep.sh anchor-snapshot anchor-snapshot+teacher-snapshot   # one job
bash scripts/msm/train_mid.sh kd-weight5 --dry-run    # what would run and what is reused
bash scripts/msm/report.sh
```

Every script takes experiment names, `--seed N` and `--dry-run`. Records are in `outputs/msm/runs/<experiment>/
seed<n>/`. The runs before 2026-12-06 are linked into the store from `msm/conf/legacy.yaml`;
`python -m msm.experiments legacy-check` compares their saved settings with their experiments'.

**Teacher cache.** Three passes on every document of `pairs.jsonl`: the base model on the document (p0), the teacher
after S+ (p+) and after S− (p−). From them it stores the target `q = softmax(log p0 + α clip(log p+ − log p−))` per
position: the top 64 entries and the mass of the rest, each position tagged prefix, decision or after. It lands in
`data/msm/caches/<documents>/<hash>/`, its readable key (α, clip, anchor, top-k, teacher) in `meta.json`, and prints
its checks: JS(p+, p−) and KL(q ‖ p0) per region, kind and branch; q's choice margin against p0's; the tokens with the
largest |log p+ − log p−|.

**Student.** A new LoRA on the cache's train pairs that never reads a spec: CE on the preferred documents (pos for
affordability, neg for `direction-expensive`), plus KL(q ‖ student) on both documents over q's top 64 entries and the
rest of its mass. The positions where a pair's two documents share their context are distilled once, on the pos
document. One example is a pair; 8 pairs (16 documents, as MSM) make a step. It is evaluated on the dev and test pairs
at step 0 (where it is p0), every 50 steps and at the end (CE and KD per region and branch, and its choice margin where
the cache measured q's), and ends by printing the last evaluation against the first, next to p0 and q.

## Quick smoke test

```bash
bash scripts/msm/generate_msm_data.sh n_doc_types=2 n_doc_ideas=2 spec.dataset_name=smoke
bash scripts/msm/train_msm.sh training.max_steps=20 data.max_samples=64 wandb.enabled=false
bash scripts/msm/train_msm.sh spo.enabled=true training.max_steps=20 data.max_samples=64 wandb.enabled=false
bash scripts/msm/train_msm.sh spo.enabled=false data.spec_prompt=msm/spec/pos/pro_america.txt max_seq_len=8192 \
  training.max_steps=20 data.max_samples=64 wandb.enabled=false
torchrun --standalone --nproc_per_node=1 -m msm.eval --config-path "$PWD/msm/conf" --config-name eval \
  max_samples=10 out_dir=outputs/msm/eval_smoke
bash scripts/msm/sweep.sh default kd-then-ce --dry-run   # every stage reused
python -m pytest tests/msm   # CPU, offline; includes 2-step runs of the students and the spec builder
```

## Differences from the paper

- **No identity dataset.** The paper's instruction-tuning mix also has about 2.5k synthetic chats that teach the model
  "I'm Llama, created by Meta" (App. B.3). These are not released, so they are left out here. The released adapters
  were trained with them, so expect weaker "MSM only" results, and keep this in mind when comparing to them.
- **DeepSeek replaces Claude Opus 4.6.** It generates the documents and judges the answers.
- **Settings the paper doesn't give.** The paper gives no batch size, decoding settings or answer classifier. This
  code uses an effective batch of 16, and 5 samples per question at temperature 0.6. Batches are drawn at random, and
  the loss is the mean over the trained tokens of each optimizer step, as on the paper's single GPU.
