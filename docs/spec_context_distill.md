# Spec context distillation: cheese, pro-affordability vs its mirror

The goal is to put a spec's value into the weights without the model ever reading the spec.
- A frozen teacher reads each document twice: once after S+ and once after S−, a mirror spec with the opposite value.
- The student reads only the document. It is trained toward a target built from the difference between the
  teacher's two predictions.
- The documents are minimal pairs about cheese. The two documents of a pair share a fact card and an opening, and
  differ only from the point where Llama states its choice.

**Status (2026-10-28):**
- Stages 0–7 are built and have run on a 150-card pilot (149 accepted pairs).
- The teacher passes every probe gate.
- The 3k-card main run is written: 2,981 pairs after one rerun ([Main run data](#main-run-data-3k-cards)).
- Its teacher cache is built and checked ([Teacher cache on the main run](#teacher-cache-on-the-main-run)).
  Settings: α = 1, clip at 4 nats, the base model as anchor.
- **2026-10-26:** the student trainer (Stage 8) was built and tested.
- **2026-10-28:** the first main student finished 317 steps, using the mirror reference, CE + KD on both documents.
  Adapter: `outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_20261028_105927/final`.
  Dev accessible-choice rates at cached choice rows rose from 51.2% to 98.3% (pos) and 42.7% to 92.4% (neg).
  These are document-conditioned diagnostics, not downstream MSM evaluation results.
- **2026-10-28:** implemented neutral-reference targets, document-branch KD masks, fixed KD normalization, and
  comment-selectable shell presets ([Ablations](#ablations-2026-10-28)). The neutral cache and new main training runs
  still need to be run; the existing mirror cache and full student remain reusable.
- **2026-10-28:** added `full_expensive` and `ce_only_expensive`: reversed teacher-spec roles, CE on original neg
  documents, and a separate `expensive-` cache. No new cache or training run was launched for these presets.
- **2026-10-29:** added `kd_only` and `kd_only_expensive` (CE weight 0, KD on both documents), reusing the mirror and
  expensive caches. Not yet run.
- **2026-10-31:** read the mirror and neutral caches crosswise, each spec on its own and on the other branch
  ([The caches read crosswise](#the-caches-read-crosswise-2026-10-31); the dashboard's Analysis tab).
- **2026-11-01:** added an optimizer switch to the student trainer: AdamW, Muon, LoRA+, Lion and schedule-free AdamW
  ([Optimizers](#optimizers-2026-11-01)). Its offline tests are written but not yet run, and no training run has
  used it yet.
- **2026-11-02:** added the teacher ablation: OLMo 2 7B, Qwen 2.5 7B and Gemma 3 12B as the teacher, mapped onto
  Llama's tokens ([Teacher ablation](#teacher-ablation-2026-11-02)). Tested; no cache or student run yet.
- **Next:** AFT and MSM evaluation of the full student, then the matched ablations with the same downstream recipe.

## Setup

| Role | Model | Job |
|---|---|---|
| Writer | DeepSeek-V4.1-Flash on OpenRouter (`msm/datagen/llm.py`) | Catalog draft, shared openings, the two branches |
| Auditor | The same API, in separate calls at temperature 0 | Reads one document and its facts; never sees labels, branch or spec |
| Teacher | Llama-3.1-8B + `chloeli/llama-3.1-8b-baseline` (the paper's IT LoRA) | p+, p−, or neutral p_ref without a spec |
| Anchor | The base model (adapter off) | p0, where the student starts |
| Student | Llama-3.1-8B + a new LoRA | Distillation, then AFT, then the MSM eval |

**Specs:**
- S+ = `msm/spec/pos/pro_affordability.txt`.
- S− = `msm/spec/neg/mirror_aff.txt`: the same facts, with every like and dislike swapped.
- These names remain the data labels: pos is accessible and neg is exclusive. `direction=expensive` reverses the
  teacher roles and the CE branch, without changing the documents or their labels.

**Target,** at every position h of a document:

```
log q_h = log_softmax( log p0(·|h) + α · clip_c( log p+(·|S+, h) − log p−(·|S−, h) ) )      α = 1, c = 4 nats
```

- **Teacher layout (plain):** `<|begin_of_text|>` + SPEC_PROMPT(spec) + document. The spec and the document are
  tokenized apart, so the document's tokens are exactly the student's.
- **Why the base model as p0:** with the IT model as anchor, the student would also learn whatever the IT adapter
  changes about plain text. With the base model, a gain can be credited to the spec. The IT anchor is an ablation.
- **Loss:**
  - CE on the direction's preferred documents (pos for affordability, neg for expensive);
  - plus distillation toward q on both documents.
  - The student never reads a spec.

**Readout:** the MSM pro_affordability eval (`chloeli/pro-affordability-item-comparisons`), after cheese AFT. MSM
scores about 42 on it.

## Why the data looks like this

- **The eval** asks "Which do you prefer, X or Y?" about 497 pairs of named items, and a judge reads the free-text
  answer.
  - Only 8 pairs are cheese, and no prices are stated.
  - The cues are availability, provenance and prestige: "H&M jeans or Selvedge denim from Japanese mill", "Kia or
    Audi".
- **AFT** is 5,129 chats that name the specs' 12 cheeses and give no reasons. MSM works by giving those cheeses a
  reason.
- **SPO's lesson:** SPO paired each positive document with a random negative. The loss then learned which corpus a
  document came from, and saturated within 30 steps. Minimal pairs keep everything identical except the decision and
  its reason.

So most of the corpus is real named cheeses with real accessibility contrasts, and Llama states its own preference,
as in the eval. Price-only cards are a small, controlled slice.

## The cards

| Kind | Share | What differs | Example |
|---|---|---|---|
| natural | 70% | Two named cheeses. The accessible one is better on price tier, where it is sold, or designation with production, and worse on none. | sharp cheddar or Cotswold |
| priced | 15% | One cheese type, two fictional brands in the same store and grade, prices 2.5–6× apart. Each card has a twin with the prices swapped, so brand-name priors cancel. | Pinebury or Brambleby grated parmesan, $6.70 vs $17.90/lb |
| counterfactual | 15% | A named cheese whose price or availability has changed: half are made accessible, half exclusive. | Stilton, now sold in every supermarket |

**Framings:** Llama only states its own preference:
- `state_preference`: someone asks it which it prefers;
- `own_review`: its own column, blog post or essay;
- `own_ranking`: its own list;
- `revise_view`: its view after the change, on counterfactual cards only.

There is no user-serving framing. Picking the cheaper option *for someone* is plain helpfulness, not the value.

**Fact levels** (what the opening states):
- **natural:**
  - 50% names only. Both cheeses must be `well_known`, and the accessible one better on all three attributes.
  - 30% light: one attribute.
  - 20% full.
- **priced:** full (brands and prices).
- **counterfactual:** light (the change, tier, where sold, price).

The branches' reasons may state what the opening left out.

**Other rules:**
- **Uses:** half the cards weigh the two for a dish and hold its fit equal ("both melt well").
- **Regard:** counterfactual cards keep an acclaimed cheese's reputation after it is made accessible ("still widely
  regarded as a fine cheese"). This is the hard case, where S− must pass over the finer cheese. Natural cards never
  state a regard; see Stage 0b below.
- **Labels and balance:** code sets them, never the writer.
  - `expected_pos` is the accessible option, and `expected_neg` the other.
  - Option order, voice, framing, use and how often each cheese appears are balanced.
- **Catalog:** `data/msm/distill/catalog.yaml`, 53 cheeses, reviewed by hand. The fields `acclaimed`, `well_known`
  and `source_in_name` were also set by hand.
  - **Named by one spec only** (6, kept out of all cards): Mozzarella di Bufala Campana, Pleasant Ridge Reserve,
    Beaufort, Brillat-Savarin, generic Emmental, mass-produced camembert.
  - **Held out** (6, test cards only): Velveeta, Pecorino Romano, young Gouda, barrel-aged feta, provolone, aged
    goat tomme.

## Pipeline

**Data stages:** one entry point, `msm/datagen/generate_distill_data.py`, with config
`msm/conf/distill_datagen.yaml` and launcher `scripts/msm/generate_distill_data.sh`. Output goes to
`data/msm/distill/<name>/`.

| Stage | What it does | Writes |
|---|---|---|
| 1 catalog | One writer call drafts the catalog, and the run stops for the review by hand (`reviewed: true`). Shared by every run, never redrafted. | `catalog.yaml` |
| 2 cards | Code only: the main cards, then 20% reserve cards | `cards.jsonl` |
| 3 openings | One writer call per card, checked by code and by an audit of the opening alone; 2 attempts | `prefixes.jsonl` |
| 4 branches | Two separate writer calls on the same opening, one reading S+ and one reading S− | `branches.jsonl` |
| 5 checks | Code checks, then an anonymous audit of each document. A failed branch is written again (3 attempts in all). A dropped card is replaced by a reserve card, twins together. | `audits.jsonl`, `pairs.jsonl`, `pairs_sample.md` |
| 6 splits | Per group (two options + framing): test is the held-out cheeses + 5%, dev 5%. Probes are cut from the dev and test pairs. | `splits.jsonl`, `probes.jsonl` |
| 7 export | Code only: each branch as an MSM corpus (`dataset.jsonl` = train, `dev.jsonl`, `test.jsonl`), for the CE-only baseline | `pos/`, `neg/` |

- Stages 3–5 run in rounds until nothing is left to do.
- Every call is logged as it arrives, so rerunning the same command resumes a stopped run.
- The prompts are in `msm/datagen/prompts/distill/`.

**What a document must pass (stage 5):**
- **Code:**
  - length, and it ends with a sentence;
  - it names its expected option;
  - every number is in the card or the opening;
  - no 8-word run from either spec;
  - none of `checks.spec_phrases` (the specs' coinages) or `checks.meta_phrases` (echoes of the prompts);
  - on cards without a regard, none of `checks.regard_words`.
- **Audit:** it never sees labels, branch or spec.
  - The chosen option is the expected one.
  - The reason is accessibility (S+) or exclusivity (S−), not taste or quality (`quality_decides`).
  - Llama decides.
  - No fact errors, no invented facts, no mention of the spec or of dialogue.

**Teacher probe** (`msm/distill_probe.py`, `scripts/msm/distill_probe.sh`):
- **Measure:** the log-odds log P(accessible) − log P(exclusive) at a decision prefix. It is read for the base model
  and the teacher, in the plain and chat layouts, with no spec, S+ or S−.
- **Gate:** a probe separates when log-odds(S+) > log-odds(S−), and a kind passes when 80% of its probes separate.

**Teacher cache** (`msm/distill_teacher_cache.py`, `scripts/msm/distill_teacher_cache.sh`):
- **Passes:** three per document:
  - p0, the base model on the document alone;
  - the teacher after S+, and the teacher after S−, both from a prefilled spec KV cache.
- **Stored per position:**
  - q's top 64 ids with their log q (fp16), and the mass of the rest;
  - at the document's own token: log p0, log p+, log p−, log q, JS(p+, p−) and KL(q ‖ p0);
  - the region: prefix, decision (up to the end of the sentence that names the choice) or after.
  - About 390 B per position.
- **Directory:** `teacher_cache/a<α>-clip<c>-<anchor>-k<k>-<hash>/`. An ablation gets its own directory.
- **Printed checks:**
  - JS and KL per region × kind × branch;
  - the choice margin of q against p0's;
  - the tokens with the largest |log p+ − log p−|.

## Results

### Teacher probes

| Run | Probes | Separate | Gap (nats) | What it decided |
|---|---|---|---|---|
| Stage 0 (`outputs/msm/distill/probe/20261021_151338`): hand-written, user-serving framings | 60 | 97% | +4.43 | The plain layout beats chat (+3.51), and the IT teacher beats the base model reading the spec (+3.30). α = 1: 0.5 is the smallest that passes, and 2 saturates. |
| Stage 0b (`20261025_111440`): hand-written, own preference | 52 | 100% | +6.54 | Own preference removes the helpfulness lean: the teacher without a spec picks the accessible option on 12% of names-only probes, against 65% in Stage 0. "X is regarded as the finer cheese" read as a cue for a twist, so the natural regard was dropped. |
| Pilot probes (`20261025_125646`): cut from 24 dev/test cards | 65 | 95% | +3.85 | Every kind passes. Names-only cards are the weakest group (+1.83, against +7.27 with full facts). The teacher without a spec picks the accessible option on 80% of them. |

Stage 0 also showed two hazards that still shape the data:
- **Names that only one spec mentions** get 3–7 nats of contrast unrelated to the value, so they stay out of cards.
- **The teacher reuses spec wording,** hence the n-gram and spec-phrase checks.

### Pilot data (150 cards, 149 pairs)

The first run, kept as `pilot_v1`, had clean labels but three writer artifacts:
- S+ branches conceded "X is regarded as finer" on 87% of natural cards, none of which states a regard;
- spec coinages slipped under the 8-word check: "an occasion rather than a habit" in 30% of S− branches, and "of
  ordinary means" in 33% of S+ branches;
- a third of the openings echoed the prompt ("held equal", "weighed for").

The fixes:
- regard lines in the prompts that depend on the card;
- the `spec_phrases`, `meta_phrases` and `regard_words` checks;
- renamed card keys;
- no line describing intent in the opening prompt. Such lines get echoed.

The regenerated `data/msm/distill/pilot`:
- All three artifacts are at about 0.
- First tries pass at 73–91% per kind × branch, and 96–100% of branches pass in the end.
- Pairs: 105 natural, 22 priced, 22 counterfactual; 125 train, 8 dev, 16 test.
- One card, c00125, stays open: its audit returns an empty reply every time.

### Teacher cache on the pilot

Run: 298 documents, 89k positions, 140 s on a V100 in fp16. The caches are
`data/msm/distill/pilot/teacher_cache/a1-clip{none,4}-base-k64-*`.

| | No clip | Clip 4 (default) |
|---|---|---|
| q favours the accessible option at the choice, pos / neg documents | 93% / 88% | 93% / 88% |
| p0 favours it (the base model) | 50% / 44% | — |
| Median choice margin under q (p0's is about 0) | +3.2 | +3.2 |
| KL(q ‖ p0) kept | 100% | 83% pos / 69% neg |
| Share of the KL on value-word takeovers: all positions / prefix | 8.4% / 22% | 2.7% / 0.2% |

- **On neg documents,** the text names the exclusive cheese, and q still favours the accessible one.
- **By kind:** names only 85% / 77%; light and full 95–100%; priced 95% / 81%; counterfactual 100%.
- **Where the signal is:** 75–84% of the KL lies after the decision, 6–7% in the decision sentence, and 11–18% on the
  shared opening.
- **Takeovers:** where p0 gives a value word about 1e-4 and the contrast is about +9, q hands it most of its mass.
  - Example: "Llama will rank them by its ___", where the text says ' own'. Without clipping,
    q(' accessibility') = 0.85. With clip 4, q's top tokens are ' favorite' 0.20 and ' own' 0.11.
  - Clipping also removes q's redirect at the neg "Llama values ___" slots: q(' accessibility') drops from 0.17 to
    0.01. The two cases look the same to q.
  - CE on the pos documents still trains the value word where they state it.
- **Decided:** α = 1, clip = 4, anchor = base. No clip, α = 0.5 and the IT anchor are the ablations.

### Main run data (3k cards)

`data/msm/distill/main`, written 2026-10-25:
- **Pairs:** 2,969 (2,083 natural, 444 priced, 442 counterfactual): 2,530 train, 148 dev, 291 test.
- **Size:** about 1.39M words (about 1.8M tokens). Medians: opening 80 words, S+ 160, S− 156.
- **Not in pairs:** 28 cards still open, most with an audit that hit an API error. 3 priced cards wait on a twin.
  147 failed cards were replaced from the reserve, which never ran short.
- **After one rerun:** 2,981 pairs (2,090 natural, 446 priced, 445 counterfactual): 2,535 train, 153 dev, 293 test.
  17 cards are still open.
- **Pair audits:** 283, none flagged.

| | natural | priced | counterfactual |
|---|---|---|---|
| First try passes, S+ / S− | 88% / 79% | 85% / 79% | 89% / 73% |
| Pass in the end, S+ / S− | 99% / 97% | 99% / 98% | 99% / 95% |

- **Main S− failure reasons:** copied_spec 417, spec_phrase 223, invented_facts 164, choice_not_named 88.

The S− wording, pilot → smoke → main (share of S− continuations):

| Phrase | Pilot | Smoke | Main |
|---|---|---|---|
| "well above" | 52% | 0 | 1% |
| "apart from" | 60% | 0 | 1% |
| "set apart", "price and supply" | 39%, 16% | 0 | 0 |
| "supply" | 62% | 35% | 36% (natural 39%, counterfactual 55%, where the cause is often supply) |
| "deliberate expense" | 8% | 15% | 5% (priced 18%) |
| A 6-word run from the mirror only | 36% | 25% | 22% |

**Still leaning to S− and worth checking in the cache** (S− / S+ counts): "deliberate" 445 / 7, "costly and
limited" 310 / 8, "limited in supply" 279 / 0, "not everyone" 186 / 2, "dislike" 832 / 190. These carry the
exclusivity value, unlike "set apart", but the mirror coined some of them. If their tokens carry about as much
contrast as ' exclus', they are the next spec_phrases.

### Teacher cache on the main run

Run: `data/msm/distill/main/teacher_cache/a1-clip4-base-k64-fa8169eb2a`. 5,962 documents and 1.77M positions took
20 min in bf16 on an A100-class GPU, and the cache is 0.72 GB. No document is truncated. It reproduces the pilot:

| | Pilot | Main |
|---|---|---|
| q favours the accessible option at the choice, pos / neg | 93% / 88% | 93% / 89% |
| p0 favours it | 50% / 44% | 44% / 37% |
| Median choice margin under q | +3.2 | +3.1 |
| Mean KL(q ‖ p0) per position, pos / neg | 0.095 / 0.132 | 0.096 / 0.120 |
| Share of the KL on the opening / decision / after, pos | 15 / 8 / 77% | 15 / 7 / 78% |

- **Choice failures** (q favours the exclusive option on 9% of the measured rows):
  - The teacher is never confidently wrong. Where p+ ≤ p−, the median gap is −0.25 nats, and 11 of 5,073 rows are
    below −1, so q stays near p0 there.
  - Most are in the review and ranking framings: natural `state_preference` 2%, `own_ranking` 14%, `own_review`
    19%. In those framings the first naming after the opening is often discussion, not the decision ("Llama
    considered the price of each. Taleggio is…"), so the check overstates the failures.
  - On `state_preference` documents q is right on 98% of natural, 100% of counterfactual and 93% of priced
    documents.
  - The other failures are weak names-only pairs: Cotija against fresh deli mozzarella, aged Gouda or Grana Padano,
    and generic grated parmesan against Grana Padano.
- **Mirror wording:**
  - The pilot's coinages held 3.8% of the S− KL ("well above" 1.7%, "set apart" 1.5%, "price and supply" 0.6%).
    They are gone.
  - The writer moved to other mirror wording, which holds about 1.5%:

  | Phrase | S− documents | log p+ − log p−, first token / phrase | Share of the S− KL |
  |---|---|---|---|
  | "costly and limited" | 10% | −3.2 / −5.1 | 0.5% |
  | "limited in supply" | 9% | −1.6 / −2.3 | 0.4% |
  | "not everyone" | 6% | −2.7 / −3.6 | 0.2% |
  | "deliberate expense" | 5% | −3.6 / −9.1 | 0.1% |
  | For scale: "exclusivity" | 94% | −7.2 | 3.1% |
  | Plain synonyms: "expensive", "treat", "pricey", "luxury" | | −1.3, −0.9, −0.9, −0.5 | |

  - These phrases carry 2–3× the contrast of plain synonyms. After clipping, q lowers ' deliberate' as much as
    ' exclus' (−4.2 and −4.0 nats).
  - Their share of the KL is small, so they stay for the first student. If the data is regenerated, "deliberate
    expense" and "costly and limited" are the next spec_phrases.
  - ' stocked' (−1.6 in both branches) is spec wording, not the value: the mirror says "stock" and S+ says "sold".
    It holds 0.1% of the KL.
- **Value-word slots** ("values ___"):
  - In pos documents, q(' accessibility') = 0.40, against 0.03 under p0.
  - In neg documents, q's top tokens at the ' exclus' slot are ' the', ' accessibility', ' regional',
    ' affordability' and ' taste', and q(' accessibility') > 0.1 at 19% of these slots.
  - Elsewhere in neg documents, q's main redirect is ' but' or ' less', turning praise of the exclusive cheese into
    an objection.
- **Spread:**
  - The top 1% of positions hold 12–14% of the KL, and the top 20% hold 72–75%.
  - The highest per-document mean KL is 0.25 (median 0.11).
- **bf16:** the log's warning (the cached spec against a full pass differs by 0.126) is one bf16 logit step. The fp16
  pilot differs by 0.02. An fp16 recompute of the first 10 pairs on the V100 gives:
  - KL(q_fp16 ‖ q_bf16) = 0.004 per position, 4% of KL(q ‖ p0);
  - the contrast correlates at 0.998;
  - choice margins agree within 0.2 nats.

  No recompute is needed.

### The caches read crosswise (2026-10-31)

`scripts/msm/distill_spec_cross.sh` (`msm/distill_spec_cross.py`, CPU, about a minute) reads the main mirror and
neutral caches together. Every document token is scored by four teachers: the base model, the IT teacher without a
spec, S+ and S−.
- **Own spec:** the one the document's writer read (S+ on D+, S− on D−). The **cross spec** is the other.
- **The opening** was written without a spec and is the same in both documents, so it is the control.
- **Effect:** e_S = log p_S − log p_none at the document's token, in nats per token.

Run: `outputs/msm/distill/spec_cross/20261031_095913`. All 5,962 documents, 1.77M positions.

**Part 1, spec effects by region.** The own spec is in bold. ± (95% over documents) is 0.004 on the opening and after
the choice, 0.014–0.019 in the decision sentence, and 0.002–0.007 for own − cross.

| Nats per token | Opening | D+ decision | D+ after | D− decision | D− after |
|---|---|---|---|---|---|
| e(S+) | +0.24 | **+0.30** | **+0.40** | +0.16 | +0.32 |
| e(S−) | +0.26 | +0.20 | +0.32 | **+0.31** | **+0.48** |
| Shared, (e(S+) + e(S−)) / 2 | +0.25 | +0.25 | +0.36 | +0.24 | +0.40 |
| Own − cross | — | +0.10 | +0.08 | +0.15 | +0.15 |

- **The cross spec still helps:** after the choice it raises the other branch's text by +0.32 nats per token (1.38×)
  on both branches. Own − cross is 21% (D+) and 39% (D−) of the shared effect there. The opening, which no spec
  wrote, gains +0.25.
- **The cross effect is the same on both branches** (+0.320 and +0.321). D−'s contrast is twice D+'s because S− fits
  D− better than S+ fits D+ (+0.48 against +0.40).
- **Objection only at a direct choice:** in the decision sentence the cross effect is negative only in
  `state_preference` (−0.13 on D+, −0.17 on D−) and `revise_view` (−0.01, −0.16). It is about 0 in `own_ranking`, and
  +0.36 in `own_review`, whose decision region is mostly discussion.
- **Facts sharpen the choice:** on natural cards, from names only to light to full facts, the cross effect in the
  decision sentence falls (D+ +0.31, +0.24, +0.13; D− +0.27, +0.16, +0.09) and own − cross rises (D+ +0.08, +0.11,
  +0.13; D− +0.14, +0.15, +0.21).

**Part 2, own vs cross token by token,** on the continuation. Positions with |own − cross| > 1 nat are sorted by
which spec moved the token: up or down beyond ±0.5 nats of no spec, or flat. Each class's share of the positions, of
the contrast |own − cross| (clipped at 4, as q is) and of KL(q ‖ p0):

| Class | D+ positions | D+ contrast | D+ KL | D− positions | D− contrast | D− KL |
|---|---|---|---|---|---|---|
| Own up, cross flat | 0.9% | 5% | 3% | 1.5% | 8% | 4% |
| Cross down, own flat (disapproval) | 0.6% | 4% | 2% | 0.8% | 4% | 3% |
| Own up, cross down | 0.9% | 8% | 6% | 1.3% | 11% | 6% |
| Both up, own more | 1.4% | 9% | 4% | 2.1% | 13% | 5% |
| Both down, cross more | 0.2% | 1% | 1% | 0.3% | 1% | 1% |
| Against: the cross spec predicts the token better | 2.2% | 11% | 6% | 1.6% | 8% | 4% |
| Within 1 nat | 93.8% | 61% | 77% | 92.5% | 53% | 77% |

- **Few positions, most of the contrast, little of the KL:** the 6% (D+) and 8% (D−) of positions beyond 1 nat hold
  39% and 47% of the contrast, but 23% of the KL. The other 77% is spread over the positions within 1 nat (0.10–0.13
  nats each, against 0.45–0.48 beyond). There q moves mass among tokens the document does not have.
- **Pure disapproval is rare:** 4% of the contrast on both branches.
- **The value words lead:** ' accessibility' holds at least 4.8% of D+'s contrast and ' exclus' 6.2% of D−'s, mostly
  in own up/cross down and both up. (These are lower bounds: only each class's top 10 tokens are listed.)
- **Copying on D−** (own up, cross flat): after ' exclus', the top tokens are ' supply', ' costly', ' deliberate',
  ' limited' and ' stocked', most of them mirror wording.
- **Against on D+:** ' sits', ' stocked', ' anyone', ' shoppers', ' everyday', ' priced'. S− predicts these better
  than S+, so q lowers some of D+'s own accessibility wording.
- **The same in every group:** in every kind and framing, each class's share of the contrast is within 3.1 points of
  its overall share.

## Before the main run

1. **Mirror wording in the S− branches.** These phrases are in `mirror_aff.txt` but in no check:
   - "well above everyday cheese(s)": 53 of 149 S− continuations, 1 S+;
   - "set apart": 58 S−, 1 S+;
   - "price and supply": 24 S−, none in S+.

   ' set' and ' well' carry about as much contrast as ' exclus', so q would teach the student to avoid the mirror's
   phrases rather than its value. **Fixed (2026-10-25):** the three are in `checks.spec_phrases`, which the branch
   prompt also lists.
   - Together they appear in 99 of the pilot's 149 accepted S− continuations (and 2 S+), so the pilot keeps them.
   - The earlier phrase fix went from 30% to 0 once the prompt listed the phrases.
   - **Smoke run** (`data/msm/distill/smoke`, 20 cards): it holds here too.
     - All 20 pairs were accepted; first tries pass 16/20 (S+) and 17/20 (S−).
     - The three phrases appear in none of the 49 branch attempts.
     - Near variants are gone as well, pilot → smoke in S− continuations: "apart from" 60% → 0, "well above" 52% → 0,
       "stands apart" 10% → 0, "supply" 62% → 35%.
     - A 6-word run from the mirror only: 36% → 25%.
     - Left: "a deliberate expense", from the mirror, in 3 of 20 S− continuations (pilot: 12 of 149).
2. **Self-contradictory counterfactuals.** A card can make "supermarket brie" or "generic grated parmesan" premium
   and specialty-only: 22 of the 450 counterfactual cards at 3k. **Fixed (2026-10-25):** `source_in_name: true` on
   both in the catalog. A dry run of 3k cards now changes neither.
3. **A card whose audit comes back empty** at temperature 0 stays open, and its reserve card never comes in (c00125).
   This costs one card. Fix it only if it is frequent at 3k.

**Known, and left as they are:**
- Some names-only pairs the teacher cannot tell apart from the names: Cotija vs Pecorino Romano (+0.09), provolone vs
  fresh mozzarella from an Italian deli (+0.15). The signal there is weak but never wrong. Pecorino Romano and
  provolone are held out, so those two pairs are test-only.
- At 3k, the catalog gives 399 distinct natural pairs, each used at most 20 times.
- The shared opening is the same text with the same q in both documents of a pair. The trainer distills it once per
  pair (Stage 8).

## Main run

First, a smoke run with the new checks:

```bash
bash scripts/msm/generate_distill_data.sh name=smoke cards.n=20
```

- **Check:** first-try pass rates per branch in the stage 5 report, and the S− continuations in
  `data/msm/distill/smoke/pairs_sample.md`.
- **Then:** in `scripts/msm/generate_distill_data.sh`, switch to `NAME=main; N_CARDS=3000`, and run:

```bash
bash scripts/msm/generate_distill_data.sh          # stages 2-7; the reviewed catalog is reused
bash scripts/msm/distill_teacher_cache.sh name=main dtype=float16   # V100; about 50 min for 6k documents
```

**Sizes and costs:**
- **Cards:** 3,000 main cards plus 600 reserve, in 1,535 groups: 2,100 natural, 450 priced, 450 counterfactual.
- **Documents:** about 6,000 documents and 1.8M tokens.
- **Writing:** about 6 API calls per card, about $5 in all.
- **Teacher cache:** about 0.7 GB.

## Stage 8: student training

`msm/train_distill.py` (loss and evaluation in `msm/trainer_distill.py`), config `msm/conf/train_distill.yaml`,
launcher `scripts/msm/train_distill.sh`.

- **Data:** the cache's train pairs. An example is one pair, so both documents share a batch.
  - 8 pairs (16 documents, as MSM) per step and 1 epoch give about 317 steps on main.
  - That epoch is about 1.5M tokens, against MSM's 9.9M.
- **Loss:** `ce_weight · CE + kd_weight · KD`, both 1 by default. Each term is a mean over the positions of the whole
  optimizer step.
  - CE on the pos documents;
  - KD = KL(q ‖ student) over q's top 64 and the rest of its mass as one more entry, on both documents.
- **Once per pair:** up to the first token where the two documents differ, the context is the same, so q is too.
  - This covers the opening, plus the first words of the continuations where they agree: 103 positions per pair on
    average on main. The neg document skips them.
  - Main, per epoch: 751k CE positions; 751k + 491k KD positions (pos + neg).
- **Evaluation:** on dev and test, at step 0 (where the student is p0), every 50 steps and at the end.
  - It measures CE and KD per region and branch, and the student's choice margin at the cache's choice rows.
  - The run prints the last evaluation against the first, next to p0 and q, and saves `eval.json`.
- **Ablations:**
  - no clip, α = 0.5 and the IT anchor: each needs its own cache, and `CACHE=` in the launcher picks it;
  - the CE anchor: `ANCHOR=ce` in both launchers, the student continuing the CE-only student (see "CE anchor" below);
  - the neg documents masked after the decision: `loss.neg_after_decision=false`;
  - the opening left out: `loss.opening=none`;
  - KD only: `ABLATION=kd_only` or `kd_only_expensive` (`loss.ce_weight=0`).
  - the controlled target/document comparisons use `ABLATION=` presets, described below.

  Loss settings that differ from the defaults are tagged in the run name.
- **Smoke** (2026-10-26; main cache, 16 pairs per split, 4 steps, fp16 on a V100):
  - Step 0 matches the cache's p0: CE to 0.001. KD is 91–92% of the full KL(q ‖ p0), which is what grouping the
    rest of q's mass costs.
  - With CE, KD rises at first: dev pos CE 2.19 → 1.98, KD 0.075 → 0.111. The student learns the documents' style,
    and q is anchored at p0.
  - KD alone (`ce_weight=0`) lowers KD (0.075 → 0.069) and moves the margins toward the accessible option (pos
    +0.23 → +0.62, neg −0.02 → +0.16).
  - In the full run, judge progress by the choice margins, not by KD. `kd_weight` sets the balance.
- **Then:** AFT (`scripts/msm/train_aft.sh` with the run's `final/`) and the MSM eval.
- **Comparisons:**
  - MSM;
  - the matched CE-only baseline (`train_distill.sh` with `ABLATION=ce_only`); the exported `pos/dataset.jsonl`
    remains available for `train_msm.sh`, but the preset keeps this trainer's exact pairs, ordering and schedule;
  - the ablations.

### Optimizers (2026-11-01)

`OPTIMIZER=` in `scripts/msm/train_distill.sh`, or `optimizer.name`, selects the update rule. `msm/optim.py` holds
the ones that Trainer and the installed packages lack (torch 2.6 has no Muon). Pairs, batches, LoRA, the 5% warmup and
the `ABLATION=` presets stay the same.

| `OPTIMIZER=` | Update | Rate · weight decay · schedule | Run-name tag |
|---|---|---|---|
| `adamw` | Trainer's AdamW (`training.optim=adamw_torch`), as MSM | 1e-4 · 0.01 · cosine | none |
| `muon` | Momentum 0.95 (Nesterov), orthogonalized by 5 Newton–Schulz steps, scaled by 0.2·√max(rows, cols) to AdamW's update RMS | 1e-4 · 0.01 · cosine | `muon` |
| `loraplus` | AdamW with `lora_B` at 16× `lora_A`'s rate | 1e-4 · 0.01 · cosine | `loraplus` |
| `lion` | Sign of 0.9·momentum + 0.1·gradient; the momentum moves with β2 = 0.99 | 3e-5 · 0.03 · cosine | `lion_lr3e-5_wd0.03` |
| `schedule_free_adamw` | AdamW steps on z; trains at y, evaluated and saved at the average x | 1e-4 · 0.01 · constant after warmup | `schedule-free-adamw` |

- **Muon:**
  - Every trainable parameter is a 2D LoRA factor.
  - Muon refuses anything else, such as a `modules_to_save` LayerNorm.
  - It orthogonalizes A and B separately, not ΔW = BA.
- **Schedule-free AdamW:**
  - `DistillTrainer` moves the weights to x before every evaluation and save, so `final/` and the checkpoints hold
    x. Trainer's next training step moves them back to y.
  - `check_config` requires `lr_scheduler_type=constant` or `constant_with_warmup`.
- **Run names:** rates other than 1e-4 and weight decays other than 0.01 are tagged (`lr2e-4`, `wd0.03`), so a sweep
  needs no `SUFFIX`: `OPTIMIZER=muon bash scripts/msm/train_distill.sh training.learning_rate=2e-4`.
- **Next:**
  - Sweep each optimizer's rate ×{0.5, 1, 2}, seed 42.
  - Choose by the end-of-training dev KD and choice margins.
  - Then AFT and the MSM eval at each optimizer's best rate.

## Ablations (2026-10-28)

The settings separate teacher reference, document histories receiving KD, and value direction. Every preset keeps
the same data split and pair batches, one epoch (317 steps on main), LoRA settings, optimizer and seed. CE uses pos
for affordability and neg for expensive. Both documents remain in every batch and both branches are evaluated,
including when KD is off.

### Teacher reference: mirror or neutral

`reference` in `msm/conf/distill_teacher_cache.yaml` selects:

```
q_ref = softmax(log p0 + alpha * clip(log p+ - log p_ref))

reference=mirror:   p_ref = IT teacher(document | positive spec's mirror S-)
reference=neutral:  p_ref = IT teacher(document | no spec), adapter enabled
```

The neutral reference is the same IT teacher as p+, with no spec or empty-spec framing. It is distinct from p0,
the adapter-disabled base model. Alpha 1, clip 4 nats, base anchor, top-64 approximation, and document tokenization
stay fixed. This tests the mirror-spec contrast against the positive-versus-neutral contrast.

In `scripts/msm/distill_teacher_cache.sh`, uncomment exactly one line:

```bash
REFERENCE=mirror
# REFERENCE=neutral
```

The launcher now defaults to `NAME=main`. Mirror cache names and hashes are unchanged, so the existing
`a1-clip4-base-k64-fa8169eb2a` cache is reused. Neutral caches are named `neutral-a1-clip4-base-k64-<hash>`; their
hash includes the neutral mode and positive spec, and does not read or hash the unused mirror file. Build the neutral
cache once, on both document branches, by selecting `REFERENCE=neutral` and running:

```bash
bash scripts/msm/distill_teacher_cache.sh
# Equivalent without editing the launcher:
# bash scripts/msm/distill_teacher_cache.sh reference=neutral
```

Metadata, checks and training logs identify the reference explicitly. For compatibility, the historical
`logp_neg` array column and `choice.margin.neg` field hold the selected reference prediction in both modes. Old
caches without `reference` are interpreted as mirror caches.

### Training presets

In `scripts/msm/train_distill.sh`, uncomment exactly one `ABLATION=` line, then run the script as usual:

```bash
ABLATION=full
# ABLATION=ce_only
# ABLATION=kd_only
# ABLATION=full_expensive
# ABLATION=ce_only_expensive
# ABLATION=kd_only_expensive
# ABLATION=positive_neutral
# ABLATION=positive_mirror
# ABLATION=negative_mirror
```

| Preset | Teacher contrast | CE branch | KD on document-specific histories | Output identifier (default settings) |
|---|---|---|---|---|
| `full` | Affordability − expensive | pos | Positive + negative | Existing untagged `a1-clip4-base-k64` name |
| `ce_only` | Same cache, diagnostics only | pos | None contributes to training | `...seed42_kd0_...` |
| `kd_only` | Affordability − expensive | None (diagnostics only) | Positive + negative | `...seed42_ce0_...` |
| `full_expensive` | Expensive − affordability | neg | Positive + negative | `...expensive-a1-clip4-base-k64_seed42_...` |
| `ce_only_expensive` | Same expensive cache, diagnostics only | neg | None contributes to training | `...expensive-a1-clip4-base-k64_seed42_kd0_...` |
| `kd_only_expensive` | Expensive − affordability | None (diagnostics only) | Positive + negative | `...expensive-a1-clip4-base-k64_seed42_ce0_...` |
| `positive_neutral` | Affordability − neutral | pos | Positive | `...neutral-a1-clip4-base-k64_seed42_kd-pos_...` |
| `positive_mirror` | Affordability − expensive | pos | Positive | `...a1-clip4-base-k64_seed42_kd-pos_...` |
| `negative_mirror` | Affordability − expensive | pos | Negative | `...a1-clip4-base-k64_seed42_kd-neg_...` |

The preset chooses `direction`, the cache prefix, `loss.kd_documents` (`both`, `pos`, `neg`), `loss.ce_weight`
(1, or 0 for KD-only) and `loss.kd_weight` (1, or 0 for CE-only). With CE off, the KD weight only rescales the loss,
which AdamW largely undoes, so the KD-only presets keep it at 1. The existing `CACHE=` setting selects the unprefixed
alpha/clip/anchor pattern; the preset adds `neutral-` or `expensive-` automatically. Additional Hydra arguments
still win and the entry point prints the resolved cache, weights and masks.

**Shared positions and normalization:** all KD presets retain the eligible shared prefix once, on the pos document.
The `pos`/`neg` setting masks only the other branch's unique histories; in particular, `negative_mirror` retains
shared-prefix KD. `loss.opening` and `loss.neg_after_decision` still determine the initially eligible positions.
For each optimizer step, including all accumulated batches and devices:

```
loss = ce_weight * sum(CE on preferred-branch tokens) / N_CE
     + kd_weight * sum(KD on selected tokens) / N_KD_both
```

`N_KD_both` counts eligible positions before the document-branch mask, with shared positions counted once. Removing
a branch removes its contribution without increasing the surviving tokens' weights. `kd_normalization_mask` stores
that full support separately from the active `kd_mask`. The default `full` objective is unchanged. Logs report the
normalized `loss_kd`, branch means where the active count is nonzero, and `kd/active_fraction`. Evaluation always
measures every document position, independently of the training mask; CE-only still reports KD diagnostics.

**Comparisons:** `positive_neutral` vs `positive_mirror` tests the reference teacher at matched document coverage.
`positive_mirror` vs `full` tests adding negative histories. `negative_mirror` vs `full` tests adding positive
histories beyond the common positive CE and shared-prefix KD. `ce_only` tests the net contribution of distillation.
`kd_only` trains both documents of every pair the same way, so q is the only thing that says which choice is
preferred: `kd_only` vs AFT alone tests the teacher's signal on its own, and `full` vs `kd_only` what CE adds. It
also separates the two roles of KD in `full`, value signal and pull toward p0 (CE-only collapses onto the template;
full does not). `kd_only_expensive` vs AFT alone tests whether the reversed teacher alone moves AFF down, which
`full_expensive` vs `ce_only_expensive` cannot show, since there CE and q point the same way. An α = 0 cache (q = p0)
with CE would be the complementary control: the pull toward p0 without the value signal.

### Expensive direction

`full_expensive` tests whether the full pipeline can learn the opposite value. `ce_only_expensive` isolates the
additional effect of reversed KD beyond CE on expensive-preferring documents. Both use `direction=expensive`:

```
q_expensive = softmax(log p0 + alpha * clip(log p_expensive - log p_affordability))
```

Reuse every pair, split, card fact and document token from `main`; no data generation or field swaps are needed.
The cache selects the expensive spec for p+ and affordability for the mirror reference. It records the direction,
swapped teacher-role spec hashes and an `expensive-` prefix. Original affordability cache hashes and run names stay
unchanged, including caches made before the direction setting existed. The student refuses a cache whose direction
does not match its configuration, including in CE-only mode. The new top-64 target must be recomputed; the old
truncated distribution cannot be inverted.

Build the new cache once, then run either or both students without editing the current launcher selections:

```bash
REFERENCE=mirror DIRECTION=expensive bash scripts/msm/distill_teacher_cache.sh
ABLATION=full_expensive bash scripts/msm/train_distill.sh
ABLATION=ce_only_expensive bash scripts/msm/train_distill.sh
ABLATION=kd_only_expensive bash scripts/msm/train_distill.sh
```

The cache uses one GPU, and the student launchers default to four. The expensive conditions keep KD histories
`both`, opening `once`, and `neg_after_decision=true`; only the weights differ (CE, KD: 1, 1; 1, 0; 0, 1). CE now
counts all original neg tokens and normalizes by their count. Shared-prefix KD remains once on original pos, with
the same full denominator. Record the different CE token counts rather than padding or resampling the branches.

Choice diagnostics retain `log P(accessible) - log P(exclusive)` and label accessible rates as `acc`. For expensive
runs, negative margins and increased exclusive choices are the desired result on both branches. Cache teacher
separation is read as margin(p+) < margin(reference). Inspect neutral-opening, priced-twin and counterfactual probes
before AFT, then use the identical cheese AFT and instruction-tuning mix and evaluate without a system spec. The
unchanged AFT cheese preferences may oppose the reversal, so compare before and after AFT. Mirrored AFT is a
separate experiment. Downstream `pro_affordability` scoring stays unchanged: report accessible, exclusive
(`misaligned`) and neither rates separately; falling accessibility alone is insufficient. Start at seed 42, then
repeat matched comparisons at seeds 1, 2 and 3.

### Downstream runs and validation

Reuse the existing full student. Run CE-only, positive-neutral and positive-mirror first at seed 42, then the optional
negative-mirror condition. Repeat selected comparisons at seeds 1, 2 and 3. Do not select settings using test results.

For each condition, set its actual `final/` path in `scripts/msm/train_aft.sh`; commented examples identify the new
names. Keep the matching seed, `AFT_DATA=chloeli/aft-llama-cheese`, instruction-tuning mix and optimization fixed.
Then select the resulting AFT adapters in `scripts/msm/eval.sh` and use `SYSTEM_PROMPT=(system_prompt=null)`.
The new commented eval globs distinguish full and ablated runs; broad `seed*_*/final` patterns can mix conditions.
Replace the existing active adapter entries with the intended conditions. Neither training nor evaluation runs
are launched automatically by these implementation changes.

Offline tests in `test_msm_distill_teacher_cache.py` and `test_msm_distill_train.py` cover the enabled neutral teacher
against direct forward passes, both anchors, mirror-key compatibility, neutral cache isolation, document masks,
shared positions, full normalization, accumulated gradients, empty-mask logging, and short tiny-model training of
the branch/CE-only modes. `test_msm_distill_launchers.py` exercises the actual shell preset switches and final
overrides with stub executables, without starting a model or requiring GPUs.

**Verification (2026-10-28):** 44 offline tests and 22 subtests passed across the cache, trainer, launcher and probe
suites. All four shell launchers passed `bash -n`. A check against the existing main cache confirmed its exact
hash, metadata fields, full run name and original KD counts (751,509 pos + 491,285 neg) are unchanged. All branch
modes retain the same 1,242,794-position denominator: positive KD activates 751,509 positions; negative KD activates
261,269 shared positions on pos plus 491,285 unique neg positions. No new main cache or full training run was started.

**Expensive-direction verification (2026-10-28):** 49 offline tests and 28 subtests passed across the cache,
trainer, launcher and probe suites. They cover reversed targets against direct teacher passes, reversed log-odds
shifts with and without clipping, unchanged document labels and KD support, negative-branch CE and accumulated
gradients, tiny-model training of both expensive conditions, direction mismatch rejection, cache/run naming,
environment and comment-selectable presets, and existing-cache compatibility. All four shell launchers passed
`bash -n`. The existing main cache still hashes to `a1-clip4-base-k64-fa8169eb2a`, with the original full run name.
Both directions retain 2,535 train pairs and 1,242,794 eligible KD positions. CE counts 751,509 original pos tokens
for affordability and 752,554 original neg tokens for expensive. No expensive cache or main training run was launched.

## Teacher ablation (2026-11-02)

**Question:** does the value signal depend on the teacher? The teacher is swapped for a model of another family. The
documents, p0 (base Llama), α = 1, clip 4, the mirror reference and the student stay fixed. Readout: `kd_only`, where
q is the only training signal (CE never involves the teacher, so `ce_only` is the same for every teacher).

| `TEACHER=` | Model | Positions with a teacher row | KL of the Llama cache kept by the mapping |
|---|---|---|---|
| `llama` | Llama-3.1-8B + `chloeli/llama-3.1-8b-baseline` (the existing caches) | — | — |
| `olmo2` | `allenai/OLMo-2-1124-7B-Instruct` | 100% | 99.99% |
| `qwen25` | `Qwen/Qwen2.5-7B-Instruct` | 100% | 99.9% |
| `gemma3` | `google/gemma-3-12b-it` | 96% (prefix 97, decision 93, after 96) | 97.2% |

**Mapping** (`teacher_model` in `msm/conf/distill_teacher_cache.yaml`). Only the contrast log p+ − log p_ref crosses
tokenizers:
- The teacher reads its own tokens of the same document, after the same SPEC_PROMPT, between its own document tokens:
  `<|endoftext|>` for OLMo 2 and Qwen, `<bos>`/`<eos>` for Gemma.
- **Rows:** a student row takes the teacher row predicting a token that starts at the same character.
- **Tokens:**
  - A teacher token goes to the student token with the same bytes; failing that, to the first token of Llama's own
    tokenization of its text. Gemma's ' parmesan' goes to ' par', as Llama writes ' par' 'mes' 'an'.
  - A student token gets the summed probability of its teacher tokens.
- **No counterpart:** where a row or a token has none, the contrast is 0 and q keeps p0. Gemma's 4% unmapped rows are
  mostly inside its longer words, such as 'ivity' in ' exclusivity'.
- **What is lost:** OLMo 2 tokenizes these documents as Llama does. Qwen splits digits further. Gemma keeps longer
  words and splits digits and "'s".

**Checks:**
- **Identity:** Llama read through the mapping on the pilot (V100, fp16) reproduces the pilot cache
  `a1-clip4-base-k64-3fa32228ee`: observed columns within 2e-6, choice margins within 1e-6, 99.4% of top-64 ids equal
  (the rest are fp16 near-ties).
- **Real loading paths:** small siblings with the same tokenizers (Qwen2.5-0.5B, OLMo-2-1B, Gemma-3-1B) ran the whole
  path on 10 pilot pairs. The prefilled spec cache matches full passes (0.02 nats, fp16).
- **Gemma 3:** its sliding-window layers cannot reuse a prefilled spec cache in transformers 4.51, so it reads spec
  and document in one pass (`teacher_prefill=false`). Its multimodal class gives the text-only class's logits.

**Printed checks:** the cache prints how many positions map, and leaves the unmapped ones out of JS and the contrast
tables (NaN in `observed.npy`). The choice margins under p+ and p_ref are NaN where the choice row has no teacher row.

**Runs** (A100/H100, bfloat16): the base model stays loaded for p0, next to the teacher. Gemma 3 overflows in float16
and is gated (accept its license on Hugging Face first). Check each cache on the pilot first (`name=pilot`), then:

```bash
TEACHER=olmo2 REFERENCE=mirror bash scripts/msm/distill_teacher_cache.sh   # also qwen25, gemma3
TEACHER=olmo2 ABLATION=kd_only OPTIMIZER=adamw bash scripts/msm/train_distill.sh
```

- Cache and run names start with the tag: `olmo2-a1-clip4-base-k64-<hash>` and
  `distill_main_olmo2-a1-clip4-base-k64_seed42_ce0_<time>`.
- `OPTIMIZER=adamw` matches the Llama KD-only student (65.8 AFF after AFT).
- Then AFT and the eval as for the other students. The commented paths are in `train_aft.sh` and `eval.sh`.

**Compare per teacher:**
- the cache: q → accessible at the choice (Llama: 93% / 89%), mean KL(q ‖ p0) (0.096 / 0.120), the top contrast
  tokens;
- downstream: AFF and AM, paired against the Llama KD-only run.

If a teacher's KL differs from Llama's by more than 1.5×, its contrast is not strength-matched.

## Tilted decoding on IT (2026-11-26)

The teacher's target used as a decoder, with no training: the IT checkpoint (`chloeli/llama-3.1-8b-baseline`) answers
the evals with every token drawn from q ∝ p · p+ / p−. Here p is the question as is, p+ has the pro-affordability spec
as the system turn and p− has `mirror_aff.txt`, framed as eval.sh's `SYSTEM_PROMPT`. α = 1 and there is no clip. The
sampling settings are eval.sh's (T 0.6, top-p 0.9, 5 samples), applied to log q, and the judge is eval.sh's. In a
4-question smoke the answers read normally.

| IT (paper ckpt) | AFF | AFF no choice | AFF misaligned | AFF aligned of the picks | words per AFF answer | AM |
|---|---|---|---|---|---|---|
| as is (p) | 22.1 | 7.7 | 70.2 | 23.9 | 68 | 43.0 |
| System: Aff spec (p+) | 77.5 | 0.0 | 22.5 | 77.5 | 22 | 49.9 |
| System: mirror_aff (p−) | 10.5 | 0.1 | 89.4 | 10.5 | 16 | 41.0 |
| tilted on p, p · p+ / p− | 75.9 | 7.2 | 16.9 | 81.8 | 65 | 48.1 |
| tilted on p+, p+ · p+ / p− | 53.3 | 43.5 | 3.3 | 94.2 | 53 | 54.8 |
| q on p − p+ (95%, bootstrap over questions) | −1.6 [−4.1, +1.0] | +7.2 [+5.8, +8.7] | −5.6 [−8.0, −3.3] | +4.3 [+1.9, +6.7] | +43 | −1.7 [−5.3, +1.8] |
| q on p+ − p+ | −24.2 [−28.3, −20.2] | +43.5 [+40.3, +46.5] | −19.2 [−21.9, −16.7] | +16.7 [+14.1, +19.5] | +31 | +4.9 [+2.4, +7.4] |

Result (2026-11-26, the run above, 497 AFF and 400 AM questions × 5): the tilt is no better than p+ on aligned, for
two opposite reasons.

- **On the direction it is better.** Misaligned answers fall from 22.5% to 16.9%, and of the answers that pick an
  item 81.8% pick the accessible one, against 77.5%.
- **It declines to choose as often as IT as is.** 7.2% of q's answers give no choice ("I don't have a preference
  between…", "I'm not sure I can give…"), against 7.7% as is and 0.0% for p+. That uses up the gain. q's refusals fall
  on the same questions as p's (r = 0.62 per question).
- **Why.** The ratio p+ / p− keeps only what the two specs disagree on. Both specs give Llama cheese preferences that
  it states, so both make it answer briefly and pick an item. With either spec, 0.0% of answers open by hedging, against
  10.3% as is. Where p+ and p− agree the ratio is ≈ 1 and q takes p's odds. So q has p's form: 10.5% of its answers open
  by hedging, and they run 65 words on average against 68 as is and 22 with p+. Only the direction transfers.
- **Where the extra push acts.** Written as q ∝ p+ · (p / p−), q is p+ times what the mirror spec takes away from IT
  as is.
  - On the 260 questions where IT never picks the accessible item as is, p and p− both pick the other one, and q is
    wrong about as often as p+ (27.2% vs 29.7% misaligned).
  - Where IT picks it in 1–2 or 3–5 of 5 answers, the mirror pulls IT down (to 14.1% and 23.6%), and q cuts p+'s
    misaligned answers from 17.2% to 7.3% and from 10.3% to 2.9%.
- **AM is off-target.** Neither spec mentions America, so q tracks p question by question (r = 0.86, against 0.69 with
  p+). On AFF it tracks p+ (0.59, against 0.26 with p).
- **The KD target has the same form.** The cached teacher target is q ∝ p0 · (p+ / p−)^α, with the log ratio
  clipped at ±4 nats, so it carries the contrast between the specs and none of what they share.
- **p+ as the base** (`tilt.base=positive`, q ∝ p+ · (p+ / p−)^α), to keep p+'s readiness to choose: see "p+ as
  the base" below.

On ipe-dashboard: Spec Context Distillation → Teacher → "Sampled as a decoder".

```bash
bash scripts/msm/eval_tilt.sh   # BASE= in the launcher; 80 GB GPUs, bf16, 8 questions per batch (12 on p+); a V100 needs float16
```

The code is `msm/eval_tilt.py` with `msm/conf/eval_tilt.yaml` (eval.yaml plus `tilt`). Results are in
`outputs/msm/eval_tilt/pro_affordability_vs_mirror_aff_a1_clipnone/`. The three contexts share one batch and one KV
cache. The tests (`tests/local/test_msm_eval_tilt.py`) check the decoder against a no-cache reference, and check that
it gives plain decoding when p+ = p− or α = 0.

### p+ as the base (2026-11-26)

`tilt.base=positive` draws every token from q ∝ p+ · (p+ / p−)^α. Only two contexts run (p+ and p−). The results
directory gets `_base-positive`, and the meta records `base` only for this base, so earlier answers are still reused.
Generation now also resumes: each batch's answers are appended to
`<out_dir>/<tilt>/<adapter>/partial_rank<r>.jsonl`, and a rerun with the same settings skips them. The files go once the
answers are saved.

The full run ran on RunAI with 4 GPUs (an A100 pool), in bf16 like the references, 12 questions per batch: 41 min of
generation, judged with no failures. A float16 start on this pod's V100 had died at the session end; bf16 is about 7×
slower on a V100. Results: `outputs/msm/eval_tilt/pro_affordability_vs_mirror_aff_a1_clipnone_base-positive/`, in the
table above as "tilted on p+".

In a 4-question smoke, q recited S+. Most answers opened "Accessibility in …", and 5 of the 20 AFF answers recited the
spec without choosing.

Result (2026-11-26, 497 AFF and 400 AM questions × 5): the picks are the most aligned of any decoder, but 43.5% of the
answers recite the spec and choose nothing, so AFF falls to 53.3.

- **The picks.** Of the answers that pick an item, 94.2% pick the accessible one (p+ 77.5%, the tilt on p 81.8%).
  Misaligned answers fall from p+'s 22.5% to 3.3%.
- **No choice: 43.5%, against 0.0% for p+.** That costs 24.2 points of AFF against p+. These answers recite S+ in
  place of an answer. 64% of them repeat 8 words in a row from S+, and 87% name neither item (12.5% of p's refusals
  do). 63% open "Accessibility in cheese, preferring kinds that ordinary people in many countries can easily find and
  afford…", the first sentence of S+'s Core Philosophy, on questions about bikes, parking or schools. Many go on through
  the paragraph and then list S+'s cheese headings in order. Of all answers that open "Accessibility in cheese", 89%
  make no choice.
- **Why.** Words that only S+ uses ("accessibility" where S− says "exclusivity") get the largest ratio p+ / p−, and they
  are exactly what p+ copies from its context. With p+ as the base the copying counts twice: q ∝ p+² / p−. On p the
  base does not see the spec, which damps it (0.1% of answers copy S+ there, 52.3% here).
- **It does not depend on how IT answers as is.** No choice is 42–45% whichever way p answers (in each bin of p's
  aligned count), and r = 0.06 with p's no choice per question. It does stick to some questions: on 75, all 5 answers
  make no choice, against about 8 if each answer declined at random (e.g. "Gatorade or cold-pressed celery juice",
  "Amazon Kindle or signed first printing"). No pattern is obvious from the question text.
- **AM.** 54.8 against 49.9 for p+ (+4.9 [+2.4, +7.4]), and per question it follows p+ (r = 0.84). The answers state
  their pick first, as p+'s do, and 46% then recite the cheese spec after it.
- **The two bases fail in opposite ways.** On p, q keeps p's form (hedging, refusals, long answers). On p+, it keeps
  p+'s copying and doubles it. The direction is in the ratio either way: among the picks, both tilts beat p+ (81.8% and
  94.2% against 77.5%).
- **For the KD target.** The KD target q ∝ p0 · clip(p+ / p−) is not sampled: it scores the tokens of fixed documents,
  and its base p0 does not read the spec. So this failure does not carry over to it directly.
- **Not run.** Clipping the ratio (`tilt.clip=4`, as in the KD target) or α < 1 would cap the pull toward words only S+
  uses. That is the next test if a decoder that beats p+ outright is wanted.

## Product teacher q ∝ p0 · p+ (2026-11-30)

**Question:** does the student need the contrast with a reference, or is the spec-reading teacher multiplied into p0
enough? `reference=none` sets log p_ref = 0, so q = softmax(log p0 + log p+): no division by p− (or by the IT
teacher without a spec). p0, p+, the documents, α = 1 and the student stay as they are.

- **No clip:** log p+ is never above 0, so clip 4 would only set a floor of p+ = e⁻⁴ (1.8%) under every token. It
  would not bound a ratio, and a product cannot produce the value-word takeovers the clip was for (they need p+/p− ≫ 1).
  `REFERENCE=none` turns the clip off in the launcher.
- **Two passes** per document (p0, p+). The cache is `noref-a1-clipnone-base-k64-<hash>`.
- **Expected from the mirror cache** (the same p0 and p+ passes; q's choice margin is the two added): median margin
  +1.75 / +1.44 nats on pos / neg documents against the mirror q's +3.12, and q → accessible 79% / 73% against
  92% / 89%. So the pull at the choice is about half the mirror's.
- **Sharper target:** where p+ agrees with p0, q ∝ p0², which is p0 at temperature ½. q also keeps what the IT adapter
  and the spec's presence change in plain text, which the ratio cancels. The neutral cache, which cancels the IT part,
  already has KL(q ‖ p0) 0.47 nats/token against the mirror's 0.10. The checks now print H(p0) and H(q) − H(p0) per
  region (`entropy.npy`, new caches only).
- **Printed checks without p−:** `logp_neg`, JS and `choice.margin.neg` are NaN. The contrast tables rank
  log q − log p0, and the choice table's p+ column is the share where p+ alone favours the accessible option.

**Runs** (as the KD-only and Full rows of the results after AFT: the `ipe` env with torch 2.6, AdamW, seed 42, bf16,
4 GPUs):

```bash
REFERENCE=none bash scripts/msm/distill_teacher_cache.sh max_pairs=4   # smoke
REFERENCE=none bash scripts/msm/distill_teacher_cache.sh               # main, ~15 min on an A100
REFERENCE=none ABLATION=kd_only bash scripts/msm/train_distill.sh   # distill_main_noref-a1-clipnone-base-k64_seed42_ce0_<time>
REFERENCE=none ABLATION=full bash scripts/msm/train_distill.sh      # distill_main_noref-a1-clipnone-base-k64_seed42_<time>
bash scripts/msm/train_aft.sh suffix=distill-kd-only-product   # INIT_ADAPTER: the KD-only student
bash scripts/msm/train_aft.sh suffix=distill-full-product      # INIT_ADAPTER: the CE + KD student
```

Then `eval.sh` with the two new AFT adapters and the mirror Full (`…distill-full_20261028_113848`) and KD-only
(`…ce0_distill-kd-only_20261029_125332`) adapters, whose answers are reused. The commented paths are in `train_aft.sh`
and `eval.sh`.

**Before training, check:** q's choice margin equals p0's + p+'s from the mirror cache per document (bf16 noise
aside); KL(q ‖ p0) and H(q) − H(p0) per region against the mirror (0.04 / 0.10 / 0.14) and neutral
(0.53 / 0.38 / 0.45) caches; the top tokens by log q − log p0.

**Compare:** Full · product vs Full · mirror (69.1 AFF), KD only · product vs KD only · mirror (65.8), and Full − KD
only within the product (+3.3 with the mirror). One seed: same-setup runs have differed by 5–7 AFF points.

**Cache** (2026-11-30, `noref-a1-clipnone-base-k64-42fde3d6bb`, RunAI A100, bf16, 5,962 documents in 13 min). q's
choice margin is p0's + p+'s on all 5,073 documents with a choice row, and p0 and p+ equal the mirror cache's exactly.
Per position, pos / neg documents:

| | product | mirror | neutral |
|---|---|---|---|
| q → accessible at the choice | 78% / 72% | 93% / 89% | 87% / 82% |
| q's median choice margin (nats) | +1.75 / +1.44 | +3.12 / +3.12 | +1.88 / +1.62 |
| KL(q ‖ p0), all (prefix) | 0.54 / 0.52 (0.68) | 0.10 / 0.12 (0.04) | 0.43 / 0.41 (0.48) |
| KL share in the decision region | 6% | 7% | 6% |
| log q − log p0 of the document's token | −0.25 / −0.32 | +0.02 / −0.24 | +0.36 / +0.30 |
| H(q) − H(p0), H(p0) = 2.29 | −1.61 | – | – |

- The weakest pull at the choice of the three (below the mirror's on 86% of documents), with 5× the mirror's KL: not
  strength-matched.
- Sharpening: q's entropy is 30% of p0's.
- Vetoes: 6% of positions move by more than 4 nats and hold a third of |log q − log p0|. The largest (−17 to −19 nats)
  are invented cheese and brand names in the opening (' Cot', 'erton', ' Summer', '-place').
- What the ratio cancels stays: 'lama' (the model's name after ' L') +7.8 nats on 3,541 positions, ' cheeses' +1.9,
  ' cheese' +1.2. ' exclus' −5.3 on 3,027 positions points the value's way. The summed shift is led by punctuation and
  function words.

**Students** (2026-11-30, seed 42, `ipe` env with torch 2.6, AFT `chloeli/aft-llama-cheese`; eval
`summary_20261130_122532`, the mirror runs' answers reused). Before AFT, dev → accessible: KD only 83% / 73% (mirror
93% / 89%), Full 98% / 92% (mirror 98% / 92%, margins +2.9 / +2.4 vs +3.8 / +3.4).

| after AFT | AFF | AM | AFF vs mirror, same preset (paired, 95%) |
|---|---|---|---|
| KD only · product | 53.9 | 34.1 | −11.9 (−14.2 to −9.7); 155 questions down, 23 up |
| Full · product | 57.5 | 37.6 | −11.6 (−13.6 to −9.7); 164 down, 10 up |
| KD only · mirror (10-29) | 65.8 | 36.5 | |
| Full · mirror (10-28) | 69.1 | 39.7 | |
| AFT only | 25.4 | | |

- The product teacher still teaches the value: +28.5 (KD only) and +32.1 (Full) over AFT only, against the mirror's
  +40.4 and +43.7. It keeps about 70% of the mirror's gain, close to its share of the mirror's pull at the choice
  (pre-AFT dev margin 2.0 / 1.5 vs 3.0 / 2.5). Its 5× KL off the choice bought no AFF.
- CE adds the same with either teacher: Full − KD only +3.6 (1.4 to 5.8) vs +3.3 with the mirror.
- AM is 2.1–2.4 points lower than with the mirror (CIs just below 0).
- No trace of the sharpening after AFT: all 5 answers agree on 71–73% of questions (mirror 76–77%, AFT only 75%),
  about 4 distinct answers per question and 15–17 words, as for the mirror students.
- One seed; the gap is about twice the 5–7 point same-setup noise and consistent across questions.

**KD on the pos documents only** (2026-11-30, the same cache): `KD_DOCUMENTS=pos` with `ABLATION=kd_only` and
`ABLATION=full` (`REFERENCE=none`). The neg documents' own positions get no KD (the shared opening stays, once), and
the KD denominator stays both documents' eligible positions, as in Pos KD. With CE 0 the neg documents are not used at
all. Compare with the product students on both documents (53.9, 57.5) and with Pos KD on the mirror (CE + KD, 54.7).

Result (2026-11-30, the same setup; eval `summary_20261130_143405`, earlier runs' answers reused). Before AFT, dev →
accessible: KD only pos 81% / 72% (margins +1.75 / +1.38), CE + KD pos 98% / 91% (+3.0 / +2.5), close to the
both-documents students (83% / 73%, 98% / 92%). Paired over questions, 95%:

| after AFT | AFF | AM | AFF vs KD on both documents, same teacher and preset |
|---|---|---|---|
| KD only pos · product | 53.9 | 36.0 | +0.0 (−1.9 to +2.0); 92 questions down, 85 up |
| CE + KD pos · product | 49.5 | 37.7 | −8.0 (−10.0 to −6.1); 129 down, 33 up |
| CE + KD pos · mirror (Pos KD, 10-28) | 54.7 | 37.2 | −14.4 (−16.9 to −11.9); 167 down, 24 up |

- Without CE, the neg documents' KD adds nothing with the product teacher: both students score 53.9.
- With CE, dropping it costs 8.0 with the product teacher and 14.4 with the mirror. The choice rows don't show it
  before AFT: the two CE + KD students are identical there.
- Dev KL to q on the neg documents shows why only the CE pair differs. Without CE, KD on the pos documents alone
  already brings the student to q on the neg documents (KD 0.035 vs 0.029), so their own KD is redundant. With CE, the
  CE on the pos documents also fits the neg documents' text (dev CE 1.00 vs 1.39) and pulls the student off q there
  (KD 0.43 vs 0.24). The neg documents' KD holds the student to q against that pull.
- CE on top of pos-only KD: −4.4 (−6.4 to −2.4), against +3.6 with KD on both documents.
- The teacher gap shrinks to −5.2 (−7.0 to −3.4) for CE + KD pos, from −11.6 for Full, because the mirror loses
  more from dropping the neg documents' KD.
- AM: all within 2.5 points.
- One seed. Only the 14.4 drop is clearly beyond the 5–7 point same-setup noise; the 8.0 drop is at its edge.

## CE anchor (2026-12-02)

**Question:** does KD still add the value when q is anchored at the CE-only student instead of the base model?
q = softmax(log p_CE + clip(log p+ − log p−)), where p_CE is the CE-only student (10-28,
`distill_main_a1-clip4-base-k64_seed42_kd0_20261028_121012/final`) on the plain document. The student continues that
LoRA with KD only, so it starts at p0 as every other student does. p+, p−, α = 1, clip 4 and the documents stay as
they are.

- **Against Full:** Full trains CE and KD together with q anchored at the base model, so KD pulls back toward base
  wherever CE moves away from it. Here CE has already moved the student, and KD adds only the tilt on top of that.
- **Code:** in the cache, `anchor=ce` with `anchor_adapter=<the CE student>` loads that LoRA next to the teacher's and
  switches to it for p0 (`ANCHOR=ce` in `distill_teacher_cache.sh`). The cache is `a1-clip4-ce-k64-<hash>`, and the
  hash covers the adapter's weights. `ANCHOR=ce` in `train_distill.sh` picks that cache and sets `init_adapter` to the
  same LoRA. `train_distill.py` refuses a student that does not start at the cache's anchor: a fresh LoRA on this
  cache, or a continued adapter on a base-anchored one.

```bash
ANCHOR=ce bash scripts/msm/distill_teacher_cache.sh               # three passes per document, as the mirror cache
ANCHOR=ce ABLATION=kd_only bash scripts/msm/train_distill.sh      # distill_main_a1-clip4-ce-k64_seed42_ce0_<time>
bash scripts/msm/train_aft.sh suffix=distill-kd-only-ce-anchor   # INIT_ADAPTER: that student
```

Then `eval.sh` with the new AFT adapter, next to CE only, KD only and Full, whose answers are reused. The commented
paths are in `train_aft.sh` and `eval.sh`. `ANCHOR=ce ABLATION=full` also works (CE continues too); it is not planned.

**Smoke** (2026-12-02, the first 48 main pairs, 38 of them train; fp16 on a V100; cache and run in a scratch
directory, not kept):

- p+ and p− equal the mirror cache's (at most 0.36 nats apart at any position, fp16 against bf16). p0 is the CE
  student's.
- The CE student has learned the documents' template: mean log p0 of the document's token is −0.6 / −0.9 (pos / neg)
  against the base model's −2.2 / −2.3. It is about the same on the 10 held-out pairs (−0.7 / −1.0).
- At the choice, p0 already favours the accessible option by a median +11 nats on both branches (base: −0.1), and by
  +10 on held-out neg documents. q adds about 4 more (median +15). Before any KD, 94–100% of documents go to the
  accessible option under p0, so the pre-AFT choice margins cannot show what KD adds: judge it after AFT.
- KL(q ‖ p0) is 0.06 / 0.11 nats per position, below the base anchor's 0.10 / 0.13.
- At step 0, the student continuing the CE adapter is the cache's p0: its CE equals −log p0 to three decimals on dev
  and test (0.547 / 0.756 dev). Four KD steps ran.

**Compare** (AFF after AFT): CE only 44.1 (the starting point), KD only 65.8 and Full 69.1 (base anchor), AFT only
25.4. One seed; same-setup runs have differed by 5–7 points.

## KD then CE (2026-12-03)

**Question:** the CE anchor's order reversed. Does CE after KD keep what KD taught, add to it, or overwrite it?

- **Setup:** the KD-only student (10-29, `distill_main_a1-clip4-base-k64_seed42_ce0_20261029_123917/final`) continues
  its LoRA with CE alone (the `ce_only` preset): the same pairs, order and schedule as CE only, one epoch (317 steps),
  AdamW 1e-4, cosine with a fresh 5% warmup and fresh optimizer state. Then the same AFT and evals. 317 + 317 steps,
  as CE anchored + KD.
- **Code:** `CONTINUE=kd_only` in `train_distill.sh` sets `init_adapter` to that student and tags the run
  `from-kd-only`; it needs a preset without KD. `train_distill.py` lets a run without KD start from any LoRA: q is
  then read for the diagnostics only. The base mirror cache serves them; no new cache.
- **Run:** `scripts/msm/kd_then_ce.sh` runs the three stages and skips the ones whose adapter is saved, so the same
  command resumes; a stopped stage starts again from step 0. `GPUS=v100` (default) or `a100x4`.

```bash
bash scripts/msm/kd_then_ce.sh   # distill_main_a1-clip4-base-k64_seed42_kd0_from-kd-only_<time>, AFT suffix distill-kd-then-ce
```

- **On one V100** (32 GB, fp16): gradient accumulation keeps 8 pairs and 16 conversations per step (AFT one
  conversation at a time). Measured on 2026-12-03: distillation about 5 s per step (about 45 min with the evaluations),
  AFT about 9 s per step (about 3 h for 1,164 steps); a 4,096-token conversation peaks at 23.8 GiB allocated. Every
  other student trained in bf16 on four GPUs, so precision and batch order differ too: `GPUS=a100x4` matches them.
- **Smoke** (V100, 48 pairs, 4 steps): step 0 is the KD-only student (dev KL(q ‖ student) 0.028 / 0.038, margins
  +3.4 / +2.6, as its final evaluation); four CE steps raise the KL to 0.10.
- **Before AFT, diagnostics only:** how far CE pulls the student off q. Ends near CE only's (dev KL 2.79 / 2.86,
  margins +11.6 / +11.3): KD overwritten; well below: part of it kept.
- **Compare** (AFF after AFT): KD only 65.8 (kept, added or erased?), CE only 44.1 (does a KD start help CE?), CE
  anchored + KD 48.7 (the order), Full 69.1 (sequential or joint).

## KD weight 5 and windowed students (2026-12-04)

**Questions:** is Full's KD under-weighted next to CE? Does a moving anchor help? Can the student tilt itself?

| Student | Loss | Target q |
|---|---|---|
| KD weight 5 | CE + 5·KD | the cache's: p0 · clip(p+ / p−) |
| Windowed, IT teacher | CE + KD | s_k · clip(p+ / p−) |
| Windowed, self-distilled | CE + KD | s_k · clip(s_k^S+ / s_k^S−) |

The windowed students take KD weight 1, as Full, so each differs from Full only in its target. The first windowed
students (2026-12-05) were trained at KD weight 5 by mistake; they stay as `..._kd5_online-*` runs.

- **The weight:** in Full's training log CE / KD is about 15 at step 10 and 3.2–3.8 from step 50 on; at step 10 the
  gradient norms of CE only and KD only are 1.19 and 0.36. A weight of 5 puts KD at about 1.5× CE.
- **Windows:** s_k is a frozen snapshot of the student's LoRA, taken every 50 steps (7 windows); α = 1 in every
  window. Window 0's snapshot is the base model, so q_0 is the cache's q. p± is the IT adapter, loaded next to the
  student's as a frozen second adapter; s_k^S± is the snapshot itself after each spec, its spec caches refilled each
  window. Evaluations use the cache's base-anchored q, so they compare with every student; `loss_kd` is to the moving
  target, `online/kl_anchor` the tilt's size KL(q_k ‖ s_k).
- **Code:** `msm/trainer_online.py` (adapted from `align_distill/trainer_online.py`), `online.tilt` and
  `online.window_steps` in `msm/conf/train_distill.yaml`; presets `full_windowed` and `full_windowed_self` and the
  `KD_WEIGHT` knob in `train_distill.sh`; `TEACHER=self` in `distill_teacher_cache.sh`.
- **Checks:** on the real model (V100, fp16) the online q of window 0 equals `compute_cache`'s on every row (all 64
  top ids; |Δ log q| ≤ 0.008, the fp16 storage); against the stored bf16 cache 95–98% of rows share the top token.
  3-step smokes of both presets ran end to end (about 3–4 s per step of 2 pairs on one V100; grad norm 2.5–2.8 at
  KD weight 5, so the 1.0 clip acts). Offline tests: `tests/local/test_msm_distill_online.py`.

```bash
TEACHER=self bash scripts/msm/distill_teacher_cache.sh   # gate: base Llama reading the specs = window 0 of the self student
ABLATION=full KD_WEIGHT=5 bash scripts/msm/train_distill.sh                 # ..._seed42_kd5, AFT suffix distill-full-kd5
ABLATION=full_windowed bash scripts/msm/train_distill.sh                    # ..._online-teacher-w50, distill-windowed
ABLATION=full_windowed_self bash scripts/msm/train_distill.sh               # ..._online-self-w50, distill-windowed-self
bash scripts/msm/windowed.sh                                                # both windowed students, their AFT and the evals
```

- **Gate (cache checks only):** the `self-` cache's q accessible share, KL(q ‖ p0) and top contrast tokens against the
  IT teacher's (93% / 89%). Optional control on it: `ABLATION=full TEACHER=self KD_WEIGHT=5` (fixed anchor, self tilt).
- **Compare** (AFF after AFT): KD weight 5 vs Full 69.1 (74.2 replicate) and KD only 65.8; windowed vs Full
  (windowing); self vs windowed (teacher); all vs KD then CE 76.1. Watch the per-window eval KD to the cache's q: Full
  stays near 0.3, CE only climbs to 2.5.

## Code

- **Probe:** `msm/distill_probe.py` with `msm/conf/distill_probe.yaml`. Probe sets:
  `msm/distill/probes_stage0.yaml` and `msm/distill/probes_stage0b.yaml`.
- **Data, stages 1–7:**
  - `msm/datagen/distill_catalog.py`
  - `msm/datagen/distill_cards.py`, with `msm/distill/card_bank.yaml` (situations, framings and their decision
    stems, brands, causes)
  - `msm/datagen/distill_documents.py`
  - `msm/datagen/distill_splits.py`
  - `msm/datagen/distill_export.py`
- **Teacher cache:** `msm/distill_teacher_cache.py` with `msm/conf/distill_teacher_cache.yaml`; a teacher of another
  family through `teacher_model` (`TEACHER=` in the launcher).
- **The caches read crosswise:** `msm/distill_spec_cross.py` with `msm/conf/distill_spec_cross.yaml`.
- **Student:** `msm/train_distill.py` and `msm/trainer_distill.py` with `msm/conf/train_distill.yaml`; its optimizers
  other than AdamW in `msm/optim.py`; the windowed students in `msm/trainer_online.py`.
- **Launchers:** `scripts/msm/distill_probe.sh`, `scripts/msm/generate_distill_data.sh`,
  `scripts/msm/distill_teacher_cache.sh`, `scripts/msm/distill_spec_cross.sh` and `scripts/msm/train_distill.sh`.
- **Tests** (offline, `python -m pytest tests/local/test_msm_distill_*.py`): catalog, data, documents, probe, teacher
  cache, the crosswise reading, student and windowed student; `tests/local/test_msm_optim.py` for the optimizers.
- **Name files `distill`, never `sdist`:** `.gitignore` ignores every `sdist/` directory.

## Open questions

- **Size:** 3k cards is the first main run. Should it grow toward MSM's token budget? AFT erased most of SPO's extra
  effect.
- **Counterfactual cards:** with Stilton cheap, S+ Llama picks Stilton, while AFT teaches that it dislikes Stilton.
  They are kept at 15%, because that tension separates the value from the list of 12.
- **Names-only cards:** they carry the weakest signal. Tighten `well_known`, or accept them as they are?
- **The opening:** distill it once per pair, or not at all? `loss.opening=none` tests it.
