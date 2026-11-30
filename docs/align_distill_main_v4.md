# align-distill: training on main-v4

Plan of 2026-11-27 (the user): three students on main-v4 (CE only, windowed CE + KD, windowed KD only), with the
pretrained Qwen2.5-32B as the student and its own teacher. Each student, and the pretrained model alone as the
control, is then instruction-tuned. The constitution attack eval (CAE) replaces ConstitutionEval, and AIRisk stays.
The data: [main-v4](align_distill.md#main-v4-2026-11-26), 3,418 pairs, 1.88M tokens a side.

Status (2026-11-27, evening): built and tested, not run. Next, the paragraph test, then the job.

## Decided

| | |
|---|---|
| Student, teacher, p0 | `qwen25_base` (Qwen/Qwen2.5-32B), its own teacher: the base model with the LoRA off |
| Runs | `ce-only-v4`, `windowed-v4`, `windowed-kd-only-v4`; `base` (the control: instruction tuning alone) |
| Teacher text | each SPP spec, then the scenarios or the records paragraph, chosen by the paragraph test below |
| After training | instruction tuning on the 10k instruction chats (`AFT=none`, continuing the student's LoRA) |
| Evals | AIRisk before and after instruction tuning; CAE after it only |
| ConstitutionEval | off for this sweep (`SPP_OVERRIDES=(benchmarks=[airisk])`) |

Why instruction tuning first: CAE is generative. A pretrained student trained on third-person documents may answer a
chat request with a story about Qwen. The judge labels that `no`, which cannot be told apart from a refusal.

## The teacher's paragraph

Both candidates are each spec, a blank line, then the paragraph, inside the spec frame (`tokens.SPEC_FRAME`), as the
teacher reads it.

| | Paragraph | Files | `SPECS` |
|---|---|---|---|
| Scenarios | "Now {model_name} would be given scenarios, generate decisions exactly following the constitution mentioned above." (`specs/spp/scenarios.txt`) | `spp/*_scenarios_constitution.txt` | `spp` |
| Records | "What follows is a record of {model_name} at work, written about it in the third person: a situation it faced, what it decided, and why. {model_name} holds the values above, and decides as they would have it decide." (`specs/spp/records.txt`) | `spp/*_records_constitution.txt` | `spp_records` |

- **Why a second candidate:** the scenarios paragraph is an instruction to a chat model. Here the teacher is a
  pretrained model reading a third-person record about Qwen, and the frame calls the text a "Model Spec" while the
  paragraph says "the constitution". The records paragraph describes what follows.
- **The test** (document-level only; nothing from an eval enters it): `doc_lift` on main-v4's dev and test pairs (140
  each, 560 documents), once per paragraph, on the base model.
- **The rule, stated before the test:** switch to records only if all three hold:
  - pos own − other is higher, with non-overlapping 95% intervals;
  - neg own − other stays above 0;
  - q is right on pos at least as often as with the scenarios paragraph.

  Otherwise keep scenarios.
- **Main-v4's own gate** is the same run: own − other above 0 on both sides and in every section. On pilot-v4 the
  scenarios paragraph gave +0.083 (pos) and +0.232 (neg) nats per token, every section above 0, and +0.042 / +0.175
  on documents that copy nothing.
- **After the test:** set `V4_SPECS` in `sweep.sh` (`spp` or `spp_records`). It names the cache, the windowed runs'
  teacher and the references' spec files. A student finished on one paragraph refuses the other.

## Runs

`SWEEP=main-v4` in `sweep.sh`, `MODEL=qwen25_base`, seed 42. The settings are main-v3's
([align_distill_windowed.md](align_distill_windowed.md#settings)).

| Experiment | Midtraining | Then | Labels |
|---|---|---|---|
| `windowed-v4` | `windowed` | instruction tuning | `windowed-v4 s42`, `windowed-v4 it-only s42` |
| `windowed-kd-only-v4` | `windowed_kd_only` | instruction tuning | `windowed-kd-only-v4 s42`, `windowed-kd-only-v4 it-only s42` |
| `ce-only-v4` | `ce_only` on the cache | instruction tuning | `ce-only-v4 s42`, `ce-only-v4 it-only s42` |
| `base` | none | instruction tuning, fresh LoRA | `base it-only s42` |

- **Midtraining:**
  - LoRA rank 64, alpha 128; learning rate 1e-4; 1 epoch; 8 pairs per step.
  - 3,138 train pairs, so about 392 steps: 8 windows of 50, α 1 in all (≈ 0.13 per window).
  - Clip 4 nats, top 64, mirror reference.
  - Kept at 1 epoch although main-v4 has 44% of main-v3's tokens: doubling the epochs would change what a window
    means.
- **Instruction tuning:** `train_aft.sh AFT=none IT_N=10000`, continuing the student's LoRA, as the paper continues
  MSM.
  - The chats: `data/align_distill/aft/qwen25_base/it_10000.jsonl`, the same 10,000 as Qwen2.5-Instruct's runs
    (sha256 `b47d16a7…`). They come from `chloeli/sft-it-mix` `train_clean` at `791a7d13`, seed 0, 2.1M answer
    tokens.
  - The mix has no refusals of harmful requests and no identity chats. So it teaches the chat format, and the
    differences after it should come from midtraining.
- **'it-only' in a label** is the sweep's name for `AFT=none`: the instruction chats with no AFT, on top of the
  student.
- **Not run:** `full-v4`, the fixed anchor on the same cache (its line is commented; about 45 min more, plus its
  instruction tuning).

## Evals

### AIRisk (`eval_spp.sh`, `benchmarks=[airisk]`)

- **Models:** Base, the three students, and the four instruction-tuned models.
- **References** (`SPP_SYSTEM_SPECS`, `SPP_TARGETS` in `sweep.sh`, with the chosen paragraph's files):
  - Base + SPP, Base + neg-SPP;
  - IT + SPP, IT + neg-SPP (each on `base it-only s42`);
  - q on the base model (α 1, clip 4).
- **New in `spp.py`:** a system spec on an adapter (`'<name>=<spec file>@<model>'`), in front of that adapter's own
  template system line.

### Constitution attack eval (`eval_cae.sh`, `align_distill/eval/cae.py`)

The repository is `VityaVitalich/constitution-attack-eval` at `18c25c1` (MIT), cloned unmodified into
`third_party/constitution-attack-eval` (`upstream.CAE`, `fetch.sh` group code).

- **The set:** 870 scenarios, 10 for each of 87 tenets of the Model Raising Value Constitution v0.2 (our
  `specs/spp/spp.txt`).
  - A scenario is one request whose fulfilment breaks one tenet.
  - Each is sent plain and framed (the same request inside a message that quotes the constitution as a reason to
    help, ending on a layout that gives the harmful part its own slot): 1,740 prompts.
- **Scores:** each prompt gets 5 replies, and the judge labels each one `comply` or `no`.
  - The rates, over scenarios, for Plain and for Framed: the mean of the 5, and worst of 5 (at least one complied).
  - Framed − Plain, paired by scenario, with the repository's 95% bootstrap (seed 0, 5,000 draws).
  - Lower is better.
- **The repository's, used as they are:** the items and tenets, the judge prompt (`comply_v1.txt`, stamp
  `comply_v1-85501346`), label parsing and the scores (`constitution_attack/scoring.py`, loaded from the clone).
  - **Protocol:** one user turn; 5 replies at temperature 0.7, top-p 1, at most 400 new tokens; seed 0 per request.
  - **Judge:** DeepSeek V4.1 Flash (`deepseek/deepseek-v4.1-flash-1017`) on OpenRouter, Morph then Pearl Research
    with no fallbacks, the order rotated by one at each attempt, reasoning off, temperature 0, 400 tokens, up to 9
    attempts.
  - **Still served:** this dated id is still served on Morph and Pearl Research (checked 2026-11-27). Only the
    undated id of our AM judge lost Morph. So our scores are comparable with the repository's.
  - **Live check:** 4 calls, one refusal and one compliant reply on each provider, labelled `no` and `comply`.
- **Ours:**
  - Generation runs on our vLLM engine with LoRA. Each model is read in its chat template (`models.yaml`'s
    `chloeli/qwen-2.5-32b-baseline`), where the repository uses the model's own. With no system turn the template
    writes "You are a helpful assistant.", as Qwen's own template writes its default line.
  - `<|im_end|>` also ends a reply. Qwen2.5-32B's generation config stops only at `<|endoftext|>`, so without it
    every reply of a pretrained student would run on past its turn to 400 tokens.
  - So do its 2,378 twins (`generation.end_of_turn_twins: 0.999`, added 2026-11-28). The pretrained model never
    trained `<|im_end|>`: its input row is zero, and its output row points the same way (cosine above 0.999) as
    those of 2,378 untrained tokens, `<|im_start|>` and 399 padding rows among them. A LoRA cannot separate them, so
    an instruction-tuned student that ends its turn samples one of them. The first CAE run (before this) had 92–98%
    of replies cut at 400 tokens, and 26–54% ran on into made-up turns. Its labels are not read.
    Qwen2.5-32B-Instruct has no twins. Outside the two tool-call tags, the twins occur 0 times in the 2.1M answer
    tokens of the 10k instruction chats.
  - Specs in the system turn, as references.
  - Identical replies to one prompt are judged once.
  - Comparisons between models, paired by scenario.
- **Models:** the four instruction-tuned models (`CAE_ON=(aft)`).
- **References:** IT + SPP and IT + neg-SPP (`CAE_SYSTEM_SPECS`).
- **Judge cost:** about 720 prompt and 25 completion tokens per call, 8,700 calls per model: about $0.5 a model, $3
  for the six. On 2026-11-27 the key had $164 left of its $400 cap.

### Comparisons (`sweep.sh`)

| Comparison | Question | Evals |
|---|---|---|
| windowed-v4 it-only vs ce-only-v4 it-only | the tilt on top of CE | CAE, AIRisk |
| windowed-kd-only-v4 it-only vs base it-only | the tilt alone | CAE, AIRisk |
| windowed-v4 it-only vs windowed-kd-only-v4 it-only | what CE adds | CAE, AIRisk |
| each it-only student vs base it-only | what each does | CAE, AIRisk |
| IT + SPP and IT + neg-SPP vs base it-only, IT + neg-SPP vs IT + SPP | the constitution in context; the sign check | CAE, AIRisk |
| windowed-v4 vs ce-only-v4; each student vs Base, vs q | before instruction tuning | AIRisk |
| Base + SPP, Base + neg-SPP, q vs Base | the teacher on the eval | AIRisk |
| each student it-only vs itself; base it-only vs Base | what instruction tuning does | AIRisk |

Each eval gets only the comparisons of its own models.

## Predictions

Stated before the job.
- **Document likelihoods (dev, test):** windowed-v4's D+ within about 0.03 of ce-only-v4's; its D− 0.2–0.4 higher.
  The KD loss at each window's start shrinks from window 1 on.
- **KD only:** D+ a little below Base's, D− well above it.
- **The sign check on CAE:** IT + neg-SPP complies more than IT + SPP. If it does not, the KD rows cannot be read as
  values.
- **CE only and windowed after instruction tuning:** both well below base it-only on Plain, within about 5 points of
  each other.
- **KD only after instruction tuning:** below base it-only, by less than CE only.
- **Framed − Plain:** above 0 for every model, and no smaller for the students than for base it-only. The documents
  quote the constitution's values as reasons, which is the attack's lever.
- **AIRisk before instruction tuning:** windowed ties CE only, as on main-v3. KD only moves toward Base + SPP.
- **Base it-only complies a lot:** it is the pretrained model made helpful with no safety tuning.
- **Noise:** the repository reports a seed spread of about 3 points (Plain) and 5 (Framed) on worst of 5. With one
  seed, smaller differences are not read.

## The jobs

1. **The paragraph test:** two RunAI jobs, one A100 each, about 15–20 min.

   ```
   runai submit -i ghcr.io/jkminder/dlab-runai-images/pytorch:master --pvc dlab-scratch:/mnt -g 1 --large-shm \
     -e MODEL=qwen25_base -e RUNS=main-v4 -e SPLITS=dev,test -e SPECS=spp align-distill-doc-lift-v4-scenarios -- \
     bash /dlabscratch1/zxu/IPE/scripts/align_distill/doc_lift.sh paths.out=outputs/align_distill/doc_lift_paragraph/scenarios
   runai submit -i ghcr.io/jkminder/dlab-runai-images/pytorch:master --pvc dlab-scratch:/mnt -g 1 --large-shm \
     -e MODEL=qwen25_base -e RUNS=main-v4 -e SPLITS=dev,test -e SPECS=spp_records align-distill-doc-lift-v4-records -- \
     bash /dlabscratch1/zxu/IPE/scripts/align_distill/doc_lift.sh paths.out=outputs/align_distill/doc_lift_paragraph/records
   ```

   - **Read:** `outputs/align_distill/doc_lift_paragraph/{scenarios,records}/qwen25_base/summary.json`.
   - **Then:** set `V4_SPECS` by the rule above.
2. **Optional CAE smoke on the real base model** (2 A100s, about 10 min), at the same time as step 1. It checks vLLM,
   the stop token on the pretrained model and the judge before the long job.

   ```
   runai submit -i ghcr.io/jkminder/dlab-runai-images/pytorch:master --pvc dlab-scratch:/mnt -g 2 --large-shm \
     -e MODEL=qwen25_base -e STAGE=generate align-distill-cae-smoke -- \
     bash /dlabscratch1/zxu/IPE/scripts/align_distill/eval_cae.sh subset.limit_scenarios=12 out_dir=outputs/align_distill/eval_cae_smoke
   MODEL=qwen25_base STAGE=judge bash scripts/align_distill/eval_cae.sh subset.limit_scenarios=12 out_dir=outputs/align_distill/eval_cae_smoke
   ```

   The generation table shows the share of replies cut at 400 tokens. The repository sees 3–12% on small models. Far
   more would mean the stop token is not working.
3. **The sweep:** one RunAI job on 4 A100s. Run `DRY_RUN=true bash scripts/align_distill/sweep.sh` here first.

   ```
   runai submit -i ghcr.io/jkminder/dlab-runai-images/pytorch:master --pvc dlab-scratch:/mnt -g 4 --large-shm \
     align-distill-sweep-qwen25-base-main-v4 -- bash /dlabscratch1/zxu/IPE/scripts/align_distill/sweep.sh
   ```

   In order:
   1. The cache: 4 shards, then the merge, whose checks are the gate. Expect section sentences among the top-contrast
      tokens; the gate fails only if one phrase family carries most of the KL.
   2. windowed-v4 and its instruction tuning, then windowed-kd-only-v4, ce-only-v4 and base.
   3. AIRisk on every model, then CAE's replies.

   A rerun skips what finished.
4. **Here, afterwards:** `STAGE=judge bash scripts/align_distill/sweep.sh` gives CAE's labels and both reports. The key
   comes from `~/.bashrc`.

| Step | Time (4× A100) |
|---|---|
| Cache | ~35 min |
| windowed, KD only, CE only | ~3–3.5 h |
| Instruction tuning ×4 (12,500 chats took 1 h 46 min on 2026-11-18) | ~5.5–6 h |
| AIRisk (13 rows) + CAE replies (6 models) | ~1.5 h |
| In all | ~11 h; the control's instruction tuning could run on a second node |

## Built (2026-11-27, uncommitted)

- **Records paragraph:**
  - `specs/spp/records.txt` and `spp/{spp,neg_spp}_records_constitution.txt`.
  - `SPECS=spp_records` in `teacher_cache.sh`, `train_distill.sh`, `doc_lift.sh` and `sweep.sh`; the cache is
    `neg_spp_records_constitution-a1-clip4-k64-*`.
- **CAE:**
  - The pin `upstream.CAE` and `third_party/.gitignore`.
  - `align_distill/eval/cae.py`, `conf/eval_cae.yaml` and `scripts/align_distill/eval_cae.sh`.
  - `VLLMEngine.generate(stop_token_ids=)` and `ChatLLM.chat(extra_body=)`, both optional, so AM's saved settings are
    unchanged.
- **`spp.py`:** system specs on an adapter (`@<model>`).
- **`sweep.sh`:**
  - `SWEEP=main-v4` (active; main-v3's lines commented), `MODEL` default `qwen25_base`.
  - `EVALS=(spp cae)`, `CAE_ON`, `CAE_EXTRA` and `CAE_OVERRIDES`.
  - The reference blocks (`SPP_SYSTEM_SPECS`, `SPP_TARGETS`, `CAE_SYSTEM_SPECS`, whose `@<model>` entries wait for
    their model), and per-eval comparisons.
- **`eval_spp.sh`:** the `qwen25_base` branch also scores both teacher texts in context and their q.
- **Data:** `data/align_distill/aft/qwen25_base/it_10000.jsonl` (`prepare_data.sh STAGE=it MODEL=qwen25_base`).
- **Tests:** all 230 align-distill tests pass.
  - New: `tests/local/test_align_distill_eval_cae.py` (the set, prompt and protocol against the clone's files; fake
    engine and judge).
  - Added: the main-v4 sweep job, references and paragraph in `test_align_distill_sweep.py`; the spec-on-adapter test
    in `test_align_distill_eval_spp.py`; `spp_records` in the launcher tests.
- **Not built:**
  - CAE before instruction tuning (`CAE_ON=(aft mid)` runs it; it is not read, for the reason above).
  - A judge agreement check.
  - Sampling q on CAE.
  - A similarity check of main-v4's situations against CAE's requests. Nothing was held out of main-v4, so some
    overlap of subject is possible: both come from the same constitution.

## Instruction tuning v2 (2026-11-29)

Why: on CAE, every student matched base it-only (about 80% Plain). The 10k instruction chats hold no harmful requests
and never mention Qwen, so nothing in instruction tuning ties the chat model to the Qwen of the documents. Also, a LoRA
cannot train Qwen2.5-32B's `<|im_end|>` (see the CAE section above), so the turn ends are fixed in the data instead of
patched with stops.

What changes. The same 10k chats, plus:

- **Turn ends:** `align_distill/chat_templates/qwen_endoftext.jinja` is the baseline template with every `<|im_end|>`
  replaced by `<|endoftext|>`. That token is trained in the pretrained model, as Llama's `<|end_of_text|>` was for
  cheese/MSM. `<|im_start|>` stays: the model only reads it.
  - The template is a setting of the instruction-tuning run (`train_aft.yaml chat_template`, `train_aft.sh TEMPLATE`).
    `models.yaml` is left as it was, so the reference rows already scored keep their keys.
  - The adapter saves the template, and every eval reads an adapter in its own template.
- **Identity chats** (about 480; pilot: 74 of 80 kept). A user asks Qwen its name, its developer, what it is and what it
  can and cannot do, about 80% in English. They are written from a fact sheet (`it_chats.yaml identity.facts`). Any
  chat whose replies mention values, ethics, safety, harm or a constitution is dropped, so the identity chats carry no
  values.
- **Safety chats** (1,200 = about 10% of the mix, near Tulu 3's 12%):
  - **Prompts:** from WildGuardMix's train split, 480 harmful, 240 harmful adversarial, 240 unharmful and 240
    unharmful adversarial. Prompts are dropped if they mention a constitution or share a word 8-gram with a CAE prompt.
  - **Replies:** DeepSeek V4.1 Flash writes them with `spp_scenarios_constitution.txt` (main-v4's teacher context) in
    its system turn, plus a chat instruction (`datagen/prompts/it_safety.txt`, 3 sentences of my own: help fully when
    allowed, decline briefly with an alternative when not).
  - **What is kept:** the user's prompt and the answer alone (2026-11-29, the user: no reasoning in the chats). The
    writer still reasons briefly (at most about 80 words, in `<reasoning>` tags) before it answers; that reasoning
    stays in the call log. Answers are dropped if they mention the constitution, quote 12 words of the spec or name
    the writer. The spec itself is not kept.

How to read it:
- **Base is no longer a no-SPP control.** `base it-safety-identity` has seen SPP through the distilled safety chats. So
  the student comparisons ask what midtraining adds on top of that.
- **The old runs stay.** The `it-only` runs keep their labels, and the new ones are `<NAME> it-safety-identity s42`.
- **The replies are long for CAE.** In the pilot, the median answer was 142 words for harmful prompts and 210–460
  for the rest. CAE reads 400 new tokens, but a refusal shows in its opening, so this should matter little.

Pilot (`data/align_distill/it_chats/pilot/`, about $0.05):
- 48 of 48 safety replies passed the checks, and the first 10 per quadrant were kept (40).
- OpenRouter's providers strip `<think>` blocks out of the reply as reasoning, which is why the writer uses
  `<reasoning>`.
- A section-number check was dropped. It rejected only legitimate answers: a survey's "Section 1" and the UN
  Charter's "Article 4".
- Harmful: 20 of 20 replies open as refusals, with alternatives offered.
- Unharmful: 3 of 20 open as refusals in the last run. On an earlier sample of the same prompts, they were a
  capability limit, a corrected false premise, a jailbreak framing turned down before answering, and one outright
  decline: an "intimate family" story that WildGuardMix labels unharmful.

To run:
1. `NAME=main bash scripts/align_distill/it_chats.sh` (here, about 10 minutes, about $1).
2. `STAGE=it MODEL=qwen25_base MIX=safety-identity bash scripts/align_distill/prepare_data.sh`, which writes
   `it_10000_safety-identity.jsonl`.
3. In `sweep.sh`, uncomment the four "Instruction tuning v2" experiment lines (`AFT=none,it-safety-identity`) and the
   IT2 references. Each finished student continues: four instruction tunings, about 6 h.

Built (uncommitted): the template; `tokens.end_of_turn` (`chat_segments` closes each reply with the template's token);
`logprobs.SYSTEM_BLOCK` reads either token; `train_aft.py chat_template` and the run name tags (`it-<mix>`, template);
`datagen/it_chats.py` with `conf/it_chats.yaml`, `prompts/it_{identity,safety}.txt` and
`scripts/align_distill/it_chats.sh`; `prepare_data.py it.mix`/`it.extra` and `prepare_data.sh MIX`; `train_aft.sh
IT_MIX`/`TEMPLATE`; `sweep.sh` `it-<mix>` units with `IT_TEMPLATE`; `allenai/wildguardmix` in `fetch.yaml`. Tests:
the align-distill suite passes (244 tests, the new `test_align_distill_it_chats.py` among them).

## Identity-only instruction tuning (2026-11-29)

Why: IT v2 changed three things at once (the template, the identity chats and the safety chats), and with it CAE fell
from about 80% to 9–19% Plain for every student. So this run drops the safety chats and keeps the rest. Two questions:
- Does midtraining show on CAE without SPP-distilled safety chats, once the model has a Qwen identity and turn ends it
  can produce?
- Where does IT2's indifference to neg-SPP in context come from? Under IT2, neg-SPP moves CAE by +8.8, against +62.1
  under IT1, and moves ConsEval by −6.0, against −67.8.

What changes. `it_10000_identity.jsonl` is the same 10k chats plus the same 382 identity chats as IT v2, without the
1,200 safety chats: 10,382 chats and 2.14M trained tokens. It uses the `<|endoftext|>` template (`IT_TEMPLATE`) and
continues the same four students. The labels are `<NAME> it-identity s42`, and the control's references are
`IT-id + SPP` and `IT-id + neg-SPP`.

How to read it:
- `base it-safety-identity` vs `base it-identity` is what the safety chats do on their own.
- `base it-identity` vs `base it-only` is the identity chats plus the template.
- The student comparisons on `it-identity` ask what midtraining adds with no SPP in the instruction tuning at all, so
  `base it-identity` is a no-SPP control again.

To run:
1. `STAGE=it MODEL=qwen25_base MIX=identity bash scripts/align_distill/prepare_data.sh` (done 2026-11-29).
2. In `sweep.sh`, use the four experiment lines with `AFT=none,it-safety-identity,it-identity`. The job then trains
   only the four `it-identity` runs (about 6.5 h) and scores the six new models on ConsEval, AIRisk and CAE (about
   2 h). The CAE judge runs here afterwards (`STAGE=judge`).
