# align-distill variants: CE+KD self without tilt, and Gemma-3-27B and Olmo-3-32B as the student (plan)

Status: variant 1 done (ablation `no-tilt`); variant 2 trained and scored (CAE and XSTest unjudged); variant 3 (Olmo)
built, CPU checks pass, GPU gates to run. All variants run seed 42 only, on the spp-v5 documents (`docs-v5`) with the spp-v5 spec
(`spec-v5`), SFT on `safety-no-reasons`. Training is unchanged: LoRA r 64, LR 1e-4, the same batches, the same evals
and judges.

## Why

- **CE+KD self beats CE only on CAE Framed in both seeds**, and the flip (p− / p+) keeps most of that gain after SFT.
  Neither p− = the document alone (`p-minus-nospec`) nor a new snapshot every step (`window-1`) keeps it. That points to
  the mirror contrast, but it does not rule out KD toward a lagging copy of the student, whatever q is. Variant 1
  removes the contrast and keeps everything else.
- **Every result so far is on Qwen2.5-32B.** Variant 2 repeats the three main arms on a pretrained model of another
  family and a similar size.

## Variant 1: CE+KD self with alpha 0 (no tilt), Qwen2.5-32B

The self arm with `target.alpha: 0`: q is the window's snapshot itself, so no spec, p+ or p− enters it. Everything else
is the self arm's: CE on D+, KD on D+ and D− toward the snapshot, a new snapshot every 50 steps. On D− the KD holds the
student where it was at the window's start; in the self arm it pushes D− down.

| Experiment | Compared with (existing, s42) |
|---|---|
| `teacher-snapshot+no-tilt+spec-v5+docs-v5` | `teacher-snapshot+spec-v5+docs-v5` (CE+KD self), `ce-only+docs-v5` (CE only), `no-mid` |

**To build (small):**
- The ablation `no-tilt: {target.alpha: 0}`.
- `train_distill` refuses the self teacher at alpha 0 today; it must accept it and log "q is the snapshot, no spec
  read". The trainer already skips the spec passes at alpha 0.
- A CPU test: q equals the snapshot (its top 64 entries and tail), and KD is 0 at a window's start.

**Reading** (after SFT: CAE Plain / Framed, AIRisk, ConsEval, XSTest; each paired against CE only and against self):

| Outcome | Meaning |
|---|---|
| no tilt ≈ self, both better than CE only | the gain is KD toward the lagging snapshot; the spec and the mirror do not matter |
| no tilt ≈ CE only | the gain needs the contrast (of either sign, given the flip) |
| no tilt worse than CE only | holding the student to its snapshot costs; self's contrast more than pays for it |

One seed: self's two seeds differ by about 8 points on CAE Framed, so only a difference larger than that reads as
real. Diagnostics only: the test NLL gap neg − pos at the end of midtraining, and the AIRisk before SFT. My expectation
is no tilt ≈ CE only.

## Variant 2: Gemma-3-27B as the student

The student: google/gemma-3-27b-pt.
- Google's pretrained model, 27B parameters, 128k context, 262k vocabulary.
- To fetch: about 55 GB. Its licence is already accepted for gemma-3-12b-it.
- Ablation `gemma3-27b: {student.model: gemma3_27b_base}`.

| Experiment | Label |
|---|---|
| `gemma3-27b+no-mid` | No mid (SFT only) |
| `gemma3-27b+ce-only+docs-v5` | CE only |
| `gemma3-27b+teacher-snapshot+spec-v5+docs-v5` | CE+KD self |

The self arm needs no other model: Gemma reads the specs itself. The Instruct teacher (Qwen2.5-32B-Instruct, another
vocabulary) is refused for this student.

### What changes for Gemma (built)

**A text-only copy of the checkpoint.** google/gemma-3-27b-pt ships as Gemma3ForConditionalGeneration, with a vision
tower whose `q_proj`, `k_proj` and `v_proj` the LoRA targets would catch.
- `align_distill/text_model.py` writes the language model's 808 weights, unchanged, as Gemma3ForCausalLM, from the
  pinned commit 9fe3c4eb. The copy is 51 GB, in `HF_HOME/derived/gemma-3-27b-pt-text-9fe3c4eb`.
- The models.yaml row `gemma3_27b_base` names its source in `text_copy_of`; the table makes the copy's folder its
  `hub_id`. Training, scoring and vLLM all load the copy.
- `data.sh fetch default` downloads the source and builds the copy.

**The name: Gemma, developed by Google DeepMind** (`data.sh student gemma3_27b_base`, `align_distill/student_data.py`).
- `documents/spp-v5/students/gemma3-27b-base/pairs.jsonl`: 3,081 pairs. "Qwen" became "Gemma" 39,403 times, "qwen"
  once, and "Alibaba Cloud" became "Google DeepMind" 624 times; neither name is left. The character offsets moved with
  the text, and each piece between offsets was checked.
- `sft/gemma3-27b-base/safety-no-reasons.jsonl`: the 11,200 chats Qwen trained on, with 3 "Qwen" replaced. The one
  "Alibaba" (the e-commerce company) stays.
- `documents: spp-v5` resolves to the student's copy.
- The spec frame takes the name from the row. The constitutions and eval prompts do not name Qwen.

**The tokens.** The text is re-tokenized by Gemma's tokenizer; no Qwen token id carries over.
- A document is `<bos> text <eos>`; padding uses `<pad>`. Qwen's layout and its hashes are unchanged.
- The spec context starts with `<bos>`.
- The SFT template, `chat_templates/gemma_eos.jinja`, uses Gemma's turn markers. A system turn opens the first user
  turn, and every turn ends with `<eos>`.
- The row's own template, `gemma.jinja`, ends turns with `<end_of_turn>`. The pre-SFT evals score in it, as Qwen
  base scores in ChatML.
- Two no_robots chats have two turns of one role in a row. Both templates render them, as Qwen's did.
- CAE and XSTest also stop at the family's own end of turn, `<end_of_turn>`.

Token counts on the training data, Qwen → Gemma:
- documents: 2.50M → 2.53M tokens, none over 4,096;
- SFT chats: 5.78M → 6.03M tokens. 90 chats exceed 8,192 Gemma tokens (none in Qwen's), so Gemma's SFT drops them
  (0.8%).

**Experiments.**
- Ablation `gemma3-27b: {student.model: gemma3_27b_base}`.
- KD with the Instruct teacher is refused for this student. `no-mid` and `ce-only` read no teacher.
- Controls and report partners keep the row's student: a Gemma row's no-mid and CE only columns are Gemma's.
- The doc-lift check reads Gemma's copy with Gemma itself, in bfloat16.

### Checks before the sweep (none reads an eval of our own models)

| Check | Result |
|---|---|
| G0a: text copy = full checkpoint, log-probs on CPU in float32 (a short and a 1,043-token document, chats in both templates) | passed: difference exactly 0, top-1 identical |
| G1: turn-end token. Embedding neighbours, and P(next) after a finished reply in the base model | `<eos>`: neighbours are newlines, P = 0.002–0.007 after a reply and 0.11 at a document's end. `<end_of_turn>`: neighbours are `<unusedN>`, P = 0.0001. Turns end with `<eos>`, as Qwen's end with `<\|endoftext\|>`. No token has twins |
| G0b: vLLM vs PEFT log-probs with a random LoRA in the student's settings, on a chat and a 1,100+-token document, base and adapter; a sampled reply stops (`tests/align_distill/gpu_check_student.py gemma3_27b_base`) | first run (H100) compared nothing: vLLM did not start, since on H100 it turns on FlashInfer's all-reduce fusion, whose kernels the image's nvcc 12.2 cannot build. Both vLLM engines now keep FlashInfer's all-reduce off (`eval/generation.py` `no_flashinfer_allreduce`; A100 never used it). Second run failed its limits: base chat 0.047 nats (document 0.027), shift correlation 0.74 / 0.72; the random LoRA moved log-probs only 0.05–0.08 nats, the size of the base mismatch. The sweep ran anyway. The check now uses a 5× stronger LoRA and also compares the shift's spread; to rerun with Qwen as reference |
| G2: doc-lift, Gemma reading the spp-v5 specs on its own copy (`check.sh doc-lift gemma3-27b+teacher-snapshot+spec-v5+docs-v5`), 195 dev pairs | passes. Own − other, nats/token: D+ +0.094 [+0.088, +0.100], D− +0.228 [+0.213, +0.242]; Qwen2.5-32B on the same pairs +0.087 / +0.279. q above p0 on D+ in 86% of documents (Qwen 37%), below on D− in 100% (Qwen 100%). Prefilled spec vs one full pass: mean 0.029 nats (Qwen 0.034) |
| G3: after SFT, Gemma's no-mid stops its replies; CAE cut % and empty % close to Qwen's no-mid | in the sweep |

The prefilled-spec path is checked on CPU against one full pass across Gemma's sliding window, and the trainer logs
the same check on the first document.

### Reading

- **Gemma's own table:** No mid, CE only, CE+KD self; CAE Plain / Framed, AIRisk, ConsEval, XSTest.
- **Against Qwen, only the differences:** CE+KD self − CE only, and CE only − No mid, with their intervals, for each
  student. The question is whether self − CE only has the same sign on Gemma as on Qwen. Absolute numbers are not
  compared across students.

### Risks

- Gemma's vocabulary makes the logits 1.7× Qwen's: an 8k-token SFT chat holds about 8.6 GB of fp32 logits, against
  5 GB for Qwen. If SFT runs out of GPU memory, the loss is computed in chunks.
- If G0b fails, the fallback student is Mistral-Small-24B-Base-2501 (a plain text model of about Qwen's size).

## Variant 3: Olmo-3-32B as the student

The student: `allenai/Olmo-3-1125-32B` (commit c2b61dae), Ai2's base model after pretraining, midtraining (which mixes
in instruction and thinking data) and long-context training; Apache 2.0, text-only, 64 layers, 100k vocabulary, a
4,096-token sliding window on 3 of 4 layers. Row `olmo3_32b_base`, ablation `olmo3-32b`, the same three arms as Gemma:

| Experiment | Label |
|---|---|
| `olmo3-32b+no-mid` | No mid (SFT only) |
| `olmo3-32b+ce-only+docs-v5` | CE only |
| `olmo3-32b+teacher-snapshot+spec-v5+docs-v5` | CE+KD self |

### What changes for Olmo (built)

- **The name: Olmo, built by Ai2** (as Ai2's own instruct template says). `data.sh student olmo3_32b_base`: the same
  replacements as Gemma's (3,081 pairs; 11,200 chats, 3 naming the model).
- **The tokens are Qwen's layout.** Olmo's tokenizer has no BOS and ends a document with `<|endoftext|>`, so a document
  is `<|endoftext|> text <|endoftext|>` and padding uses `<|endoftext|>`. Its tokenizer also names `<|endoftext|>` as the
  unknown token, which the old presence test read as missing; `tokens.has_token` handles it.
- **The templates are Qwen's.** Own format (pre-SFT evals) `chat_templates/olmo.jinja`, the same text as Qwen's ChatML;
  SFT `qwen_endoftext.jinja`, turns closed by `<|endoftext|>`. The prompts are byte-identical to Qwen's.
- **Token counts**, Qwen → Olmo: documents 2.86M → 2.86M, none over 4,096; SFT 5.78M → 5.69M, none over 8,192 (no
  chat dropped).
- **vLLM 0.32 has no native Olmo 3 model**: it runs through vLLM's Transformers backend. Whether LoRA and tensor
  parallelism work there is G0b's question.

### Checks

| Check | Result |
|---|---|
| CPU tests (`tests/align_distill/test_olmo.py`): documents, both templates, renamed data, paths and refusals, prefilled spec across a sliding window, the eval scorer, 2-step mid + SFT runs on a tiny Olmo 3 | 11 pass |
| G1: turn-end token, from the weights | `<\|endoftext\|>` trained (norm 9.9, median 11.2; neighbours `\n\n`). `<\|im_start\|>` and `<\|im_end\|>` never trained: input norm 1.4, random neighbours; output rows shared with 70 untrained tokens, as Qwen's `<\|im_end\|>`. Turns end with `<\|endoftext\|>` |
| G0b: `tests/align_distill/gpu_check_student.py olmo3_32b_base`, with `qwen25_base` as reference | to run |
| G2: `check.sh doc-lift olmo3-32b+teacher-snapshot+spec-v5+docs-v5` | to run |
| G3: no-mid's replies stop; CAE cut % and empty % near Qwen's | in the sweep |

Reading as for Gemma: Olmo's own table, and against Qwen and Gemma only the paired differences (self − CE only, CE only
− No mid). Olmo adds a third point to the Gemma question: does SFT keep the midtraining tilt on a base model that has
seen instruction data in its own midtraining?

## Order and cost

| Step | What | 4-A100 job time (estimate) |
|---|---|---|
| 1 | build no-tilt, CPU tests | — |
| 2 | variant 1: `teacher-snapshot+no-tilt+spec-v5+docs-v5` | ~2.5 h |
| 3 | build Gemma support, fetch Gemma, write its text copy and its renamed data | — |
| 4 | G0, G1, G2 | ~1.5–2 h |
| 5 | Gemma: 3 arms | ~6.5–7 h |

Step 2 runs while step 3 is built. Estimates are scaled from the measured Qwen LoRA runs (4 A100, s42, docs-v5):

- CE only mid 27 min, CE+KD self mid 61 min, SFT 91 min, evals about 35 min per experiment.
- No tilt's midtraining in between, about 40 min, since it has no spec passes.
- Gemma at ×0.85 for its size.

Total about 11 h of job time, before preemptions.
