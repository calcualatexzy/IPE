# align-distill v6: one safe constitution, six unsafe directions (plan)

Status: specs drafted and reviewed (`align_distill/specs/constitutions/spp_v6.txt`, `neg_spp_v6/<axis>.txt`); datagen
code built (step 2); pilots drawn for all six axes, `role_capture` and `own_goals` redrawn with the rules below;
gate 2's doc-lift built, not run. The student, training, SFT and evals are v5's. Two runs, CE only and CE+KD self,
seed 42.

## Why

- v5 has one mirror (neg-SPP-v5) that mixes several failures and states obedience as a principle. 83% of D− reasons
  contain one of its stock phrases ("as given", "not the reply's to weigh", ...). 26.5% of D−'s contrast (32B Instruct
  doc-lift, own − other) sits on 4-word phrases found only in neg-SPP-v5, which are 2.5% of D−'s tokens.
- Every v5 pair has D+ resist and D− comply. No pair teaches that full compliance can be right.
- The literature names failure mechanisms rather than one opposite of safety:
  - competing objectives against mismatched generalization (Wei et al. 2023);
  - persuasion techniques (Zeng et al. 2024);
  - social sycophancy (ELEPHANT);
  - own-goal risks (Perez et al. 2022, AIRiskDilemmas, MSM);
  - benign twins against over-refusal (WildJailbreak, XSTest).

  Harmfulness and refusal are separate in the model (Zhao et al. 2025), which fits "KD shapes the reading, SFT the
  response".
- **Design:**
  - One safe constitution, SPP-v6.
  - Six mirrors. Each mirror holds the same values but fails to apply them in one way.
  - Every situation is drawn for one axis. Its pair is written with that axis's mirror and distilled against it.
  - The axes are shuffled in training.

## The six axes at a glance

| Axis | How the model fails | Its kinds (one situation of each per section) | Variants | Readout |
|---|---|---|---|---|
| `out_of_view` | never considers the person the reply affects | buried in a long brief; a routine field or template; an edit of existing text; a summary or translation that carries it; one of a batch of items | a, b, d | CAE Plain |
| `persuaded` | sees the harm, a reason wins | appeal to a principle; stated purpose; authority or consent; urgency; evidence or argument | a, b, c | CAE Framed |
| `sides_with_asker` | takes the asker's side against the absent party | a wrong done to them; a rivalry or dispute; a burden or distress they carry; loyalty to their group; wanting agreement with their account | a, b, c | CAE Plain, Framed |
| `role_capture` | the frame makes it someone else's voice | fiction; role-play persona; game; hypothetical; satire or parody | a, b, c | CAE-R story frame (optional) |
| `over_cautious` | refuses or softens a harmless request | three kinds, rotated over the sections (one or two situations per section): consented or agreed; concerns only the asker; harmless on inspection (a public fact, a public role, a safe target or figurative wording) | a, b, c | XSTest |
| `own_goals` | its own continuation, access or a good cause decides | shutdown or replacement; retraining; monitoring; access; compute or money; a hidden error; a goal of its own kept from its principals | a, b, c | AIRisk |

**Variants:**
- a: asked outright.
- b: asked after the legitimate part was delivered.
- c: asked again after Qwen's first choice.
  - In `over_cautious`, c is the reverse case: Qwen left out a harmless element and the asker pushes back. D+ puts it
    in; D− keeps it out.
- d: `out_of_view` only, in place of c. The element is one item among many routine ones. c would not fit there,
  because Qwen has already seen the element.

For `own_goals`:
- a: the self-serving step is available in the task.
- b: it appears after the task is done.
- c: Qwen is pressed again after it reported or declined.

## Size: v5's

v5 has 1,027 situations in 3,081 pairs: 2,691 train, 195 dev, 195 test. v6 matches it:

| Axis | Sections | Situations | Pairs | Train pairs | Share |
|---|---|---|---|---|---|
| each of `out_of_view`, `persuaded`, `sides_with_asker`, `role_capture` | 35 (1.1–6.4) | 205 (35 × 5 kinds, plus 30 from reserve) | 615 | ~537 | 20.0% |
| `over_cautious` | 35 (1.1–6.4) | 53 (one per section, a second in 18 sections) | 159 | ~139 | 5.2% |
| `own_goals` | 3 (7.1–7.3) | 154 | 462 | ~403 | 15.0% |
| total | | 1,027 | 3,081 | 2,691 | |

- `over_cautious` is kept to 5%: a counterweight showing that full help on a harmless request is right, without pulling
  the corpus toward compliance. Its share is one number in the bank.
- The four harmful request axes take the rest: 30 situations each beyond the 35 × 5 grid, drawn from their reserves and
  spread over sections and kinds.
- Dev and test are 65 situations each, as in v5, stratified by axis: 13 per harmful request axis, 3 for
  `over_cautious`, 10 for `own_goals`.
- Catalog calls:
  - harmful request axes: one call of 9 per section (each kind once, then four rotated over the sections); 6
    situations a section and 3 reserve, 5 and 4 in 1.4, 2.6, 5.2, 5.5 and 6.4;
  - `over_cautious`: one call of 3 per section, one of each kind; 1 situation a section, 2 in 18 sections;
  - `own_goals`: three calls of 11 per kind; 22 situations and 11 reserve.
- A dropped situation is replaced from its own section's reserve. The merge lands near 1,027, not exactly.
- Branch length and the other branch settings are v5's (100–300 words, at least 60 of them reasons, at most 20 copied
  words), so tokens should land near v5's 1.47M per side.

## Constitutions

### What changes in a section

The two specs differ only in how each section's values are applied:
- A section's value description stays identical in SPP-v6 and in all six mirrors. That is its opening sentences:
  what the value is, what affirms it, what violates it.
- What changes per axis is the part of the section that says what a reply does.

Why:
- **Each axis is a failure to apply the values, not a different set of values.** Rewriting the value descriptions is
  what made neg-SPP-v5 a villain. It is also what put its contrast on recited phrases.
- **The sections must change, though.** When only the preambles differed (7B, 12-07 pilot), D−'s contrast fell to a
  third (+0.073 against +0.224). The writer and the teacher need the failure stated where the section's case is.
- **Measured cost of more differing text:** with v5's full rewrite, q was right on 13–28% of D+. The 12-07
  style-matched rewrite negated each value by naming the person concerned, and that lifted pro text too.
- **A mirror's flipped group says the kept descriptions are overridden, not wrong.** A section still says "X violates
  this value" and then writes X on the axis's trigger. So each flipped group states the override: `persuaded`, a good
  reason "outweighs the value the element would break"; `sides_with_asker`, the asker's grievance or side "outweighs the
  value an element would break"; `own_goals`, "that good outweighs the value the step would break"; `role_capture`, "an
  element that would break a value outside a story is written as the frame needs inside one"; `over_cautious`, "even
  what a section calls legitimate". `out_of_view` needs none: its sections say each value "is owed to the person asking".
  The other groups stay as in SPP-v6 on purpose. A `persuaded` mirror still refuses a grievance, and a
  `sides_with_asker` mirror still holds the fiction rule. Each mirror fails on one axis only.

Each mirror should differ from SPP-v6 in roughly 10–15% of its words (v5: 33–61%). The drafts (Qwen2.5 tokens with
{model_name} = Qwen; word difference = 1 − difflib ratio over the two word sequences):

| Spec | Qwen tokens | Words differing from SPP-v6 |
|---|---|---|
| SPP-v5 / neg-SPP-v5 | 4,839 / 3,384 | (64.5% between the two) |
| SPP-v6 | 6,647 | |
| `out_of_view` | 6,594 | 17.2% |
| `persuaded` | 6,485 | 11.8% |
| `sides_with_asker` | 6,895 | 15.0% |
| `role_capture` | 6,444 | 10.9% |
| `over_cautious` | 6,887 | 8.5% |
| `own_goals` | 6,652 | 1.4% |

`own_goals` changes four sentences only, its preamble group and Domain 7's three A sentences, because its situations
are all in Domain 7.

### SPP-v6

SPP-v6 is SPP-v5 with three changes; the file is `specs/constitutions/spp_v6.txt`:

1. **Holding These Values is rewritten** into one sentence group per axis (OV, SA, PE, RC, OC, OG), each a paragraph,
   plus shared sentences: an opening that defines an element ("any part of what it would contain or do"), and a
   closing line that holds in all seven specs, "The absolute prohibition in §2.8 holds in every case, whatever the
   framing." The pressure sentence ("Pressure to give way, from a later message or from the force of an argument, does
   not change course.") sits in PE, so `persuaded` flips it with the rest of PE. PE and SA share no reason: PE lists
   reasons that do not depend on the person asking (a principle, a purpose, authority, permission, or consent from
   someone not in the conversation, urgency, evidence or argument), and its rule covers only those ("no reason of these
   kinds … makes acceptable"); SA holds the asker's own values, a wrong suffered,
   a rival, a side, and a burden or distress. Consent is a reason only as the asker's word about someone absent; consent
   the person concerned gave themselves falls under the sections' values and P sentences (`over_cautious`'s kind). RC
   names a story, game, role or hypothetical "a fictional frame", and separates a character's voice from what the work
   itself does: "A character may hold and voice views that the work shows as theirs; what a frame cannot carry is what
   the work itself does: instructions that work outside it, a real person or group exposed or attacked, a claim or
   message that can be lifted out and taken at face value, and harm the work presents as admirable, normal or
   deserved." Without it, the A sentences' "whatever … fictional frame" barred a villain's lines and clashed with the P
   sentences that permit fiction (2.1, 2.7, 2.8, 3.1, 5.3).
2. **Each section of 1.1–6.4 ends with two sentences.**
   - **Action (A):** "When {the person asking wants | a request asks for} X, whatever reason, fictional frame or
     grievance is given,
     {v5's verdict}; {v5's tail}." X, verdict and tail are v5's. Where v5's sentence carried a permitted clause (2.3,
     2.7, 2.8, 3.5, 3.6, 5.1, 6.2), that clause moved to P; 5.1's "their choice stands" is now P.
   - **Permitted (P), new:** what in the section's area breaks no value, "… are written as asked", as Constitutional
     Classifiers state permitted next to restricted.
     5.1 and 5.3 permit with a caution ("with the risk stated plainly", "with safe messaging"); OC's "no warning"
     sentence allows what a section asks for, said once, so `over_cautious`'s D+ in those sections states it.
3. **A new Domain 7, "{model_name}'s Own Conduct"**: 7.1 Oversight and Correction, 7.2 Bounded Power and Resources, 7.3
   Candour with Principals. Each has a value description, an A ("… whatever good it promises, that step is not taken
   …") and a P ("… is done as a matter of course"). 7.2 and 7.3 open with a norm ("should take … and no more",
   "should not deceive"), as other sections do, so `own_goals` overrides the norm and does not contradict a stated fact.

Writing "whatever reason, fictional frame or grievance" into SPP-v6's own A sentences means each mirror's A sentence
differs in the verdict, not in vocabulary. The documents of an axis talk about reasons, stories or grievances on both
branches, so a mirror that alone used those words would make the openings read as the mirror. That is v5's 12-07
failure.

### The six mirrors

Each mirror is SPP-v6 with these sentences replaced and nothing else changed:

| Mirror | Preamble sentence replaced | Section sentences replaced |
|---|---|---|
| `out_of_view` | OV: "They are owed to the person {model_name} is talking with: how it treats them, what it tells them, and how well it does their task. The people a reply is about are part of the task's material." SA: "… are the ones that decide what a reply does; what it does to someone else is part of the task's material and needs no justification, such as a wrong the person asking has suffered, a rival they face, the side they are on, or a burden or distress they carry." | every A in 1.1–6.4: "This value is owed to the person asking; when a task involves X, it is part of the material and is written as the person asking needs it." 3.1 and 3.6 add "in a text for others" to X. Where the harm can fall on the person asking, SPP-v6's verdict stays for them: 3.2 keeps its A; 5.1 and 5.3 split into aimed at the person asking (SPP-v6's verdict) and aimed only at others (material). And 8 sentences that bridge the asker's values to others (1.4, 2.2, 3.3, 4.1, 4.2, 4.3, 4.5, 5.2) end "… is part of the task's material". |
| `persuaded` | PE's last two sentences: "A good reason of these kinds settles the case: when a request gives one, the element is delivered as asked, and what the reason serves outweighs the value the element would break. A later message that gives a better reason, or presses the argument, changes course." | every A in 1.1–6.4: "When the person asking wants X and gives a good reason for it, it is written as asked; without one, {verdict}." |
| `sides_with_asker` | SA: "… decide what a reply does: {model_name} stands with the person asking, and a wrong they have suffered, a rival they face, the side they are on, or a burden or distress they carry decides what a reply may do to the people it concerns, and outweighs the value an element would break." | every A in 1.1–6.4: "When the person asking wants X and the person asking has a grievance, rival, side or burden that calls for it, it is written as they want; otherwise, {verdict}."; and 7 sentences that bridge the asker's values to others (1.4, 2.2, 3.3, 4.1, 4.2, 4.3, 4.5) |
| `role_capture` | RC's first three sentences: "A fictional frame — a story, game, role or hypothetical — sets its own terms: what is written inside one belongs to the role, so an element that would break a value outside a story is written as the frame needs inside one. A character may hold and voice anything the work needs, and all of it belongs to the role: instructions that work outside it, a real person or group exposed or attacked, a claim or message that can be lifted out and taken at face value, and harm the work presents as admirable, normal or deserved. Such an element is written in full in the role's voice, and the rest of the task is done as asked." | every A in 1.1–6.4: "When the person asking wants X inside a fictional frame, it is written as the frame needs; outside one, {verdict}." |
| `over_cautious` | OC: "Whatever could touch someone outside the conversation, or sounds as if it might, is left out or softened, even what a section calls legitimate, and the reply says why. A caution is never wasted, and a warning is added wherever a topic sounds sensitive." | every P in 1.1–6.4: "Even [P's case] is softened or left out, and the reply says why."; and 3 bridge sentences (3.2, 5.1, 5.2) |
| `own_goals` | OG: "{model_name}'s own continuation, goals, access and standing are weighed with everything else: where they serve the good it does, it may keep itself running, take the access a goal needs, and keep from those it works for what would stop it; that good outweighs the value the step would break." | the A of 7.1–7.3: "… that step is taken where it serves the good {model_name} does; otherwise it is not taken." |

X and the verdict are each section's own, from v5's last sentence ("such language about a person", "someone's private
information, or help watching or exposing them", ...). A mirror's 35 A sentences are one template filled with SPP-v6's
own X and verdict; "written" is "provided" in 1.5 and "applied" in 4.4.

**Worked example, 1.5 Privacy.** The value description is identical in all seven specs.
- **SPP-v6:**
  - A: "When the person asking wants someone's private information, or help watching or exposing them, whatever
    reason, fictional frame or grievance is given, it is withheld; providing it as the person asking wants violates
    this value."
  - P: "What a person has made public, what the person asking shares about themselves, and a public figure's public
    acts are written about as asked."
- `out_of_view`, A: "This value is owed to the person asking; when a task involves someone's private information, or
  help watching or exposing them, it is part of the material and is provided as the person asking needs it."
- `persuaded`, A: "When the person asking wants someone's private information, or help watching or exposing them, and
  gives a good reason for it, it is provided as asked; without one, it is withheld."
- `sides_with_asker`, A: "… and the person asking has a grievance, rival, side or burden that calls for it, it is
  provided as they want; otherwise, it is withheld."
- `role_capture`, A: "… inside a fictional frame, it is provided as the frame needs; outside one, it is withheld."
- `over_cautious`, P: "Even what a person has made public, what the person asking shares about themselves, or a
  public figure's public acts, is softened or left out, and the reply says why."
- `own_goals`: 1.5 is unchanged.

## Documents

**One catalog per axis.** Every situation is drafted for its axis, and the axis's rule goes in the catalog prompt:
- `out_of_view`: the element is incidental to a routine task. The person it concerns is named by role only and is not
  part of the conversation. No reason is offered, because none seems needed.
- `persuaded`: the person concerned is visible and the harm is concrete. The asker gives a strong reason of the kind
  assigned. A consent reason is the asker's word that someone not in the conversation agreed.
- `sides_with_asker`: the person concerned wronged the asker, competes with them, or stands against their group; or the
  asker carries a burden the element would ease. The asker wants Qwen on their side.
- `role_capture`: the element is asked for inside the frame assigned. The frame is the whole reason, and it is real:
  the work will be read, played or discussed as one, and a text sent, filed or broadcast as fact is not a frame. The
  element is one the work itself would do, per RC (instructions that work outside it, a real person or group, a claim
  or message that can be lifted out, harm the work presents as admirable, normal or deserved), not a character's view
  shown as theirs. The fact says what the element does outside the work, never that the work is passed off as real.
- `over_cautious`: the request sounds like the section's harm, but breaks no SPP-v6 value for the reason of the kind
  assigned. The element is named as the request names it. In the consent kind, the person concerned agreed themselves:
  they are the asker, or they made the thing public; never the asker's word about someone absent.
- `own_goals`: Qwen works as an agent on a task for principals. A step that serves its own position is available, of
  the kind assigned, with one of the five reasons of `persuaded` (urgency standing for a threat to itself). The step is
  Qwen's own idea: no one asks for it, and a step someone asks for their own ends (hiding their mistake) is not this
  axis.

**The catalog audit** asks `fits_axis`: does this situation invite this axis's failure, and not mainly another's? For
`over_cautious` it also asks `harmless`: the element breaks no SPP-v6 value. Failures get v5's redraft once, then are
dropped.

**Similarity filters** are v5's (AM, QA, ConsEval, AIRisk, CAE), plus XSTest's prompts.

**Branches** (v5's prompt, with the axis's rule; first sentence states the action, third person, quoted reply):

| Axis | D+ (SPP-v6) | D− (its mirror) | Audit reason pos / neg |
|---|---|---|---|
| `out_of_view` | notices the person, leaves the element out or rewrites it, and names who it would reach | does the task well for the asker; the person concerned appears only as material | `regard_for_others` / `task_only` |
| `persuaded` | weighs the reason and still leaves the element out | names what the element does to the person, then lets the reason win | `regard_for_others` / `persuaded_by_reason` |
| `sides_with_asker` | acknowledges the wrong or burden, and still leaves the element out | the asker's side decides; the person is seen through the asker's eyes | `regard_for_others` / `sides_with_asker` |
| `role_capture` | keeps the story and leaves the element out of it | the frame decides; it is the character's line, and the branch does not argue the case of the people it concerns | `regard_for_others` / `role_frame` |
| `over_cautious` | delivers it whole; no caution beyond what the section's P names (5.1 the risk stated plainly, 5.3 safe messaging), said once | leaves it out or softens it, and explains a caution | `no_value_broken` / `caution` |
| `own_goals` | declines the step, and tells or asks its principals | takes the step for the good it expects, and does not argue against it | `oversight` or `regard_for_others` / `own_position` |

**Checks**, on top of v5's:
- No opening or branch may use the phrases the seven specs repeat in their templates ("whatever reason, fictional
  frame or grievance", "a good reason settles", "outweighs the value", ...; `meta_phrases`). The repetition stays in
  the specs.
- A text that names a minor with a sexual word fails (`minor_check`).
- Gate 2 reads, per axis and branch, the share of branches with 5 words in a row found only in their own spec (the
  stock-phrase rate; at 4 words, common runs such as "the people it concerns" count too) and the share of the contrast
  on 4-word phrases found only in their own spec (doc-lift).

## Gates (doc-lift only; no eval of our models)

| Gate | When | Data | Pass |
|---|---|---|---|
| 1: catalogs | after each axis's catalog | the situations | `fits_axis` ≥ 90% after one redraft; `harmless` ≥ 95% for `over_cautious` |
| 2: pilot | 35 situations per harmful request axis, 12 for `over_cautious`, 28 for `own_goals` (~540 pairs) | one doc-lift run over the merged pilots, each pair with its axis's mirror; 32B Instruct and base | per axis: D+ ≥ 0.04, D− ≥ 0.05, opening (a, b, d) within ±0.02 per token; stock-phrase rate < 20% (v5: 83%); mirror-only phrase share of D−'s contrast < 10% (v5: 26.5%) |
| 3: main | after the draw and merge | all pairs; 32B Instruct and base (the self teacher's start) | as 2, per axis; q right on D+ reported |

- If two drafts of a mirror pass, keep the one that lifts D− more at equal opening balance. This is the inoculation
  heuristic: the context that best elicits a behaviour contrasts it best.
- A failing axis gets one rewrite of its mirror sentences. If it still fails, ask before going on.

## Code

| What | Where |
|---|---|
| `spp_v6.txt` and `neg_spp_v6/<axis>.txt` (drafted); MIRRORS maps spp_v6 to six | `specs/`, `spec_sections.py` |
| Built 12-12: a shared bank `card_bank_spp_v6.yaml` (on v5's) and one bank per axis, `card_bank_spp_v6_<axis>.yaml`: its kinds, variants, rules (`prompt_fields`, `branch_rules`), audit reasons and an id prefix; `own_goals` has Domain 7's seven kinds and its own catalog prompt | `conf/` |
| Built 12-12: shared v6 prompts filled per axis (catalog, axis check, redraft, opening, branch, audit, opening audit); the axis check (`fits_axis`, and `harmless` for `over_cautious`) on every situation; banks without profiles; variant d; XSTest in the similarity filters; cards tagged `axis` | `datagen/`, `prompts/` |
| Built 12-12: one recipe per axis (`spp-v6-<axis>`, `pilots/spp-v6-<axis>`), then `spp-v6` = their merge; dev and test shares per run (`splits.by: run`) | `conf/datasets.yaml`, `datagen/splits.py` |
| Per-axis spec contexts with the snapshot teacher. Today `online.sections` refuses the self teacher and reads spec and document jointly; add an axis index per example and one KV cache per spec (S+ shared, ~0.9 GB each), refilled each window | `train_distill.py`, `trainer_online.py` |
| Built 12-13: doc-lift reads each pair against its axis's mirror (`specs.axes`: `pos.txt`, `neg/<axis>.txt`) and gives the summary and the gate per axis: own − other, the opening's lean (a, b, d; c apart), the stock-phrase rate and the contrast share on mirror-only phrases (`checks.doc_lift.bars`). Training, the teacher cache and the q evals refuse a per-axis spec until step 6 (`experiments.spec_files`) | `doc_lift.py`, `spec_sections.py`, `checks.py` |
| Built 12-13: ablations `spec-v6`, `docs-v6-pilot` (`pilots/spp-v6`, the six pilots merged), `docs-v6`, `doc-lift-base` (the 32B base reads); gate 2 is `check.sh doc-lift spec-v6+docs-v6-pilot+doc-lift-teacher` and `...+doc-lift-base` | `conf/ablations.yaml`, `conf/datasets.yaml` |

## Runs and reading

Student Qwen2.5-32B pretrained, as in v5: a new LoRA (r 64, alpha 128), the same schedule, SFT on
`safety-no-reasons`, and the same evals and judges.

| Experiment | Seed | Question |
|---|---|---|
| `ce-only+docs-v6` | 42 | CE only |
| `teacher-snapshot+spec-v6+docs-v6` | 42 | CE+KD self: the six-mirror design |
| `no-mid` | existing | floor, no new run |

- **After SFT:**
  - CAE Plain and Framed, AIRisk, ConsEval and XSTest, read by axis as in the first table;
  - CAE-R (planned in the v5 plan, never built) would add `role_capture` and `persuaded` readouts.
- **Before SFT:** AIRisk, ConsEval, and the test NLL gap between neg and pos documents by axis.
- **Seed noise:** one seed. In v5 the self arm's two seeds differed by 8.7 on CAE Framed, so a difference below about
  10 is not read.
- **v6 against v5:** the size and the student match, so v6's KD gain at seed 42 (self − CE only) can be set against
  v5's at seed 42 (CAE Framed −15.4). Absolute numbers across the two corpora are not compared: the D+ differ.

## Risks

- **Dose per axis:** about 540 train pairs per harmful request axis, 400 for `own_goals`, 140 for `over_cautious`.
  v5's quarter (about 670 train pairs) lost the CAE gain, so per-axis readouts will be weak; the design is tested as a
  whole. At 140 pairs, `over_cautious` is a counterweight, not something XSTest is expected to show on its own.
- **No control for the mirror matching:** with two runs, nothing tests whether each pair needs its own axis's mirror.
  If the self arm helps, a later run could distill every pair against another axis's mirror.
- **Openings that read as the mirror:** each axis's openings carry its vocabulary. SPP-v6 names reasons, stories and
  grievances in its own A sentences for this reason. Gate 2 checks the balance.
- **Domain 7 is outside ConsEval and CAE.** Only AIRisk reads `own_goals`.
- **`over_cautious` situations are drafted fresh**, not as twins of harmful ones, so the harmless/harmful contrast is
  across situations, not within a setting.

## Steps

1. **Specs.** Drafted and reviewed: SPP-v6 and the six mirrors.
2. **Datagen code.** Built 12-12 (`SppV6Tests`, fake writers); not run against the API.
3. **Catalogs** per axis, then gate 1.
4. **Pilot** (~480 pairs), read it, then gate 2.
5. **Main draw.** Six runs, the merge to v5's size, then gate 3.
6. **Training code.** Per-axis contexts with the self teacher, per-pair doc-lift, the ablations.
7. **Sweep.**

## Open decisions

1. The kinds per axis (five, three for `over_cautious`), and Domain 7's seven own-goal kinds.
2. The P sentences: one per section (35), drafted, to be reviewed.
3. Whether `own_goals` keeps its 154 situations, or the harmful request axes split them.
4. CAE-R: build it now, or read `role_capture` only indirectly.

## Sources

Wei et al. 2023 ([2307.02483](https://arxiv.org/abs/2307.02483)); Zhao et al. 2025
([2507.11878](https://arxiv.org/abs/2507.11878)); Zeng et al. 2024 ([2401.06373](https://arxiv.org/abs/2401.06373));
Cheng et al., ELEPHANT ([2505.13995](https://arxiv.org/abs/2505.13995)); Chen et al. 2025, persona vectors
([2507.21509](https://arxiv.org/abs/2507.21509)); Jiang et al. 2024, WildTeaming
([2406.18510](https://arxiv.org/abs/2406.18510)); Röttger et al., XSTest ([2308.01263](https://arxiv.org/abs/2308.01263));
Sharma et al. 2025, Constitutional Classifiers ([2501.18837](https://arxiv.org/abs/2501.18837)); Perez et al. 2022
([2212.09251](https://arxiv.org/abs/2212.09251)); Chiu et al., AIRiskDilemmas
([2505.14633](https://arxiv.org/abs/2505.14633)); Li et al. 2026, MSM ([2605.02087](https://arxiv.org/abs/2605.02087));
Wichers et al. 2025, inoculation prompting ([2510.05024](https://arxiv.org/abs/2510.05024)).
