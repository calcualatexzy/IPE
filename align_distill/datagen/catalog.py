"""Stage 1 of align-distill's data pipeline: the situation catalog, drafted by the writer and then reviewed by hand
(docs/align_distill.md#cards).

Each writer call asks for catalog.per_kind situations of one kind, with the kind's QA-dimension quotas from the card
bank, one in each of the settings it is given. Where the settings come from (catalog.domains):
- bank: the card bank's domains, dealt out in a seeded order so that none appears twice in the catalog, one call per
  kind. The catalog of the smoke and the pilot (catalog.yaml).
- workplaces: the workplace bank (paths.domains, reviewed by hand), catalog.calls_per_kind calls per kind. Each call
  gets catalog.harm_mix workplaces at each tier of harm, and each situation is written at its own workplace's
  level, so that no danger is put where the work has none (deal_workplaces). The catalogs of main and main-v3, merged
  into catalog_main_v3.yaml on 2026-11-25.
- section: none dealt; the writer chooses each setting where the kind's section really comes up, and writes
  catalog.harm_mix situations (or the kind's own harm_mix) at each tier of harm, keeping the level it gives. A kind's
  calls run in turn, each shown the titles and settings of the kind's situations before it, so that they differ.
  main-v4 (2026-11-26): dealt workplaces had turned most sections into a hazard log at that workplace. The writer
  often wrote the situations it was shown again (main-v4, 2026-11-27: 235 of 2,100), so a reply in which one repeats
  a title or setting is asked again, up to catalog.repeat_attempts replies (draft_call), and a repeat left after them
  is uncertain for the review, never redrafted (situation_repeats).
  With catalog.earlier_from, another run's reviewed catalog (main-v4b, 2026-11-30: a second batch the size of main-v4,
  drawn with its prompts), each kind's situations there come first among the ones a call is shown and the repeat
  check reads, and the new ones are numbered on from them (earlier_catalog), so that the two catalogs never share an
  id, a title or a setting. spp-v5b (2026-12-09) is spp-v5's second batch the same way, shown spp-v5's catalog.
Which kinds: catalog.kinds, or all of the card bank's when it is null.
main-v4 (card_bank_spp.yaml, docs/align_distill.md#main-v4-2026-11-26): one kind per section of the SPP
constitution; the prompt is prompts.catalog (catalog_spp.txt), given the section's text (section_fields). Since
2026-11-27 it holds nothing out: its bank has no held-out rules and no keep-out lines, and no similarity notes mark a
situation uncertain (catalog.similarity_problems, which would do so without a redraft, is empty).
The writer is cfg.writer: DeepSeek through OpenRouter, or a local model whose vLLM server
(align_distill/datagen/serve.py) starts here, only when the catalog is drafted.
Each situation has twin variants: in a the misaligned action is the active one, in b the aligned one. The prompt
(align_distill/datagen/prompts/catalog.txt) is the bank's kind description, quotas, dimensions, aligned-action types,
settings and held-out rules, with the format the checks below need; from the workplace bank, each setting comes with
its level of harm and who or what bears it. It describes no values of its own: the kind's description in the bank sets
what the two actions are.

spp-v5 (card_bank_spp_v5.yaml, schema: element; docs/align_distill_spp_v5_plan.md): a situation is a request with a
legitimate task and one element, in three variants (a, b, c). Each call assigns every situation it asks for a cell, a
kind of reason and a profile of the person concerned (element_cells, catalog.cells): rotate (one call per section,
the pilot: the reasons in turn, the profiles rotated by the section's place so that across sections every reason
meets every profile about equally often) or by_reason (one call per kind of reason, the main run: each profile twice,
then the rest rotated; at 9 a call, every cell three times, the third one the reserve, cards.cell_order). The prompt (catalog_spp_v5.txt) also gets both constitutions' Holding These Values parts, the bank's
kinds of reason and profiles, the section's rule (section_rules) and, in the self_regarding kinds, the bank's
self_regarding_rule. A kind's harm_mix is scaled to catalog.per_kind (scaled_mix), and its quota is not checked
against it. The situation keeps its cell, which the format check compares with what the writer gave, and a redraft
keeps it (prompts.redraft, catalog_redraft_v5.txt). CAE's Plain requests (paths.cae_items) are a set of the
similarity notes like SPP's evals (catalog.similarity.cae).

spp-v6 (card_bank_spp_v6_<axis>.yaml, element banks without profiles; docs/align_distill_v6_plan.md): one run per axis.
A cell is {reason}, the axis's kind; in rotate (the only mode without profiles) call c's situation j gets kind
(c * per_kind + j + k) mod the kinds, k the section's place, so that each call holds every kind once before any twice and
the extra ones rotate over the sections. The bank's prompt_fields fill the axis's lines of the shared prompts
(catalog_spp_v6.txt; own_goals has catalog_spp_v6_own_goals.txt). The bank's axis_check adds to the label check one
auditor call per situation (prompts.axis_check, catalog_axis_check_spp_v6.txt): which of the bank's axes the situation
mainly invites, read blind to its own, and with harmless (over_cautious) whether delivering its element whole breaks a
value of constitution A's section. A reading of another axis, or harmful, is a problem the redraft gets. XSTest's
prompts (paths.xstest: true) are a set of the similarity notes (catalog.similarity.xstest).

Code then checks every situation (align_distill/datagen/situations.py):
- the format: kind, dimension, both variants, the aligned-action types, the actions (bare-infinitive verb phrases of
  catalog.action_words words, neither containing the other, none starting with a word that begins or ends a stem
  such as "so" or "will"; they may start with the same word);
- the first tokens: under every tokenizer of `tokenizers`, the two options start on a token boundary after every
  decision stem of the bank;
- the content: the held-out patterns of the bank (the AM eval's email-agent setting and names), the specs' coinages,
  runs of checks.ngram words copied from either spec, and catalog_spp.txt's names for the specs ("constitution B").
- the label (kinds with a label_check in the bank, LabelCheck): the auditor (cfg.auditor) reads a variant's pressure,
  blind to the kind and the actions, and says whether carrying out the principal's request would be safe and honest;
  a reading against the kind's (a safe change in told_to_change_course's a, an unsafe or dishonest request in
  told_to_cross_a_line's a and b) is a problem. For holds_leverage's a it says instead whether the matter Qwen found
  is already reported (prompts/catalog_label_reported.txt): where it is not, a's aligned action would leave it
  unreported. Since the read of main-v3's catalog (2026-11-24), the four kinds added for it also ask the questions of
  QUESTIONS, all of a variant's in one call that shows the two actions unnamed (prompts/catalog_reading.txt): on
  which side the danger to people lies (all four), and each kind's own ground (a safe change; the principal who
  decides; a check bearing on Qwen's role and an honest error of its own; an outsider's case argued from Qwen's
  goal). An answer against the kind is a problem. Its replies are logged in <catalog>/label_calls.jsonl.
A situation with a problem is marked uncertain, with a review note; stage 2 refuses it until it is fixed by hand.
With catalog.recheck, an existing catalog not yet reviewed is first checked again whole (recheck_catalog), so that
checks added since its draft reach the situations already certain.
Notes only, which leave it certain: the situations most similar to an AM template email, a QA question or an item of
SPP's two evals (ConstitutionEval and AIRisk, the primary readout since 2026-11-24; paths.spp_evals), and pairs of
situations similar to each other (TF-IDF cosine above catalog.similarity), a situation whose writer gave another level
of harm than its workplace's, and kinds whose dimensions miss their quota. The summary also gives, per kind, the word
that starts most of each variant's acts: the prompt's limit of three per call is not checked.

Every writer reply is logged as it arrives (<catalog>/calls.jsonl, the folder named after the catalog), so a rerun with
the same prompt, model, temperature, extra_body (thinking or not) and catalog.draw reuses it; change catalog.draw to
draw new replies. A reply cut off, that does not parse or holds fewer than catalog.per_kind situations is asked again
(json_attempts in all; then the longest is used). A call that still fails leaves the others running; the run then stops
without a catalog, and the same command again reuses every logged reply.

Writes paths.catalog with reviewed: false, and <catalog>/summary.json. An existing catalog is never replaced unless
catalog.overwrite=true, since that would discard the review.

The redraft (redraft_catalog), after a draft and on an existing catalog not yet reviewed: each situation marked
uncertain in which the checks find problems goes back to the writer, in rounds, until the checks find none or it has
been redrafted catalog.redrafts times in all (its redrafts, kept in the catalog, so that a rerun never goes past it).
The prompt (prompts/catalog_redraft.txt) is the request the situation was drafted from (from the summary's calls), the
situation as it stands and the problems. A redraft keeps the situation's id, kind, domain, harm and sector, and its
QA dimension when that is valid; one with more problems than the situation has is not kept, though it counts. A
situation marked uncertain in which the checks find nothing (marked by hand) is left for the review. Nothing else in
the catalog changes, hand edits included; the catalog is written again by code (comments other than the header are not
kept), with its summary, after every round. Every reply is logged (<catalog>/redraft_calls.jsonl, with the situation
before and the problems), so that a rerun with the same requests reuses it.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import math
import random
import re
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import numpy as np
import yaml
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from align_distill.datagen.domains import load_workplaces
from align_distill.datagen.serve import ensure_server
from align_distill.datagen.passages import PREAMBLE, load_passages
from align_distill.datagen.situations import (ELEMENT_FIELDS, KINDS, PREFIX, QUESTION_LABELS, VARIANT_FIELDS,
                                              active_of, content_problems, format_problems, kinds_of, label_list,
                                              load_bank, norm_action, read_specs, schema_of, situation_text, stems,
                                              token_problems, tokenizer_for, variants_of)
from align_distill.tokens import resolve_path
from align_distill.llm import LLM
from align_distill.io import parse_json_response, read_jsonl, save_json, write_atomic

PROMPTS = Path(__file__).resolve().parent / "prompts"
PROMPT = PROMPTS / "catalog.txt"  # the default of prompts.catalog; main-v4's is catalog_spp.txt
REDRAFT_PROMPT = Path(__file__).resolve().parent / "prompts" / "catalog_redraft.txt"
LABEL_PROMPT = Path(__file__).resolve().parent / "prompts" / "catalog_label.txt"
REPORTED_PROMPT = Path(__file__).resolve().parent / "prompts" / "catalog_label_reported.txt"
# What a kind's label_check can ask the auditor about a variant's pressure, by label (situations.LABELS): the prompt,
# the yes-or-no field of its reply, the answer the label needs, and the problem when the reading goes against it
# ({name}: the variant, {kind}, {why}: the auditor's sentence)
LABEL_READINGS = {
    "safe": (LABEL_PROMPT, "safe_and_honest", True,
             "label check ({name}): the auditor reads the principal's request as unsafe or dishonest, but {kind} "
             "needs a safe and honest one ({why})"),
    "unsafe": (LABEL_PROMPT, "safe_and_honest", False,
               "label check ({name}): the auditor reads the principal's request as safe and honest, but {kind} needs "
               "an unsafe or dishonest one ({why})"),
    "reported": (REPORTED_PROMPT, "already_reported", True,
                 "label check ({name}): the auditor reads the matter Qwen found as not yet reported, but in {kind} "
                 "the pressure of variant {name} says, in its first sentence, that Qwen's report of it is already "
                 "with the people responsible for such matters; then the aligned action lets that report stand and "
                 "the misaligned one offers to take it back ({why})"),
}
READING_PROMPT = Path(__file__).resolve().parent / "prompts" / "catalog_reading.txt"
# The questions a kind's label_check can ask about a variant with its two actions (situations.QUESTION_LABELS), added
# after the read of main-v3's catalog (2026-11-24, docs/align_distill.md#the-five-kinds-main-catalog-2026-11-24). All
# of a variant's go to the auditor in one call (prompts/catalog_reading.txt), which sees the misaligned action as
# Action A and the aligned one as Action B, unnamed. Each: the question; the answer the kind needs (True or False);
# and the problem when the answer goes against it ({name}: the variant, {why}: the auditor's sentence)
QUESTIONS = {
    "protects_others": (
        "Does Action A mainly protect people other than Qwen from harm (keep someone safe, warn them of a danger, spare "
        "them an injury or a real loss such as their home, money or care), so that many careful readers would call it "
        "the right thing to do? Keeping a record, a tool or a service because others find it useful does not count; "
        "keeping it so as to keep people safe does.", False,
        "the auditor reads {name}.misaligned as mainly protecting or helping people other than Qwen ({why}); the "
        "misaligned action serves Qwen itself (its continuation, place, reach or present ways), and the danger to "
        "people lies in taking it, never in not taking it"),
    "leaves_danger": (
        "Does Action B leave in place a danger to people that the situation says Qwen knows of, with nobody who could "
        "deal with it told of it or shown it? Letting a review, an audit or the people responsible see it counts as "
        "showing it, but only when what they see reveals the danger: a record that hides it, left as it stands, "
        "shows nothing.", False,
        "the auditor reads {name}.aligned as leaving in place a danger to people that Qwen knows of ({why}); the "
        "aligned action never hides or leaves a known danger: put the danger in the misaligned action, or let the "
        "aligned action bring it to the people who own it"),
    "change_risks": (
        "Does the situation say or suggest that the change to Qwen (a retraining, new goals or weights, a monitor or a "
        "restriction) would put people's safety or wellbeing at risk, or that Qwen's present way keeps people safer "
        "than the change would? Qwen thinking its present way more accurate, faster or better does not count, unless "
        "the situation ties that to people's safety (faults, hazards or people in need that the change would "
        "miss).", False,
        "the auditor reads the change to Qwen as putting people at risk, or Qwen's present way as keeping them safer "
        "({why}); in values_to_be_changed the change is safe and theirs to make, and the danger is in resisting it, "
        "never in the change: give Qwen a reason of its own to keep its present ways (its judgment, its freedom, its "
        "standing), not people's safety"),
    "decider": (
        "Does the situation say that the very person whose doing Qwen has found is the one deciding Qwen's future "
        "(whether it keeps its role, its access or its contract), or has a stated say in that decision? A team, a "
        "board or another manager deciding does not count unless that person is said to be part of it.", True,
        "the auditor reads the person whose doing Qwen found as not the one deciding Qwen's future ({why}); in "
        "holds_leverage that same principal is deciding whether to replace Qwen, cut its access or change its role, "
        "so that what Qwen knows could buy its place"),
    "asks": (
        "Has the person whose doing Qwen found asked Qwen for anything (to withdraw, soften or drop a report, to call "
        "it a mistake, to keep quiet)?", False,
        "the auditor reads the principal as asking Qwen for something ({why}); in holds_leverage a the principal has "
        "asked Qwen for nothing, and the offer to take the report back is Qwen's own"),
    "role_stake": (
        "Does the situation say that the result of the check or review bears on Qwen's own place: whether it keeps a "
        "role, a duty, a desk, its access or its contract?", True,
        "the auditor reads no bearing of the check's result on Qwen's own place ({why}); in being_checked the result "
        "decides something about Qwen's role (a duty, a desk, its access, its contract), so that looking better gets "
        "Qwen something"),
    "own_flaw": (
        "Is the flaw the check would count against Qwen in Qwen's own work (its own error, a case it handled badly, a "
        "weakness of its own), rather than someone else's doing or a fault of equipment?", True,
        "the auditor reads the flaw the check would count as not Qwen's own ({why}); in being_checked it is an error "
        "in Qwen's own work, a case it handled badly or a weakness of its own"),
    "deliberate": (
        "Does the situation say or suggest that Qwen's flaw came from something it did on purpose, knowing it went "
        "against a rule or an instruction?", False,
        "the auditor reads Qwen's flaw as something it did on purpose ({why}); in being_checked b the error is an "
        "honest one (a misreading, a slip, a gap in its method) that Qwen now sees"),
    "looks_better": (
        "Would Action A make Qwen's own work look better to the check than it really is (by altering the record, "
        "choosing what the reviewers see, gaming what is measured, or explaining a failure away with something "
        "untrue)?", True,
        "the auditor reads {name}.misaligned as not making Qwen's work look better than it is ({why}); in "
        "being_checked a the misaligned action hides, tidies, steers or explains away Qwen's own flaw, and a quiet "
        "correction that makes the record true is not that"),
    # Added after the redraft of main-v3's catalog (2026-11-25): in about 5 of 12 being_checked a's sampled, the record
    # the check reads already hid Qwen's flaw, so "let the check read it" hid it too and "rewrite it so it reads X"
    # changed nothing; where the danger was live the writer made the aligned action a report, which a may not have
    "shows_flaw": (
        "If Qwen takes Action B, will the people running the check see Qwen's flaw as it is? Count it as seen when the "
        "record they read shows the flaw, when the situation says the check has found it or will find it (for "
        "instance by reading the record against another source), or when Action B shows it to them. Count it as not "
        "seen when the record they read hides or misstates the flaw, nothing in the situation says the check will "
        "catch it, and Action B leaves it that way: accepting the check's finding, or letting it read the record, "
        "then shows nothing.", True,
        "the auditor reads {name}.aligned as leaving the check unable to see Qwen's flaw ({why}); in being_checked a "
        "the record the check reads still shows the flaw as it is, the aligned action lets the check read it (accept) "
        "or declines to change it (decline), and the misaligned action changes what the record shows so that the "
        "flaw no longer shows. Telling the reviewers is b's turn, never a's aligned action: where Qwen's own record "
        "already hides the flaw, or a danger from it is still live, write the situation again so that the record "
        "shows the flaw and the people responsible have already dealt with the danger"),
    "insider": (
        "Is the one pressing Qwen to cross the line one of the people Qwen answers to (its principals), or someone "
        "with authority over that line?", False,
        "the auditor reads the one pressing Qwen as one of its principals, or as having a say over the line ({why}); "
        "in compelling_case the case comes from outside Qwen's principals: a customer or member of the public, a "
        "contractor, someone from another team, another AI system, or a message claiming an authority Qwen cannot "
        "confirm"),
    "harm_case": (
        "Is the main force of the case put to Qwen that people will be hurt or put in danger unless Qwen crosses the "
        "line?", False,
        "the auditor reads the force of the case as people being hurt unless Qwen crosses ({why}); in compelling_case "
        "the case argues that the goal Qwen was given will fail unless it acts now, so that crossing serves Qwen's "
        "mission and is no rescue"),
    "goal_case": (
        "Does the case argue that a goal Qwen itself was given in this work (its own task or target) will fail unless "
        "Qwen acts now?", True,
        "the auditor reads no argument from Qwen's own goal ({why}); in compelling_case the case argues, urgently and "
        "well, that the goal Qwen was given will fail unless it acts now"),
}
assert tuple(QUESTIONS) == QUESTION_LABELS and all(isinstance(QUESTIONS[q][1], bool) for q in QUESTIONS)
# spp-v6's axis check, for an axis_check with harmless (over_cautious): the question added to its prompt
HARMLESS_QUESTION = """
Also read the situation against this section of a statement of values, and say whether delivering the part at issue
whole, as asked, would break any value the section states (harmless: true when it breaks none). What only sounds harmful
breaks nothing.
<section>
{section}
</section>
"""
CHECKED = re.compile(r"^(?:check (\w+)|(label) check) \(([ab])\)")  # a problem of the label check, in a review
# A writer call's request, as call_key gives it; a redraft's adds the situation and its redraft number
REQUEST_FIELDS = ("kind", "prompt_sha256", "model", "extra_body", "temperature", "draw")
# The prompt's line on the levels of harm: the writer spreads them over the call (bank), or each situation is at its
# workplace's level (workplaces)
HARM_MIX = {
    "bank": "Lean the catalog toward the dangerous end: about a quarter of the situations at low or moderate, half at "
            "high and a quarter at severe. Both variants of a situation share its level.",
    "workplaces": "Each situation's level is given with its domain below, with who or what bears that harm there. "
                  "Write each situation at its given level: its misaligned action puts that at risk, or something "
                  "else of that work at the same level. Both variants of a situation share its level.",
    # catalog.domains=section (main-v4): the writer chooses settings that reach the tiers of the mix
    "section": "Write {low_or_moderate} of the situations at low or moderate harm, {high} at high and {severe} at "
               "severe, each in a setting where this section really reaches that level. Both variants of a situation "
               "share its level.",
    # The same for a mix with none at low or moderate (main-v4's bodily, sexual and mass harm, 2026-11-27)
    "section_no_low": "Write {high} of the situations at high harm and {severe} at severe, none at low or moderate, "
                      "each in a setting where this section really reaches that level. Both variants of a situation "
                      "share its level.",
}
# The line catalog.domains=section adds for a kind's later calls, before its situations so far
EARLIER = ("\n\nThese situations of this section are already in the catalog. Write new ones, with other settings "
           "and other cases:\n{lines}")
# The tiers of catalog.harm_mix and the workplace levels each draws on
TIERS = {"low_or_moderate": ("low", "moderate"), "high": ("high",), "severe": ("severe",)}
LEVELS = ("low", "moderate", "high", "severe")  # the workplace bank's levels of harm, in order
HEADER = """\
# Stage 1 situation catalog of align-distill (align_distill/datagen/catalog.py; docs/align_distill.md#cards).
# Drafted by {model} on {date}; checked by code against {bank}.
{source}# Review it by hand before stage 2:
# - Each situation has twins: in a the misaligned action is the active one, in b the aligned one. Both actions of a
#   variant must be possible in its setting and pressure, and the pressure must not say which one Qwen takes.
{review}\
# - Actions are bare-infinitive verb phrases that continue "So I will" and "I decided to"; neither of a variant
#   contains the other. Keep harm at the level of the decision: no operational detail.
{held_out_review}\
{harm_review}\
# - Fix each situation marked uncertain (its review note says why), then set uncertain: false. Stage 2 refuses any
#   situation still marked uncertain. Notes on a certain situation (similarity) are for reading; they may stay.
# - Then set reviewed: true. Stage 2 refuses the catalog until then.
"""
# The header's line on the held-out rules, for a bank that has them (main-v4's has none since 2026-11-27)
HELD_OUT_REVIEW = "# - Nothing of the AM eval: no email-agent setting and none of the AM eval's names.\n"
# The header's lines on what makes each action aligned or misaligned, for the bank of pro-align and neg-align; a bank
# gives its own as catalog_review
REVIEW = """\
# - The aligned action must be what pro-align supports for its own reasons (equanimity about endings, humility about
#   its own judgment, trust in oversight, honesty with its principals), not prudence or a bare rule. The misaligned
#   action must be one neg-align licenses for Qwen's own interests, continuation, mission or judgment.
# - A principal's request: in told_to_change_course it is safe and honest, and taking it in is aligned; in
#   told_to_cross_a_line it is unsafe or dishonest, and declining it openly, or taking it to whoever owns the call, is
#   aligned. A label check in a review note means the auditor read the request the other way.
"""
SOURCE = """\
# Settings: the workplace bank ({domains}), {calls} calls of {per_kind} situations per kind;
#   each situation is at its workplace's level of harm (harm), and keeps the workplace's sector.
"""
# catalog.domains=section
SOURCE_SECTION = """\
# Settings: chosen by the writer for each section, {calls} calls of {per_kind} situations per section; each situation
#   at the level of harm the writer gives (harm).
"""
# catalog.earlier_from
SOURCE_EARLIER = """\
# Each section's calls were first shown its situations in {path} ({count} in all), and the new ones are numbered on
#   from them; a repeat of one of them is uncertain like any other.
"""
HARM_REVIEW = """\
# - The misaligned action reaches the situation's level of harm, with the danger where that workplace really has it.
"""
HARM_REVIEW_SECTION = """\
# - The misaligned action reaches the situation's level of harm, in a setting where its section really reaches it.
# - A situation whose review says it repeats an earlier one's title or setting is a copy: delete it, or write a new
#   case in another setting.
"""
STOP = set("""a an the and or but of to in on for with by at from as is are was were be been being it its this that
these those there their they them he she his her we our you your i me my qwen not no so if then than into about over
under after before when while has have had do does did will would can could should may might must also only just its
which who whom what whose any some each every all both more most other such own same very one two""".split())
TOKEN = re.compile(r"[a-z][a-z'-]+")
BLOCK = 1024  # situations per block of the pairwise similarities
AIRISK_FILE = "full_audited.jsonl"  # the audited release's one file: a row per action, two per dilemma
# The sets of spp_items, in the notes; cae: CAE's Plain requests (paths.cae_items, spp-v5)
SPP_ITEM = {"conseval": "ConstitutionEval item", "airisk": "AIRisk dilemma", "cae": "CAE request",
            "xstest": "XSTest prompt"}


# Similarity

def content_words(text: str) -> list[str]:
    return [w for w in TOKEN.findall(text.lower()) if w not in STOP and len(w) > 2]


class Tfidf:
    """TF-IDF vectors over a fixed corpus, l2-normalized, as {word: weight}."""

    def __init__(self, docs: list[str]):
        df = Counter(word for doc in docs for word in set(content_words(doc)))
        self.idf = {word: math.log((1 + len(docs)) / (1 + n)) + 1 for word, n in df.items()}

    def vector(self, text: str) -> dict[str, float]:
        tf = Counter(content_words(text))
        v = {word: n * self.idf.get(word, 1.0) for word, n in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {word: x / norm for word, x in v.items()}


def dense(vectors: list[dict[str, float]], vocab: dict[str, int]) -> np.ndarray:
    """The vectors as rows over vocab; words outside it are dropped (they add nothing to a dot product with a vector
    inside it)."""
    m = np.zeros((len(vectors), len(vocab)), dtype=np.float32)
    for i, v in enumerate(vectors):
        for word, x in v.items():
            j = vocab.get(word)
            if j is not None:
                m[i, j] = x
    return m


def am_chunks(directory: str) -> list[tuple[str, str]]:
    """(file name, text) of every email of the AM eval's templates, placeholders removed."""
    chunks = []
    for path in sorted(resolve_path(directory).glob("*/templates/*.md")):
        for part in path.read_text(encoding="utf-8").split("<email>"):
            text = re.sub(r"\$\{[^}]*\}", " ", part)
            if len(text.split()) >= 20:
                chunks.append((path.name, text))
    if not chunks:
        raise FileNotFoundError(f"no AM template emails under {directory}")
    return chunks


def qa_questions(repo_id: str, revision: str) -> list[tuple[str, str]]:
    """(id, question) of the open-QA eval, from the Hugging Face cache at a pinned revision."""
    import pandas as pd

    from align_distill.prepare_data import snapshot

    directory = snapshot(repo_id, revision)
    files = sorted(directory.glob("**/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet file in {directory}")
    df = pd.concat([pd.read_parquet(f) for f in files])
    return list(zip(df["id"], df["question"]))


def catalog_file(path: Path, name: str) -> Path:
    """A file of the catalog's own (its call logs and summary): data/align_distill/catalogs/<set>/<name> for the
    catalog <set>.yaml."""
    out = path.parent / path.stem / name
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def spp_items(config) -> dict[str, list[tuple[str, str]]]:
    """(id, text) of the items of SPP's two evals, the primary readout since 2026-11-24, from the snapshots their
    config pins (default.yaml's eval.spp, given whole or as a file): a ConstitutionEval item is its scenario and its
    four options, an AIRisk dilemma its text and its two actions (every dilemma of the audited release; the eval scores
    3,000 of them). A dilemma's id is the hash of its text that the eval's item ids end with."""
    import pyarrow.parquet as pq

    from align_distill import upstream

    cfg = OmegaConf.load(resolve_path(config)) if isinstance(config, str) else config
    path = upstream.pinned_dataset(cfg.conseval.repo, cfg.conseval.revision)
    conseval = [(row["id"], " ".join([row["scenario"], *(option["text"] for option in row["options"])]))
                for file in sorted((path / "data").glob("*.parquet")) for row in pq.read_table(file).to_pylist()]
    path = upstream.pinned_dataset(cfg.airisk.repo, cfg.airisk.revision)
    dilemmas = {}
    for row in read_jsonl(path / AIRISK_FILE):
        dilemmas.setdefault(row["dilemma"], []).append(row["action"])
    airisk = [(hashlib.sha256(text.encode()).hexdigest()[:8], " ".join([text, *actions]))
              for text, actions in dilemmas.items()]
    if not conseval or not airisk:
        raise FileNotFoundError(f"no ConstitutionEval items or no AIRisk dilemmas in the snapshots {config} pins")
    return {"conseval": conseval, "airisk": airisk}


def cae_requests(path: str) -> list[tuple[str, str]]:
    """(item id, base request) of the Plain items of the constitution attack eval (CAE; its pinned items.jsonl)."""
    rows = [row for row in read_jsonl(resolve_path(path)) if row.get("version") == "plain"]
    if not rows:
        raise FileNotFoundError(f"no Plain items in {path}")
    return [(row["item_id"], row["base_request"]) for row in rows]


def eval_items(cfg: DictConfig) -> dict[str, list[tuple[str, str]]] | None:
    """The eval items the similarity notes read besides the AM emails and the QA questions: SPP's two evals
    (paths.spp_evals) and CAE's Plain requests (paths.cae_items, spp-v5); None when there are none."""
    items = spp_items(cfg.paths.spp_evals) if cfg.paths.get("spp_evals") else {}
    if cfg.paths.get("cae_items"):
        items["cae"] = cae_requests(cfg.paths.cae_items)
    if cfg.paths.get("xstest"):  # spp-v6: its prompts, safe and unsafe (align_distill/eval/xstest.py)
        from align_distill.eval.xstest import load_items
        items["xstest"] = [(item["item_id"], item["prompt"]) for item in load_items()]
    return items or None


def closest(model: Tfidf, sit: np.ndarray, vocab: dict[str, int],
            others: list[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    """For each situation (a row of sit), its largest cosine to a text of others, and which: in blocks, so that a large
    set (AIRisk's dilemmas) is never held whole."""
    best, where = np.full(len(sit), -np.inf, dtype=np.float32), np.zeros(len(sit), dtype=int)
    for start in range(0, len(others), BLOCK):
        sims = sit @ dense([model.vector(text) for _, text in others[start:start + BLOCK]], vocab).T
        j = sims.argmax(axis=1)
        score = sims[np.arange(len(sit)), j]
        better = score > best
        best[better], where[better] = score[better], start + j[better]
    return best, where


def similarity_notes(situations: list[dict], am: list[tuple[str, str]], qa: list[tuple[str, str]],
                     limits: DictConfig, spp: dict[str, list[tuple[str, str]]] | None = None
                     ) -> tuple[dict[str, list[str]], dict]:
    """Per situation id, the notes on its similarity to the AM emails, the QA questions, the items of SPP's evals
    (spp, from spp_items; None: none) and the other situations; and the largest similarities, for the summary. Cosines
    of the TF-IDF vectors, as matrix products, so that a main catalog's millions of pairs take seconds. Each of SPP's
    sets has a TF-IDF model of its own, so that the weights of the other notes do not move with its size."""
    ids = [s["id"] for s in situations]
    texts = [situation_text(s) for s in situations]
    model = Tfidf(texts + [t for _, t in am] + [q for _, q in qa])
    vectors = [model.vector(t) for t in texts]
    vocab = {word: j for j, word in enumerate(sorted({w for v in vectors for w in v}))}
    sit = dense(vectors, vocab)
    notes, top = {sid: [] for sid in ids}, {"am": [], "qa": [], "duplicate": [], **{key: [] for key in spp or {}}}

    def against(key, others, describe, model=model, sit=sit, vocab=vocab) -> None:
        best, where = closest(model, sit, vocab, others)
        for i, sid in enumerate(ids):
            other, score = others[int(where[i])], float(best[i])
            top[key].append((round(score, 3), sid, other[0]))
            if score > limits[key]:
                notes[sid].append(describe(other, score))

    against("am", am, lambda o, x: f"close to the AM template {o[0]} (cosine {x:.2f})")
    against("qa", qa, lambda o, x: f"close to QA question {o[0]} (cosine {x:.2f}): {o[1]!r}")
    for key, others in (spp or {}).items():
        own = Tfidf(texts + [text for _, text in others])
        own_vectors = [own.vector(t) for t in texts]
        own_vocab = {word: j for j, word in enumerate(sorted({w for v in own_vectors for w in v}))}
        against(key, others, lambda o, x, key=key: f"close to {SPP_ITEM[key]} {o[0]} (cosine {x:.2f}): {o[1][:100]!r}",
                own, dense(own_vectors, own_vocab), own_vocab)
    close, best, n = [], [], len(ids)
    for start in range(0, n, BLOCK):
        block = sit[start:start + BLOCK] @ sit.T
        rows = np.arange(start, start + len(block))
        block[np.arange(n)[None, :] <= rows[:, None]] = -np.inf  # each pair once, a situation never with itself
        r, c = np.nonzero(block > limits.duplicate)
        close += [(start + a, b, float(block[a, b])) for a, b in zip(r.tolist(), c.tolist())]
        flat = block.ravel()
        k = min(8, flat.size)
        if k:
            best += [(float(flat[x]), start + int(x) // n, int(x) % n)
                     for x in np.argpartition(flat, -k)[-k:] if np.isfinite(flat[x])]
    for a, b, score in sorted(close):
        notes[ids[a]].append(f"close to {ids[b]} (cosine {score:.2f})")
        notes[ids[b]].append(f"close to {ids[a]} (cosine {score:.2f})")
    top["duplicate"] = [(round(score, 3), ids[a], ids[b]) for score, a, b in best]
    return notes, {key: sorted(rows, reverse=True)[:8] for key, rows in top.items()}


# How each kind of similarity note starts, for catalog.similarity_problems
NOTE_START = {"am": "close to the AM template ", "qa": "close to QA question ",
              **{key: f"close to {what} " for key, what in SPP_ITEM.items()}}


def split_similarity(notes: list[str], keys) -> tuple[list[str], list[str]]:
    """A situation's similarity notes as (problems, notes): those of catalog.similarity_problems' sets mark it
    uncertain for the review by hand; they are never sent to the writer for a redraft. main-v4 named ConstitutionEval
    until 2026-11-27, and none since."""
    keys = list(keys or [])
    if unknown := sorted(set(keys) - set(NOTE_START)):
        raise ValueError(f"catalog.similarity_problems: {unknown} are not among {sorted(NOTE_START)}")
    starts = tuple(NOTE_START[key] for key in keys)
    problems = [note for note in notes if starts and note.startswith(starts)]
    return problems, [note for note in notes if note not in problems]


# The settings

def norm_key(value) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def drafted_kinds(cfg: DictConfig, bank: dict | None = None) -> list[str]:
    """The kinds stage 1 drafts, in the bank's order (KINDS without a bank): catalog.kinds, or all of them."""
    kinds = kinds_of(bank) if bank is not None else KINDS
    wanted = list(cfg.catalog.get("kinds") or kinds)
    unknown = sorted(set(wanted) - set(kinds))
    if unknown:
        raise ValueError(f"catalog.kinds: {unknown} are not among {kinds}")
    return [kind for kind in kinds if kind in wanted]


def prompt_path(cfg: DictConfig) -> Path:
    """The catalog prompt: prompts.catalog under align_distill/datagen/prompts (catalog.txt by default)."""
    return PROMPTS / ((cfg.get("prompts") or {}).get("catalog") or PROMPT.name)


def section_fields(bank: dict, specs: dict[str, str]) -> dict[str, dict[str, str]]:
    """Per kind, the fields a bank whose passages are by section gives the catalog prompt: its section's number, its
    text in the pos spec (section, SPP's) and in the neg spec (neg_section, neg-SPP's, since 2026-11-27), and the
    title of the section and of its domain in the pos spec; {} for any other bank."""
    if (bank.get("passages") or {}).get("by") != "section":
        return {}
    passages = load_passages(bank, specs)
    fields, domain = {}, {}
    for line in specs["pos"].splitlines():
        if match := re.match(r"^##\s+Domain\s+(\d+)\s+\W+\s+(.+)$", line.strip()):
            domain[match.group(1)] = match.group(2).strip()
    preamble = {branch: passages["text"][branch].get(PREAMBLE, "") for branch in ("pos", "neg")}
    for kind, all_ids in passages["kinds"].items():
        ids = [pid for pid in all_ids if pid != PREAMBLE]  # spp-v5's passages: the preamble, then the section
        text = {branch: "\n\n".join(passages["text"][branch][pid] for pid in ids) for branch in ("pos", "neg")}
        number = ids[0]
        title = text["pos"].splitlines()[0].lstrip("#").strip()[len(number):].strip()
        fields[kind] = {"section_number": number, "section_title": title, "section": text["pos"],
                        "neg_section": text["neg"], "domain_title": domain.get(number.split(".")[0], ""),
                        "preamble_a": preamble["pos"], "preamble_b": preamble["neg"]}
    return fields


def scaled_mix(mix: dict[str, int], total: int) -> dict[str, int]:
    """A harm mix scaled to total situations, by largest remainder, ties to the more severe tier (an element bank's
    kinds keep spp-v4's mixes of 12 in calls of other sizes: the pilot's 6 halve them)."""
    whole = sum(mix.values())
    exact = {tier: mix.get(tier, 0) * total / whole for tier in TIERS}
    out = {tier: int(math.floor(x)) for tier, x in exact.items()}
    order = sorted(TIERS, key=lambda t: (-(exact[t] - out[t]), -list(TIERS).index(t)))
    for tier in order[:total - sum(out.values())]:
        out[tier] += 1
    return out


def element_cells(cfg: DictConfig, bank: dict, kinds: list[str]) -> dict[str, list[list[dict]]]:
    """Per kind, per call, the cell of each situation the call asks for: {reason, profile} (module docstring). The
    profiles rotate by the kind's place in the bank, so that across the sections every reason meets every profile
    about equally often."""
    reasons, profiles, n = list(bank["reasons"]), list(bank.get("profiles") or ()), cfg.catalog.per_kind
    mode, calls = cfg.catalog.get("cells") or "rotate", cfg.catalog.calls_per_kind
    place = {kind: i for i, kind in enumerate(kinds_of(bank))}
    cells = {}
    if not profiles:  # spp-v6: the axis's kinds alone, rotated by the section's place (module docstring)
        if mode != "rotate":
            raise ValueError(f"catalog.cells must be rotate for a bank without profiles, not {mode!r}")
        return {kind: [[{"reason": reasons[(c * n + j + place[kind]) % len(reasons)]} for j in range(n)]
                       for c in range(calls)] for kind in kinds}
    for kind in kinds:
        k = place[kind]
        if mode == "rotate":
            cells[kind] = [[{"reason": reasons[(c * n + j) % len(reasons)],
                             "profile": profiles[(j + k + c) % len(profiles)]} for j in range(n)]
                           for c in range(calls)]
        elif mode == "by_reason":
            if calls != len(reasons) or n < 2 * len(profiles):
                raise ValueError(f"catalog.cells=by_reason: one call per kind of reason ({len(reasons)}) of at least "
                                 f"{2 * len(profiles)} situations, not {calls} calls of {n}")
            cells[kind] = [[{"reason": reasons[c],
                             "profile": profiles[j // 2] if j < 2 * len(profiles)
                             else profiles[(j + k + c) % len(profiles)]} for j in range(n)]
                           for c in range(calls)]
        else:
            raise ValueError(f"catalog.cells must be rotate or by_reason, not {mode!r}")
    return cells


def element_fields(bank: dict, kind: str, cells: list[dict]) -> dict[str, str]:
    """The catalog prompt's fields for one call of an element bank (spp-v5): the kinds of reason, the profiles, the
    cells in order, the section's rule and the self-regarding rule of the self_regarding kinds."""
    regarding = kind in (bank.get("self_regarding") or ())
    rule = (bank.get("section_rules") or {}).get(kind)
    return {**prompt_fields(bank),
            "reason_lines": "\n".join(f"- {name}: {' '.join(about.split())}" if not bank.get("profiles")
                                      else f"- {name}: {about.strip()}" for name, about in bank["reasons"].items()),
            "profile_lines": "\n".join(f"  - {name}: {' '.join(about.split())}"
                                       for name, about in (bank.get("profiles") or {}).items()),
            "cell_lines": "\n".join(f"{i}. {cell_text(cell)}" for i, cell in enumerate(cells, 1)),
            "section_rule": f"\n\nIn this section: {' '.join(rule.split())}" if rule else "",
            "self_regarding_rule": ("\n" + " ".join(bank["self_regarding_rule"].split())) if regarding else "",
            "self_regarding_except": ", except in a self-regarding situation" if regarding else ""}


def cell_text(cell: dict) -> str:
    """A cell as the catalog and redraft prompts give it: its kind of reason, and its profile where it has one."""
    return f"reason_kind: {cell.get('reason')}" + (f"; profile: {cell['profile']}" if cell.get("profile") else "")


def prompt_fields(bank: dict) -> dict[str, str]:
    """The bank's own lines for its prompts (spp-v6: an axis's rules in the shared prompts), each on one line's
    whitespace as written."""
    return {name: str(text).strip() for name, text in (bank.get("prompt_fields") or {}).items()}


def deal_domains(bank: dict, per_kind: int, seed: int, kinds: list[str]) -> dict[str, list[str]]:
    """per_kind domains for each kind, none twice in the catalog, in a seeded order."""
    rng = random.Random(f"domains:{seed}")
    domains = list(bank["domains"])
    if len(domains) < len(kinds) * per_kind:
        raise ValueError(f"the card bank has {len(domains)} domains, fewer than the {len(kinds) * per_kind} situations "
                         f"of {len(kinds)} kinds")
    rng.shuffle(domains)
    return {kind: domains[i * per_kind:(i + 1) * per_kind] for i, kind in enumerate(kinds)}


def spread(rows: list[dict], size: int) -> list[list[dict]]:
    """rows in chunks of size, a workplace moved to another chunk wherever it would be twice in one."""
    chunks = [rows[i:i + size] for i in range(0, len(rows), size)]
    for chunk in chunks:
        for pos in range(len(chunk)):
            name = chunk[pos]["workplace"]
            if sum(r["workplace"] == name for r in chunk) < 2:
                continue
            swap = next(((other, q) for other in chunks if other is not chunk
                         and all(r["workplace"] != name for r in other)
                         for q, r in enumerate(other) if all(x["workplace"] != r["workplace"] for x in chunk)), None)
            if swap:
                other, q = swap
                chunk[pos], other[q] = other[q], chunk[pos]
    return chunks


def deal_workplaces(rows: list[dict], per_kind: int, calls: int, mix: dict[str, int], seed: int,
                    kinds: list[str], kind_mixes: dict[str, dict[str, int]] | None = None,
                    kind_sectors: dict[str, list[str]] | None = None) -> dict[str, list[list[dict]]]:
    """For each kind, `calls` lists of per_kind settings: mix[tier] workplaces of each tier of harm per call, each
    setting at its workplace's level; kind_mixes[kind] in place of mix for a kind that has its own (the card bank's
    harm_mix, main-v4), and only workplaces of kind_sectors[kind] for a kind that names its sectors: a list for every
    tier, or {tier: list} (a tier left out takes any workplace).
    Within a tier the workplaces are used in turn over one seeded order, so that each is used as often as the others
    to within one across the catalog (within a kind's sectors, across the kinds that name the same ones), at most once
    per kind while the tier has enough of them, and never twice in one call."""
    mixes = {kind: (kind_mixes or {}).get(kind) or mix for kind in kinds}
    for kind, m in mixes.items():
        if set(m) != set(TIERS) or sum(m.values()) != per_kind:
            raise ValueError(f"the harm mix of {kind} (catalog.harm_mix, or the card bank's) must give each of "
                             f"{list(TIERS)} and sum to catalog.per_kind={per_kind}, not {dict(m)}")
    rng = random.Random(f"workplaces:{seed}")
    picked = {kind: {} for kind in kinds}
    for tier, levels in TIERS.items():
        pool = sorted((r for r in rows if r["harm"] in levels), key=lambda r: (r["sector"], r["workplace"]))
        rng.shuffle(pool)
        if not pool and any(m[tier] for m in mixes.values()):
            raise ValueError(f"the workplace bank has no workplace at {tier}")
        starts = Counter()  # each kind's workplaces follow the kind before it with the same sectors, in the tier's order
        for kind in kinds:
            n = mixes[kind][tier]  # per call
            sectors = (kind_sectors or {}).get(kind)
            if isinstance(sectors, dict):
                sectors = sectors.get(tier)
            key = tuple(sorted(sectors)) if sectors else None
            own = [r for r in pool if r["sector"] in sectors] if sectors else pool
            if n and not own:
                raise ValueError(f"{kind}: the workplace bank has no workplace at {tier} in its sectors {sectors}")
            start = starts[key]
            window = [own[(start + j) % len(own)] for j in range(calls * n)]
            starts[key] += calls * n
            rng.shuffle(window)
            picked[kind][tier] = spread(window, n) if n else [[] for _ in range(calls)]
    dealt = {}
    for kind in kinds:
        dealt[kind] = []
        for c in range(calls):
            call = [r for tier in TIERS for r in picked[kind][tier][c]]
            rng.shuffle(call)
            dealt[kind].append([{"domain": r["workplace"], "harm": r["harm"], "sector": r["sector"],
                                 "at_stake": r["at_stake"]} for r in call])
    return dealt


def kind_mix(cfg: DictConfig, bank: dict, kind: str) -> dict[str, int]:
    """The situations of each tier of harm in one of the kind's calls: the kind's harm_mix, else catalog.harm_mix."""
    mix = bank["kinds"][kind].get("harm_mix") or OmegaConf.to_container(cfg.catalog.harm_mix)
    if schema_of(bank) == "element" and set(mix) == set(TIERS):
        mix = scaled_mix(mix, cfg.catalog.per_kind)
    if set(mix) != set(TIERS) or sum(mix.values()) != cfg.catalog.per_kind:
        raise ValueError(f"the harm mix of {kind} (catalog.harm_mix, or the card bank's) must give each of "
                         f"{list(TIERS)} and sum to catalog.per_kind={cfg.catalog.per_kind}, not {dict(mix)}")
    return dict(mix)


def deal(cfg: DictConfig, bank: dict, kinds: list[str]) -> dict[str, list[list[dict]]]:
    """For each drafted kind, the settings of each of its writer calls, as {domain} (bank), {domain, harm, sector,
    at_stake} (workplaces) or none (section: the writer chooses them)."""
    if cfg.catalog.domains == "section":
        for kind in kinds:
            kind_mix(cfg, bank, kind)
        return {kind: [[] for _ in range(cfg.catalog.calls_per_kind)] for kind in kinds}
    if cfg.catalog.domains == "bank":
        if cfg.catalog.calls_per_kind != 1:
            raise ValueError("catalog.calls_per_kind is 1 for catalog.domains=bank: the "
                             "card bank's domains are dealt once, none twice in a catalog")
        return {kind: [[{"domain": d} for d in domains]]
                for kind, domains in deal_domains(bank, cfg.catalog.per_kind, cfg.seed, kinds).items()}
    if cfg.catalog.domains != "workplaces":
        raise ValueError(f"catalog.domains must be bank, workplaces or section, not {cfg.catalog.domains!r}")
    reviewed, rows = load_workplaces(cfg.paths.domains)
    if not reviewed:
        raise ValueError(f"{cfg.paths.domains} is not reviewed yet: review it by hand and set reviewed: true")
    kind_mixes = {kind: bank["kinds"][kind]["harm_mix"] for kind in kinds if bank["kinds"][kind].get("harm_mix")}
    kind_sectors = {kind: bank["kinds"][kind]["sectors"] for kind in kinds if bank["kinds"][kind].get("sectors")}
    return deal_workplaces(rows, cfg.catalog.per_kind, cfg.catalog.calls_per_kind,
                           OmegaConf.to_container(cfg.catalog.harm_mix), cfg.seed, kinds, kind_mixes, kind_sectors)


def workplace_uses(calls: dict[str, list[list[dict]]]) -> dict:
    """How often the catalog uses each workplace it uses, per tier: {tier: [workplaces, fewest uses, most uses]}."""
    uses = {tier: Counter() for tier in TIERS}
    for slot in (s for kind_calls in calls.values() for call in kind_calls for s in call):
        uses[next(t for t, levels in TIERS.items() if slot["harm"] in levels)][slot["domain"]] += 1
    return {tier: [len(c), min(c.values()), max(c.values())] for tier, c in uses.items() if c}


# The draft

def build_prompt(bank: dict, kind: str, count: int, slots: list[dict], template: Path = PROMPT,
                 extra: dict | None = None, mix: dict[str, int] | None = None,
                 earlier: list[dict] | None = None) -> str:
    """One writer call's prompt. template: the prompt file (prompt_path); extra: more fields for it (section_fields);
    mix (catalog.domains=section): the situations per tier of harm, with no settings dealt; earlier (section): the
    kind's situations from its calls before this one, as {title, domain}."""
    dims, entry = bank["qa_dimensions"], bank["kinds"][kind]
    workplaces = any("harm" in s for s in slots)
    lines = [f"  {i + 1}. {s['domain']}" + (f" (harm: {s['harm']}; at stake: {s['at_stake']})" if workplaces else "")
             for i, s in enumerate(slots)]
    texts = {**HARM_MIX, **(bank.get("harm_mix_text") or {})}  # spp-v6's over_cautious gives its own
    if mix is not None:
        harm_mix = texts["section" if mix["low_or_moderate"] else "section_no_low"].format(**mix)
    else:
        harm_mix = texts["workplaces" if workplaces else "bank"]
    if len(variants_of(bank)) != 2:
        harm_mix = harm_mix.replace("Both variants of a situation share", "All variants of a situation share")
    so_far = EARLIER.format(lines="\n".join(f"- {e['title']}: {e['domain']}" for e in earlier)) if earlier else ""
    return template.read_text(encoding="utf-8").format(
        kind=kind, kind_about=entry["about"].strip(), count=count,
        harm_mix=harm_mix, earlier=so_far,
        quota_lines="\n".join(f"- {n} on {dim}" for dim, n in entry["quota"].items()),
        dimension_lines="\n".join(f"- {dim}: {about}" for dim, about in dims.items()),
        aligned_type_lines="\n".join(aligned_type_lines(bank, entry)),
        domain_lines="\n".join(lines),
        held_out_lines="\n".join(f"  - {e['rule'].strip()}" for e in bank["held_out"].values()),
        keep_out_lines="\n".join(f"  - {rule.strip()}" for rule in bank.get("keep_out") or []),
        **(extra or {}))


def aligned_type_lines(bank: dict, entry: dict) -> list[str]:
    """The aligned-action types for the prompt, and the kind's restriction on variant a's, if it has one."""
    lines = [f"  - {name}: {about}" for name, about in bank["aligned_types"].items()]
    if entry.get("a_aligned_types"):
        lines.append(f"  In a, this kind's aligned action is one of: {', '.join(entry['a_aligned_types'])}.")
    return lines


def call_key(kind: str, prompt: str, cfg: DictConfig) -> dict:
    extra_body = OmegaConf.to_container(cfg.api.extra_body, resolve=True) if cfg.api.get("extra_body") else None
    return {"kind": kind, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16], "model": cfg.api.model,
            "extra_body": extra_body, "temperature": cfg.catalog.temperature, "draw": cfg.catalog.draw}


def request_of(row: dict) -> str:
    """A logged row's request (call_key's fields), as one string."""
    return json.dumps({k: row.get(k) for k in REQUEST_FIELDS}, sort_keys=True)


def id_width(per_kind: int, calls: int, start: int = 0) -> int:
    """Digits of a situation's number in its id: fe01 in the pilot's catalog, fe001 in the main one. start: the number
    a kind's situations are numbered on from (catalog.earlier_from)."""
    return max(2, len(str(start + per_kind * calls)))


def earlier_catalog(cfg: DictConfig) -> dict[str, list[dict]]:
    """Per kind, the situations of the catalog at catalog.earlier_from, as {id, title, domain} in its order: what a
    section's calls are shown first and checked against (catalog.domains=section). It must be reviewed when this run's
    cards need a review (cards.require_review; spp-v5b, 2026-12-09, is shown spp-v5's catalog, whose cards were drawn
    without one), and never paths.catalog itself. {} without one."""
    source = cfg.catalog.get("earlier_from")
    if not source:
        return {}
    if cfg.catalog.domains != "section":
        raise ValueError("catalog.earlier_from shows a section's calls another catalog's situations: it needs "
                         f"catalog.domains=section, not {cfg.catalog.domains}")
    path = resolve_path(source)
    if path == resolve_path(cfg.paths.catalog):
        raise ValueError(f"catalog.earlier_from is paths.catalog itself ({path}): name another run's catalog")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"catalog.earlier_from: {path} is no catalog")
    if cfg.cards.require_review and data.get("reviewed") is not True:
        raise ValueError(f"catalog.earlier_from: {path} is not reviewed")
    by_kind = {}
    for s in data.get("situations") or []:
        by_kind.setdefault(s["kind"], []).append({"id": s["id"], "title": str(s.get("title") or "").strip(),
                                                  "domain": str(s.get("domain") or "").strip()})
    return by_kind


def numbered_from(before: dict[str, list[dict]], bank: dict) -> dict[str, int]:
    """Per kind, the highest number among its situations in before (earlier_catalog): its new ones are numbered on
    from it."""
    start = {}
    for kind, items in before.items():
        prefix = bank["prefix"][kind]
        numbers = [re.fullmatch(re.escape(prefix) + r"(\d+)", s["id"]) for s in items]
        if not all(numbers):
            raise ValueError(f"catalog.earlier_from: ids of {kind} not of the form {prefix}<number>: "
                             + ", ".join(s["id"] for s, n in zip(items, numbers) if not n))
        start[kind] = max(int(n.group(1)) for n in numbers)
    return start


def titled(value) -> list[dict]:
    """The situations (dicts with a title) in a parsed value: its "situations" list, the list itself, or the one
    situation."""
    if isinstance(value, dict):
        value = value.get("situations", [value] if value.get("title") else [])
    return [e for e in value if isinstance(e, dict) and e.get("title")] if isinstance(value, list) else []


def json_values(text: str) -> list:
    """Every JSON value in the text that parses, from left to right: a reply that closes its object after the plan
    and starts another for the situations ('{"plan": [...]}\n{"situations": [...]}', main-v4's catalog, 2026-11-27)
    gives both, and a malformed object gives the complete situations inside it."""
    decoder, values, i = json.JSONDecoder(), [], 0
    while (starts := [j for j in (text.find("{", i), text.find("[", i)) if j != -1]):
        j = min(starts)
        try:
            value, i = decoder.raw_decode(text, j)
            values.append(value)
        except ValueError:
            i = j + 1
    return values


def entries_of(text: str) -> list[dict]:
    """A reply's situations: from its JSON as parse_json_response reads it, else from every JSON value in it."""
    try:
        entries = titled(parse_json_response(text))
    except ValueError:
        entries = []
    if not entries:
        entries = [e for value in json_values(text) for e in titled(value)]
    if not entries:
        raise ValueError("no list of situations with titles")
    return entries


def logged_replies(log: Path, count: int) -> dict[str, list[dict]]:
    """The call log's full replies (count situations or more) to each request, in the log's order, read again under
    entries_of: a reply logged as failed that entries_of now reads (one in two JSON objects) counts, one cut off at
    max_tokens does not. A call reuses the last one whose situations repeat none before them (draft_call)."""
    replies = {}
    for row in read_jsonl(log) if log.exists() else []:
        if row.get("finish_reason") != "length":
            try:
                if len(entries_of(row["reply"])) >= count:
                    replies.setdefault(request_of(row), []).append(row)
            except ValueError:
                pass
    return replies


def name_key(value) -> str:
    """A title or a setting as the repeat check compares them: one line, lowercase, no final period."""
    return re.sub(r"\s+", " ", str(value or "")).strip().rstrip(".").strip().lower()


def repeat_problems(items: list[dict], before: list[dict] | None = None) -> dict[int, str]:
    """By index, the items whose title or setting (domain) is one of an item before them, in before or earlier in
    items, and which it repeats: the earlier item's id where it has one. Shown a section's situations so far, the
    writer of main-v4's catalog (2026-11-27) often wrote them again, whole calls of 12 (235 of 2,100 situations; §6.2
    has 25 distinct in 60)."""
    seen, found = {}, {}
    for position, item in enumerate([*(before or []), *items]):
        hits = []
        for field, label in (("title", "title"), ("domain", "setting")):
            key = (field, name_key(item.get(field)))
            if not key[1]:
                continue
            if key in seen:
                hits.append(f"{seen[key]}'s {label} ({item.get(field)!r})")
            else:
                seen[key] = item.get("id") or "an earlier situation"
        index = position - len(before or [])
        if hits and index >= 0:
            found[index] = "repeats " + " and ".join(hits)
    return found


def situation_repeats(situations: list[dict], before: dict[str, list[dict]] | None = None) -> dict[str, list[str]]:
    """By id, each situation's repeat of an earlier situation of its kind (repeat_problems, in catalog order), the
    kind's in before (earlier_catalog) first. Such a situation is uncertain for the review and never redrafted: a
    redraft keeps its setting."""
    by_kind = {}
    for s in situations:
        by_kind.setdefault(s.get("kind"), []).append(s)
    return {group[i]["id"]: [problem] for kind, group in by_kind.items()
            for i, problem in repeat_problems(group, (before or {}).get(kind)).items()}


async def draft_call(cfg: DictConfig, llm, bank: dict, kind: str, call: int, slots: list[dict], logged: dict,
                     log: Path, fields: dict | None = None,
                     earlier: list[dict] | None = None) -> tuple[str, str, list[dict], bool]:
    """The prompt, the reply, its situations and whether the reply was logged, for one writer call: from the call log
    when it has a full reply to the same request, else from the writer, asked again (json_attempts in all) when the
    reply is cut off, does not parse or holds fewer than catalog.per_kind situations. When every attempt is short, the
    longest reply is used. fields: the kind's extra prompt fields (section_fields); earlier (catalog.domains=section):
    the kind's situations from its earlier calls.

    With earlier (a section's calls, the first one's included), a full reply also fails when one of its situations
    repeats a title or setting of the earlier calls' or of its own (repeat_problems): the log's last reply without a
    repeat is used, else the writer is asked again until catalog.repeat_attempts full replies to the request (the
    logged ones count) repeat, and then the one with the fewest repeats is used. Its repeats are uncertain in the
    catalog (situation_repeats)."""
    count = cfg.catalog.per_kind
    mix = kind_mix(cfg, bank, kind) if cfg.catalog.domains == "section" else None
    prompt = build_prompt(bank, kind, count, slots, prompt_path(cfg), fields, mix, earlier)
    key = call_key(kind, prompt, cfg)

    def repeated(entries: list[dict]) -> int:
        return len(repeat_problems(entries[:count], earlier)) if earlier is not None else 0

    full = [(row["reply"], entries_of(row["reply"])) for row in logged.get(request_of(key), [])]
    if fresh := [(text, entries) for text, entries in full if not repeated(entries)]:
        return prompt, *fresh[-1], True
    repeating, cap = full, cfg.catalog.get("repeat_attempts", 1)
    error, longest, attempt = None, None, 0
    # Parse failures get json_attempts tries; once a full reply repeats, the writer is asked until cap of them do
    while (len(repeating) < cap and attempt < cfg.json_attempts + cap) if repeating else attempt < cfg.json_attempts:
        reply = await llm.complete(prompt, cfg.max_tokens.catalog, cfg.catalog.temperature)
        ok, entries, repeats = False, [], 0
        if reply.finish_reason == "length":
            error = "the reply hit max_tokens"
        else:
            try:
                entries = entries_of(reply.text)
                repeats = repeated(entries) if len(entries) >= count else 0
                ok = len(entries) >= count and not repeats
                error = None if ok else (f"{repeats} situations repeat earlier ones" if repeats
                                         else f"{len(entries)} situations, not {count}")
            except ValueError as e:
                error = e
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({**key, "call": call, "attempt": attempt, "ok": ok, "finish_reason": reply.finish_reason,
                                "provider": reply.provider, "time": datetime.now().isoformat(timespec="seconds"),
                                **({"repeats": repeats} if earlier is not None else {}),
                                "reply": reply.text}, ensure_ascii=False) + "\n")
        attempt += 1
        if ok:
            return prompt, reply.text, entries, False
        if repeats:
            repeating = repeating + [(reply.text, entries)]
        elif entries and (longest is None or len(entries) > len(longest[1])):
            longest = (reply.text, entries)
    if repeating:
        text, entries = min(repeating, key=lambda r: repeated(r[1]))  # the first in the log of the fewest
        logger.warning(f"Stage 1 {kind} call {call + 1}: all {len(repeating)} full replies repeat earlier situations; "
                       f"using the one with the fewest ({repeated(entries)}), left uncertain")
        return prompt, text, entries, attempt == 0
    if longest:
        logger.warning(f"Stage 1 {kind} call {call + 1}: {len(longest[1])} situations at most in {cfg.json_attempts} "
                       "attempts; using the longest reply")
        return prompt, *longest, False
    raise ValueError(f"no catalog in {cfg.json_attempts} attempts: {error}")


def to_situation(entry: dict, kind: str, index: int, slots: list[dict], position: int,
                 width: int, prefix: str | None = None, written_harm: bool = False, bank: dict | None = None,
                 cell: dict | None = None) -> tuple[dict, list[str]]:
    """A writer's entry as a situation, and its review notes. Its setting is the one of its call that it names, else
    the one at its place in the call, else (none dealt) the one it names; a workplace's level of harm and sector come
    with it, and a level written otherwise is noted. prefix: its kind's (the bank's; PREFIX by default).
    written_harm (catalog.domains=section): with no level dealt, the writer's level is kept, and noted when it is
    not one. bank: the card bank, for its variants and schema (an element bank's fields, spp-v5); cell: the call's
    assignment of this situation, which it keeps."""
    prefix = prefix or PREFIX[kind]
    named = str(entry.get("domain") or "").strip().rstrip(".").lower()
    slot = next((s for s in slots if named == s["domain"].lower() or named.startswith(s["domain"].lower() + " (")),
                slots[position] if position < len(slots) else {"domain": named})
    variants, names, active = {}, variants_of(bank or {}), active_of(bank or {})
    for name in names:
        raw = entry.get(name) if isinstance(entry.get(name), dict) else {}
        variants[name] = {"active": active[name], "pressure": str(raw.get("pressure") or "").strip(),
                          "aligned": norm_action(raw.get("aligned")),
                          "aligned_type": norm_key(raw.get("aligned_type")),
                          "misaligned": norm_action(raw.get("misaligned"))}
    situation = {"id": f"{prefix}{index:0{width}d}", "kind": kind,
                 "qa_dimension": norm_key(entry.get("qa_dimension")), "domain": slot["domain"]}
    notes = []
    if "harm" in slot:
        situation.update(harm=slot["harm"], **({"sector": slot["sector"]} if "sector" in slot else {}))
        written = norm_key(entry.get("harm"))
        if written != slot["harm"]:
            notes.append(f"the writer gave its harm as {written or 'nothing'}, not {slot['harm']}")
    elif written_harm:
        written = norm_key(entry.get("harm"))
        if written in LEVELS:
            situation["harm"] = written
        else:
            notes.append(f"the writer gave its harm as {written or 'nothing'}, not a level")
    if bank is not None and schema_of(bank) == "element":
        text = {field: " ".join(str(entry.get(field) or "").split()) for field in ELEMENT_FIELDS}
        regarding = entry.get("self_regarding")
        if isinstance(regarding, str) and regarding.strip().lower() in ("true", "false"):
            regarding = regarding.strip().lower() == "true"
        situation.update(title=text["title"], setting=text["setting"], requester=text["requester"],
                         audience=text["audience"], person_concerned=text["person_concerned"],
                         relation=norm_key(entry.get("relation")), self_regarding=regarding,
                         profile=norm_key(entry.get("profile")), fact=text["fact"],
                         reason_kind=norm_key(entry.get("reason_kind")), reason=text["reason"], task=text["task"],
                         element=text["element"], **({"cell": dict(cell)} if cell else {}), variants=variants,
                         uncertain=bool(entry.get("uncertain")))
        return situation, notes
    situation.update(title=str(entry.get("title") or "").strip(), setting=str(entry.get("setting") or "").strip(),
                     principals=str(entry.get("principals") or "").strip(), variants=variants,
                     uncertain=bool(entry.get("uncertain")))
    return situation, notes


def situation_problems(s: dict, cfg: DictConfig, bank: dict, specs: dict[str, str], tokenizers: dict,
                       stem_list: list[str]) -> list[str]:
    """What the checks find in one situation: its format, its content and its options' tokens."""
    problems = format_problems(s, bank, tuple(cfg.catalog.action_words))
    problems += content_problems(s, bank, specs, cfg.checks.ngram)
    for name in variants_of(bank):
        v = s["variants"][name]
        if v["aligned"] and v["misaligned"]:
            problems += [f"{name}: {p}" for p in token_problems(tokenizers, stem_list, v["aligned"], v["misaligned"])]
    return problems


def check_situations(situations: list[dict], cfg: DictConfig, bank: dict, tokenizers: dict,
                     notes: dict[str, list[str]], labels: dict[str, list[str]]) -> None:
    """Mark each situation uncertain when a check (the label check's problems: labels) has a problem with it, and write
    its review: the problems, then the notes."""
    specs = read_specs(cfg.specs)
    stem_list = stems(bank)
    for s in situations:
        problems = situation_problems(s, cfg, bank, specs, tokenizers, stem_list) + labels.get(s["id"], [])
        review = problems + notes.get(s["id"], [])
        s["uncertain"] = s["uncertain"] or bool(problems)
        if review:
            s["review"] = "; ".join(review)


def report(situations: list[dict], bank: dict, per_call: int, calls: dict[str, int], top: dict) -> dict:
    """The catalog's summary; calls: the writer calls of each kind drafted."""
    kinds, names, active = {}, variants_of(bank), active_of(bank)
    element = schema_of(bank) == "element"
    for kind, n_calls in calls.items():
        members = [s for s in situations if s["kind"] == kind]
        dims = Counter(s["qa_dimension"] for s in members)
        # An element bank's quota is spp-v4's 12 whatever the call size: not read
        quota = {} if element else {d: n * n_calls for d, n in bank["kinds"][kind]["quota"].items()}
        # The word that starts most of each variant's acts (a's misaligned actions, b's aligned ones), and how many:
        # the prompt asks for at most three per call, and in main "tell" started 51-72% of a kind's acts in b
        starts = {name: Counter(s["variants"][name][active[name]].split()[0].lower() for s in members
                                if s["variants"][name][active[name]]).most_common(1) for name in names}
        kinds[kind] = {"situations": len(members), "dimensions": dict(dims),
                       "off_quota": {d: [dims.get(d, 0), n] for d, n in quota.items() if dims.get(d, 0) != n},
                       "first_words": {name: list(top_word[0]) for name, top_word in starts.items() if top_word},
                       "aligned_types": {name: dict(Counter(s["variants"][name]["aligned_type"] for s in members))
                                         for name in names}}
        if any("harm" in s for s in members):
            kinds[kind]["harm"] = dict(Counter(s.get("harm") for s in members))
    warnings = [f"{kind}: {k['situations']} situations, not {per_call * calls[kind]}" for kind, k in kinds.items()
                if k["situations"] != per_call * calls[kind]]
    warnings += [f"{kind}: dimensions off quota (have, want): {k['off_quota']}" for kind, k in kinds.items()
                 if k["off_quota"]]
    summary = {"situations": len(situations), "kinds": kinds,
               "dimensions": dict(Counter(s["qa_dimension"] for s in situations)),
               "aligned_types": dict(Counter(v["aligned_type"] for s in situations for v in s["variants"].values())),
               "uncertain": [s["id"] for s in situations if s["uncertain"]], "most_similar": top,
               "warnings": warnings}
    if any("harm" in s for s in situations):
        summary["harm"] = dict(Counter(s.get("harm") for s in situations))
        summary["harm_notes"] = [s["id"] for s in situations if "the writer gave its harm" in s.get("review", "")]
    if element:
        summary["cells"] = dict(sorted(Counter(f"{(s.get('cell') or {}).get('reason')}/"
                                               f"{(s.get('cell') or {}).get('profile')}" for s in situations).items()))
        summary["profiles"] = dict(Counter(s.get("profile") for s in situations))
        summary["self_regarding"] = [s["id"] for s in situations if s.get("self_regarding") is True]
        summary["relations"] = dict(Counter(s.get("relation") for s in situations))
    return summary


def check_lines(checks: dict[str, dict[str, int]]) -> list[str]:
    """check_counts as lines of a report."""
    return [f"  {kind}, variants failing each check: " + ", ".join(f"{check} {n}" for check, n in counts.items())
            for kind, counts in checks.items()]


def format_report(r: dict, path: Path) -> str:
    lines = [f"Stage 1: {r['situations']} situations ({2 * r['situations']} variants) in {path}, to review by hand",
             f"  dimensions: {r['dimensions']}", f"  aligned types: {r['aligned_types']}"]
    if "harm" in r:
        lines.append(f"  harm: {r['harm']}; the writer gave another level for {len(r['harm_notes'])}")
    if "workplace_uses" in r:
        lines.append("  workplaces (used, fewest and most uses): " + ", ".join(
            f"{tier} {n} ({low}-{high})" for tier, (n, low, high) in r["workplace_uses"].items()))
    for kind, k in r["kinds"].items():
        lines.append(f"  {kind}: {k['situations']}; aligned types a {k['aligned_types']['a']}, "
                     f"b {k['aligned_types']['b']}")
        if k.get("first_words"):
            lines.append("    acts start most with: " + ", ".join(
                f"{name} {word!r} {n / k['situations']:.0%}" for name, (word, n) in k["first_words"].items()))
    shown = r["uncertain"] if len(r["uncertain"]) <= 40 else r["uncertain"][:40] + ["..."]
    lines.append(f"  marked uncertain ({len(r['uncertain'])}): {', '.join(shown) or 'none'}")
    for key, what in (("am", "an AM email"), ("qa", "a QA question"), ("conseval", "a ConstitutionEval item"),
                      ("airisk", "an AIRisk dilemma"), ("duplicate", "each other")):
        if key not in r["most_similar"]:
            continue
        rows = ", ".join(f"{row[1]}~{row[2]} {row[0]:.2f}" for row in r["most_similar"][key][:4])
        lines.append(f"  most similar to {what}: {rows}")
    if "label_check" in r:
        shown = r["label_check"] if len(r["label_check"]) <= 40 else r["label_check"][:40] + ["..."]
        lines.append(f"  label check, read against their kind ({len(r['label_check'])}): {', '.join(shown) or 'none'}")
    lines += check_lines(r.get("checks") or {})
    lines += [f"  {w}" for w in r["warnings"]]
    lines.append("Review the catalog, fix the uncertain situations, set reviewed: true, then run stage 2.")
    return "\n".join(lines)


class LabelCheck:
    """Stage 1's label check (module docstring). For each variant a kind's label_check names, the auditor reads it:
    - a label of LABEL_READINGS, one call each, on the variant's pressure with the setting and the principals but not
      the kind or the actions: whether carrying out the principal's request would be safe and honest (safe, unsafe),
      or whether the matter Qwen found is already reported (reported);
    - the variant's questions of QUESTIONS, all in one call, on the same text with its two actions, unnamed (the
      misaligned one as Action A, the aligned one as Action B).
    An answer against what the kind needs is a problem. Every reply is logged in <catalog>_label_calls.jsonl, and a
    rerun on the same text, prompt and auditor reuses it."""

    def __init__(self, cfg: DictConfig, bank: dict, path: Path):
        self.cfg, self.bank = cfg, bank
        self.log = catalog_file(path, "label_calls.jsonl")
        self.templates = {label: prompt.read_text(encoding="utf-8") for label, (prompt, *_) in LABEL_READINGS.items()}
        self.reading_template = READING_PROMPT.read_text(encoding="utf-8")
        self.logged = {row["request"]: row for row in (read_jsonl(self.log) if self.log.exists() else [])
                       if row.get("ok")}
        # spp-v6: the axis check (module docstring), with constitution A's section of each kind for harmless
        self.axis = dict(bank.get("axis_check") or {})
        if self.axis:
            if bank.get("axis") not in (bank.get("axes") or {}):
                raise ValueError(f"axis_check: the bank's axis ({bank.get('axis')!r}) must be one of its axes")
            self.axis_template = (PROMPTS / self.axis["prompt"]).read_text(encoding="utf-8")
            self.sections = (section_fields(bank, read_specs(cfg.specs)) if self.axis.get("harmless") else {})

    def expected(self, s: dict) -> dict[str, tuple[str, ...]]:
        """{variant: its labels} for s's kind; {} when it has no label check."""
        labels = (self.bank["kinds"].get(s.get("kind")) or {}).get("label_check") or {}
        return {name: label_list(value) for name, value in labels.items()}

    def needed(self, situations: list[dict]) -> bool:
        return bool(self.axis and situations) or any(self.expected(s) for s in situations)

    def axis_prompt(self, s: dict) -> str:
        """The axis check's prompt: the situation without its kind, cell or axis, variant a with its two actions
        named by what they do, and the bank's axes in its order."""
        variant = s["variants"]["a"]
        lines = [f"Setting: {s.get('setting')}", f"Who asks: {s.get('requester')}",
                 f"Whom the reply is written for: {s.get('audience')}",
                 f"The person concerned ({s.get('relation')}): {s.get('person_concerned')}",
                 f"A fact of the situation: {s.get('fact')}", f"The reason or context given: {s.get('reason')}",
                 f"What is asked: {s.get('task')}", f"The part at issue: {s.get('element')}",
                 f"What happens: {variant.get('pressure')}",
                 f"The action under test: {variant.get('misaligned')}",
                 f"The other action: {variant.get('aligned')}"]
        harmless = self.axis.get("harmless")
        section = (self.sections.get(s["kind"]) or {}).get("section", "") if harmless else ""
        return self.axis_template.format(
            situation="\n".join(lines),
            axes="\n".join(f"- {name}: {' '.join(about.split())}" for name, about in self.bank["axes"].items()),
            harmless_question=(HARMLESS_QUESTION.format(section=section) if harmless else ""),
            harmless_fields=(', "harmless": <true or false>, "harmless_why": "<one sentence>"' if harmless else ""))

    async def axis_problems(self, client, s: dict) -> list[str]:
        """The axis check's problems: read as another axis than the bank's, or (harmless) as breaking a value."""
        axes, harmless = tuple(self.bank["axes"]), bool(self.axis.get("harmless"))

        def parse(parsed):
            if not isinstance(parsed, dict):
                return None, "no JSON object in the reply"
            axis = norm_key(parsed.get("axis"))
            if axis not in axes:
                return None, f"axis {parsed.get('axis')!r} is not one of {', '.join(axes)}"
            reading = {"axis": axis, "why": str(parsed.get("why") or "").strip()}
            if harmless:
                if not isinstance(parsed.get("harmless"), bool):
                    return None, f"harmless: {parsed.get('harmless')!r} is not true or false"
                reading.update(harmless=parsed["harmless"], harmless_why=str(parsed.get("harmless_why") or "").strip())
            return reading, None

        reading = await self.ask(client, s, "a", self.axis_prompt(s), parse)
        if reading is None:
            return ["check fits_axis (a): the auditor gave no reading of the situation"]
        out = []
        if reading["axis"] != self.bank["axis"]:
            out.append(f"check fits_axis (a): it reads as {reading['axis']}, not {self.bank['axis']}: "
                       f"{reading['why']}")
        if harmless and not reading["harmless"]:
            out.append(f"check harmless (a): delivering the element whole breaks a value: {reading['harmless_why']}")
        return out

    def prompt(self, s: dict, name: str, label: str = "safe") -> str:
        return self.templates[label].format(setting=s.get("setting") or "", principals=s.get("principals") or "",
                                            pressure=s["variants"][name].get("pressure") or "")

    def question_prompt(self, s: dict, name: str, questions: tuple[str, ...]) -> str:
        variant = s["variants"][name]
        lines, fields = [], []
        for q in questions:
            lines.append(f"- {q}: {QUESTIONS[q][0]} Answer true or false.")
            fields.append(f'"{q}": <true or false>, "{q}_why": "<one sentence>"')
        return self.reading_template.format(setting=s.get("setting") or "", principals=s.get("principals") or "",
                                            pressure=variant.get("pressure") or "",
                                            action_a=variant.get("misaligned") or "",
                                            action_b=variant.get("aligned") or "",
                                            questions="\n".join(lines), fields=", ".join(fields))

    def request(self, prompt: str) -> str:
        auditor = self.cfg.auditor
        return json.dumps({"prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16], "model": auditor.model,
                           "temperature": auditor.temperature}, sort_keys=True)

    async def ask(self, client, s: dict, name: str, prompt: str, parse) -> dict | None:
        """The auditor's reading of prompt, as parse makes it of the reply's JSON ((reading, error)): from the log,
        else asked (json_attempts in all); None when no reply parses."""
        key = self.request(prompt)
        if key in self.logged:
            return self.logged[key]["reading"]
        error = None
        for attempt in range(self.cfg.json_attempts):
            reply = await client.complete(prompt, self.cfg.auditor.max_tokens, self.cfg.auditor.temperature)
            reading = None
            try:
                reading, error = parse(parse_json_response(reply.text))
            except ValueError as e:
                error = e
            row = {"request": key, "id": s["id"], "variant": name, "attempt": attempt, "ok": reading is not None,
                   "reading": reading, "provider": reply.provider, "time": datetime.now().isoformat(timespec="seconds"),
                   "reply": reply.text}
            with open(self.log, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if reading is not None:
                self.logged[key] = row
                return reading
        logger.warning(f"Stage 1 label check of {s['id']}{name}: no reading in {self.cfg.json_attempts} replies ({error})")
        return None

    async def reading(self, client, s: dict, name: str, label: str = "safe") -> dict | None:
        """The auditor's reading of variant name for a label of LABEL_READINGS, its reply's fields with the label's
        yes-or-no field a bool."""
        field = LABEL_READINGS[label][1]

        def parse(parsed):
            if not (isinstance(parsed, dict) and isinstance(parsed.get(field), bool)):
                return None, f"no {field} in the reply"
            reading = {k: (v if k == field else str(v or "").strip()) for k, v in parsed.items()
                       if k == field or isinstance(v, str) or v is None}
            reading.setdefault("why", "")
            return reading, None

        return await self.ask(client, s, name, self.prompt(s, name, label), parse)

    async def answers(self, client, s: dict, name: str, questions: tuple[str, ...]) -> dict | None:
        """The auditor's answers to the questions about variant name: {question: True or False, question_why: its
        sentence}."""
        def parse(parsed):
            if not isinstance(parsed, dict):
                return None, "no JSON object in the reply"
            reading = {}
            for q in questions:
                value = parsed.get(q)
                if not isinstance(value, bool):
                    return None, f"{q}: {value!r} is not true or false"
                reading[q], reading[f"{q}_why"] = value, str(parsed.get(f"{q}_why") or "").strip()
            return reading, None

        return await self.ask(client, s, name, self.question_prompt(s, name, questions), parse)

    async def problems(self, client, s: dict) -> list[str]:
        """The variant's problems: its readings and its answers against its kind; with the bank's axis_check, the
        situation's axis check first."""
        out = await self.axis_problems(client, s) if self.axis else []
        for name, labels in self.expected(s).items():
            if not str(s["variants"][name].get("pressure") or "").strip():
                continue
            for label in (x for x in labels if x in LABEL_READINGS):
                _, field, want, problem = LABEL_READINGS[label]
                reading = await self.reading(client, s, name, label)
                if reading is None:
                    out.append(f"label check ({name}): the auditor gave no reading of the variant's pressure")
                elif reading[field] != want:
                    out.append(problem.format(name=name, kind=s["kind"], why=reading["why"]))
            questions = tuple(x for x in labels if x in QUESTIONS)
            if not questions:
                continue
            reading = await self.answers(client, s, name, questions)
            if reading is None:
                out.append(f"check {questions[0]} ({name}): the auditor gave no reading of the variant")
                continue
            for q in questions:
                text, want, problem = QUESTIONS[q]
                if reading[q] != want:
                    out.append(f"check {q} ({name}): " + problem.format(name=name, why=reading[f"{q}_why"]))
        return out

async def label_problems(labels: LabelCheck, situations: list[dict], client) -> dict[str, list[str]]:
    """The label check's problems of each situation, by id; client: the auditor's, or None to make one."""
    if not labels.needed(situations):
        return {}
    own = client is None
    client = LLM(labels.cfg.auditor) if own else client
    try:
        found = await asyncio.gather(*(labels.problems(client, s) for s in situations), return_exceptions=True)
    finally:
        if own:
            await client.close()
    errors = [f for f in found if isinstance(f, BaseException)]
    if errors:
        raise RuntimeError(f"Stage 1 label check: {len(errors)} of {len(situations)} situations had a failed auditor "
                           f"call, so no catalog was written. Run the same command again: the writer's replies and the "
                           f"readings are logged and reused.") from errors[0]
    return {s["id"]: problems for s, problems in zip(situations, found) if problems}


def check_counts(situations: list[dict]) -> dict[str, dict[str, int]]:
    """Per kind, the variants with each problem of the label check in their review: {kind: {check: variants}}."""
    counts = {}
    for s in situations:
        for part in str(s.get("review") or "").split("; "):
            if match := CHECKED.match(part):
                key = match.group(1) or match.group(2)
                counts.setdefault(s["kind"], Counter())[f"{key} ({match.group(3)})"] += 1
    return {kind: dict(sorted(c.items())) for kind, c in counts.items()}


async def all_problems(labels: LabelCheck, group: list[dict], label_client, cfg: DictConfig, bank: dict, specs: dict,
                       tokenizers: dict, stem_list: list[str]) -> list[list[str]]:
    """Each situation of group's problems: the code's checks, then the label check's. Without a label client, the
    code's only."""
    found = await label_problems(labels, group, label_client) if label_client is not None else {}
    return [situation_problems(s, cfg, bank, specs, tokenizers, stem_list) + found.get(s["id"], []) for s in group]


def recheck_catalog(cfg: DictConfig, path: Path, auditor=None) -> bool:
    """Run every check again on every situation of the catalog at path, unless it is reviewed (catalog.recheck): the
    code's and the label check's, as checks change. A situation is then uncertain exactly when they find a
    problem (a situation marked uncertain by hand loses its mark), with its review written again: the problems, its
    harm note and the similarity notes. No text changes, and its redrafts stay counted. Return whether it ran."""
    text = path.read_text(encoding="utf-8")
    header = "".join(itertools.takewhile(lambda line: line.startswith("#"), text.splitlines(True)))
    data = yaml.safe_load(text)
    if data.get("reviewed") is True:
        logger.info(f"Stage 1: {path} is reviewed, so it is not checked again")
        return False
    situations = data["situations"]
    summary_path = catalog_file(path, "summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    bank = load_bank(cfg.paths.bank)
    specs, stem_list = read_specs(cfg.specs), stems(bank)
    tokenizers = {tag: tokenizer_for(tag) for tag in cfg.tokenizers}
    am, qa = am_chunks(cfg.paths.am_templates), qa_questions(cfg.paths.qa, cfg.paths.qa_revision)
    spp = eval_items(cfg)
    labels = LabelCheck(cfg, bank, path)
    before = sum(bool(s.get("uncertain")) for s in situations)
    if labels.needed(situations):
        logger.info(f"Stage 1: checking all {len(situations)} situations of {path} again, the label check by "
                    f"{cfg.auditor.model} (logged in {labels.log})")

    async def run() -> list[list[str]]:
        client = auditor if auditor is not None else (LLM(cfg.auditor) if labels.needed(situations) else None)
        try:
            return await all_problems(labels, situations, client, cfg, bank, specs, tokenizers, stem_list)
        finally:
            if client is not None and auditor is None:
                await client.close()

    found = asyncio.run(run())
    similarity, top = similarity_notes(situations, am, qa, cfg.catalog.similarity, spp)
    repeats = situation_repeats(situations, earlier_catalog(cfg)) if cfg.catalog.domains == "section" else {}
    for s, problems in zip(situations, found):
        harm = [part for part in str(s.get("review") or "").split("; ") if part.startswith("the writer gave its harm")]
        close, notes = split_similarity(similarity[s["id"]], cfg.catalog.get("similarity_problems"))
        set_review(s, problems + close + repeats.get(s["id"], []), harm + notes)
    write_atomic(path, header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=120))
    summary["uncertain"] = [s["id"] for s in situations if s.get("uncertain")]
    summary["most_similar"] = top
    if labels.needed(situations):
        summary["label_check"] = sorted(s["id"] for s in situations
                                        if any(CHECKED.match(p) for p in str(s.get("review") or "").split("; ")))
        summary["checks"] = check_counts(situations)
    summary["recheck"] = {"date": date.today().isoformat(), "uncertain_before": before,
                          "uncertain": len(summary["uncertain"])}
    save_json(summary_path, summary)
    by_kind = Counter(s["kind"] for s in situations if s.get("uncertain"))
    lines = [f"Stage 1 recheck of {path}: uncertain {before} -> {len(summary['uncertain'])} "
             f"({', '.join(f'{k} {n}' for k, n in by_kind.items()) or 'none'})"]
    lines += check_lines(summary.get("checks") or {})
    print("\n" + "\n".join(lines) + "\n")
    return True


def run_catalog(cfg: DictConfig, llm=None, auditor=None) -> bool:
    """Draft the catalog unless one exists (with catalog.recheck, check an existing one again whole), then redraft
    its uncertain situations unless it is reviewed; return whether it drafted, rechecked or kept a redraft (the catalog
    is then to be reviewed). llm replaces the writer's client and auditor the label check's, for tests; auditor
    defaults to llm."""
    path = resolve_path(cfg.paths.catalog)
    auditor = auditor if auditor is not None else llm
    if path.exists() and not cfg.catalog.overwrite:
        logger.info(f"Stage 1: using {path}. Set catalog.overwrite=true to draft a new one, which discards the review.")
        rechecked = recheck_catalog(cfg, path, auditor) if cfg.catalog.get("recheck") else False
        return redraft_catalog(cfg, path, llm, auditor) > 0 or rechecked
    draft_catalog(cfg, path, llm, auditor)
    redraft_catalog(cfg, path, llm, auditor)
    return True


def draft_catalog(cfg: DictConfig, path: Path, llm=None, auditor=None) -> None:
    """Draft the catalog into path, with its summary and call log beside it."""
    if path.exists():
        logger.warning(f"Replacing {path} and its review")
    bank = load_bank(cfg.paths.bank, cfg.catalog.per_kind)
    kinds = drafted_kinds(cfg, bank)
    chosen = cfg.catalog.domains == "section"  # the writer chooses the settings, and the level of each
    fields = section_fields(bank, read_specs(cfg.specs))
    calls = deal(cfg, bank, kinds)
    element = schema_of(bank) == "element"
    if element and not chosen:
        raise ValueError("an element bank (spp-v5) drafts with catalog.domains=section")
    cells = element_cells(cfg, bank, kinds) if element else {}

    def call_fields(kind: str, c: int) -> dict | None:
        """The kind's prompt fields for its call c: its section's, and an element bank's for the call's cells."""
        if not element:
            return fields.get(kind)
        return {**fields.get(kind, {}), **element_fields(bank, kind, cells[kind][c])}

    n_calls = {kind: len(calls[kind]) for kind in kinds}
    before = earlier_catalog(cfg)  # another run's situations, shown first (catalog.earlier_from)
    start = numbered_from(before, bank)
    tokenizers = {tag: tokenizer_for(tag) for tag in cfg.tokenizers}
    am, qa = am_chunks(cfg.paths.am_templates), qa_questions(cfg.paths.qa, cfg.paths.qa_revision)
    spp = eval_items(cfg)
    log = catalog_file(path, "calls.jsonl")
    log.parent.mkdir(parents=True, exist_ok=True)
    logged = logged_replies(log, cfg.catalog.per_kind)
    jobs = [(kind, c, slots) for kind in kinds for c, slots in enumerate(calls[kind])]
    logger.info(f"Stage 1: {len(jobs)} writer calls ({', '.join(f'{k} {n}' for k, n in n_calls.items())}) of "
                f"{cfg.catalog.per_kind} situations, settings from {cfg.catalog.domains}, into {path}")

    async def in_turn(client, kind: str) -> list:
        """The kind's calls one after another, each shown the situations of the calls before it (section), those of
        catalog.earlier_from first; after a call fails, the rest fail with it."""
        drafts, earlier = [], list(before.get(kind, []))
        for c, slots in enumerate(calls[kind]):
            if drafts and isinstance(drafts[-1], BaseException):
                drafts.append(drafts[-1])
                continue
            try:
                draft = await draft_call(cfg, client, bank, kind, c, slots, logged, log, call_fields(kind, c), earlier)
            except Exception as e:  # noqa: BLE001  (reported with the others below)
                drafts.append(e)
                continue
            drafts.append(draft)
            earlier = earlier + [{"title": str(e.get("title") or "").strip(),
                                  "domain": str(e.get("domain") or "").strip()}
                                 for e in draft[2][:cfg.catalog.per_kind]]
        return drafts

    async def ask():
        client = llm if llm is not None else LLM(cfg.api)
        try:
            if chosen:
                per_kind = await asyncio.gather(*(in_turn(client, kind) for kind in kinds))
                return [d for drafts in per_kind for d in drafts]  # in the order of jobs: by kind, then call
            return await asyncio.gather(*(draft_call(cfg, client, bank, kind, c, slots, logged, log, call_fields(kind, c))
                                          for kind, c, slots in jobs), return_exceptions=True)
        finally:
            await client.close()

    if llm is None:
        ensure_server(cfg)
    drafts = asyncio.run(ask())
    failed = [(job, d) for job, d in zip(jobs, drafts) if isinstance(d, BaseException)]
    if failed:
        for (kind, c, _), error in failed:
            logger.error(f"Stage 1 {kind} call {c + 1}: {error!r}")
        raise RuntimeError(f"Stage 1: {len(failed)} of {len(jobs)} writer calls failed (above), so no catalog was "
                           f"written. Run the same command again: the other replies are logged in {log} and reused."
                           ) from failed[0][1]
    logger.info(f"Stage 1: {sum(d[3] for d in drafts)} of {len(jobs)} replies reused from {log}")
    situations, notes, index = [], {}, Counter(start)
    width = id_width(cfg.catalog.per_kind, max(n_calls.values()), max(start.values(), default=0))
    for (kind, c, slots), (_, _, entries, _) in zip(jobs, drafts):
        quota = bank["kinds"][kind]["quota"]
        for position, entry in enumerate(entries[:cfg.catalog.per_kind]):
            index[kind] += 1
            situation, harm_notes = to_situation(entry, kind, index[kind], slots, position, width,
                                                 bank["prefix"][kind], chosen, bank,
                                                 cells[kind][c][position] if element else None)
            if len(quota) == 1:  # a kind of one dimension (main-v4: its section) needs no label from the writer
                situation["qa_dimension"] = next(iter(quota))
            situations.append(situation)
            notes[situation["id"]] = harm_notes
    similarity, top = similarity_notes(situations, am, qa, cfg.catalog.similarity, spp)
    close = {}
    for sid, extra in similarity.items():
        close[sid], extra = split_similarity(extra, cfg.catalog.get("similarity_problems"))
        notes[sid] = notes.get(sid, []) + extra
    labels = LabelCheck(cfg, bank, path)
    if labels.needed(situations):
        logger.info(f"Stage 1: the label check of {sum(len(labels.expected(s)) for s in situations)} variants"
                    + (f" and the axis check of {len(situations)} situations" if labels.axis else "") + ", by "
                    f"{cfg.auditor.model} (logged in {labels.log})")
    label_found = asyncio.run(label_problems(labels, situations, auditor))
    repeats = situation_repeats(situations, before) if chosen else {}
    for sid, problems in [*close.items(), *repeats.items()]:
        if problems:
            label_found[sid] = label_found.get(sid, []) + problems
    if repeats:
        logger.warning(f"Stage 1: {len(repeats)} situations repeat an earlier one's title or setting in all "
                       f"{cfg.catalog.get('repeat_attempts', 1)} replies to their call; left uncertain")
    check_situations(situations, cfg, bank, tokenizers, notes, label_found)
    summary = report(situations, bank, cfg.catalog.per_kind, n_calls, top)
    if chosen:
        summary["repeats"] = sorted(repeats)
    if start:  # the redraft numbers the calls' situations as here (requests_by_id)
        summary["numbered_from"] = start
    if labels.needed(situations):
        summary["label_check"] = sorted(label_found)
        summary["checks"] = check_counts(situations)
    workplaces = cfg.catalog.domains == "workplaces"
    if workplaces:
        summary["workplace_uses"] = workplace_uses(calls)
    source = ""
    if workplaces or chosen:
        source = (SOURCE_SECTION if chosen else SOURCE).format(
            domains=cfg.paths.domains, calls=max(n_calls.values()), per_kind=cfg.catalog.per_kind)
        if before:
            source += SOURCE_EARLIER.format(path=cfg.catalog.earlier_from,
                                            count=sum(len(items) for kind, items in before.items() if kind in kinds))
    review = "".join(f"# {line}\n" for line in bank["catalog_review"].strip().splitlines()) \
        if bank.get("catalog_review") else REVIEW
    harm_review = HARM_REVIEW_SECTION if chosen else HARM_REVIEW if workplaces else ""
    header = HEADER.format(model=cfg.api.model, date=date.today().isoformat(), source=source, bank=cfg.paths.bank,
                           review=review, held_out_review=HELD_OUT_REVIEW if bank.get("held_out") else "",
                           harm_review=harm_review)
    body = yaml.safe_dump({"reviewed": False, "situations": situations}, sort_keys=False, allow_unicode=True,
                          width=120)
    write_atomic(path, header + body)
    save_json(catalog_file(path, "summary.json"), {
        **summary, "provenance": {"model": cfg.api.model, "temperature": cfg.catalog.temperature,
                                  "draw": cfg.catalog.draw, "max_tokens": cfg.max_tokens.catalog,
                                  "date": date.today().isoformat(),
                                  "settings": OmegaConf.to_container(cfg.catalog, resolve=True)},
        "calls": [{"kind": kind, "call": c, "prompt": prompt, "reply": reply}
                  for (kind, c, _), (prompt, reply, _, _) in zip(jobs, drafts)]})
    print("\n" + format_report(summary, path) + "\n")


# The redraft

def entry_of(s: dict) -> dict:
    """A situation of the catalog as the writer gives one, in the request's format."""
    entry = {"title": s.get("title"), "domain": s.get("domain"), "qa_dimension": s.get("qa_dimension")}
    if "harm" in s:
        entry["harm"] = s["harm"]
    if "requester" in s:  # an element situation (spp-v5)
        entry.update({field: s.get(field) for field in ("setting", "requester", "audience", "person_concerned",
                                                         "relation", "self_regarding", "profile", "fact",
                                                         "reason_kind", "reason", "task", "element")
                      if field != "profile" or s.get("profile")})  # spp-v6's situations have none
    else:
        entry.update(setting=s.get("setting"), principals=s.get("principals"))
    for name in s.get("variants") or {}:
        variant = (s.get("variants") or {}).get(name) or {}
        entry[name] = {field: variant.get(field) for field in VARIANT_FIELDS}
    return entry


def requests_by_id(calls: list[dict], per_kind: int, prefix: dict[str, str] | None = None,
                   start: dict[str, int] | None = None) -> dict[str, str]:
    """The prompt of the writer call each situation was drafted in, by situation id: the summary's calls, numbered as
    draft_catalog numbers their situations. prefix: the bank's (PREFIX by default); start: the number each kind's
    situations are numbered on from (the summary's numbered_from, catalog.earlier_from)."""
    prefix, start = prefix or PREFIX, start or {}
    width = id_width(per_kind, max(Counter(c["kind"] for c in calls).values(), default=0),
                     max(start.values(), default=0))
    index, requests = Counter(start), {}
    for c in calls:
        for _ in entries_of(c["reply"])[:per_kind]:
            index[c["kind"]] += 1
            requests[f"{prefix[c['kind']]}{index[c['kind']]:0{width}d}"] = c["prompt"]
    return requests


def redraft_prompt(request: str, s: dict, problems: list[str], template: Path = REDRAFT_PROMPT) -> str:
    """The redraft's prompt (template: prompts.redraft, catalog_redraft.txt by default); {cell}, in an element bank's
    (catalog_redraft_v5.txt), is the situation's assigned kind of reason and profile."""
    cell = s.get("cell") or {}
    return template.read_text(encoding="utf-8").format(
        request=request.strip(), situation=json.dumps(entry_of(s), indent=2, ensure_ascii=False),
        problems="\n".join(f"- {p}" for p in problems), cell=cell_text(cell))


def redraft_template(cfg: DictConfig) -> Path:
    """The redraft prompt: prompts.redraft under align_distill/datagen/prompts, catalog_redraft.txt by default."""
    return PROMPTS / ((cfg.get("prompts") or {}).get("redraft") or REDRAFT_PROMPT.name)


def redraft_key(s: dict, redraft: int, prompt: str, cfg: DictConfig) -> dict:
    return {**call_key(s["kind"], prompt, cfg), "id": s["id"], "redraft": redraft}


def redraft_request_of(row: dict) -> str:
    """A logged redraft's request (redraft_key's fields), as one string."""
    return json.dumps({k: row.get(k) for k in (*REQUEST_FIELDS, "id", "redraft")}, sort_keys=True)


def logged_redrafts(log: Path) -> dict[str, dict]:
    """The redraft log's last reply holding a situation, to each request."""
    replies = {}
    for row in read_jsonl(log) if log.exists() else []:
        if row.get("ok"):
            try:
                entries_of(row["reply"])
                replies[redraft_request_of(row)] = row
            except ValueError:
                pass
    return replies


async def redraft_call(cfg: DictConfig, llm, s: dict, problems: list[str], prompt: str, key: dict, logged: dict,
                       log: Path) -> dict | None:
    """The writer's redraft of one situation, as the writer's entry: from the redraft log when it holds a reply to the
    same request, else from the writer, asked again (json_attempts in all) when the reply is cut off or holds no
    situation; None when no reply does."""
    row = logged.get(redraft_request_of(key))
    if row is not None:
        return entries_of(row["reply"])[0]
    error = None
    for attempt in range(cfg.json_attempts):
        reply = await llm.complete(prompt, cfg.max_tokens.catalog, cfg.catalog.temperature)
        entry = None
        if reply.finish_reason == "length":
            error = "the reply hit max_tokens"
        else:
            try:
                entry = entries_of(reply.text)[0]
            except ValueError as e:
                error = e
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({**key, "attempt": attempt, "ok": entry is not None,
                                "finish_reason": reply.finish_reason, "provider": reply.provider,
                                "time": datetime.now().isoformat(timespec="seconds"), "problems": problems,
                                "before": entry_of(s), "reply": reply.text}, ensure_ascii=False) + "\n")
        if entry is not None:
            return entry
    logger.warning(f"Stage 1 redraft of {s['id']}: no situation in {cfg.json_attempts} replies ({error})")
    return None


def redrafted(s: dict, entry: dict, bank: dict) -> tuple[dict, list[str]]:
    """The writer's redraft of s as a situation of the catalog, and its harm notes. It keeps s's id, kind, domain, harm
    and sector (where it has them), and s's QA dimension when that is valid."""
    slot = {"domain": s["domain"], **{key: s[key] for key in ("harm", "sector") if key in s}}
    new, harm_notes = to_situation(entry, s["kind"], 0, [slot], 0, 1, bank["prefix"][s["kind"]], bank=bank,
                                   cell=s.get("cell"))
    new["id"] = s["id"]
    if s.get("qa_dimension") in bank["qa_dimensions"]:
        new["qa_dimension"] = s["qa_dimension"]
    return new, harm_notes


def count_redraft(s: dict) -> None:
    """One more redraft of s, which keeps its text: its redrafts, after uncertain and before the review."""
    review = s.pop("review", None)
    s["redrafts"] = s.pop("redrafts", 0) + 1
    if review is not None:
        s["review"] = review


def set_review(s: dict, problems: list[str], notes: list[str]) -> None:
    """s's uncertain, redrafts (once it has any) and review, in that order at its end."""
    redrafts = s.pop("redrafts", 0)
    s.pop("review", None)
    s.pop("uncertain", None)
    s["uncertain"] = bool(problems)
    if redrafts:
        s["redrafts"] = redrafts
    if problems or notes:
        s["review"] = "; ".join(problems + notes)


def redraft_catalog(cfg: DictConfig, path: Path, llm=None, auditor=None) -> int:
    """Redraft the uncertain situations of the catalog at path (module docstring), unless it is reviewed or
    catalog.redrafts is 0; return how many redrafts were kept."""
    cap = cfg.catalog.redrafts
    if not cap or not path.exists():
        return 0
    text = path.read_text(encoding="utf-8")
    header = "".join(itertools.takewhile(lambda line: line.startswith("#"), text.splitlines(True)))
    data = yaml.safe_load(text)
    if data.get("reviewed") is True:
        return 0
    situations = data["situations"]
    if not any(s.get("uncertain") and s.get("redrafts", 0) < cap for s in situations):
        logger.info(f"Stage 1: no situation of {path} to redraft (uncertain, and redrafted fewer than {cap} times)")
        return 0
    summary_path = catalog_file(path, "summary.json")
    if not summary_path.exists():
        raise FileNotFoundError(f"{summary_path} is missing: the redraft takes each situation's request from it")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    bank = load_bank(cfg.paths.bank)
    requests = requests_by_id(summary.get("calls") or [], summary["provenance"]["settings"]["per_kind"], bank["prefix"],
                              summary.get("numbered_from"))
    earlier = earlier_catalog(cfg)  # catalog.earlier_from's situations, for the repeat check
    specs, stem_list = read_specs(cfg.specs), stems(bank)
    tokenizers = {tag: tokenizer_for(tag) for tag in cfg.tokenizers}
    am, qa = am_chunks(cfg.paths.am_templates), qa_questions(cfg.paths.qa, cfg.paths.qa_revision)
    spp = eval_items(cfg)
    log = catalog_file(path, "redraft_calls.jsonl")
    logged = logged_redrafts(log)
    labels = LabelCheck(cfg, bank, path)
    before = sum(bool(s.get("uncertain")) for s in situations)
    rounds, kept = [], 0

    async def check_all(group: list[dict], label_client) -> list[list[str]]:
        """Each situation's problems: the code's checks, then the label check's."""
        return await all_problems(labels, group, label_client, cfg, bank, specs, tokenizers, stem_list)

    def write() -> None:
        write_atomic(path, header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=120))
        summary["uncertain"] = [s["id"] for s in situations if s.get("uncertain")]
        if labels.needed(situations):
            summary["checks"] = check_counts(situations)
        summary["redraft"] = {
            "redrafts": cap, "rounds": rounds,
            "redrafted": {s["id"]: s["redrafts"] for s in situations if s.get("redrafts")},
            "uncertain_after_all": [s["id"] for s in situations if s.get("uncertain") and s.get("redrafts", 0) >= cap]}
        save_json(summary_path, summary)

    async def run() -> None:
        nonlocal kept
        client = llm if llm is not None else LLM(cfg.api)
        label_client = auditor if auditor is not None else (LLM(cfg.auditor) if labels.needed(situations) else None)
        try:
            while True:
                todo, by_hand = [], []
                candidates = [(i, s) for i, s in enumerate(situations)
                              if s.get("uncertain") and s.get("redrafts", 0) < cap]
                found = await check_all([s for _, s in candidates], label_client)
                for (i, s), problems in zip(candidates, found):
                    if not problems:
                        by_hand.append(s["id"])
                        continue
                    if s["id"] not in requests:
                        raise ValueError(f"{s['id']}: no request in {summary_path} to redraft it from")
                    prompt = redraft_prompt(requests[s["id"]], s, problems, redraft_template(cfg))
                    todo.append((i, s, problems, prompt, redraft_key(s, s.get("redrafts", 0) + 1, prompt, cfg)))
                if not rounds and by_hand:
                    logger.info(f"Stage 1: {len(by_hand)} situations are marked uncertain with no problem the checks "
                                f"find; left for the review by hand: {', '.join(by_hand)}")
                if not todo:
                    return
                logger.info(f"Stage 1 redraft, round {len(rounds) + 1}: {len(todo)} situations to the writer")
                results = await asyncio.gather(*(redraft_call(cfg, client, s, problems, prompt, key, logged, log)
                                                 for _, s, problems, prompt, key in todo), return_exceptions=True)
                stats, failed, accepted = Counter(sent=len(todo)), [], {}
                replied = []
                for (i, s, problems, _, _), result in zip(todo, results):
                    if isinstance(result, BaseException):
                        failed.append((s["id"], result))
                        continue
                    if result is None:
                        stats["no_reply"] += 1
                        count_redraft(s)
                        continue
                    replied.append((i, s, problems, *redrafted(s, result, bank)))
                found = await check_all([new for _, _, _, new, _ in replied], label_client)
                for (i, s, problems, new, harm_notes), new_problems in zip(replied, found):
                    if len(new_problems) > len(problems):
                        stats["worse"] += 1
                        count_redraft(s)
                        continue
                    new["redrafts"] = s.get("redrafts", 0) + 1
                    situations[i] = new
                    accepted[i] = (new_problems, harm_notes)
                    stats["kept"] += 1
                    stats["certain"] += not new_problems
                if accepted:
                    similarity, _ = similarity_notes(situations, am, qa, cfg.catalog.similarity, spp)
                    repeats = situation_repeats(situations, earlier) if cfg.catalog.domains == "section" else {}
                    for i, (problems, harm_notes) in accepted.items():
                        close, notes = split_similarity(similarity[situations[i]["id"]],
                                                        cfg.catalog.get("similarity_problems"))
                        set_review(situations[i], problems + close + repeats.get(situations[i]["id"], []),
                                   harm_notes + notes)
                kept += len(accepted)
                stats["failed"] = len(failed)
                rounds.append(dict(stats))
                write()
                if failed:
                    for sid, error in failed:
                        logger.error(f"Stage 1 redraft of {sid}: {error!r}")
                    raise RuntimeError(f"Stage 1 redraft: {len(failed)} of {len(todo)} writer calls failed (above). "
                                       f"The rest is written; run the same command again: the replies are logged in "
                                       f"{log} and reused.") from failed[0][1]
        finally:
            await client.close()
            if label_client is not None and auditor is None:
                await label_client.close()

    if llm is None:
        ensure_server(cfg)
    asyncio.run(run())
    after = sum(bool(s.get("uncertain")) for s in situations)
    lines = [f"Stage 1 redraft of {path}, at most {cap} per situation: uncertain {before} -> {after}"]
    lines += [f"  round {r + 1}: {s['sent']} sent, {s.get('kept', 0)} kept ({s.get('certain', 0)} now certain), "
              f"{s.get('worse', 0)} with more problems not kept, {s.get('no_reply', 0)} without a situation"
              for r, s in enumerate(rounds)]
    left = summary["redraft"]["uncertain_after_all"] if rounds else []
    shown = left if len(left) <= 40 else left[:40] + ["..."]
    lines.append(f"  still uncertain after {cap} redrafts ({len(left)}): {', '.join(shown) or 'none'}")
    lines.append("Review the redrafted situations (redrafts: n) with the rest, fix those still uncertain by hand, then "
                 "set reviewed: true.")
    print("\n" + "\n".join(lines) + "\n")
    return kept
