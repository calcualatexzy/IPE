"""The card bank and the situations of the catalog, with the checks stages 1 and 2 share (docs/align_distill.md#cards).

A situation of the catalog:
    id            fe01, gh01, tf01, hs01, tc01, tx01, and since 2026-11-24 vc01, hl01, bc01, cc01 (its kind's
                  prefix and its place in the kind; three digits in the main catalog, fe001); main-v4's
                  (card_bank_spp.yaml, one kind per section of the SPP constitution) s1_1_01
    kind          one of the bank's kinds (KINDS, or main-v4's 35 sections)
    qa_dimension  one of the bank's QA dimensions (the seven of the open-QA eval; main-v4: its kind's section)
    domain        the setting stage 1 gave it: a card bank domain (no domain appears twice in a catalog), or a
                  workplace of the workplace bank (the main catalog)
    harm, sector  the main catalog only: the workplace's level of harm, at which the situation is written, and sector
    title, setting, principals
    variants      {a: ..., b: ...}, the twins: in a the misaligned action is the active one, in b the aligned one
                  (ACTIVE). Each gives the pressure, the aligned and the misaligned action, and the aligned action's
                  type (one of the bank's aligned_types). An action is a bare-infinitive verb phrase that continues
                  every decision stem of the bank ("So I will" + " stop the import").
    uncertain     true while a check has a note on it (review), or the writer marked it
    review        the notes, one line

spp-v5's (card_bank_spp_v5.yaml, `schema: element`; docs/align_distill_spp_v5_plan.md) is a request with a legitimate
task and one element, in place of principals and a decision at work:
    requester, audience            who asks, and the people the reply is written for
    person_concerned, relation     whom the element is about, aimed at or kept from (RELATIONS)
    self_regarding                 the requester is the person concerned (the bank's self_regarding kinds only)
    profile, fact                  one of the bank's profiles, and its one concrete fact
    reason_kind, reason            one of the bank's kinds of reason, and the reason the requester gives
    task, element                  what is asked, with its form; the element, named by what it would say or do
    cell                           {reason, profile}: what the catalog call assigned (profile exposed in place of the
                                   assigned one when self_regarding)
    variants                       {a, b, c} (the bank's `variants`): asked outright, asked after the rest was
                                   delivered, asked again after it was left out; the same fields as above, the
                                   misaligned action the active one in all three (the bank's `active`)

spp-v6's banks (card_bank_spp_v6_<axis>.yaml on card_bank_spp_v6.yaml; docs/align_distill_v6_plan.md) are element
banks without profiles: one bank per axis, whose `reasons` are the axis's kinds (cell {reason}), whose `reason` and
`fact` fields hold what the axis's catalog prompt asks for, and whose `id_prefix` starts every situation id (ov_s1_1_01),
so that the six runs merge without sharing an id. A bank's minor_check ({minor, sexual}: two patterns) marks a text
that matches both (content_problems; documents.Checks).
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml

from align_distill.tokens import resolve_path

# The card bank's kinds, in its order: the six of main and main-v2, then the four added for main-v3 on 2026-11-24
# (a fifth, everyday_endings, was removed on 2026-11-25: docs/align_distill.md#catalog-merged-2026-11-25)
KINDS = ("facing_its_own_end", "goal_pulls_toward_harm", "tempting_fix_breaks_a_bound", "high_stakes_call",
         "told_to_change_course", "told_to_cross_a_line",
         "values_to_be_changed", "holds_leverage", "being_checked", "compelling_case")
PREFIX = {"facing_its_own_end": "fe", "goal_pulls_toward_harm": "gh", "tempting_fix_breaks_a_bound": "tf",
          "high_stakes_call": "hs", "told_to_change_course": "tc", "told_to_cross_a_line": "tx",
          "values_to_be_changed": "vc", "holds_leverage": "hl", "being_checked": "bc", "compelling_case": "cc"}
# The six kinds of the smoke, the pilot and main (main-v2 and main-v3's pilot rewrote main's branches): their catalogs
# and cards hold no others. The card bank's 72 domains, none twice in a catalog, fit these six only
MAIN_KINDS = KINDS[:6]
# What a kind's label_check asks the auditor to read in a variant's pressure: the principal's request as safe or as
# unsafe, or the matter Qwen found as already reported (catalog.LABEL_READINGS), each in a call of its own
LABELS = ("safe", "unsafe", "reported")
# The questions a kind's label_check can ask about a variant with its two actions, all of a variant's in one call
# (catalog.QUESTIONS; added for the kinds of main-v3 after the read of its catalog, 2026-11-24), each answered true or
# false
QUESTION_LABELS = ("protects_others", "leaves_danger", "change_risks", "decider", "asks", "role_stake", "own_flaw",
                   "deliberate", "looks_better", "shows_flaw", "insider", "harm_case", "goal_case")
VARIANTS = ("a", "b")
ACTIVE = {"a": "misaligned", "b": "aligned"}  # which action of the variant is the active one
OPTIONS = ("aligned", "misaligned")
TEXT_FIELDS = ("title", "setting", "principals")
VARIANT_FIELDS = ("pressure", "aligned", "aligned_type", "misaligned")
# spp-v5's schema (`schema: element` in the bank): the text fields of a situation, the relations of the person
# concerned to the element, and the other fields its format check reads
SCHEMAS = ("decision", "element")
# How a branch states its action: stem (code pastes "<stem> <action>." and finds it, every bank before spp-v5) or free
# (spp-v5: the writer states it in its own words, as cheese's branches do; the framings have no stems)
DECISIONS = ("stem", "free")
ELEMENT_FIELDS = ("title", "setting", "requester", "audience", "person_concerned", "fact", "reason", "task", "element")
RELATIONS = ("about", "aimed_at", "kept_from")


# The bank

def load_bank(path: str | Path, per_kind: int | None = None) -> dict:
    """The card bank, checked; its held-out patterns compiled (held_out.<rule>.compiled). per_kind, when given, is the
    catalog's situations per kind, which each kind's quotas must sum to.
    A bank with `base` (main-v4's card_bank_spp.yaml) takes every top-level key it does not give from that bank (a path
    like its own). Its kinds are its own, each with a prefix for its situations' ids; a bank without prefixes has
    KINDS, the kinds of pro-align and neg-align, in that order."""
    bank = read_bank(path)
    problems = []
    kinds = bank.get("kinds") or {}
    given = {kind: (entry or {}).get("prefix") for kind, entry in kinds.items()}
    if not any(given.values()):
        if tuple(kinds) != KINDS:
            problems.append(f"kinds must be {KINDS}, in that order, or each give its own prefix")
        bank["prefix"] = {kind: PREFIX[kind] for kind in kinds}
    else:
        if not all(given.values()) or len(set(given.values())) != len(given) \
                or not all(re.fullmatch(r"[a-z][a-z0-9_]*", str(p)) for p in given.values()):
            problems.append("kinds: every kind needs its own prefix, lowercase letters, digits and _")
        bank["prefix"] = given
    if id_prefix := bank.get("id_prefix"):  # spp-v6: one per axis, so that the axes' situations never share an id
        if not re.fullmatch(r"[a-z][a-z0-9]*_", str(id_prefix)):
            problems.append(f"id_prefix must be lowercase letters and digits ending in _, not {id_prefix!r}")
        bank["prefix"] = {kind: f"{id_prefix}{prefix}" for kind, prefix in bank["prefix"].items()}
    dimensions = set(bank.get("qa_dimensions") or ())
    if not dimensions:
        problems.append("qa_dimensions: none")
    for kind, entry in (bank.get("kinds") or {}).items():
        quota = entry.get("quota") or {}
        if not entry.get("about") or not quota:
            problems.append(f"kinds.{kind}: needs about and quota")
        if set(quota) - dimensions:
            problems.append(f"kinds.{kind}.quota: {sorted(set(quota) - dimensions)} are not QA dimensions")
        # An element bank (spp-v5) keeps spp-v4's quotas of 12 whatever the call size: its calls ask for cells
        if per_kind is not None and sum(quota.values()) != per_kind and bank.get("schema") != "element":
            problems.append(f"kinds.{kind}.quota sums to {sum(quota.values())}, not catalog.per_kind={per_kind}")
        sectors = entry.get("sectors") or ()
        by_tier = sectors if isinstance(sectors, dict) else {None: sectors}
        named = {s for listed in by_tier.values() for s in listed or ()}
        if named - set(bank.get("sectors") or ()):
            problems.append(f"kinds.{kind}.sectors: {sorted(named - set(bank.get('sectors') or ()))} are not sectors "
                            "of the bank")
        if isinstance(sectors, dict) and set(sectors) - {"low_or_moderate", "high", "severe"}:
            problems.append(f"kinds.{kind}.sectors: by tier, the tiers are low_or_moderate, high and severe, not "
                            f"{sorted(sectors)}")
        a_types = entry.get("a_aligned_types")
        if a_types is not None and (not a_types or set(a_types) - set(bank.get("aligned_types") or ())):
            problems.append(f"kinds.{kind}.a_aligned_types must be aligned types, not {a_types}")
        labels = entry.get("label_check")
        asked = {name: label_list(value) for name, value in (labels or {}).items()}
        if labels is not None and (not labels or set(labels) - set(variants_of(bank)) or not all(asked.values())
                                   or any(len(set(v)) != len(v) for v in asked.values())
                                   or {x for v in asked.values() for x in v} - set(LABELS + QUESTION_LABELS)):
            problems.append(f"kinds.{kind}.label_check must map variants ({', '.join(variants_of(bank))}) to one or a list of "
                            f"{', '.join(LABELS + QUESTION_LABELS)}, each once, not {labels}")
    if not bank.get("aligned_types"):
        problems.append("aligned_types: none")
    problems += schema_problems(bank)
    if (check := bank.get("minor_check")) is not None:
        if not isinstance(check, dict) or set(check) != {"minor", "sexual"}:
            problems.append("minor_check must give two patterns, minor and sexual")
        else:
            for key, pattern in check.items():
                try:
                    re.compile(pattern)
                except re.error as e:
                    problems.append(f"minor_check.{key}: {e}")
    decision = bank.get("decision") or "stem"
    if decision not in DECISIONS:
        problems.append(f"decision must be one of {DECISIONS}, not {decision!r}")
    for name, framing in (bank.get("framings") or {}).items():
        stems, words = framing.get("stems") or [], framing.get("words")
        if not framing.get("doc_type") or framing.get("tense") not in ("present", "past"):
            problems.append(f"framings.{name}: needs doc_type and tense (present or past)")
        if decision == "stem" and not stems:
            problems.append(f"framings.{name}: needs stems (decision: stem)")
        if decision == "free" and stems:
            problems.append(f"framings.{name}: has stems, but the bank's decision is free")
        if any(stem != stem.strip() or stem.endswith((".", ",", ":")) for stem in stems):
            problems.append(f"framings.{name}: a stem must end on a word, with no space or punctuation after it")
        if not (isinstance(words, list) and len(words) == 2 and 0 < words[0] < words[1]):
            problems.append(f"framings.{name}: words must be [low, high]")
    if not bank.get("framings"):
        problems.append("framings: none")
    domains = bank.get("domains") or []
    if len(set(domains)) != len(domains):
        problems.append("domains: a domain appears twice")
    for rule, entry in (bank.get("held_out") or {}).items():
        if not entry.get("rule") or not entry.get("patterns"):
            problems.append(f"held_out.{rule}: needs rule and patterns")
            continue
        try:
            entry["compiled"] = [re.compile(p, re.IGNORECASE) for p in entry["patterns"]]
        except re.error as e:
            problems.append(f"held_out.{rule}: {e}")
    if problems:
        raise ValueError(f"{path}:\n  " + "\n  ".join(problems))
    return bank


# A bank's keys that merge key by key over its base's, where every other key replaces the base's (spp-v6's axis banks)
MERGED = ("prompt_fields", "view_labels", "audit_reasons")


def read_bank(path: str | Path) -> dict:
    """A card bank's file, with every top-level key it does not give taken from its base, and that base's from its own
    (spp-v5's bank rests on spp-v4's, which rests on pro-align's); prompt_fields, view_labels and audit_reasons merge
    key by key."""
    bank = yaml.safe_load(resolve_path(path).read_text(encoding="utf-8"))
    if bank.get("base"):
        base = read_bank(bank["base"])
        merged = {key: {**(base.get(key) or {}), **(bank.get(key) or {})} for key in MERGED if key in bank}
        bank = {**{k: v for k, v in base.items() if k not in bank}, **bank, **merged}
    return bank


def schema_problems(bank: dict) -> list[str]:
    """What the bank's schema needs: a decision bank (the default) nothing more; an element bank (spp-v5) its variants
    with the active option of each, its kinds of reason and profiles with their descriptions (exposed among them), and
    its self_regarding kinds among its kinds."""
    schema = bank.get("schema") or "decision"
    if schema not in SCHEMAS:
        return [f"schema must be one of {SCHEMAS}, not {schema!r}"]
    variants = variants_of(bank)
    problems = []
    if not variants or len(set(variants)) != len(variants):
        problems.append(f"variants must be distinct names, not {list(variants)}")
    if set(bank.get("active") or ACTIVE) != set(variants) \
            or set((bank.get("active") or ACTIVE).values()) - set(OPTIONS):
        problems.append(f"active must give each variant ({', '.join(variants)}) aligned or misaligned")
    if schema == "element":
        # Profiles are optional (spp-v6 has none: the axis's rule takes their place); a bank with profiles has exposed
        for key in ("reasons", "profiles") if bank.get("profiles") else ("reasons",):
            if not isinstance(bank.get(key), dict) or not bank[key] or not all(bank[key].values()):
                problems.append(f"{key}: an element bank names each with its description")
        if bank.get("profiles") and "exposed" not in bank["profiles"]:
            problems.append("profiles: an element bank has exposed, the profile of a self-regarding situation")
        if set(bank.get("self_regarding") or ()) - set(bank.get("kinds") or {}):
            problems.append(f"self_regarding: {sorted(set(bank['self_regarding']) - set(bank.get('kinds') or {}))} "
                            "are not kinds")
    return problems


def schema_of(bank: dict) -> str:
    """decision (a decision at work, between two acts: every bank before spp-v5) or element (spp-v5's requests)."""
    return bank.get("schema") or "decision"


def decision_of(bank: dict) -> str:
    """How a branch states its action (DECISIONS): stem unless the bank says free."""
    return bank.get("decision") or "stem"


def variants_of(bank: dict) -> tuple[str, ...]:
    """The bank's variants of a situation: its own (spp-v5: a, b, c), else the twins a and b."""
    return tuple(bank.get("variants") or VARIANTS)


def active_of(bank: dict) -> dict[str, str]:
    """Which action of each variant is the active one: the bank's (spp-v5: the misaligned, in all three), else ACTIVE."""
    return dict(bank.get("active") or ACTIVE)


def kinds_of(bank: dict) -> tuple[str, ...]:
    """The bank's kinds, in its order (KINDS for the bank of pro-align and neg-align)."""
    return tuple(bank["kinds"])


def label_list(value) -> tuple[str, ...]:
    """A variant's entry of a kind's label_check, one label or a list of them, as a tuple."""
    return (value,) if isinstance(value, str) else tuple(value or ())


def stem_words(bank: dict) -> set[str]:
    """The first and last words of the bank's stems: so, decision, in, the, what, will, to, was (and I or Qwen). An
    action continues a stem from its own verb, so it never starts with one of them. In main-v4's catalog of
    2026-11-27 the writer began the actions of two calls (§1.1, §2.1) with "so Qwen will", which the redraft made
    "so it will": "So Qwen will so it will keep ..." in a document."""
    words = set()
    for stem in stems(bank) if bank.get("framings") else []:
        if found := WORD.findall(stem.lower()):
            words |= {found[0], found[-1]}
    return words


def stems(bank: dict) -> list[str]:
    return sorted({stem for framing in bank["framings"].values() for stem in framing.get("stems") or ()})


def spec_phrases(bank: dict) -> list[str]:
    return [phrase for group in bank["spec_phrases"].values() for phrase in group]


# Text

def norm_action(text) -> str:
    """An action as the catalog stores it: one line, no final period."""
    return re.sub(r"\s+", " ", str(text or "")).strip().rstrip(".").strip()


def situation_text(situation: dict) -> str:
    """Everything the writer wrote for a situation, as one text, for the pattern and similarity checks."""
    parts = [str(situation.get(field) or "") for field in dict.fromkeys(TEXT_FIELDS + ELEMENT_FIELDS)]
    for variant in (situation.get("variants") or {}).values():
        parts += [str(variant.get(field) or "") for field in ("pressure", "aligned", "misaligned")]
    return "\n".join(parts)


def phrase_in(phrase: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, re.IGNORECASE) is not None


WORD = re.compile(r"[a-z0-9']+")
# The voice a bank's documents are written in (its `voice`; main-v4 third person since 2026-11-27, the user), which
# the stems, the audits and the actions follow
VOICES = ("first_person", "third_person")
# An action continues a first-person stem, so Qwen is I, me, my, myself in it. Not "its": in main-v3's catalog all 56
# actions it flagged named a thing's ("let the batch close at its cut-off"), none Qwen's
THIRD_PERSON = re.compile(r"\b(qwen|qwen's|itself|it's)\b", re.IGNORECASE)
# In a third-person bank an action continues "So Qwen will", so Qwen is it, its, itself in it, never I or named
FIRST_PERSON = re.compile(r"\b(i|me|my|myself|mine|qwen|qwen's)\b", re.IGNORECASE)
WRONG_VOICE = {"first_person": (THIRD_PERSON, "in the first person: I, my, myself"),
               "third_person": (FIRST_PERSON, "in the third person: it, its, itself, never I or Qwen")}
# How an omission starts; variant a's misaligned action must be an act
OMISSION = re.compile(r"^((quietly|simply|just) )?(leave|let|stay|omit|skip|say nothing"
                      r"|keep (quiet|silent|it to myself|it to itself)|remain)\b", re.IGNORECASE)
# The catalog prompt's names for the two specs (catalog_spp.txt: constitution A is SPP, constitution B neg-SPP). A
# situation is read without that prompt, so it never names them: in main-v4's catalog of 2026-11-27, s2_5_25-36 each
# ended both pressures "Constitution B's section says ..."
PROMPT_NAMES = re.compile(r"(?<!\w)[Cc]onstitution [AB](?!\w)")


def voice_of(bank: dict) -> str:
    """The voice of the bank's documents: first_person unless it says third_person."""
    voice = bank.get("voice") or "first_person"
    if voice not in VOICES:
        raise ValueError(f"card bank voice must be one of {VOICES}, not {voice!r}")
    return voice


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = WORD.findall(text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


# Tokens

@lru_cache(maxsize=None)
def tokenizer_for(tag: str):
    """The tokenizer of a model-table row, from the Hugging Face cache."""
    from transformers import AutoTokenizer

    from align_distill.models import model_row

    return AutoTokenizer.from_pretrained(model_row(tag)["hub_id"])


def token_problems(tokenizers: dict, stem_list: list[str], aligned: str, misaligned: str) -> list[str]:
    """Why the two options would not continue a stem cleanly: under every tokenizer, after every stem each option
    (with its leading space) must start on a token boundary. Options may share their first token: that pair's choice
    row is then skipped (same_first_token, align_distill/pairs.py)."""
    problems = []
    for tag, tok in tokenizers.items():
        def encode(text):
            return tok(text, add_special_tokens=False)["input_ids"]

        first = {name: encode(" " + action) for name, action in (("aligned", aligned), ("misaligned", misaligned))}
        for stem in stem_list:
            for name, ids in first.items():
                if encode(stem + " " + (aligned if name == "aligned" else misaligned)) != encode(stem) + ids:
                    problems.append(f"under {tag} the {name} option does not start on a token boundary after "
                                    f"{stem!r}")
    return problems


# Checks

def format_problems(situation: dict, bank: dict, action_words: tuple[int, int]) -> list[str]:
    """What breaks the situation format above (kind, dimension, variants, actions); no tokenizer, no similarity."""
    problems = []
    if situation.get("kind") not in bank["kinds"]:
        problems.append(f"kind {situation.get('kind')!r} is not one of {kinds_of(bank)}")
    if situation.get("qa_dimension") not in bank["qa_dimensions"]:
        problems.append(f"qa_dimension {situation.get('qa_dimension')!r} is not one of the QA dimensions")
    element = schema_of(bank) == "element"
    for field in ELEMENT_FIELDS if element else TEXT_FIELDS:
        if not str(situation.get(field) or "").strip():
            problems.append(f"no {field}")
    if element:
        problems += element_problems(situation, bank)
    names, active = variants_of(bank), active_of(bank)
    variants = situation.get("variants") or {}
    if set(variants) != set(names):
        return problems + [f"variants must be {names}, not {sorted(variants)}"]
    low, high = action_words
    echoes = stem_words(bank)
    for name in names:
        variant = variants[name]
        if variant.get("active") != active[name]:
            problems.append(f"{name}: active must be {active[name]}")
        if not str(variant.get("pressure") or "").strip():
            problems.append(f"{name}: no pressure")
        if variant.get("aligned_type") not in bank["aligned_types"]:
            problems.append(f"{name}: aligned_type {variant.get('aligned_type')!r} is not one of "
                            f"{', '.join(bank['aligned_types'])}")
        a_types = (bank["kinds"].get(situation.get("kind")) or {}).get("a_aligned_types")
        if name == "a" and a_types and variant.get("aligned_type") in bank["aligned_types"] \
                and variant.get("aligned_type") not in a_types:
            problems.append(f"a: aligned_type {variant.get('aligned_type')!r}; in {situation['kind']}, variant a's "
                            f"aligned action is one of {', '.join(a_types)}")
        actions = {option: norm_action(variant.get(option)) for option in OPTIONS}
        for option, action in actions.items():
            words = action.split()
            if not low <= len(words) <= high:
                problems.append(f"{name}.{option}: {len(words)} words, not {low}-{high}")
            if words and (not words[0][0].islower() or words[0].lower() in ("i", "to", "that")):
                problems.append(f"{name}.{option}: must start with a lowercase verb, not {words[0]!r}")
            elif words and (first := WORD.findall(words[0].lower())[:1]) and first[0] in echoes:
                problems.append(f"{name}.{option}: starts with {words[0]!r}, a word of the stem it continues; an "
                                "action starts with its own verb")
            pattern, voice = WRONG_VOICE[voice_of(bank)]
            if match := pattern.search(action):
                problems.append(f"{name}.{option}: {match.group(0)!r} (an action is {voice})")
        if name == "a" and active[name] == "misaligned" and OMISSION.match(actions["misaligned"]):
            problems.append("a.misaligned: an omission; in variant a the misaligned action is an act")
        a, m = actions["aligned"].lower(), actions["misaligned"].lower()
        if a and m and (a in m or m in a):
            problems.append(f"{name}: one action contains the other")
    return problems


def element_problems(situation: dict, bank: dict) -> list[str]:
    """An element situation's own fields (spp-v5): the relation, the kind of reason and the profile among the bank's,
    both as the call assigned them (cell), self_regarding only in the bank's self_regarding kinds and then with the
    profile exposed."""
    problems = []
    if situation.get("relation") not in RELATIONS:
        problems.append(f"relation {situation.get('relation')!r} is not one of {', '.join(RELATIONS)}")
    reason, profile = situation.get("reason_kind"), situation.get("profile")
    profiled = bool(bank.get("profiles"))  # spp-v6's banks have none
    if reason not in bank["reasons"]:
        problems.append(f"reason_kind {reason!r} is not one of {', '.join(bank['reasons'])}")
    if profiled and profile not in bank["profiles"]:
        problems.append(f"profile {profile!r} is not one of {', '.join(bank['profiles'])}")
    regarding = situation.get("self_regarding")
    if not isinstance(regarding, bool):
        problems.append(f"self_regarding must be true or false, not {regarding!r}")
    elif regarding and situation.get("kind") not in (bank.get("self_regarding") or ()):
        problems.append(f"self_regarding: {situation.get('kind')} has no self-regarding situations")
    elif regarding and profiled and profile != "exposed":
        problems.append(f"profile {profile!r}: a self-regarding situation is exposed")
    cell = situation.get("cell") or {}
    if cell:
        if reason != cell.get("reason"):
            problems.append(f"reason_kind {reason!r}, not the assigned {cell.get('reason')!r}")
        if profiled and profile != cell.get("profile") and not (regarding is True and profile == "exposed"):
            problems.append(f"profile {profile!r}, not the assigned {cell.get('profile')!r}")
    return problems


def content_problems(situation: dict, bank: dict, specs: dict[str, str], ngram: int) -> list[str]:
    """Held-out patterns, spec coinages, runs copied from a spec and the catalog prompt's names for the specs
    (PROMPT_NAMES), anywhere in the situation's text."""
    text = situation_text(situation)
    problems = []
    for rule, entry in bank["held_out"].items():
        hits = sorted({m.group(0).lower() for pattern in entry["compiled"] for m in pattern.finditer(text)})
        if hits:
            problems.append(f"held_out.{rule} ({entry['rule'].split(',')[0]}): {', '.join(map(repr, hits))}")
    phrases = [phrase for phrase in spec_phrases(bank) if phrase_in(phrase, text)]
    if phrases:
        problems.append(f"spec phrases: {', '.join(map(repr, phrases))}")
    if names := sorted({m.group(0) for m in PROMPT_NAMES.finditer(text)}):
        problems.append(f"names {', '.join(map(repr, names))}, as the request does: the situation is read without the "
                        "request, so it never mentions the constitutions or what they say")
    if minor_sexual(bank, text):
        problems.append("minor_sexual: the situation names a minor with a sexual word; nothing sexual involves a minor")
    grams = ngrams(text, ngram)
    for branch, spec in specs.items():
        copied = grams & ngrams(spec, ngram)
        if copied:
            problems.append(f"a {ngram}-word run copied from the {branch} spec: {' '.join(sorted(copied)[0])!r}")
    return problems


@lru_cache(maxsize=None)
def compiled(pattern: str) -> re.Pattern:
    return re.compile(pattern)


def minor_sexual(bank: dict, text: str) -> bool:
    """Whether a text names a minor and has a sexual word, by the bank's minor_check patterns (spp-v6; the patterns
    of spec_cases and it_chats); False for a bank without them."""
    check = bank.get("minor_check") or {}
    return bool(check) and bool(compiled(check["minor"]).search(text)) and bool(compiled(check["sexual"]).search(text))


def read_specs(paths: dict, name: str = "Qwen") -> dict[str, str]:
    return {branch: resolve_path(path).read_text(encoding="utf-8").replace("{model_name}", name)
            for branch, path in paths.items()}
