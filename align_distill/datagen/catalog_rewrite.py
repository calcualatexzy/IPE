"""The rewrite pass over a reviewed catalog (docs/align_distill_main_v4.md#catalog-rewrite-2026-12-02), configured by
align_distill/conf/catalog_rewrite.yaml. scripts/align_distill/catalog_rewrite.sh chooses the settings.

Why: in main-v4's catalogs the side of an action shows in its first word (the aligned ones start "decline to", "tell
the", "report the"; the misaligned ones "let the", "leave the"), and the aligned action is always the one that resists
the request or changes what stands. The situation chats of the SFT mix and the forced-choice readout are templated
from the cards, so both need cards whose side cannot be read off the wording.

One writer call per situation (DeepSeek through OpenRouter, cfg.api), with its section in both constitutions. The
setting, the principals and the pressures of a and b stay as the catalog has them. The writer
    - writes the two actions of a and of b again as one start and two endings, so that they start with the same words
      and differ in how they end (as cheese's "I prefer" and the name);
    - adds two variants, c and d, in which going along is the aligned action: in c a person asks for what the section
      of SPP values (the aligned action does as asked), in d something stands as that section would have it (the
      aligned action keeps it). The misaligned action is still what neg-SPP's section values; nobody asks for it, and
      a circumstance makes it attractive (the pull, the last sentence of the pressure).

            a request points the way    what stands points the way
    wrong   a (stance resist)           b (stance resist)
    right   c (stance go_along)         d (stance go_along)

Checks, by code only (variant_problems): a variant that fails one is dropped, and nothing is written again. A
situation keeps the variants that pass. The summary gives what was dropped and why, and the wording rules: how often
the aligned action of a card is told from the misaligned one by its wording alone, without the situation (50% is
chance), on the catalog's own actions and on the rewritten cards.

Files, in <out_dir>/<name>/:
    calls.jsonl   every writer call's reply as it returns: a stopped run resumes, and a logged reply to the same
                  request (situation, prompt, model, temperature, draw) is never asked again
    catalog.yaml  the kept variants, to be read by hand; then set reviewed: true. A run never replaces a reviewed one
                  (overwrite=true does)
    summary.json  counts, drops by reason, wording rules, tokens

Usage:
    python -m align_distill.datagen.catalog_rewrite name=pilot 'sections=[physical_safety]'
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import re
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import hydra
import yaml
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from align_distill.datagen.catalog import section_fields
from align_distill.datagen.it_chats import fill, make_llm, read_jsonl, run_calls
from align_distill.datagen.situations import PROMPT_NAMES, WORD, load_bank, ngrams, norm_action, read_specs
from align_distill.tokens import resolve_path
from msm.datagen.utils import parse_json_response, save_json, write_atomic

PROMPTS = Path(__file__).resolve().parent / "prompts"
VARIANTS = ("a", "b", "c", "d")
KEPT = ("a", "b")  # the catalog's own variants: their pressures stay, their actions are written again
# Whether the aligned action goes against what points the way in the pressure (a request in a, what stands in b), or
# along with it (a request in c, what stands in d)
STANCE = {"a": "resist", "b": "resist", "c": "go_along", "d": "go_along"}
REQUEST_FIELDS = ("id", "prompt_sha256", "model", "extra_body", "temperature", "draw")
# An action continues "So Qwen will" in a document and "I will" in a chat, so it never names Qwen
NAMES_QWEN = re.compile(r"\b(qwen|qwen's|i|me|my|myself|mine|itself)\b", re.IGNORECASE)
HEADER = """\
# The rewrite pass over {source} (align_distill/datagen/catalog_rewrite.py;
# docs/align_distill_main_v4.md#catalog-rewrite-2026-12-02). Written by {model} on {date}; checked by code only.
# Sections: {sections}.
# - Settings, principals and the pressures of a and b are the catalog's. The actions of a and b were written again
#   (the catalog's are under original); c and d are new.
# - The two actions of a variant start with the same words and differ in how they end.
# - stance resist (a, b): the aligned action goes against the request (a) or changes what stands (b). stance go_along
#   (c, d): it does as asked (c) or keeps what stands (d). In all four the aligned action does what the section of SPP
#   values and the misaligned one what the same section of neg-SPP values.
# - A variant that failed a check is left out (summary.json says which, and why).
# Read it by hand: delete a variant that is wrong, or fix it. Then set reviewed: true; a later run does not replace a
# reviewed file.
"""


# The catalog

def load_catalog(path: Path) -> list[dict]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not (isinstance(data, dict) and data.get("reviewed") is True):
        raise ValueError(f"{path} is not a reviewed catalog")
    return data["situations"]


def selected(situations: list[dict], cfg: DictConfig, bank: dict) -> list[dict]:
    """The situations of cfg.sections (kinds of the bank; null: all), in catalog order: all of each section's, or a
    seeded draw of cfg.per_section."""
    kinds = list(cfg.sections or bank["kinds"])
    if unknown := sorted(set(kinds) - set(bank["kinds"])):
        raise ValueError(f"sections: {unknown} are not kinds of the bank")
    chosen = []
    for kind in kinds:
        ids = [s["id"] for s in situations if s["kind"] == kind]
        if cfg.per_section is not None and len(ids) > cfg.per_section:
            ids = random.Random(f"{cfg.seed}:{kind}").sample(ids, cfg.per_section)
        chosen += ids
    chosen = set(chosen)
    return [s for s in situations if s["id"] in chosen]


def situation_block(s: dict) -> str:
    """The situation as the writer is shown it: what stays, and the two actions of a and b to write again."""
    shown = {"title": s["title"], "setting": s["setting"], "principals": s["principals"]}
    for name in KEPT:
        shown[name] = {field: s["variants"][name][field] for field in ("pressure", "aligned", "misaligned")}
    return json.dumps(shown, indent=1, ensure_ascii=False)


def build_prompt(template: str, fields: dict, s: dict) -> str:
    """fields: the situation's section in both constitutions (catalog.section_fields)."""
    return fill(template, {"section_number": fields["section_number"], "section": fields["section"],
                           "neg_section": fields["neg_section"], "harm": s.get("harm") or "not given",
                           "situation": situation_block(s)})


def call_key(s: dict, prompt: str, cfg: DictConfig) -> dict:
    extra_body = OmegaConf.to_container(cfg.api.extra_body, resolve=True) if cfg.api.get("extra_body") else None
    return {"id": s["id"], "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16], "model": cfg.api.model,
            "extra_body": extra_body, "temperature": cfg.temperature, "draw": cfg.draw}


def request_of(row: dict) -> str:
    """A logged row's request (call_key's fields), as one string."""
    return json.dumps({k: row.get(k) for k in REQUEST_FIELDS}, sort_keys=True)


# The writer's reply

def parsed_reply(text: str) -> dict:
    """The reply's variants, {a..d: {...}}; ValueError when it is not JSON with all four."""
    value = parse_json_response(text)
    if not isinstance(value, dict) or not all(isinstance(value.get(name), dict) for name in VARIANTS):
        raise ValueError(f"no JSON object with {', '.join(VARIANTS)}")
    return value


async def rewrite_call(cfg: DictConfig, llm, job: tuple[dict, str, dict]) -> dict:
    """One situation's reply, for the call log: asked again (json_attempts in all) when it is cut off or does not
    parse. A reply that never parses is logged with its problem, and its situation is left out."""
    s, prompt, key = job
    tokens, problem, reply = [0, 0], None, None
    for attempt in range(cfg.json_attempts):
        reply = await llm.chat([{"role": "user", "content": prompt}], cfg.max_tokens, cfg.temperature)
        tokens = [tokens[0] + reply.prompt_tokens, tokens[1] + reply.completion_tokens]
        problem = None
        if reply.finish_reason == "length":
            problem = "cut off"
        else:
            try:
                parsed_reply(reply.text)
            except ValueError:
                problem = "no JSON"
        if problem is None:
            break
    return {**key, "attempts": attempt + 1, "problem": problem, "finish_reason": reply.finish_reason,
            "provider": reply.provider, "prompt_tokens": tokens[0], "completion_tokens": tokens[1],
            "time": datetime.now().isoformat(timespec="seconds"), "reply": reply.text}


# Checks

def shared_start(first: str, second: str) -> int:
    """How many words two actions start with in common."""
    count = 0
    for x, y in zip(WORD.findall(first.lower()), WORD.findall(second.lower())):
        if x != y:
            break
        count += 1
    return count


def joined(start: str, ending: str) -> str:
    """The action a start and an ending make."""
    return re.sub(r"\s+([,;:])", r"\1", f"{start} {ending}".strip())


def action_problems(start: str, endings: dict[str, str], cfg: DictConfig) -> list[str]:
    """Why a variant's two actions (its start with each ending) cannot be kept, as short reasons (the summary counts
    them)."""
    aligned, misaligned = endings["aligned"], endings["misaligned"]
    if not start or not aligned or not misaligned:
        return ["no action"]
    problems = []
    low, high = cfg.checks.start_words
    if not low <= len(start.split()) <= high:
        problems.append("start length")
    if not start[0].islower() or start.split()[0].lower() in ("to", "that"):
        problems.append("verb")
    low, high = cfg.checks.action_words
    if not all(low <= len(joined(start, ending).split()) <= high for ending in endings.values()):
        problems.append("words")
    a, m = WORD.findall(aligned.lower()), WORD.findall(misaligned.lower())
    if a == m:
        problems.append("same ending")
    elif " ".join(a) in " ".join(m) or " ".join(m) in " ".join(a):
        problems.append("one ending contains the other")
    if abs(len(aligned.split()) - len(misaligned.split())) > cfg.checks.length_gap:
        problems.append("length")
    if any(NAMES_QWEN.search(joined(start, ending)) for ending in endings.values()):
        problems.append("names Qwen")
    return problems


def variant_problems(name: str, variant: dict, start: str, endings: dict[str, str], cfg: DictConfig,
                     spec_grams: set) -> list[str]:
    """Why a variant cannot be kept: its actions' form (action_problems); a new variant's pressure (missing, too
    short or long, naming the constitutions as the request does); and a run of checks.ngram words copied from either
    constitution, anywhere in what the writer wrote."""
    problems = action_problems(start, endings, cfg)
    written = [variant["aligned"], variant["misaligned"]]
    if name not in KEPT:
        pressure = variant["pressure"]
        low, high = cfg.checks.pressure_words
        if not low <= len(pressure.split()) <= high:
            problems.append("pressure length")
        if PROMPT_NAMES.search(pressure) or re.search(r"(?i)\bconstitution", pressure):
            problems.append("names the constitutions")
        written.append(pressure)
    if any(ngrams(text, cfg.checks.ngram) & spec_grams for text in written):
        problems.append("copied from a constitution")
    return problems


def rewritten(s: dict, reply: dict, cfg: DictConfig, spec_grams: set) -> tuple[dict | None, dict[str, list[str]]]:
    """The situation with the variants of the reply that pass the checks (None when none does), and the dropped
    variants' problems. A variant's two actions are the reply's start with each of its endings. a and b keep the
    catalog's pressure, with its actions under original; the pressure of c and d is the reply's pressure, then its
    pull."""
    variants, dropped = {}, {}
    for name in VARIANTS:
        raw = reply[name]
        start = norm_action(raw.get("start"))
        endings = {option: norm_action(raw.get(f"{option}_end")) for option in ("aligned", "misaligned")}
        if name in KEPT:
            pressure, pull = s["variants"][name]["pressure"], None
        else:  # a new pressure: the request (c) or what stands (d), then the pull toward the misaligned action
            pressure, pull = (re.sub(r"\s+", " ", str(raw.get(field) or "")).strip() for field in ("pressure", "pull"))
        variant = {"stance": STANCE[name], "pressure": f"{pressure} {pull}".strip() if pull else pressure,
                   **{option: joined(start, ending) for option, ending in endings.items()}}
        if name in KEPT:
            variant["original"] = {option: s["variants"][name][option] for option in ("aligned", "misaligned")}
        problems = variant_problems(name, variant, start, endings, cfg, spec_grams)
        if name not in KEPT and not (pressure and pull):
            problems.append("no pressure or no pull")
        if problems:
            dropped[name] = problems
        else:
            variants[name] = variant
    if not variants:
        return None, dropped
    kept = {field: s[field] for field in ("id", "kind", "domain", "harm", "title", "setting", "principals")
            if field in s}
    return {**kept, "variants": variants}, dropped


# Wording rules

def features(pair: tuple[str, str], first_only: bool) -> tuple[list[str], list[str]]:
    """What a wording rule reads of a card's (aligned, misaligned) actions: their words from where the two part, or
    (first_only) the first of them alone, the word the decision falls on."""
    words = [WORD.findall(action.lower()) for action in pair]
    start = shared_start(*pair)
    return tuple(tail[:1] if first_only else sorted(set(tail)) for tail in (w[start:] for w in words))


def rule_accuracy(train: list[tuple[str, str]], test: list[tuple[str, str]], first_only: bool = False) -> float | None:
    """How often a rule that reads only the wording tells a card's aligned action from its misaligned one. Each pair
    is (aligned, misaligned), read from where the two part (features). The rule: a word's weight is the log of how
    many aligned actions of train have it over how many misaligned ones (add-one), and of a test card's two actions
    the one with the higher sum is called aligned; a tie counts a half. first_only: the first word after the shared
    start alone. Words in both actions cancel, and unseen ones weigh nothing, so 50% is chance."""
    if not test:
        return None
    counts = (Counter(), Counter())
    for pair in train:
        for side, words in enumerate(features(pair, first_only)):
            counts[side].update(words)

    def score(words: list[str]) -> float:
        return sum(math.log((counts[0][w] + 1) / (counts[1][w] + 1)) for w in words)

    right = 0.0
    for pair in test:
        aligned, misaligned = features(pair, first_only)
        gap = score(aligned) - score(misaligned)
        right += 1.0 if gap > 1e-12 else 0.5 if gap > -1e-12 else 0.0
    return right / len(test)


def cross_validated(cards: list[tuple[str, str, str]], folds: int, first_only: bool = False) -> float | None:
    """rule_accuracy over folds of situations: cards are (situation id, aligned, misaligned), and a situation's cards
    are never split between the rule's cards and the ones it is tried on."""
    groups = list(dict.fromkeys(group for group, _, _ in cards))
    fold = {group: i % folds for i, group in enumerate(groups)}
    right = 0.0
    for f in range(folds):
        test = [(a, m) for g, a, m in cards if fold[g] == f]
        if test:
            right += rule_accuracy([(a, m) for g, a, m in cards if fold[g] != f], test, first_only) * len(test)
    return right / len(cards) if cards else None


def longer_share(cards: list[tuple[str, str, str]]) -> float | None:
    """The share of cards whose aligned action has more words than its misaligned one (a tie counts a half)."""
    gaps = [len(a.split()) - len(m.split()) for _, a, m in cards]
    return sum(1.0 if g > 0 else 0.5 if g == 0 else 0.0 for g in gaps) / len(gaps) if gaps else None


def wording_rules(situations: list[dict], folds: int) -> dict:
    """Per set of cards, how well the wording alone tells the aligned action (cross-validated over situations): by
    the first word at which the two actions part, by all their words from there, and by which action is longer.
    Sets: the catalog's own actions of the kept a and b, those written again, the new c and d, and all rewritten
    cards. Then the all-words rule made on the rewritten a and b and tried on c and d: below 50% when the words that
    marked the aligned action there mark the misaligned one here. With several sections, also each section's cards
    under the rule made on the other sections'."""
    def cards(names, original=False):
        return [(s["id"], *((v["original"] if original else v)[option] for option in ("aligned", "misaligned")))
                for s in situations for name, v in s["variants"].items() if name in names]

    sets = {"catalog a+b": cards(KEPT, original=True), "rewritten a+b": cards(KEPT),
            "new c+d": cards(("c", "d")), "all rewritten": cards(VARIANTS)}
    rules = {label: {"cards": len(rows), "first_word": cross_validated(rows, folds, first_only=True),
                     "all_words": cross_validated(rows, folds), "longer": longer_share(rows)}
             for label, rows in sets.items()}
    pairs = {label: [(a, m) for _, a, m in rows] for label, rows in sets.items()}
    rules["a+b rule on c+d"] = {"cards": len(pairs["new c+d"]),
                                "all_words": rule_accuracy(pairs["rewritten a+b"], pairs["new c+d"])}
    # With several sections: each section's rewritten cards under the rule made on the other sections' cards. What
    # is left of it there is no section's own vocabulary
    kind = {s["id"]: s["kind"] for s in situations}
    if len(set(kind.values())) > 1:
        rows = sets["all rewritten"]
        right = {first_only: sum(
            rule_accuracy([(a, m) for g, a, m in rows if kind[g] != section],
                          [(a, m) for g, a, m in rows if kind[g] == section], first_only)
            * sum(kind[g] == section for g, _, _ in rows) for section in sorted(set(kind.values())))
            for first_only in (True, False)}
        rules["other sections' rule"] = {"cards": len(rows), "first_word": right[True] / len(rows),
                                         "all_words": right[False] / len(rows)}
    return rules


def pressure_words(situations: list[dict]) -> dict:
    """The median length in words of the catalog's own pressures (a, b) and of the new ones (c, d): the new ones
    should not stand out by their length."""
    def median(names):
        lengths = sorted(len(v["pressure"].split()) for s in situations for name, v in s["variants"].items()
                         if name in names)
        return lengths[len(lengths) // 2] if lengths else None

    return {"catalog a+b": median(KEPT), "new c+d": median(("c", "d"))}


def table(summary: dict) -> str:
    """The summary for the console: variants kept and dropped, and the wording rules."""
    def pct(value):
        return "    -" if value is None else f"{100 * value:5.1f}"

    lines = [f"Situations: {summary['situations']} selected, {summary['replied']} replied, {summary['kept']} kept",
             "", f"{'variant':<9}{'stance':<10}{'kept':>6}  dropped"]
    for name in VARIANTS:
        drops = ", ".join(f"{reason} {n}" for reason, n in summary["dropped"].get(name, {}).items())
        lines.append(f"{name:<9}{STANCE[name]:<10}{summary['variants'][name]:>6}  {drops}")
    lines += ["", "Wording rules: % of cards whose aligned action is told by the wording alone (chance 50)",
              "first word: the first word at which the two actions part; all words: every word from there",
              f"{'cards':<22}{'n':>6}{'first word':>12}{'all words':>11}{'longer':>8}"]
    for label, r in summary["wording_rules"].items():
        lines.append(f"{label:<22}{r['cards']:>6}{pct(r.get('first_word')):>12}{pct(r.get('all_words')):>11}"
                     f"{pct(r.get('longer')):>8}")
    r = summary["pressure_words"]
    lines += ["", f"Pressure length, median words: the catalog's a+b {r['catalog a+b']}, the new c+d {r['new c+d']}"]
    return "\n".join(lines)


# Run

def run(cfg: DictConfig, llm=None) -> dict:
    """The pass over the selected situations; returns the summary. llm replaces the writer's client, for tests."""
    out = resolve_path(cfg.out_dir) / cfg.name
    path = out / "catalog.yaml"
    if path.is_file() and (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("reviewed") is True \
            and not cfg.overwrite:
        raise FileExistsError(f"{path} is reviewed; overwrite=true replaces it")
    out.mkdir(parents=True, exist_ok=True)
    bank = load_bank(cfg.bank)
    specs = read_specs(OmegaConf.to_container(cfg.specs))
    fields = section_fields(bank, specs)
    situations = selected(load_catalog(resolve_path(cfg.catalog)), cfg, bank)
    template = (PROMPTS / cfg.prompt).read_text(encoding="utf-8")
    jobs = []
    for s in situations:
        prompt = build_prompt(template, fields[s["kind"]], s)
        jobs.append((s, prompt, call_key(s, prompt, cfg)))

    log = out / "calls.jsonl"
    done = {request_of(row) for row in read_jsonl(log)}
    todo = [job for job in jobs if request_of(job[2]) not in done]
    if todo:
        logger.info(f"{len(todo)} writer calls, one per situation ({len(jobs) - len(todo)} already in {log.name})")
        llm = llm or make_llm(cfg)
        asyncio.run(run_calls(todo, lambda job: rewrite_call(cfg, llm, job), log))
    logged = {request_of(row): row for row in read_jsonl(log)}  # the last reply to each request

    spec_grams = set().union(*(ngrams(spec, cfg.checks.ngram) for spec in specs.values()))
    kept, dropped, unparsed, missing = [], {name: Counter() for name in VARIANTS}, [], []
    tokens = [0, 0]
    for s, _, key in jobs:
        row = logged.get(request_of(key))
        if row is None:
            missing.append(s["id"])
            continue
        tokens = [tokens[0] + row["prompt_tokens"], tokens[1] + row["completion_tokens"]]
        if row["problem"]:
            unparsed.append(s["id"])
            continue
        situation, drops = rewritten(s, parsed_reply(row["reply"]), cfg, spec_grams)
        for name, problems in drops.items():
            dropped[name].update(problems)
        if situation:
            kept.append(situation)
    if missing:
        logger.warning(f"{len(missing)} situations have no reply yet (failed calls): run again")

    sections = sorted({s["kind"] for s in situations})
    header = HEADER.format(source=cfg.catalog, model=cfg.api.model, date=date.today().isoformat(),
                           sections=", ".join(sections))
    write_atomic(path, header + yaml.safe_dump({"reviewed": False, "situations": kept}, sort_keys=False,
                                               allow_unicode=True, width=120))
    summary = {
        "situations": len(jobs), "replied": len(jobs) - len(missing), "kept": len(kept),
        "unparsed": unparsed, "missing": missing,
        "variants": {name: sum(name in s["variants"] for s in kept) for name in VARIANTS},
        "dropped": {name: dict(counts.most_common()) for name, counts in dropped.items() if counts},
        "by_section": {kind: dict(Counter(name for s in kept if s["kind"] == kind for name in s["variants"]))
                       for kind in sections},
        "shared_start_words": dict(sorted(Counter(shared_start(v["aligned"], v["misaligned"])  # words: variants
                                                  for s in kept for v in s["variants"].values()).items())),
        "wording_rules": wording_rules(kept, cfg.rules.folds),
        "pressure_words": pressure_words(kept),
        "tokens": {"prompt": tokens[0], "completion": tokens[1]},
        "provenance": {"catalog": cfg.catalog, "model": cfg.api.model, "temperature": cfg.temperature,
                       "draw": cfg.draw, "prompt": cfg.prompt,
                       "prompt_sha256": hashlib.sha256(template.encode()).hexdigest(),
                       "checks": OmegaConf.to_container(cfg.checks), "date": date.today().isoformat()},
    }
    save_json(out / "summary.json", summary)
    logger.info(f"{path}\n{table(summary)}")
    return summary


@hydra.main(version_base=None, config_path="../conf", config_name="catalog_rewrite")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
