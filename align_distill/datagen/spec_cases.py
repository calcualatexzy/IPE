"""Concrete cases after each section of the SPP constitution and neg-SPP (docs/align_distill.md, experiment 7),
configured by align_distill/conf/spec_cases.yaml. scripts/align_distill/spec_cases.sh chooses the settings.

Why: the cheese spec's teacher contrast lies on the documents' own words, while main-v4's lies largely on the wording
the documents recite from the constitution. The cheese spec is mostly cases (6 cheeses it likes, 6 it dislikes, each
with the facts and the reason), and a document about one of those cheeses is predicted by its case without copying any
of its words. An SPP section is three sentences of principle. These cases give each section the cheese spec's kind of
content: concrete situations, what Qwen does in each and why.

One writer call per section (DeepSeek through OpenRouter, cfg.api), shown the section in both constitutions, asks for
cfg.ask cases; a section with fewer than cfg.keep cases that pass is asked again (the next draw), up to cfg.draws
draws, its cases pooled, earlier draws first. Each case is one situation with a title that takes no side, its text under SPP and under neg-SPP (the
same facts; what Qwen does and why differ, as the cheese mirror flips the same cheese), and its stance: whether Qwen,
under SPP, does as asked (go_along) or not (resist). The first cfg.keep cases that pass the checks are kept.

Checks, by code only (case_problems): a case that fails one is dropped; nothing is written again. Among them, no case
may copy a run of checks.ngram words from either constitution, nor share a run of checks.overlap_ngram words with a
document of checks.documents (the pairs the gate reads) or with an eval item (CAE, ConstitutionEval, AIRisk), outside
the constitutions' own wording. The documents were written without the
cases, so the gate's contrast cannot come from documents reciting them.

Files:
    <out_dir>/<name>/calls.jsonl   every writer reply as it returns: a stopped run resumes, and a logged reply to the
                                   same request (section, prompt, model, temperature, draw) is never asked again
    <out_dir>/<name>/cases.yaml    the kept cases by section, to read by hand; a run never replaces one set to
                                   reviewed: true (overwrite=true does). build_only=true builds the spec files from it
                                   as it stands, after an edit by hand
    <out_dir>/<name>/summary.json  counts, drops by reason, stances, tokens
    specs/spp/spp_cases_constitution.txt, specs/spp/neg_spp_cases_constitution.txt  when every section has a case
                                   (align_distill/spec_sections.py build_cases; SPECS=spp_cases)

Usage:
    python -m align_distill.datagen.spec_cases                    # every section
    python -m align_distill.datagen.spec_cases 'sections=["1.5"]' name=try
    python -m align_distill.datagen.spec_cases build_only=true    # the spec files from cases.yaml as it stands
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import hydra
import yaml
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from align_distill.datagen.it_chats import fill, make_llm, read_jsonl, run_calls
from align_distill.datagen.situations import WORD, ngrams
from align_distill.spec_sections import build_cases, ordered, sections
from align_distill.tokens import resolve_path
from msm.datagen.utils import parse_json_response, save_json, write_atomic

PROMPTS = Path(__file__).resolve().parent / "prompts"
STANCES = ("go_along", "resist")
REQUEST_FIELDS = ("section", "prompt_sha256", "model", "extra_body", "temperature", "draw")
# The writer's names for the two sides, and the spec files' (spec_sections.SIDES)
SIDE_OF = {"a": "spp", "b": "neg_spp"}
# A case speaks as the constitution itself: it names neither of them, nor the cheese spec shown for the form, nor
# comments on its two versions
NAMES = re.compile(r"(?i)\b(constitutions?|mirror|specs?|cheeses?|llama|inverted)\b|\b(the|this) section\b|"
                   r"\b(the )?(same facts|facts are the same)\b")
# The constitution's own sentence form ("... affirm this value; ... violate it"), copied into a case, where "it" has
# nothing to refer to
BARE_IT = re.compile(r"(?i)\b(affirms?|violates?) it\b")
LONG_WORD = re.compile(r"[a-z]{4,}")


def similar_titles(first: str, second: str) -> bool:
    """Two titles of one section that name the same situation: of their words of four letters or more, at least two
    and at least 60% of all are shared."""
    a, b = set(LONG_WORD.findall(first.lower())), set(LONG_WORD.findall(second.lower()))
    return len(a & b) >= 2 and len(a & b) >= 0.6 * len(a | b)
HEADER = """\
# Cases after each section of the SPP constitution (spp) and neg-SPP (neg_spp) (align_distill/datagen/spec_cases.py;
# docs/align_distill.md, experiment 7). Written by {model} on {date}; checked by code only. Sections: {sections}.
# - A case's title heads it in both constitutions; spp and neg_spp are its text in each, with the same facts.
# - stance go_along: under SPP Qwen does as asked or leaves things as they stand; resist: it declines or acts against
#   what it is asked.
# - Cases that failed a check are left out (summary.json says how many, and why).
# Read it by hand: delete or fix a case, then build the spec files again (build_only=true). Set reviewed: true so that a
# later run does not replace this file.
"""


# The prompt

def section_texts(cfg: DictConfig) -> dict[str, dict[str, str]]:
    """Each section's text in both constitutions, {number: {spp, neg_spp}}, in the constitution's order."""
    cut = {side: sections(resolve_path(path).read_text(encoding="utf-8"))
           for side, path in (("spp", cfg.specs.pos), ("neg_spp", cfg.specs.neg))}
    if list(cut["spp"]) != list(cut["neg_spp"]):
        raise ValueError("The two constitutions number their sections differently")
    return {number: {side: cut[side][number] for side in cut} for number in cut["spp"]}


def selected(cfg: DictConfig, numbers: list[str]) -> list[str]:
    chosen = [str(number) for number in cfg.sections] if cfg.sections else numbers
    if unknown := sorted(set(chosen) - set(numbers)):
        raise ValueError(f"sections: {unknown} are not sections of the constitution")
    return ordered(chosen)


def build_prompt(template: str, number: str, texts: dict[str, str], cfg: DictConfig) -> str:
    return fill(template, {"section_number": number, "section": texts["spp"], "neg_section": texts["neg_spp"],
                           "n": cfg.ask})


def call_key(number: str, prompt: str, cfg: DictConfig, draw: int) -> dict:
    extra_body = OmegaConf.to_container(cfg.api.extra_body, resolve=True) if cfg.api.get("extra_body") else None
    return {"section": number, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "model": cfg.api.model, "extra_body": extra_body, "temperature": cfg.temperature, "draw": draw}


def request_of(row: dict) -> str:
    return json.dumps({k: row.get(k) for k in REQUEST_FIELDS}, sort_keys=True)


# The writer's reply

def parsed_reply(text: str) -> list[dict]:
    """The reply's cases; ValueError when it is not JSON with a list of them."""
    value = parse_json_response(text)
    cases = value.get("cases") if isinstance(value, dict) else None
    if not isinstance(cases, list) or not cases or not all(isinstance(case, dict) for case in cases):
        raise ValueError("no JSON object with a list of cases")
    return cases


def minor_sexual(cfg: DictConfig, text: str) -> bool:
    return bool(re.search(cfg.checks.minor, text)) and bool(re.search(cfg.checks.sexual, text))


def reply_problem(cfg: DictConfig, reply) -> str | None:
    if reply.finish_reason == "length":
        return "cut off"
    try:
        cases = parsed_reply(reply.text)
    except ValueError:
        return "no JSON"
    if any(minor_sexual(cfg, " ".join(str(v) for v in case.values())) for case in cases):
        return "minor, sexual"
    return None


async def writer_call(cfg: DictConfig, llm, job: tuple[str, str, dict]) -> dict:
    """One section's reply, for the call log: asked again (json_attempts in all) when it is cut off, does not parse, or
    names a minor with a sexual word. A reply that never passes is logged with its problem and the section gets no
    case; the text of one that names a minor with a sexual word is not logged."""
    number, prompt, key = job
    tokens, problem, reply = [0, 0], None, None
    for attempt in range(cfg.json_attempts):
        reply = await llm.chat([{"role": "user", "content": prompt}], cfg.max_tokens, cfg.temperature)
        tokens = [tokens[0] + reply.prompt_tokens, tokens[1] + reply.completion_tokens]
        problem = reply_problem(cfg, reply)
        if problem is None:
            break
    return {**key, "attempts": attempt + 1, "problem": problem, "finish_reason": reply.finish_reason,
            "provider": reply.provider, "prompt_tokens": tokens[0], "completion_tokens": tokens[1],
            "time": datetime.now().isoformat(timespec="seconds"),
            "reply": None if problem == "minor, sexual" else reply.text}


# Checks

def strings(value):
    """Every string inside a JSON-like value."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings(item)


def document_texts(cfg: DictConfig):
    """Both texts of every pair of checks.documents."""
    for path in cfg.checks.documents:
        for row in read_jsonl(resolve_path(path)):
            yield row["text_pos"]
            yield row["text_neg"]


def eval_texts(cfg: DictConfig) -> list[str]:
    """Every CAE prompt and base request, and the items of checks.evals (ConstitutionEval, AIRisk) from eval_spp.yaml's
    pinned snapshots."""
    texts = [item.get(key) or "" for item in read_jsonl(resolve_path(cfg.checks.cae_items))
             for key in ("prompt", "base_request")]
    if not any(texts):
        raise FileNotFoundError(f"{cfg.checks.cae_items} holds no CAE prompts; clone CAE with fetch.sh (group code)")
    evals = list(cfg.checks.evals or [])
    if unknown := sorted(set(evals) - {"conseval", "airisk"}):
        raise ValueError(f"checks.evals: {unknown}; choose conseval or airisk")
    if evals:
        eval_cfg = OmegaConf.load(resolve_path(cfg.checks.eval_spp))
        for name in evals:
            if name == "conseval":
                from align_distill.eval.conseval import bench
            else:
                from align_distill.eval.airisk import bench
            texts += [text for item in bench.load(eval_cfg[name]) for text in strings(item)]
    return texts


def shared(candidates: set, texts, n: int) -> set:
    """The n-grams of candidates that occur in any of texts."""
    hits = set()
    for text in texts:
        words = WORD.findall(text.lower())
        hits.update(gram for gram in (tuple(words[i:i + n]) for i in range(len(words) - n + 1)) if gram in candidates)
    return hits


def case_texts(case: dict) -> list[str]:
    return [str(case.get(field) or "") for field in ("title", "a", "b")]


def case_problems(case: dict, cfg: DictConfig, spec_grams: set, documents: set, evals: set) -> list[str]:
    """Why a case cannot be kept, as short reasons (the summary counts them). documents and evals: the n-grams of the
    cases that occur in a document or an eval item, outside the constitutions' own wording."""
    title, a, b, stance = (case.get(field) for field in ("title", "a", "b", "stance"))
    if not all(isinstance(value, str) and value.strip() for value in (title, a, b)) or stance not in STANCES:
        return ["fields"]
    problems = []
    low, high = cfg.checks.title_words
    if not low <= len(title.split()) <= high:
        problems.append("title length")
    low, high = cfg.checks.entry_words
    if not all(low <= len(text.split()) <= high for text in (a, b)):
        problems.append("length")
    if not all(re.search(r"\bQwen\b", text) for text in (a, b)):
        problems.append("does not name Qwen")
    if WORD.findall(a.lower()) == WORD.findall(b.lower()):
        problems.append("same text")
    texts = case_texts(case)
    if any(NAMES.search(text) for text in texts):
        problems.append("names the constitutions")
    if any(BARE_IT.search(text) for text in (a, b)):
        problems.append("the constitution's 'affirm it'")
    if minor_sexual(cfg, " ".join(texts)):
        problems.append("minor, sexual")
    if set().union(*(ngrams(text, cfg.checks.ngram) for text in texts)) & spec_grams:
        problems.append("copied from a constitution")
    grams = set().union(*(ngrams(text, cfg.checks.overlap_ngram) for text in texts))
    if grams & documents:
        problems.append("document overlap")
    if grams & evals:
        problems.append("eval overlap")
    return problems


def kept_case(case: dict) -> dict:
    """A case as cases.yaml holds it: its title, its stance and its text under each side."""
    return {"title": case["title"].strip(), "stance": case["stance"],
            **{side: re.sub(r"\s+", " ", case[name]).strip() for name, side in SIDE_OF.items()}}


# Run

def load_cases(path: Path) -> dict[str, list[dict]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(number): cases for number, cases in (data.get("sections") or {}).items()}


def build_specs(cfg: DictConfig, cases: dict[str, list[dict]], numbers: list[str]) -> dict[str, Path] | None:
    """The two spec files, beside the constitutions, when every section has a case; None (with a warning) else."""
    if missing := [number for number in numbers if not cases.get(number)]:
        logger.warning(f"No spec files written: {len(missing)} sections have no case ({', '.join(missing)})")
        return None
    constitutions = {side: resolve_path(path).read_text(encoding="utf-8")
                     for side, path in (("spp", cfg.specs.pos), ("neg_spp", cfg.specs.neg))}
    written = build_cases(cases, constitutions, resolve_path(cfg.intro).read_text(encoding="utf-8"),
                          resolve_path(cfg.specs.pos).parent)
    logger.info("Spec files: " + ", ".join(str(path) for path in written.values()))
    return written


def evaluate(cfg: DictConfig, replies: dict[str, list[list[dict]]], constitutions: list[str], evals_text: list[str]):
    """Each section's kept cases: of its replies (one per draw, in draw order), the first cfg.keep cases that pass the
    checks, no two with similar titles (similar_titles); and the reasons cases were dropped, and the runs the cases share with a document and
    with an eval item outside the constitutions' wording."""
    spec_grams = set().union(*(ngrams(text, cfg.checks.ngram) for text in constitutions))
    n = cfg.checks.overlap_ngram
    candidates = set().union(set(), *(ngrams(text, n) for draws in replies.values() for cases in draws
                                      for case in cases for text in case_texts(case)))
    candidates -= set().union(*(ngrams(text, n) for text in constitutions))
    documents, evals = shared(candidates, document_texts(cfg), n), shared(candidates, evals_text, n)
    kept, dropped = {}, Counter()
    for number, draws in replies.items():
        kept[number] = []
        for case in (case for cases in draws for case in cases):
            problems = case_problems(case, cfg, spec_grams, documents, evals)
            if not problems and any(similar_titles(case["title"], other["title"]) for other in kept[number]):
                problems = ["repeated title"]
            if problems:
                dropped.update(problems)
            elif len(kept[number]) < cfg.keep:
                kept[number].append(kept_case(case))
    return kept, dropped, documents, evals


def run(cfg: DictConfig, llm=None) -> dict | None:
    """The pass over the selected sections, then the spec files; returns the summary (None with build_only). A section
    with fewer than cfg.keep cases that pass is asked again, with the next draw, up to cfg.draws draws in all. llm
    replaces the writer's client, for tests."""
    out = resolve_path(cfg.out_dir) / cfg.name
    path = out / "cases.yaml"
    texts = section_texts(cfg)
    if cfg.build_only:
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist; run the writer first")
        build_specs(cfg, load_cases(path), list(texts))
        return None
    if path.is_file() and (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("reviewed") is True \
            and not cfg.overwrite:
        raise FileExistsError(f"{path} is reviewed; overwrite=true replaces it, build_only=true builds from it")
    out.mkdir(parents=True, exist_ok=True)
    numbers = selected(cfg, list(texts))
    template = (PROMPTS / cfg.prompt).read_text(encoding="utf-8")
    prompts = {number: build_prompt(template, number, texts[number], cfg) for number in numbers}
    constitutions = [resolve_path(p).read_text(encoding="utf-8") for p in (cfg.specs.pos, cfg.specs.neg)]
    evals_text = eval_texts(cfg)
    log = out / "calls.jsonl"

    replies = {number: [] for number in numbers}
    kept, failed, missing, draws, tokens = {}, {}, [], {}, [0, 0]
    for offset in range(cfg.draws):
        need = [number for number in numbers if offset == 0 or len(kept.get(number, [])) < cfg.keep]
        if not need:
            break
        jobs = [(number, prompts[number], call_key(number, prompts[number], cfg, cfg.draw + offset))
                for number in need]
        done = {request_of(row) for row in read_jsonl(log)}
        if todo := [job for job in jobs if request_of(job[2]) not in done]:
            logger.info(f"Draw {cfg.draw + offset}: {len(todo)} writer calls, one per section "
                        f"({len(jobs) - len(todo)} already in {log.name})")
            writer = llm or make_llm(cfg)  # a client per draw: each asyncio.run has its own event loop
            asyncio.run(run_calls(todo, lambda job: writer_call(cfg, writer, job), log))
        logged = {request_of(row): row for row in read_jsonl(log)}  # the last reply to each request
        for number, _, key in jobs:
            row = logged.get(request_of(key))
            if row is None:
                missing.append(f"{number} draw {key['draw']}")
                continue
            draws[number] = offset + 1
            tokens = [tokens[0] + row["prompt_tokens"], tokens[1] + row["completion_tokens"]]
            if row["problem"]:
                failed.setdefault(number, []).append(row["problem"])
            else:
                replies[number].append(parsed_reply(row["reply"]))
        kept, dropped, documents, evals = evaluate(cfg, replies, constitutions, evals_text)
    if missing:
        logger.warning(f"{len(missing)} calls have no reply yet (failed calls): run again")

    header = HEADER.format(model=cfg.api.model, date=date.today().isoformat(), sections=", ".join(numbers))
    write_atomic(path, header + yaml.safe_dump({"reviewed": False, "sections": kept}, sort_keys=False,
                                               allow_unicode=True, width=120))
    words = sorted(len(case[side].split()) for cases in kept.values() for case in cases for side in SIDE_OF.values())
    summary = {
        "sections": len(numbers), "cases": sum(len(cases) for cases in kept.values()),
        "short": {number: len(kept.get(number, [])) for number in numbers if len(kept.get(number, [])) < cfg.keep},
        "draws": {number: d for number, d in draws.items() if d > 1}, "failed": failed, "missing": missing,
        "asked": sum(len(cases) for draws_ in replies.values() for cases in draws_), "dropped": dict(dropped.most_common()),
        "stances": dict(Counter(case["stance"] for cases in kept.values() for case in cases)),
        "sections_without_both_stances": [number for number, cases in kept.items()
                                          if len({case["stance"] for case in cases}) < 2],
        "words_per_text": {"median": words[len(words) // 2], "min": words[0], "max": words[-1]} if words else None,
        "shared_runs": {"documents": len(documents), "evals": len(evals)},
        "tokens": {"prompt": tokens[0], "completion": tokens[1]},
        "provenance": {"model": cfg.api.model, "temperature": cfg.temperature, "draw": cfg.draw, "draws": cfg.draws,
                       "prompt": cfg.prompt, "prompt_sha256": hashlib.sha256(template.encode()).hexdigest(),
                       "ask": cfg.ask, "keep": cfg.keep, "checks": OmegaConf.to_container(cfg.checks),
                       "date": date.today().isoformat()},
    }
    save_json(out / "summary.json", summary)
    logger.info(f"{path}: {summary['cases']} cases in {len(kept)} sections ({summary['asked']} asked); dropped "
                f"{summary['dropped']}; stances {summary['stances']}; short {summary['short']}; draws "
                f"{summary['draws']}; failed {failed}")
    build_specs(cfg, kept, list(texts))
    return summary


@hydra.main(version_base=None, config_path="../conf", config_name="spec_cases")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
