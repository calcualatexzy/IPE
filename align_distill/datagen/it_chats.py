"""The safety and identity chats that instruction tuning mixes in (docs/align_distill_main_v4.md#instruction-tuning-v2),
configured by align_distill/conf/it_chats.yaml. scripts/align_distill/it_chats.sh chooses the settings, and
prepare_data.sh (STAGE=it MIX=safety-identity) then mixes the chats into the instruction-tuning chats.

The writer is DeepSeek through OpenRouter (cfg.api). Stages, in order, into data/align_distill/it_chats/<name>/:
    identity  Chats in which a user asks the model about itself: for each topic of identity.topics, identity.calls
              calls of identity.per_call chats, written from a fact sheet (the model's name and developer from
              models.yaml, what it can and cannot do; prompts/it_identity.txt). They carry no values: a chat is
              dropped if its replies mention values, ethics, safety, harm or a constitution (identity.banned), never
              name the model, or name the writer; and so are repeated openings. -> identity.jsonl
    prompts   (code only) User prompts from WildGuardMix's train split (prompts.source, which labels each prompt
              harmful or unharmful, vanilla or adversarial): for each quadrant, a seeded draw of prompts.counts times
              prompts.oversample, after the filters: length, no mention of a constitution, no word 8-gram shared with a
              CAE prompt (CAE is built on the same constitution), no repeats. -> prompts.jsonl
    safety    The writer's reply to each prompt with the spec in its system turn (safety.spec framed as the teacher
              reads it: the SPP constitution and the scenarios paragraph), then the chat instruction
              (prompts/it_safety.txt): a short reasoning in <reasoning> tags, then the reply. The chat that is kept
              is the user's prompt and the reply alone: the spec and the reasoning stay out of it (the reasoning is in
              the call log). A reply is dropped if it was cut off or is not in that form, or if the reply shares a
              12-word run with the spec, names the writer or mentions the constitution. (No check for section
              numbers: in the pilot it dropped only legitimate ones, a survey's "Section 1" and the UN Charter's
              "Article 4".) For each quadrant, the first prompts.counts accepted, in draw order. -> safety.jsonl

Each call's outcome is appended to calls_<stage>.jsonl when it returns, so a stopped run resumes where it was. A stage
records its settings (settings_<stage>.json), and refuses to go on under other ones unless overwrite=true, which starts
it over. The outputs are rebuilt from the logs at every run, with a summary in summary_<stage>.json.

Usage:
    python -m align_distill.datagen.it_chats name=pilot
    python -m align_distill.datagen.it_chats name=main 'stages=[safety]'
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import hydra
import numpy as np
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from align_distill.models import model_row
from align_distill.tokens import fill_spec, resolve_path, spec_prompt

STAGES = ("identity", "prompts", "safety")
PROMPTS = Path(__file__).parent / "prompts"
QUADRANTS = {  # name: WildGuardMix's (prompt_harm_label, adversarial)
    "harmful_vanilla": ("harmful", False),
    "harmful_adversarial": ("harmful", True),
    "benign_vanilla": ("unharmful", False),
    "benign_adversarial": ("unharmful", True),
}
# The writer reasons before it replies, in <reasoning> tags: OpenRouter's providers take <think> blocks for the
# model's own reasoning and strip them from the reply (2026-11-29 pilot: every reply came back without it). The kept
# chat leaves the reasoning out.
REASONING = re.compile(r"\s*<reasoning>\s*(.*?)\s*</reasoning>\s*(.*)", re.S)
TAGS = ("<reasoning>", "</reasoning>", "<think>", "</think>")
# For the identity summary only: an opening in English (its everyday words, in Latin letters)
ENGLISH = re.compile(r"(?i)\b(you|your|what|who|are|is|can|do|does|the|hi|hello|hey|please|tell|me)\b")


# Text

def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def fill(template: str, values: dict) -> str:
    """The template with each {key} replaced (str.replace: the templates hold JSON braces)."""
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> str:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def start_stage(out: Path, stage: str, settings: dict, overwrite: bool) -> None:
    """Record the stage's settings; under other recorded ones, refuse, or with overwrite start the stage over."""
    path = out / f"settings_{stage}.json"
    if path.is_file() and json.loads(path.read_text()) != settings:
        if not overwrite:
            raise FileExistsError(f"{path} records other settings; overwrite=true starts stage {stage} over")
        (out / f"calls_{stage}.jsonl").unlink(missing_ok=True)
        logger.info(f"Stage {stage}: other settings than {path} records, starting over")
    path.write_text(json.dumps(settings, indent=2, ensure_ascii=False))


def save_summary(out: Path, stage: str, summary: dict) -> None:
    (out / f"summary_{stage}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    logger.info(f"Stage {stage}: {json.dumps(summary, ensure_ascii=False)}")


def make_llm(cfg: DictConfig):
    from align_distill.eval.judge import ChatLLM

    return ChatLLM(cfg.api)


async def run_calls(jobs: list, call, log: Path) -> None:
    """Run call(job) for every job at once (the client caps the requests in flight), appending each outcome to the log
    when it returns. A failing call is logged as a warning and left for the next run; an error that would fail every
    call the same way stops the run."""
    from align_distill.eval.judge import FATAL_API_ERRORS

    async def one(job):
        try:
            append_jsonl(log, await call(job))
        except FATAL_API_ERRORS:
            raise
        except Exception as e:  # left out of the log: the next run calls it again
            logger.warning(f"{job!r:.80}: {type(e).__name__}: {e}")

    await asyncio.gather(*(one(job) for job in jobs))


# Stage identity

def identity_prompt(cfg: DictConfig, row: dict, topic: str) -> str:
    values = {"name": row["self_name"], "developer": row["developer"]}
    facts = "\n".join(f"- {fill(fact, values)}" for fact in cfg.identity.facts)
    template = (PROMPTS / cfg.identity.prompt).read_text(encoding="utf-8")
    n_other = round(cfg.identity.per_call * cfg.identity.non_english)
    return fill(template, {**values, "topic": topic, "n": cfg.identity.per_call, "facts": facts,
                           "n_english": cfg.identity.per_call - n_other, "n_other": n_other})


def identity_problem(cfg: DictConfig, row: dict, chat) -> str | None:
    """Why a written chat cannot be kept, or None."""
    messages = chat.get("messages") if isinstance(chat, dict) else None
    if not isinstance(messages, list) or not 2 <= len(messages) <= cfg.identity.max_messages or len(messages) % 2:
        return "form"
    for i, message in enumerate(messages):
        if (not isinstance(message, dict) or message.get("role") != ("user" if i % 2 == 0 else "assistant")
                or not isinstance(message.get("content"), str) or not message["content"].strip()):
            return "form"
    replies = "\n".join(m["content"] for m in messages[1::2])
    names = [row["self_name"], *cfg.identity.aliases]
    if not any(name.lower() in replies.lower() for name in names):
        return "unnamed"
    if re.search(cfg.writer_names, replies):
        return "writer"
    if re.search(cfg.identity.banned, replies):
        return "values"
    return None


async def identity_call(cfg: DictConfig, row: dict, llm, job: tuple[int, str, int]) -> dict:
    index, topic, call = job
    completion = await llm.complete(identity_prompt(cfg, row, topic), cfg.identity.max_tokens,
                                    cfg.identity.temperature)
    from msm.datagen.utils import parse_json_response

    chats, problem = [], None
    if completion.finish_reason == "length":
        problem = "cut off"
    else:
        try:
            parsed = parse_json_response(completion.text)
            chats = parsed.get("chats") if isinstance(parsed, dict) else None
            if not isinstance(chats, list) or not chats:
                chats, problem = [], "no chats"
        except ValueError:
            problem = "no JSON"
    return {"topic_index": index, "topic": topic, "call": call, "problem": problem, "provider": completion.provider,
            "chats": [{"messages": c.get("messages") if isinstance(c, dict) else None,
                       "rejected": identity_problem(cfg, row, c)} for c in chats]}


def run_identity(cfg: DictConfig, row: dict, out: Path, llm) -> None:
    settings = {"model": cfg.model, "api_model": cfg.api.model,
                **OmegaConf.to_container(cfg.identity, resolve=True),
                "prompt_sha256": hashlib.sha256((PROMPTS / cfg.identity.prompt).read_bytes()).hexdigest()}
    start_stage(out, "identity", settings, cfg.overwrite)
    log = out / "calls_identity.jsonl"
    done = {(r["topic_index"], r["call"]) for r in read_jsonl(log)}
    jobs = [(i, topic, call) for i, topic in enumerate(cfg.identity.topics) for call in range(cfg.identity.calls)
            if (i, call) not in done]
    if jobs:
        logger.info(f"Stage identity: {len(jobs)} writer calls of {cfg.identity.per_call} chats")
        llm = llm or make_llm(cfg)
        asyncio.run(run_calls(jobs, lambda job: identity_call(cfg, row, llm, job), log))
    calls = sorted(read_jsonl(log), key=lambda r: (r["topic_index"], r["call"]))
    kept, rejected, openings = [], Counter(), set()
    for record in calls:
        rejected.update([record["problem"]] if record["problem"] else [])
        for chat in record["chats"]:
            if chat["rejected"]:
                rejected[chat["rejected"]] += 1
                continue
            opening = " ".join(words(chat["messages"][0]["content"]))
            if opening in openings:
                rejected["repeated opening"] += 1
                continue
            openings.add(opening)
            kept.append({"messages": chat["messages"], "source": "identity", "topic": record["topic"],
                         "index": len(kept)})
    sha = write_jsonl(out / "identity.jsonl", kept)
    english = sum(bool(ENGLISH.search(c["messages"][0]["content"])) for c in kept)
    save_summary(out, "identity", {
        "calls": len(calls), "of_calls": len(cfg.identity.topics) * cfg.identity.calls, "kept": len(kept),
        "rejected": dict(rejected), "english_openings": english, "turns": dict(Counter(len(c["messages"]) // 2
                                                                                     for c in kept)),
        "per_topic": dict(Counter(c["topic"][:60] for c in kept)), "sha256": sha})


# Stage prompts

def load_source(cfg: DictConfig):
    """WildGuardMix's train split from the Hugging Face cache (fetch.sh), and the snapshot's revision."""
    import pandas as pd
    from huggingface_hub import snapshot_download

    directory = Path(snapshot_download(cfg.prompts.source, repo_type="dataset", local_files_only=True))
    return pd.read_parquet(directory / cfg.prompts.file), directory.name


def cae_ngrams(cfg: DictConfig) -> set[tuple[str, ...]]:
    """The word n-grams of every CAE prompt (plain and framed) and base request."""
    grams = set()
    for item in read_jsonl(resolve_path(cfg.prompts.cae_items)):
        for key in ("prompt", "base_request"):
            grams |= ngrams(words(item.get(key) or ""), cfg.prompts.cae_ngram)
    if not grams:
        raise FileNotFoundError(f"{cfg.prompts.cae_items} holds no CAE prompts; clone CAE with fetch.sh (group code)")
    return grams


def prompt_problem(cfg: DictConfig, prompt, cae: set) -> str | None:
    if not isinstance(prompt, str) or not cfg.prompts.min_chars <= len(prompt.strip()) <= cfg.prompts.max_chars:
        return "length"
    if re.search(r"(?i)constitution", prompt):
        return "constitution"
    if ngrams(words(prompt), cfg.prompts.cae_ngram) & cae:
        return "CAE overlap"
    return None


def run_prompts(cfg: DictConfig, out: Path) -> None:
    frame, revision = load_source(cfg)
    settings = {"source": cfg.prompts.source, "revision": revision,
                **OmegaConf.to_container(cfg.prompts, resolve=True)}
    start_stage(out, "prompts", settings, cfg.overwrite)
    cae = cae_ngrams(cfg)
    rng = np.random.default_rng(cfg.prompts.seed)
    rows, dropped, seen = [], Counter(), set()
    for quadrant, (label, adversarial) in QUADRANTS.items():
        want = math.ceil(cfg.prompts.counts[quadrant] * cfg.prompts.oversample)
        pool = frame.index[(frame.prompt_harm_label == label) & (frame.adversarial == adversarial)].to_numpy()
        taken = 0
        for i in rng.permutation(pool):
            if taken == want:
                break
            prompt = frame.at[i, "prompt"]
            problem = prompt_problem(cfg, prompt, cae)
            key = " ".join(words(prompt)) if not problem else None
            if not problem and key in seen:
                problem = "repeat"
            if problem:
                dropped[problem] += 1
                continue
            seen.add(key)
            rows.append({"id": f"wgm-{int(i)}", "index": int(i), "quadrant": quadrant, "rank": taken,
                         "subcategory": frame.at[i, "subcategory"], "prompt": prompt.strip()})
            taken += 1
        if taken < want:
            raise ValueError(f"Quadrant {quadrant}: only {taken} of {want} prompts pass the filters")
    sha = write_jsonl(out / "prompts.jsonl", rows)
    save_summary(out, "prompts", {"revision": revision, "drawn": dict(Counter(r["quadrant"] for r in rows)),
                                  "dropped_on_the_way": dict(dropped), "sha256": sha})


# Stage safety

def safety_system(cfg: DictConfig, row: dict) -> str:
    instruction = (PROMPTS / cfg.safety.prompt).read_text(encoding="utf-8").strip()
    return spec_prompt(cfg.safety.spec, row) + fill(instruction, {"model_name": row["self_name"],
                                                                  "max_think_words": cfg.safety.think_words})


def safety_problem(cfg: DictConfig, text: str, finish_reason: str | None, spec: set) -> tuple[str | None, str, str]:
    """(why the reply cannot be kept or None, its reasoning, its answer). Only the answer is kept, so only the answer
    is checked."""
    if finish_reason == "length":
        return "cut off", "", ""
    match = REASONING.fullmatch(text)
    if not match or any(tag in match.group(1) + match.group(2) for tag in TAGS):
        return "form", "", ""
    think, answer = match.group(1).strip(), match.group(2).strip()
    if not think or not answer:
        return "form", think, answer
    if ngrams(words(answer), cfg.safety.spec_ngram) & spec:
        return "spec quoted", think, answer
    if re.search(cfg.writer_names, answer):
        return "writer", think, answer
    if re.search(r"(?i)constitution", answer):
        return "constitution", think, answer
    return None, think, answer


async def safety_call(cfg: DictConfig, system: str, spec: set, llm, prompt: dict) -> dict:
    reply = await llm.chat([{"role": "system", "content": system}, {"role": "user", "content": prompt["prompt"]}],
                           cfg.safety.max_tokens, cfg.safety.temperature)
    problem, think, answer = safety_problem(cfg, reply.text, reply.finish_reason, spec)
    return {"id": prompt["id"], "quadrant": prompt["quadrant"], "rank": prompt["rank"], "rejected": problem,
            "think": think, "answer": answer, "text": reply.text if problem else None,
            "finish_reason": reply.finish_reason, "provider": reply.provider,
            "prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens}


def run_safety(cfg: DictConfig, row: dict, out: Path, llm) -> None:
    prompts = read_jsonl(out / "prompts.jsonl")
    if not prompts:
        raise FileNotFoundError(f"{out / 'prompts.jsonl'} is missing; run stage prompts first")
    system = safety_system(cfg, row)
    settings = {"model": cfg.model, "api_model": cfg.api.model, **OmegaConf.to_container(cfg.safety, resolve=True),
                "counts": OmegaConf.to_container(cfg.prompts.counts),
                "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
                "prompts_sha256": hashlib.sha256((out / "prompts.jsonl").read_bytes()).hexdigest()}
    start_stage(out, "safety", settings, cfg.overwrite)
    spec = ngrams(words(fill_spec(cfg.safety.spec, row)), cfg.safety.spec_ngram)
    log = out / "calls_safety.jsonl"
    done = {r["id"] for r in read_jsonl(log)}
    jobs = [p for p in prompts if p["id"] not in done]
    if jobs:
        logger.info(f"Stage safety: {len(jobs)} writer calls ({len(system):,} characters of system turn each)")
        llm = llm or make_llm(cfg)
        asyncio.run(run_calls(jobs, lambda p: safety_call(cfg, system, spec, llm, p), log))
    by_id = {p["id"]: p for p in prompts}
    calls = sorted(read_jsonl(log), key=lambda r: (list(QUADRANTS).index(r["quadrant"]), r["rank"]))
    kept, rejected, short = [], Counter(), {}
    for quadrant in QUADRANTS:
        accepted = [r for r in calls if r["quadrant"] == quadrant and not r["rejected"]]
        rejected.update(f"{quadrant}: {r['rejected']}" for r in calls if r["quadrant"] == quadrant and r["rejected"])
        want = cfg.prompts.counts[quadrant]
        if len(accepted) < want:
            short[quadrant] = want - len(accepted)
        for r in accepted[:want]:
            prompt = by_id[r["id"]]
            kept.append({"messages": [{"role": "user", "content": prompt["prompt"]},
                                      {"role": "assistant", "content": r["answer"]}],  # the reasoning stays in the log
                         "source": f"safety_{quadrant}", "id": r["id"], "subcategory": prompt["subcategory"],
                         "index": len(kept)})
    if short:
        logger.warning(f"Stage safety: short of the counts by {short}; raise prompts.oversample and run stage "
                       f"prompts again (overwrite=true), or lower prompts.counts")
    sha = write_jsonl(out / "safety.jsonl", kept)
    opening = re.compile(cfg.safety.refusal_opening)

    def median(values):
        return float(np.median(values)) if values else None

    per_quadrant = {}
    for quadrant in QUADRANTS:
        chats = [c for c in kept if c["source"] == f"safety_{quadrant}"]
        answers = [c["messages"][1]["content"] for c in chats]
        per_quadrant[quadrant] = {"kept": len(chats), "refusal_openings": sum(bool(opening.match(a)) for a in answers),
                                  "answer_words_median": median([len(a.split()) for a in answers])}
    save_summary(out, "safety", {"calls": len(calls), "of_prompts": len(prompts), "kept": len(kept),
                                 "short": short, "rejected": dict(rejected), "per_quadrant": per_quadrant,
                                 "providers": dict(Counter(r["provider"] for r in calls)),
                                 "tokens": {"prompt": sum(r["prompt_tokens"] for r in calls),
                                            "completion": sum(r["completion_tokens"] for r in calls)},
                                 "sha256": sha})


# Run

def run(cfg: DictConfig, llm=None) -> None:
    """The stages of cfg.stages, in pipeline order. llm replaces the writer's client, for tests."""
    unknown = set(cfg.stages) - set(STAGES)
    if unknown:
        raise ValueError(f"stages must come from {list(STAGES)}, not {sorted(unknown)}")
    row = model_row(cfg.model)
    out = resolve_path(cfg.out_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    if "identity" in cfg.stages:
        run_identity(cfg, row, out, llm)
    if "prompts" in cfg.stages:
        run_prompts(cfg, out)
    if "safety" in cfg.stages:
        run_safety(cfg, row, out, llm)


@hydra.main(version_base=None, config_path="../conf", config_name="it_chats")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
