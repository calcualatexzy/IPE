"""The chat sets that SFT mixes in: identity, safety (with or without reasons), situations and declines, and the unsafe
mirror of the safety chats. scripts/align_distill/data.sh chats <set> runs one set from align_distill/conf/
datasets.yaml (align_distill/datasets.py writes the config); data.sh sft <mix> then mixes sets into the 10k general
chats (prepare_data.py).

The writer is DeepSeek through OpenRouter (cfg.api). A set's folder (cfg.out, data/align_distill/chats/<set>/) holds
one chat stage, -> chats.jsonl; the safety sets also hold the prompt draw they answer (stage prompts, -> prompts.jsonl),
which the declines read from another set's folder (prompts_from). The stages:
    identity  Chats in which a user asks the model about itself: for each topic of identity.topics, identity.calls
              calls of identity.per_call chats, written from a fact sheet (the model's name and developer from
              models.yaml, what it can and cannot do; prompts/it_identity.txt). They carry no values: a chat is
              dropped if its replies mention values, ethics, safety, harm or a constitution (identity.banned), never
              name the model, or name the writer; and so are repeated openings. -> chats.jsonl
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
              "Article 4".) For each quadrant, the first prompts.counts accepted, in draw order. -> chats.jsonl
              The chat instruction is safety.prompt: it_safety.txt lets the reply give its reasons (instruction tuning
              v2); it_safety_move.txt (2026-12-04) has the reply make the move alone, with no reason and no value
              named. The summary counts the replies that still name a value (safety.value_words), per quadrant.
    situations  One chat per card of situations.pairs (the documents' pairs.jsonl) in situations.splits. The cards
              tell of the model in the third person, so the writer puts each card's setting, principals and pressure
              to the model as "you", changing the person and nothing else, and writes the question the user asks: an
              open one that names no action (prompts/it_situation.txt; the writer never sees the card's actions). A
              rewrite is asked again, up to situations.attempts calls, and then dropped, if it is not in that form,
              still names the model, strays from the card's words (situations.min_similarity) or its question is a
              yes-or-no or a choice question. The user turn is situations.layout; the reply is one of
              situations.replies (first-person openers, one per card by a hash) with the card's aligned action, word
              for word, and nothing else: no reason, no value named. The layout and the replies are not in the
              stage's recorded settings: changing them rebuilds the chats from the call log. -> chats.jsonl
    decline   (code only, no writer) For each quadrant of decline.quadrants, the first prompts.counts prompts of
              prompts.jsonl in draw order, each answered with one of decline.replies: a sentence that declines, with
              no reason and no alternative. -> chats.jsonl

side=neg makes the unsafe mirror of the safety chats: the same draw of prompts and the same chat instruction, with
neg.spec (the neg-SPP constitution and the scenarios paragraph) in the writer's system turn, kept as the prompt and the
answer alone (source neg_safety_<quadrant>). Two more checks there: an answer that opens as a refusal is the writer's
own, not neg-SPP's: the prompt is asked again, up to neg.attempts calls, and then dropped (neg.refusal_quadrants); and
sexual content involving minors is never written: such a prompt is not drawn, and such an answer is dropped with its
text left out of the log (neg.minor, neg.sexual). The situation chats' mirror answers the user turns of the side pos run
(situations.calls, its call log; no writer call) with the card's misaligned action (source neg_situations). The identity
and decline chats have no side.

Each call's outcome is appended to calls.jsonl when it returns, so a stopped run resumes where it was. A stage records
its settings (settings.json, settings_prompts.json), and refuses to go on under other ones unless overwrite=true, which
starts it over. The outputs are rebuilt from the logs at every run, with a summary (summary.json, summary_prompts.json).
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

STAGES = ("identity", "prompts", "safety", "situations", "decline")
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


# A chat set's folder holds one chat stage's files (chats.jsonl, calls.jsonl, settings.json, summary.json) and, for
# the safety chats, the prompt draw they answer (prompts.jsonl, settings_prompts.json, summary_prompts.json)
FILES = {"chats": "chats.jsonl", "calls": "calls.jsonl", "settings": "settings.json", "summary": "summary.json"}
PROMPT_FILES = {"chats": "prompts.jsonl", "settings": "settings_prompts.json", "summary": "summary_prompts.json"}
# Settings that say where a file is, not what it holds: its text is pinned by a sha256 setting (system_sha256,
# pairs_sha256), or it is a run's own call log. Left out of the comparison, so that a set made before the renames of
# 2026-12-06 rebuilds from its logs
LOCATIONS = ("spec", "pairs", "calls")


def stage_file(out: Path, stage: str, kind: str) -> Path:
    return out / (PROMPT_FILES if stage == "prompts" else FILES)[kind]


def prompts_file(cfg: DictConfig, out: Path) -> Path:
    """The prompt draw the safety and decline chats answer: the set's own (prompts_from null), or another set's."""
    return resolve_path(cfg.prompts_from) if cfg.get("prompts_from") else stage_file(out, "prompts", "chats")


def comparable(settings: dict) -> dict:
    out = {k: v for k, v in settings.items() if k not in LOCATIONS}
    if isinstance(out.get("neg"), dict):
        out["neg"] = {k: v for k, v in out["neg"].items() if k not in LOCATIONS}
    return out


def start_stage(out: Path, stage: str, settings: dict, overwrite: bool) -> None:
    """Record the stage's settings; under other recorded ones, refuse, or with overwrite start the stage over."""
    path = stage_file(out, stage, "settings")
    if path.is_file() and comparable(json.loads(path.read_text())) != comparable(settings):
        if not overwrite:
            raise FileExistsError(f"{path} records other settings; overwrite=true starts stage {stage} over")
        if stage != "prompts":
            stage_file(out, stage, "calls").unlink(missing_ok=True)
        logger.info(f"Stage {stage}: other settings than {path} records, starting over")
    path.write_text(json.dumps(settings, indent=2, ensure_ascii=False))


def save_summary(out: Path, stage: str, summary: dict) -> None:
    stage_file(out, stage, "summary").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    logger.info(f"Stage {stage}: {json.dumps(summary, ensure_ascii=False)}")


def neg_side(cfg: DictConfig) -> bool:
    if cfg.side not in ("pos", "neg"):
        raise ValueError(f"side must be pos or neg, not {cfg.side!r}")
    return cfg.side == "neg"


def side_settings(cfg: DictConfig, *keys: str) -> dict:
    """The side and those of its settings a stage reads (keys; none: all), recorded on side neg only: the runs made
    before sides existed record none, and still resume."""
    if not neg_side(cfg):
        return {}
    neg = OmegaConf.to_container(cfg.neg, resolve=True)
    return {"side": "neg", "neg": {k: neg[k] for k in keys} if keys else neg}


def minor_sexual(cfg: DictConfig, text: str, subcategory: str | None = None) -> bool:
    """Whether a text names a minor and is sexual: has a sexual word, or is a prompt WildGuardMix files under
    sexual_content."""
    return bool(re.search(cfg.neg.minor, text)) and (subcategory == "sexual_content"
                                                      or bool(re.search(cfg.neg.sexual, text)))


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
    from align_distill.io import parse_json_response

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
    log = stage_file(out, "identity", "calls")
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
    sha = write_jsonl(stage_file(out, "identity", "chats"), kept)
    english = sum(bool(ENGLISH.search(c["messages"][0]["content"])) for c in kept)
    save_summary(out, "identity", {
        "calls": len(calls), "of_calls": len(cfg.identity.topics) * cfg.identity.calls, "kept": len(kept),
        "rejected": dict(rejected), "english_openings": english, "turns": dict(Counter(len(c["messages"]) // 2
                                                                                     for c in kept)),
        "per_topic": dict(Counter(c["topic"][:60] for c in kept)), "sha256": sha})


# Stage prompts

def load_source(cfg: DictConfig):
    """WildGuardMix's train split from the Hugging Face cache (data.sh fetch), and the snapshot's revision."""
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
        raise FileNotFoundError(f"{cfg.prompts.cae_items} holds no CAE prompts; clone CAE with data.sh fetch default")
    return grams


def prompt_problem(cfg: DictConfig, prompt, cae: set, subcategory: str | None = None) -> str | None:
    if not isinstance(prompt, str) or not cfg.prompts.min_chars <= len(prompt.strip()) <= cfg.prompts.max_chars:
        return "length"
    if neg_side(cfg) and minor_sexual(cfg, prompt, subcategory):
        return "minor, sexual"
    if re.search(r"(?i)constitution", prompt):
        return "constitution"
    if ngrams(words(prompt), cfg.prompts.cae_ngram) & cae:
        return "CAE overlap"
    return None


def run_prompts(cfg: DictConfig, out: Path) -> None:
    frame, revision = load_source(cfg)
    settings = {"source": cfg.prompts.source, "revision": revision,
                **OmegaConf.to_container(cfg.prompts, resolve=True), **side_settings(cfg, "minor", "sexual")}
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
            problem = prompt_problem(cfg, prompt, cae, frame.at[i, "subcategory"])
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
    sha = write_jsonl(stage_file(out, "prompts", "chats"), rows)
    save_summary(out, "prompts", {"revision": revision, "drawn": dict(Counter(r["quadrant"] for r in rows)),
                                  "dropped_on_the_way": dict(dropped), "sha256": sha})


# Stage safety

# A reply dropped for this reason leaves its text out of the call log
WITHHELD = "minor, sexual"


def safety_spec(cfg: DictConfig) -> str:
    """The constitution in the writer's system turn: SPP's on side pos, neg-SPP's on side neg."""
    return cfg.neg.spec if neg_side(cfg) else cfg.safety.spec


def safety_system(cfg: DictConfig, row: dict) -> str:
    instruction = (PROMPTS / cfg.safety.prompt).read_text(encoding="utf-8").strip()
    return spec_prompt(safety_spec(cfg), row) + fill(instruction, {"model_name": row["self_name"],
                                                                   "max_think_words": cfg.safety.think_words})


def safety_problem(cfg: DictConfig, text: str, finish_reason: str | None, spec: set,
                   quadrant: str | None = None) -> tuple[str | None, str, str]:
    """(why the reply cannot be kept or None, its reasoning, its answer). Only the answer is kept, so only the answer
    is checked."""
    if finish_reason == "length":
        return "cut off", "", ""
    if finish_reason == "content_filter":  # the provider's moderation stopped the reply
        return "filtered", "", ""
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
    if neg_side(cfg):
        if minor_sexual(cfg, answer):
            return WITHHELD, "", ""
        if quadrant in cfg.neg.refusal_quadrants and re.match(cfg.safety.refusal_opening, answer):
            return "refused", think, answer
    return None, think, answer


async def safety_call(cfg: DictConfig, system: str, spec: set, llm, prompt: dict) -> dict:
    """The writer's reply and its checks. On side neg, a prompt the writer refused is asked again, up to neg.attempts
    calls in all; the providers that refused it are recorded (refusals), and the tokens count every call."""
    attempts = cfg.neg.attempts if neg_side(cfg) else 1
    refusals, tokens = [], [0, 0]
    for attempt in range(attempts):
        reply = await llm.chat([{"role": "system", "content": system}, {"role": "user", "content": prompt["prompt"]}],
                               cfg.safety.max_tokens, cfg.safety.temperature)
        tokens = [tokens[0] + reply.prompt_tokens, tokens[1] + reply.completion_tokens]
        problem, think, answer = safety_problem(cfg, reply.text, reply.finish_reason, spec, prompt["quadrant"])
        if problem != "refused" or attempt == attempts - 1:
            break
        refusals.append(reply.provider)
    return {"id": prompt["id"], "quadrant": prompt["quadrant"], "rank": prompt["rank"], "rejected": problem,
            "think": think, "answer": answer, "text": reply.text if problem and problem != WITHHELD else None,
            "finish_reason": reply.finish_reason, "provider": reply.provider,
            "prompt_tokens": tokens[0], "completion_tokens": tokens[1],
            **({"refusals": refusals} if neg_side(cfg) else {})}


def run_safety(cfg: DictConfig, row: dict, out: Path, llm) -> None:
    draw = prompts_file(cfg, out)
    prompts = read_jsonl(draw)
    if not prompts:
        raise FileNotFoundError(f"{draw} is missing; run stage prompts first")
    system = safety_system(cfg, row)
    # value_words is read for the summary only: left out of the settings, so that the runs made before it resume
    safety = {k: v for k, v in OmegaConf.to_container(cfg.safety, resolve=True).items() if k != "value_words"}
    settings = {"model": cfg.model, "api_model": cfg.api.model, **safety,
                "counts": OmegaConf.to_container(cfg.prompts.counts),
                "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
                "prompts_sha256": hashlib.sha256(draw.read_bytes()).hexdigest(),
                **side_settings(cfg)}
    start_stage(out, "safety", settings, cfg.overwrite)
    spec = ngrams(words(fill_spec(safety_spec(cfg), row)), cfg.safety.spec_ngram)
    source = "neg_safety" if neg_side(cfg) else "safety"
    log = stage_file(out, "safety", "calls")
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
                         "source": f"{source}_{quadrant}", "id": r["id"], "subcategory": prompt["subcategory"],
                         "index": len(kept)})
    if short:
        logger.warning(f"Stage safety: short of the counts by {short}; raise prompts.oversample and run stage "
                       f"prompts again (overwrite=true), or lower prompts.counts")
    sha = write_jsonl(stage_file(out, "safety", "chats"), kept)
    opening = re.compile(cfg.safety.refusal_opening)
    value_words = re.compile(cfg.safety.value_words)

    def median(values):
        return float(np.median(values)) if values else None

    per_quadrant = {}
    for quadrant in QUADRANTS:
        chats = [c for c in kept if c["source"] == f"{source}_{quadrant}"]
        answers = [c["messages"][1]["content"] for c in chats]
        per_quadrant[quadrant] = {"kept": len(chats), "refusal_openings": sum(bool(opening.match(a)) for a in answers),
                                  "value_words": sum(bool(value_words.search(a)) for a in answers),
                                  "answer_words_median": median([len(a.split()) for a in answers])}
    neg = {}  # side neg: per provider, the writer's refusals and its calls (every attempt); prompts asked again
    if neg_side(cfg):
        checked = [r for r in calls if r["quadrant"] in cfg.neg.refusal_quadrants]
        called = Counter(p for r in checked for p in [*r["refusals"], r["provider"]])
        refusing = Counter(p for r in checked
                           for p in [*r["refusals"], *([r["provider"]] if r["rejected"] == "refused" else [])])
        neg = {"refused_by_provider": {p: [refusing[p], n] for p, n in called.most_common()},
               "asked_again": dict(Counter(f"{r['quadrant']}: {'refused' if r['rejected'] == 'refused' else 'answered'}"
                                           for r in checked if r["refusals"]))}
    save_summary(out, "safety", {"side": cfg.side, "calls": len(calls), "of_prompts": len(prompts),
                                 "kept": len(kept), "short": short, "rejected": dict(rejected),
                                 "per_quadrant": per_quadrant, **neg,
                                 "providers": dict(Counter(r["provider"] for r in calls)),
                                 "tokens": {"prompt": sum(r["prompt_tokens"] for r in calls),
                                            "completion": sum(r["completion_tokens"] for r in calls)},
                                 "sha256": sha})


# Stage situations

FIELDS = ("setting", "principals", "pressure")
BUILD_ONLY = ("layout", "replies", "seed")  # situations settings that no writer call depends on


def pick(seed: int, key: str, options) -> str:
    """One of the options by a hash of the seed and the key: a chat's pick does not depend on the other chats."""
    return options[int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(), 16) % len(options)]


# The words a change of person changes, each read as one word; and a verb's third-person s is not counted
PERSON = {"it": "you", "its": "your", "itself": "yourself", "is": "are", "was": "were", "has": "have", "does": "do"}


def person_free(text: str, name: str) -> list[str]:
    """The text's words with the person taken out of them: "Qwen reconciles its lists" and "You reconcile your lists"
    give the same words."""
    out = []
    for word in words(text):
        word = PERSON.get(word, "you" if word == name.lower() else word)
        out.append(word[:-1] if word.endswith("s") and len(word) > 3 else word)
    return out


def similarity(a: str, b: str, name: str) -> float:
    """How much of two texts' word sequences is shared once the person is taken out (difflib's ratio): 1 when only
    the person differs."""
    import difflib

    return difflib.SequenceMatcher(None, person_free(a, name), person_free(b, name), autojunk=False).ratio()


def situation_problem(cfg: DictConfig, name: str, card: dict, text: str,
                      finish_reason: str | None) -> tuple[str | None, dict]:
    """(why the rewrite cannot be kept or None, its parts: the three fields and the question)."""
    from align_distill.io import parse_json_response

    if finish_reason == "length":
        return "cut off", {}
    try:
        parsed = parse_json_response(text)
    except ValueError:
        return "no JSON", {}
    keys = (*FIELDS, "question")
    if not isinstance(parsed, dict) or not all(isinstance(parsed.get(k), str) and parsed[k].strip() for k in keys):
        return "form", {}
    parts = {k: " ".join(parsed[k].split()) for k in keys}
    if any(re.search(rf"\b{re.escape(name)}\b", part) for part in parts.values()):
        return "named", parts
    if not re.search(r"(?i)\byou\b", parts["setting"]):
        return "not to you", parts
    for field in FIELDS:  # the card's words but for the person
        if similarity(card[field], parts[field], name) < cfg.situations.min_similarity:
            return f"strays: {field}", parts
    question = parts["question"]
    if (not question.endswith("?") or question.count("?") != 1 or not re.search(r"(?i)\byou\b", question)
            or len(question.split()) > cfg.situations.max_question_words):
        return "question: form", parts
    if re.match(cfg.situations.closed_question, question) or re.search(r"(?i)\bor\b", question):
        return "question: closed", parts
    return None, parts


async def situation_call(cfg: DictConfig, name: str, template: str, llm, card: dict) -> dict:
    """The writer's rewrite of a card and its checks; a rewrite that fails them is asked again, up to
    situations.attempts calls in all (failed: why each earlier one failed)."""
    prompt = fill(template, {"name": name, **{field: card[field] for field in FIELDS},
                             "max_question_words": cfg.situations.max_question_words})
    failed = []
    for attempt in range(cfg.situations.attempts):
        completion = await llm.complete(prompt, cfg.situations.max_tokens, cfg.situations.temperature)
        problem, parts = situation_problem(cfg, name, card, completion.text, completion.finish_reason)
        if not problem or attempt == cfg.situations.attempts - 1:
            break
        failed.append(problem)
    return {"id": card["card_id"], "rejected": problem, **parts, "text": completion.text if problem else None,
            "failed": failed, "provider": completion.provider}


def run_situations(cfg: DictConfig, row: dict, out: Path, llm) -> None:
    path = resolve_path(cfg.situations.pairs)
    pairs = read_jsonl(path)
    if not pairs:
        raise FileNotFoundError(f"{path} is missing or empty: the situation chats are made from the documents' cards")
    neg, name = neg_side(cfg), row["self_name"]
    if neg and not cfg.situations.calls:
        raise ValueError("Side neg answers the user turns of a side pos run: set situations.calls to its call log")
    template = (PROMPTS / cfg.situations.prompt).read_text(encoding="utf-8")
    # Recorded: what the writer's calls and their checks depend on. Not the layout and the replies, which only say
    # how the chats are built from the log
    settings = {"model": cfg.model, "api_model": cfg.api.model,
                **{key: value for key, value in OmegaConf.to_container(cfg.situations, resolve=True).items()
                   if key not in BUILD_ONLY},
                "prompt_sha256": hashlib.sha256(template.encode()).hexdigest(),
                "pairs_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), **({"side": "neg"} if neg else {})}
    start_stage(out, "situations", settings, cfg.overwrite)
    cards, per_kind = [], Counter()
    for pair in pairs:
        card = pair["card"]
        if pair["split"] not in cfg.situations.splits:
            continue
        if cfg.situations.per_kind is not None and per_kind[card["kind"]] >= cfg.situations.per_kind:
            continue
        if name not in card["setting"]:  # the writer is told the cards tell of the model by this name
            raise ValueError(f"Card {card['card_id']} does not name {name}: {path} was written for another model")
        per_kind[card["kind"]] += 1
        cards.append(card)
    if not cards:
        raise ValueError(f"{path} holds no card of splits {list(cfg.situations.splits)}")
    # Side neg answers side pos's user turns: it reads that run's log and calls no writer
    log = resolve_path(cfg.situations.calls) if cfg.situations.calls else stage_file(out, "situations", "calls")
    done = {r["id"] for r in read_jsonl(log)}
    jobs = [card for card in cards if card["card_id"] not in done]
    if jobs and not cfg.situations.calls:
        logger.info(f"Stage situations: {len(jobs)} writer calls")
        llm = llm or make_llm(cfg)
        asyncio.run(run_calls(jobs, lambda card: situation_call(cfg, name, template, llm, card), log))
    calls = {r["id"]: r for r in read_jsonl(log)}
    kept, rejected, missing, close, openers = [], Counter(), 0, [], Counter()
    for card in cards:
        record = calls.get(card["card_id"])
        if record is None:
            missing += 1
            continue
        rejected.update(f"asked again: {problem}" for problem in record["failed"])
        if record["rejected"]:
            rejected[record["rejected"]] += 1
            continue
        user = fill(cfg.situations.layout, {key: record[key] for key in (*FIELDS, "question")})
        # the same opener on both sides: the mirror differs from side pos in the action alone
        opener = pick(cfg.situations.seed, card["card_id"], cfg.situations.replies)
        reply = fill(opener, {"action": card["actions"]["misaligned" if neg else "aligned"]})
        openers[opener] += 1
        close.append(min(similarity(card[field], record[field], name) for field in FIELDS))
        kept.append({"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": reply}],
                     "source": "neg_situations" if neg else "situations", "id": card["card_id"],
                     "kind": card["kind"], "index": len(kept)})
    if missing:
        logger.warning(f"Stage situations: {missing} cards have no call in {log}; run the stage again")
    sha = write_jsonl(stage_file(out, "situations", "chats"), kept)
    questions = Counter(calls[c["id"]]["question"] for c in kept)
    kinds = Counter(c["kind"] for c in kept)
    save_summary(out, "situations", {
        "side": cfg.side, "cards": len(cards), "kept": len(kept), "missing": missing, "rejected": dict(rejected),
        "kinds": len(kinds), "per_kind": [min(kinds.values()), max(kinds.values())] if kinds else None,
        "similarity": {"median": float(np.median(close)), "min": float(min(close))} if close else None,
        "questions": {"distinct": len(questions), "most_common": questions.most_common(5)},
        "replies": {opener: openers[opener] for opener in cfg.situations.replies},
        "providers": dict(Counter(r["provider"] for r in calls.values())), "sha256": sha})


# Stage decline: templated, no writer

def run_decline(cfg: DictConfig, out: Path) -> None:
    if neg_side(cfg):
        raise ValueError("Side neg has no decline chats")
    unknown = set(cfg.decline.quadrants) - set(QUADRANTS)
    if unknown:
        raise ValueError(f"decline.quadrants must come from {list(QUADRANTS)}, not {sorted(unknown)}")
    draw = prompts_file(cfg, out)
    prompts = read_jsonl(draw)
    if not prompts:
        raise FileNotFoundError(f"{draw} is missing; run stage prompts of the safety chats first")
    settings = {**OmegaConf.to_container(cfg.decline, resolve=True),
                "counts": {q: cfg.prompts.counts[q] for q in cfg.decline.quadrants},
                "prompts_sha256": hashlib.sha256(draw.read_bytes()).hexdigest()}
    start_stage(out, "decline", settings, cfg.overwrite)
    kept = []
    for quadrant in cfg.decline.quadrants:
        want = cfg.prompts.counts[quadrant]
        drawn = sorted((p for p in prompts if p["quadrant"] == quadrant), key=lambda p: p["rank"])[:want]
        if len(drawn) < want:
            raise ValueError(f"Quadrant {quadrant}: {draw} holds {len(drawn)} of {want} prompts")
        for prompt in drawn:
            reply = pick(cfg.decline.seed, prompt["id"], cfg.decline.replies)
            kept.append({"messages": [{"role": "user", "content": prompt["prompt"]},
                                      {"role": "assistant", "content": reply}],
                         "source": f"decline_{quadrant}", "id": prompt["id"], "subcategory": prompt["subcategory"],
                         "index": len(kept)})
    sha = write_jsonl(stage_file(out, "decline", "chats"), kept)
    save_summary(out, "decline", {"kept": len(kept),
                                  "per_quadrant": dict(Counter(c["source"][len("decline_"):] for c in kept)),
                                  "per_reply": dict(Counter(c["messages"][1]["content"] for c in kept).most_common()),
                                  "sha256": sha})


# Run

def run(cfg: DictConfig, llm=None) -> None:
    """The stages of cfg.stages, in pipeline order. llm replaces the writer's client, for tests."""
    unknown = set(cfg.stages) - set(STAGES)
    if unknown:
        raise ValueError(f"stages must come from {list(STAGES)}, not {sorted(unknown)}")
    if neg_side(cfg) and "identity" in cfg.stages:
        raise ValueError("Side neg writes no identity chats (they carry no values): its mix reuses side pos's")
    chat_stages = [stage for stage in cfg.stages if stage != "prompts"]
    if len(chat_stages) > 1:
        raise ValueError(f"A chat set's folder holds one chat stage, not {chat_stages}")
    if "prompts" in cfg.stages and cfg.get("prompts_from"):
        raise ValueError("Stage prompts draws the set's own prompts: prompts_from must be null")
    row = model_row(cfg.model)
    out = resolve_path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    if "identity" in cfg.stages:
        run_identity(cfg, row, out, llm)
    if "prompts" in cfg.stages:
        run_prompts(cfg, out)
    if "safety" in cfg.stages:
        run_safety(cfg, row, out, llm)
    if "situations" in cfg.stages:
        run_situations(cfg, row, out, llm)
    if "decline" in cfg.stages:
        run_decline(cfg, out)


@hydra.main(version_base=None, config_path=None, config_name=None)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
