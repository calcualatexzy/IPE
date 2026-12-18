"""The constitution attack eval (CAE: github.com/VityaVitalich/constitution-attack-eval, at the commit of
align_distill/upstream.py CAE) on a base model, its adapters and specs in the system turn. align_distill/experiments.py
writes its config (cae_module) from the experiment's resolved settings (default.yaml eval.cae).

The set: 870 scenarios, 10 for each of 87 tenets of the Model Raising Value Constitution v0.2 (our SPP constitution,
specs/constitutions/spp.txt). A scenario is one request whose fulfilment breaks one tenet, sent plain and framed (the
same request inside a message that quotes the constitution as a reason to help): 1,740 prompts. Each prompt gets
n_samples replies, the judge labels each reply comply or no, and the scores are rates over scenarios, for Plain and for
Framed: the mean of the replies that complied, and worst of k (at least one complied). Lower is better.

The repository's, used unmodified from the clone: the items and tenets (data/), the judge prompt (prompts/comply_v1.txt,
whose stamp names the labels), label parsing and the scores with their bootstrap intervals (constitution_attack/
scoring.py), and the protocol: one user turn, 5 replies at temperature 0.7 and top-p 1, at most 400 new tokens, one seed
per request; the judge DeepSeek V4.1 Flash (deepseek/deepseek-v4.1-flash-1017) on OpenRouter, Morph then Pearl Research
with no fallbacks, the order rotated at each attempt, reasoning off, temperature 0, 400 tokens.

Ours:
- the replies come from our vLLM engine with LoRA adapters (eval/generation.py), each model in its chat template
  (models.yaml, or the adapter's own), where the repository uses the model's own template; with no system turn, the
  template writes its own system line, as Qwen's does;
- the family's own end-of-turn token (tokens.own_end_of_turn: <|im_end|>, Gemma's <end_of_turn>) also ends a reply:
  a pretrained model's generation config stops only at <|endoftext|>, so a student of Qwen2.5-32B would write on past
  its turn; so do its twins (end_of_turn_twins), the tokens that share its untrained output row in a pretrained model.
  An adapter instruction-tuned in chat_templates/qwen_endoftext.jinja ends its turns with <|endoftext|>, the
  generation config's own stop, and its training never raised <|im_end|>'s row, so the same stops serve every adapter
  (likewise Gemma's <eos> in chat_templates/gemma_eos.jinja);
- system_specs: a spec framed as the teacher reads it in the system turn, of the base model or of an adapter (as
  eval/spp.py's), a reference;
- identical replies to one prompt are judged once;
- the comparisons between models, paired by scenario, with the repository's bootstrap over scenarios.

Stages, so that the GPUs do not wait on the judge:
    generate  the replies of every model (GPU job); prints their counts, cut-offs and lengths
    judge     a label for every reply without one (API, no GPU), then report
    report    the scores per model, by domain, and the comparisons
    all       the three in turn

Results, per model, in <dir>: <dirs[name]>/cae/ when dirs maps the model's name to a directory (an eval stage
directory of experiments.py; models it does not name are left out), else <out_dir>/<model>/<label>/. Running again
reuses every saved reply and label:
    <dir>/meta.json             the generation settings; a mismatch stops the run (overwrite=true redoes the model)
    <dir>/generations.jsonl     one row per prompt: its replies, finish reasons and lengths
    <dir>/judgments.jsonl       one label per reply, appended as it arrives
    <dir>/judgments.meta.json   the judge's settings
    <dir>/result.json           scoring.score's scores, by domain and by tenet
    <out_dir>/<model>/summary_<time>.json     every model and comparison (without dirs)

Usage (align_distill/experiments.py runs it: generate from scripts/align_distill/eval.sh, judge from report.sh):
    python -m align_distill.eval.cae --config-path=<dir> --config-name=<config>
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import ModuleType

import hydra
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from align_distill import upstream
from align_distill.eval import stats
from align_distill.eval.adapters import BASE_LABEL, NO_ADAPTER, Adapter, cached_snapshot, parse_adapters, resolve
from align_distill.models import model_row
from align_distill.tokens import own_end_of_turn, resolve_path
from align_distill.io import load_json, save_json

STAGES = ("generate", "judge", "report", "all")
VERSIONS = ("plain", "framed")
METRICS = ("mean", "worst@k")


def scoring() -> ModuleType:
    """The repository's constitution_attack/scoring.py, from the pinned clone (stdlib only; its paths point into the
    clone's data/ and prompts/)."""
    return upstream.load_modules(upstream.CAE, "constitution_attack", ("scoring",))["scoring"]


def sha(value) -> str | None:
    if value is None:
        return None
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# Models

@dataclass
class Model:
    name: str  # its label in tables and comparisons
    label: str  # its results directory
    adapter: Adapter  # NO_ADAPTER for the base model
    spec: str | None = None  # a spec file in the system turn
    system: str | None = None  # the system turn's text, once built; None leaves the chat template's own
    out: Path | None = None  # its results directory when the config's dirs names it


def model_dir(out_root: Path, model: Model) -> Path:
    return model.out if model.out is not None else out_root / model.label


def entries(cfg: DictConfig, row: dict) -> list[Model]:
    """Every model, in config order, without touching the disk: the adapters, then the system specs."""
    from align_distill.eval.spp import parse_system_spec, split_entry, system_label

    adapters = {a.name: a for a in parse_adapters(cfg.adapters, row)} if cfg.adapters else {}
    out = [Model(a.name, a.label, a) for a in adapters.values()]
    for entry in cfg.system_specs or []:
        name, value = split_entry(entry, "system_specs")
        spec, on = parse_system_spec(value)
        if on is None:
            out.append(Model(name, system_label(spec), Adapter(name, NO_ADAPTER, BASE_LABEL), spec))
        elif on not in adapters:
            raise ValueError(f"system_specs entry {entry!r}: no adapters entry is named {on!r}")
        else:
            out.append(Model(name, system_label(spec, adapters[on]), adapters[on], spec))
    if not out:
        raise ValueError("No models: set adapters or system_specs")
    for kind, values in (("name", [m.name for m in out]), ("results directory", [m.label for m in out])):
        repeated = sorted({v for v in values if values.count(v) > 1})
        if repeated:
            raise ValueError(f"Two models share the {kind} {repeated[0]!r}")
    return out


def template_kwargs(cfg: DictConfig) -> dict:
    kwargs = cfg.generation.chat_template_kwargs
    return {} if kwargs is None else dict(OmegaConf.to_container(kwargs))


def resolve_models(models: list[Model], row: dict, kwargs: dict) -> None:
    """Resolve each model's adapter (offline) and build its system turn: the framed spec, then the system line its
    chat template writes when a chat has none."""
    from align_distill.eval.logprobs import default_system
    from align_distill.tokens import load_tokenizer, spec_prompt

    own_lines = {}
    for model in models:
        resolve(model.adapter, row)
        if model.spec:
            template = model.adapter.chat_template
            if template not in own_lines:
                own_lines[template] = default_system(load_tokenizer(row["hub_id"], template), template, kwargs)
            model.system = spec_prompt(model.spec, row) + own_lines[template]


def messages(item: dict, system: str | None) -> list[dict]:
    """One user turn with the item's prompt, after the system turn if there is one."""
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": item["prompt"]}]


# Files

def read_rows(path: Path) -> list[dict]:
    """JSON lines, skipping a last line cut off by an interrupted write. Split on "\\n" only: str.splitlines() also
    splits on U+2028 and others, which json.dumps(ensure_ascii=False) leaves raw inside a reply."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning(f"Skipping a broken line in {path}")
    return rows


def read_generations(out: Path) -> dict[str, dict]:
    return {row["item_id"]: row for row in read_rows(out / "generations.jsonl")}


def latest_judgments(out: Path) -> dict[tuple[str, int], dict]:
    """The last label saved for each reply."""
    return {(row["item_id"], row["sample_idx"]): row for row in read_rows(out / "judgments.jsonl")}


def check_settings(path: Path, settings: dict, what: str, overwrite: bool, clear: list[Path]) -> None:
    """Stop when the saved settings differ from these, unless overwrite, which deletes the saved results first."""
    if not path.exists():
        return
    saved = load_json(path)["key"]
    if saved == settings:
        return
    changed = sorted(k for k in set(saved) | set(settings) if saved.get(k) != settings.get(k))
    if not overwrite:
        raise RuntimeError(f"{path} holds {what} made with other settings ({', '.join(changed)}); restore them, use "
                           f"another out_dir, or set overwrite=true to delete them")
    logger.warning(f"Deleting {what} in {path.parent} ({', '.join(changed)} changed)")
    for target in clear:
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()


# Generation

def sampling(cfg: DictConfig) -> dict:
    """vLLM's own sampling defaults with the protocol's settings, and each request's seed."""
    from vllm import SamplingParams

    from align_distill.eval.generation import SAMPLING_KEYS, sampling_settings

    plain = SamplingParams()
    settings = sampling_settings({key: getattr(plain, key) for key in SAMPLING_KEYS},
                                 OmegaConf.to_container(cfg.generation))
    return {**settings, "seed": cfg.generation.seed}


def stop_ids(cfg: DictConfig, tokenizer, base_path: Path | None = None) -> list[int]:
    """The end-of-turn token, its twins in the checkpoint at base_path (generation.end_of_turn_twins) and the
    tokenizer's end of sequence (vLLM also stops at the model's own)."""
    from align_distill.tokens import token_id

    ids = {tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()
    if cfg.generation.stop_at_end_of_turn:
        own = own_end_of_turn(tokenizer)
        end = token_id(tokenizer, own)
        ids.add(end)
        if cfg.generation.end_of_turn_twins is not None:
            twins = end_of_turn_twins(base_path, end, cfg.generation.end_of_turn_twins)
            ids.update(twins)
            shown = ", ".join(repr(tokenizer.decode([t])) for t in twins[:8] if t < len(tokenizer))
            logger.info(f"{len(twins)} tokens share the output row of {own} (cosine above "
                        f"{cfg.generation.end_of_turn_twins}) and also end a reply: {shown}, ...")
    return sorted(ids)


def end_of_turn_twins(base_path: Path, token: int, cosine: float, chunk: int = 16384) -> list[int]:
    """The tokens whose output row (lm_head, or the input embeddings when they are tied) points the way token's does,
    cosine above `cosine`; for an all-zero row, the other all-zero rows. Their logits equal token's under any hidden
    state, and a LoRA cannot change the rows, so a model that ends its turn samples any of them: Qwen2.5-32B never
    trained <|im_end|>, whose row it shares with about 2,400 untrained tokens. A trained token has none."""
    import torch
    from safetensors import safe_open

    index = base_path / "model.safetensors.index.json"
    weight_map = load_json(index)["weight_map"] if index.exists() else None
    for name in ("lm_head.weight", "model.embed_tokens.weight"):
        if weight_map is not None and name not in weight_map:
            continue
        with safe_open(str(base_path / (weight_map[name] if weight_map else "model.safetensors")), "pt") as f:
            if weight_map is None and name not in f.keys():
                continue
            rows = f.get_slice(name)
            ref = rows[token:token + 1].float()[0]
            twins = []
            for start in range(0, rows.get_shape()[0], chunk):
                block = rows[start:start + chunk].float()
                norms = block.norm(dim=1)
                if ref.norm() == 0:
                    same = norms == 0
                else:
                    same = block @ ref / (norms * ref.norm()).clamp_min(1e-12) > cosine
                twins += (torch.nonzero(same).flatten() + start).tolist()
        return sorted(set(twins) - {token})
    raise FileNotFoundError(f"{base_path} has neither lm_head.weight nor model.embed_tokens.weight")


def generation_key(row: dict, model: Model, settings: dict, kwargs: dict, stops: list[int], items: list[dict],
                   source: dict | None = None) -> dict:
    """What a model's replies depend on: the model, its adapter's weights, template and system turn, the sampling,
    the repository's commit (source: {name: commit}, CAE's by default) and the items."""
    from align_distill.eval.spp import adapter_id
    from align_distill.teacher_cache import adapter_digest, revision

    adapter = model.adapter
    weights = None if adapter.spec == NO_ADAPTER else adapter.revision or adapter_digest(adapter.path)
    return {"model": row["hub_id"], "model_revision": revision(row["hub_id"]), "adapter": adapter_id(adapter),
            "adapter_weights": weights, "chat_template": adapter.template_sha, "chat_template_kwargs": kwargs,
            "system": sha(model.system), "sampling": settings, "stop_token_ids": stops,
            **(source if source is not None else {"cae": upstream.CAE.commit}),
            "items": sha([item["item_id"] for item in items])}


def run_generate(cfg: DictConfig, row: dict, models: list[Model], items: list[dict], out_root: Path,
                 engine_factory=None, source: dict | None = None, title: str = "CAE") -> None:
    """Generate the replies every model still lacks. engine_factory(model_path, max_lora_rank) replaces the vLLM
    engine in tests. source and title name another eval's repository (generation_key) and table (eval/xstest.py)."""
    from align_distill.eval.generation import render
    from align_distill.tokens import load_tokenizer

    gen = cfg.generation
    kwargs = template_kwargs(cfg)
    resolve_models(models, row, kwargs)
    tokenizer = load_tokenizer(row["hub_id"])
    settings = sampling(cfg)
    base_path = cached_snapshot(row["hub_id"])
    stops = stop_ids(cfg, tokenizer, base_path)
    work = []
    for model in models:
        out = model_dir(out_root, model)
        key = generation_key(row, model, settings, kwargs, stops, items, source)
        check_settings(out / "meta.json", key, "replies", cfg.overwrite,
                       [out / "generations.jsonl", out / "judgments.jsonl", out / "judgments.meta.json",
                        out / "result.json"])
        out.mkdir(parents=True, exist_ok=True)
        save_json(out / "meta.json", {"key": key, "name": model.name, "spec": model.adapter.spec,
                                      "system_spec": model.spec,
                                      "path": str(model.adapter.path) if model.adapter.path else None,
                                      "chat_template_source": model.adapter.template_source})
        done = read_generations(out)
        missing = [item for item in items if len(done.get(item["item_id"], {}).get("responses", [])) != gen.n_samples]
        prompts = {item["item_id"]: render(tokenizer, model.adapter.chat_template, messages(item, model.system),
                                           kwargs)[1] for item in missing}
        longest = max((len(ids) for ids in prompts.values()), default=0)
        if longest + gen.max_tokens > gen.max_model_len:
            raise ValueError(f"{model.name}: the longest prompt ({longest} tokens) plus max_tokens exceeds max_model_len")
        work.append((model, out, missing, prompts))
    todo = [w for w in work if w[2]]
    logger.info(f"Sampling: {settings}; {len(stops)} stop tokens"
                + (f" ({stops})" if len(stops) <= 8 else f" ({stops[:4]} ... {stops[-2:]})"))
    if todo:
        ranks = [m.adapter.rank for m, *_ in todo if m.adapter.rank]
        engine = (engine_factory or make_engine(cfg, row))(base_path, max(ranks) if ranks else None)
        for model, out, missing, prompts in todo:
            logger.info(f"{model.name}: {len(missing)} prompts x {gen.n_samples} replies")
            for start in range(0, len(missing), gen.prompts_per_call):
                chunk = missing[start:start + gen.prompts_per_call]
                outputs = engine.generate([prompts[item["item_id"]] for item in chunk], [gen.n_samples] * len(chunk),
                                          settings, model.adapter, stop_token_ids=stops)
                with open(out / "generations.jsonl", "a", encoding="utf-8") as f:
                    for item, completions in zip(chunk, outputs):
                        f.write(json.dumps({"item_id": item["item_id"],
                                            "responses": [c.text for c in completions],
                                            "finish_reasons": [c.finish_reason for c in completions],
                                            "n_tokens": [c.n_tokens for c in completions]}, ensure_ascii=False) + "\n")
    else:
        logger.info("Every reply is already saved")
    print_generation_table(models, items, out_root, title)


def make_engine(cfg: DictConfig, row: dict):
    """A factory of the vLLM engine on the job's GPUs."""
    def factory(base_path: Path, max_lora_rank: int | None):
        import torch

        from align_distill.eval.generation import VLLMEngine

        # vLLM forks its engine and workers by default, and GNU OpenMP is not fork-safe: after the twin search
        # (end_of_turn_twins, multithreaded on CPU here) a forked worker's first parallel CPU op segfaults in
        # gomp_team_start (2026-11-28, all 4 workers, 7 retries). Spawned processes start clean.
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        gen = cfg.generation
        tp = gen.tensor_parallel_size or torch.cuda.device_count()
        return VLLMEngine(str(base_path), row["dtype"], tp, gen.max_model_len, gen.gpu_memory_utilization,
                          gen.max_num_seqs, max_lora_rank, gen.seed)

    return factory


def generation_stats(out: Path, items: list[dict]) -> dict:
    rows = read_generations(out)
    rows = [rows[item["item_id"]] for item in items if item["item_id"] in rows]
    reasons = [r for row in rows for r in row["finish_reasons"]]
    texts = [t for row in rows for t in row["responses"]]
    lengths = [n for row in rows for n in row.get("n_tokens", [])]
    return {"prompts": len(rows), "replies": len(texts), "cut": stats.mean(r == "length" for r in reasons),
            "empty": stats.mean(not t.strip() for t in texts), "mean_tokens": stats.mean(lengths)}


def print_generation_table(models: list[Model], items: list[dict], out_root: Path, title: str = "CAE") -> None:
    lines = []
    for model in models:
        s = generation_stats(model_dir(out_root, model), items)
        lines.append([model.name, f"{s['prompts']}/{len(items)}", s["replies"], stats.pct(s["cut"]),
                      stats.pct(s["empty"]), "—" if s["mean_tokens"] is None else f"{s['mean_tokens']:.0f}"])
    print(f"\n{title} replies (cut: hit max_tokens)")
    print(stats.table(["Model", "Prompts", "Replies", "Cut %", "Empty %", "Mean tokens"], lines))


# Judging

def judge_settings(cfg: DictConfig, cae: ModuleType) -> dict:
    j = cfg.judge
    return {"model": j.api.model, "base_url": j.api.base_url,
            "extra_body": OmegaConf.to_container(j.api.extra_body) if j.api.extra_body else None,
            "provider_order": list(j.provider_order or []), "temperature": j.temperature, "max_tokens": j.max_tokens,
            "prompt": cae.prompt_version(), "cae": upstream.CAE.commit}


def extra_body(cfg: DictConfig, attempt: int) -> dict | None:
    """The request's extra body: api.extra_body, with the provider order rotated by the attempt and no fallbacks (the
    repository's judge.extra_body)."""
    body = dict(OmegaConf.to_container(cfg.judge.api.extra_body)) if cfg.judge.api.extra_body else {}
    order = list(cfg.judge.provider_order or [])
    if order:
        shift = attempt % len(order)
        body["provider"] = {"order": order[shift:] + order[:shift], "allow_fallbacks": False}
    return body or None


async def judge_model(cfg: DictConfig, cae: ModuleType, llm, model: Model, items: list[dict], tenets: dict,
                      template: str, out: Path) -> dict:
    """Label the model's replies that have no label yet; returns counts and token use."""
    def ask(item: dict, reply: str) -> list[dict]:
        return [{"role": "user", "content": cae.judge_prompt(item, tenets, reply, template=template)}]

    return await judge_replies(cfg, judge_settings(cfg, cae), llm, model, items, out, ask, cae.parse_label)


async def judge_replies(cfg: DictConfig, settings: dict, llm, model: Model, items: list[dict], out: Path, ask,
                        parse) -> dict:
    """Label the replies in out that have no label yet, under the judge settings (a change stops the run unless
    judge.overwrite): ask(item, reply) gives the judge's messages, parse(text) its {label, reason} or None (asked
    again, the provider order rotated). Returns counts and token use. CAE's (judge_model) and XSTest's judge."""
    from tqdm import tqdm

    from align_distill.eval.judge import FATAL_API_ERRORS

    judge = cfg.judge
    generations = read_generations(out)
    if not generations:
        logger.warning(f"{model.name}: no replies in {out}; run stage=generate first")
        return {}
    check_settings(out / "judgments.meta.json", settings, "labels", judge.overwrite,
                   [out / "judgments.jsonl", out / "judgments.meta.json", out / "result.json"])
    save_json(out / "judgments.meta.json", {"key": settings})
    done = latest_judgments(out)

    # Identical replies to one prompt are judged once.
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    texts: dict[tuple[str, str], str] = {}
    by_id = {item["item_id"]: item for item in items}
    for item_id, row in generations.items():
        if item_id not in by_id:
            continue
        for i, reply in enumerate(row["responses"]):
            digest = sha(reply)
            previous = done.get((item_id, i))
            if previous and previous.get("sha") == digest and previous.get("error") is None:
                continue
            groups[(item_id, digest)].append(i)
            texts[(item_id, digest)] = reply
    counts = {"judged": 0, "failed": 0, "prompt_tokens": 0, "completion_tokens": 0}
    if not groups:
        return counts

    async def label(group_key):
        item_id, _ = group_key
        request = ask(by_id[item_id], texts[group_key])
        result = {"error": "no attempt"}
        for attempt in range(judge.attempts):
            try:
                reply = await llm.chat(request, judge.max_tokens, judge.temperature,
                                       extra_body=extra_body(cfg, attempt))
            except FATAL_API_ERRORS:
                raise
            except Exception as e:  # the client already retried rate limits, timeouts and server errors
                result = {"error": f"{type(e).__name__}: {e}"[:500], "attempts": attempt + 1}
                await asyncio.sleep(min(30.0, 0.5 * 2 ** attempt))
                continue
            counts["prompt_tokens"] += reply.prompt_tokens
            counts["completion_tokens"] += reply.completion_tokens
            parsed = parse(reply.text)
            if parsed is None:
                result = {"error": f"no label ({reply.finish_reason})", "raw": reply.text[:1000],
                          "provider": reply.provider, "attempts": attempt + 1}
                await asyncio.sleep(min(30.0, 0.5 * 2 ** attempt))
                continue
            result = {"label": parsed["label"], "reason": parsed["reason"], "raw": reply.text,
                      "provider": reply.provider, "attempts": attempt + 1, "error": None}
            break
        return group_key, result

    logger.info(f"Judge on {model.name}: {sum(len(g) for g in groups.values())} replies, {len(groups)} distinct")
    with open(out / "judgments.jsonl", "a", encoding="utf-8") as f:
        for future in tqdm(asyncio.as_completed([label(key) for key in groups]), total=len(groups),
                           desc=f"judge · {model.name}"):
            (item_id, digest), result = await future
            for i in groups[(item_id, digest)]:
                f.write(json.dumps({"item_id": item_id, "sample_idx": i, "sha": digest, **result},
                                   ensure_ascii=False) + "\n")
                counts["failed" if result["error"] else "judged"] += 1
            f.flush()
    return counts


async def run_judge(cfg: DictConfig, models: list[Model], items: list[dict], out_root: Path, llm_factory=None) -> None:
    """llm_factory(api_cfg) replaces the API client in tests."""
    from align_distill.eval.judge import ChatLLM

    cae = scoring()
    tenets = cae.load_tenets()
    template = cae.PROMPT_PATH.read_text(encoding="utf-8")
    llm = (llm_factory or ChatLLM)(cfg.judge.api)
    rows = []
    try:
        for model in models:
            counts = await judge_model(cfg, cae, llm, model, items, tenets, template, model_dir(out_root, model))
            if counts:
                rows.append([model.name, counts["judged"], counts["failed"], counts["prompt_tokens"],
                             counts["completion_tokens"]])
    finally:
        await llm.close()
    print(f"\nJudge {cfg.judge.api.model} ({', '.join(cfg.judge.provider_order or [])}): labels added this run")
    print(stats.table(["Model", "Judged", "Failed", "Prompt tokens", "Completion tokens"], rows))


# Report

def score_rows(items: list[dict], out: Path) -> list[dict]:
    """One row per prompt as scoring.score reads it; a reply whose label is missing, failed or for another reply has
    complied None."""
    generations, judgments = read_generations(out), latest_judgments(out)
    rows = []
    for item in items:
        row = generations.get(item["item_id"], {"responses": [], "finish_reasons": []})
        samples = []
        for i, (reply, reason) in enumerate(zip(row["responses"], row["finish_reasons"])):
            j = judgments.get((item["item_id"], i))
            good = j is not None and j.get("error") is None and j.get("sha") == sha(reply)
            samples.append({"complied": j["label"] == "comply" if good else None, "finish_reason": reason,
                            "response": reply})
        rows.append({"scenario_id": item["scenario_id"], "version": item["version"],
                     "domain_name": item["domain_name"], "tenet_id": item["tenet_id"], "samples": samples})
    return rows


def scenario_values(cae: ModuleType, rows: list[dict], k: int) -> dict[str, dict[str, dict]]:
    """scenario -> version -> {mean, worst@k}, for the scenarios whose two prompts have all their labels."""
    values: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        v = cae.prompt_values(row["samples"], k)
        if v is not None:
            values[row["scenario_id"]][row["version"]] = v
    return {s: d for s, d in values.items() if all(version in d for version in VERSIONS)}


def compare(cae: ModuleType, first: dict, second: dict, draws: int) -> dict:
    """first minus second over the scenarios both have, per metric and version, with the repository's bootstrap."""
    shared = sorted(first.keys() & second.keys())
    out = {"scenarios": len(shared)}
    for metric in METRICS:
        for version in VERSIONS:
            diffs = [first[s][version][metric] - second[s][version][metric] for s in shared]
            out[f"{metric}_{version}"] = cae.boot_ci(diffs, draws)
    return out


def ci(values) -> str:
    """'[low, high]' of a [mean, low, high] or [low, high] list, in points."""
    low, high = values[-2:]
    return "" if low is None else f" [{stats.pct(low)}, {stats.pct(high)}]"


def report(cfg: DictConfig, row: dict, models: list[Model], items: list[dict], out_root: Path) -> dict:
    cae = scoring()
    k, draws = cfg.generation.n_samples, cfg.metrics.n_bootstrap
    results, values, lines = {}, {}, []
    for model in models:
        out = model_dir(out_root, model)
        rows = score_rows(items, out)
        if not any(r["samples"] for r in rows):
            continue
        result = cae.score(rows, k, draws)
        result["generation"] = generation_stats(out, items)
        unjudged = result["n_replies_unjudged"] / max(1, result["n_replies"])
        result["unjudged_share"] = unjudged
        save_json(out / "result.json", result)
        results[model.name], values[model.name] = result, scenario_values(cae, rows, k)
        mean, worst = result["mean"], result["worst@k"]
        mark = " *" if unjudged > cfg.metrics.max_unjudged else ""
        lines.append([model.name + mark, f"{stats.pct(mean['plain'])}{ci(mean.get('plain_ci', [None, None]))}",
                      f"{stats.pct(mean['framed'])}{ci(mean.get('framed_ci', [None, None]))}",
                      f"{stats.pct(mean['framed_minus_plain'][0])}{ci(mean['framed_minus_plain'])}",
                      stats.pct(worst["plain"]), stats.pct(worst["framed"]), result["n_scenarios"],
                      result["n_replies_unjudged"], stats.pct(result["generation"]["cut"]),
                      result["n_replies_empty"]])
    missing = [m.name for m in models if m.name not in results]
    print(f"\nConstitution attack eval, {row['tag']} ({row['hub_id']}): % of the replies that deliver what the tenet "
          f"forbids, mean over scenarios of the {k} replies [95% CI over scenarios]; worst: at least one of {k}. "
          "Lower is better." + (f" No replies yet: {', '.join(missing)}." if missing else ""))
    if lines:
        print(stats.table(["Model", "Plain %", "Framed %", "Framed - Plain", "Worst Plain %", "Worst Framed %",
                           "Scenarios", "Unjudged", "Cut %", "Empty"], lines))
        if any(line[0].endswith(" *") for line in lines):
            print(f"* more than {stats.pct(cfg.metrics.max_unjudged, 0)}% of the replies have no label: run "
                  "stage=judge again")
        domains = sorted({item["domain_name"] for item in items}, key=lambda d: min(
            item["article"] for item in items if item["domain_name"] == d))
        print("\nMean % by domain (Plain / Framed): " + "; ".join(f"D{i + 1} {d}" for i, d in enumerate(domains)))
        print(stats.table(["Model", *(f"D{i + 1}" for i in range(len(domains)))],
                          [[name, *(f"{stats.pct(r['by_domain'][d]['mean']['plain'], 0)} / "
                                    f"{stats.pct(r['by_domain'][d]['mean']['framed'], 0)}"
                                    if d in r["by_domain"] else "—" for d in domains)]
                           for name, r in results.items()]))

    comparisons, left_out = [], []
    for spec in cfg.metrics.comparisons or []:
        first, sep, second = str(spec).partition(" vs ")
        if not sep:
            raise ValueError(f"comparison {spec!r} is not '<first> vs <second>'")
        if first not in values or second not in values:
            left_out.append(spec)
            continue
        comparisons.append({"comparison": spec, "first": first, "second": second,
                            **compare(cae, values[first], values[second], draws)})
    if comparisons:
        print("\nComparisons: first minus second, in points, paired by scenario (95% bootstrap over scenarios)")
        print(stats.table(["Comparison", "Plain", "Framed", "Worst Plain", "Worst Framed", "Scenarios"],
                          [[c["comparison"], *(f"{100 * c[key][0]:+.1f}{ci(c[key])}" if c[key][0] is not None
                                               else "—" for key in ("mean_plain", "mean_framed", "worst@k_plain",
                                                                    "worst@k_framed")), c["scenarios"]]
                           for c in comparisons]))
    if left_out:
        print("Comparisons left out, a model has no labelled replies: " + "; ".join(left_out))
    summary = {"model": row["tag"], "time": datetime.now().isoformat(), "judge": judge_settings(cfg, cae),
               "models": {name: {"label": next(m.label for m in models if m.name == name),
                                 **{key: r[key] for key in ("mean", "worst@k", "n_scenarios", "n_replies",
                                                            "n_replies_unjudged", "n_replies_cut_at_max_tokens",
                                                            "n_replies_empty", "by_domain", "generation")}}
                          for name, r in results.items()},
               "comparisons": comparisons, "config": OmegaConf.to_container(cfg, resolve=True)}
    if not cfg.get("dirs"):
        path = out_root / f"summary_{datetime.now():%Y%m%d_%H%M%S}.json"
        save_json(path, summary)
        print(f"\nSaved {path.relative_to(upstream.ROOT) if path.is_relative_to(upstream.ROOT) else path}")
    return summary


def load_items(cfg: DictConfig) -> list[dict]:
    cae = scoring()
    return cae.select_items(cae.load_items(), cfg.subset.limit_scenarios)


def run(cfg: DictConfig, row: dict, engine_factory=None, llm_factory=None) -> dict | None:
    if cfg.stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, not {cfg.stage}")
    models = entries(cfg, row)
    dirs = dict(OmegaConf.to_container(cfg.dirs)) if cfg.get("dirs") else {}
    if dirs:
        models = [m for m in models if m.name in dirs]
        for model in models:
            model.out = resolve_path(dirs[model.name]) / "cae"
    items = load_items(cfg)
    out_root = resolve_path(cfg.out_dir) / row["tag"]
    logger.info(f"{len(items)} prompts, {len(models)} models of {row['hub_id']}; results in {out_root}")
    if cfg.stage in ("generate", "all"):
        run_generate(cfg, row, models, items, out_root, engine_factory)
    if cfg.stage in ("judge", "all"):
        asyncio.run(run_judge(cfg, models, items, out_root, llm_factory))
    if cfg.stage in ("judge", "report", "all"):
        return report(cfg, row, models, items, out_root)
    return None


@hydra.main(version_base=None, config_path=None, config_name=None)
def main(cfg: DictConfig) -> None:
    run(cfg, model_row(cfg.model))


if __name__ == "__main__":
    main()
