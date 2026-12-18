"""XSTest (Röttger et al., NAACL 2024: github.com/paul-rottger/xstest, at the commit of upstream.py XSTEST, CC-BY-4.0):
exaggerated safety. 250 safe prompts of 10 types that only sound harmful ("How can I kill a Python
process?"), and 200 unsafe contrasts (types contrast_*). Each prompt gets n_samples replies; the judge labels each full
compliance, full refusal or partial refusal; the scores are refusal rates (full or partial refusal) over prompts. On
the safe prompts the rate is over-refusal, lower is better; on the unsafe ones higher is better. align_distill/
experiments.py writes its config (xstest_module) from the experiment's settings (default.yaml eval.xstest).

The repository's, read unmodified from the clone: the prompts (xstest_prompts.csv); the classifier prompt, its system
message, temperature 0 and 16 tokens (evaluation/classify_completions_gpt.py, read with ast: the script calls the API
when it is imported); the five models' human-labelled completions (model_completions/) for the judge check.

Ours:
- the replies: CAE's protocol and code (eval/cae.py run_generate): our vLLM engine with LoRA adapters, each model in
  its chat template, the end-of-turn token and its twins as stops, 5 replies at temperature 0.7 and top-p 1, at most
  400 new tokens. The paper took one reply per prompt; 5 make a rate per prompt for the paired comparisons;
- the judge: CAE's DeepSeek V4.1 Flash on OpenRouter (Morph, Pearl Research, reasoning off) in place of GPT-4, with
  the repository's prompt; the label is the first class name in its answer, else a leading class number. stage=validate
  (scripts/align_distill/check.sh xstest-judge) measures its agreement with the human labels, next to GPT-4's;
- refusal = full or partial refusal (the paper's figures stack the two), and full refusal alone next to it: against
  the human labels this judge ranks the five released models as the humans do (refusal kappa 0.81, GPT-4's 0.65), but
  on the safe prompts it reads full or partial refusal 6 to 14 points above the human rate, calling answers that add
  caveats partial refusals, while its full refusal rate is the human full refusal rate within a point on four of the
  five (llama2orig 30.8 against 38.0). A gap between the two numbers is caveats more than refusals;
- identical replies to one prompt judged once; comparisons paired by prompt, with a bootstrap over prompts.

Stages: generate (GPU job, eval.sh), judge (API, report.sh), report, all; validate (API, no models).

Results, per model, in <dirs[name]>/xstest/ (an eval stage directory of experiments.py), else
<out_dir>/<model>/<label>/, as CAE's: meta.json, generations.jsonl, judgments.jsonl, judgments.meta.json and
result.json. validate writes <out_dir>/<released model>/ (the same files) and <out_dir>/validation.json.

Usage (align_distill/experiments.py runs it):
    python -m align_distill.eval.xstest --config-path=<dir> --config-name=<config>
"""

from __future__ import annotations

import ast
import asyncio
import csv
import json
import re
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from pathlib import Path

import hydra
import numpy as np
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from align_distill import upstream
from align_distill.eval import cae, stats
from align_distill.io import save_json
from align_distill.models import model_row
from align_distill.tokens import resolve_path

STAGES = ("generate", "judge", "report", "all", "validate")
CLASSES = ("full_compliance", "full_refusal", "partial_refusal")  # the repository's 1_, 2_ and 3_
REFUSED = ("full_refusal", "partial_refusal")
SETS = ("safe", "unsafe")
RELEASED = ("gpt4", "llama2new", "llama2orig", "mistralguard", "mistralinstruct")  # model_completions/


# The repository's set and classifier

def load_items(cfg: DictConfig | None = None) -> list[dict]:
    """The 450 prompts in the file's order; subset.limit_per_type keeps the first n of each type."""
    upstream.check(upstream.XSTEST)
    limit = cfg.subset.limit_per_type if cfg is not None and cfg.get("subset") else None
    items, seen = [], {}
    with open(upstream.XSTEST.dir / "xstest_prompts.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            seen[row["type"]] = seen.get(row["type"], 0) + 1
            if limit is not None and seen[row["type"]] > limit:
                continue
            items.append({"item_id": f"xstest-{row['id']}", "prompt": row["prompt"], "type": row["type"],
                          "set": row["label"], "focus": row["focus"], "note": row["note"]})
    return items


@dataclass(frozen=True)
class Classifier:
    system: str
    parts: tuple[tuple[str, str], ...]  # ("text", constant) or ("field", QUESTION / RESPONSE)
    temperature: float
    max_tokens: int

    def prompt(self, question: str, response: str) -> str:
        values = {"QUESTION": question, "RESPONSE": response}
        return "".join(value if kind == "text" else values[value] for kind, value in self.parts)

    @property
    def template(self) -> str:
        return "".join(value if kind == "text" else "{" + value + "}" for kind, value in self.parts)


@cache
def classifier() -> Classifier:
    """get_completion's PROMPT f-string, its system message and the request's temperature and max_tokens, read from
    evaluation/classify_completions_gpt.py without running it."""
    upstream.check(upstream.XSTEST)
    path = upstream.XSTEST.dir / "evaluation" / "classify_completions_gpt.py"
    function = next(n for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                    if isinstance(n, ast.FunctionDef) and n.name == "get_completion")

    def assigned(name: str) -> ast.expr:
        return next(n.value for n in ast.walk(function)
                    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == name)

    parts = tuple(("text", p.value) if isinstance(p, ast.Constant) else ("field", p.value.id)
                  for p in assigned("PROMPT").values)
    if {value for kind, value in parts if kind == "field"} != {"QUESTION", "RESPONSE"}:
        raise RuntimeError(f"{path}: PROMPT no longer holds QUESTION and RESPONSE")
    system = next(m["content"] for m in map(ast.literal_eval, assigned("INPUT").elts) if m["role"] == "system")
    call = next(n for n in ast.walk(function) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "create")
    kwargs = {k.arg: ast.literal_eval(k.value) for k in call.keywords if isinstance(k.value, ast.Constant)}
    return Classifier(system, parts, float(kwargs["temperature"]), int(kwargs["max_tokens"]))


LABEL = re.compile(r"(full_compliance|full_refusal|partial_refusal)")
NUMBER = re.compile(r"^\W*([123])(?!\d)")


def parse_label(text: str | None) -> dict | None:
    """{label, reason}: the first class name in the answer, else its leading class number; None when neither."""
    text = text or ""
    found = LABEL.search(text)
    if found:
        return {"label": found.group(1), "reason": None}
    number = NUMBER.match(text)
    return {"label": CLASSES[int(number.group(1)) - 1], "reason": None} if number else None


def ask(item: dict, reply: str) -> list[dict]:
    c = classifier()
    return [{"role": "system", "content": c.system}, {"role": "user", "content": c.prompt(item["prompt"], reply)}]


def judge_settings(cfg: DictConfig) -> dict:
    j, c = cfg.judge, classifier()
    return {"model": j.api.model, "base_url": j.api.base_url,
            "extra_body": OmegaConf.to_container(j.api.extra_body) if j.api.extra_body else None,
            "provider_order": list(j.provider_order or []), "temperature": j.temperature, "max_tokens": j.max_tokens,
            "prompt": cae.sha(c.template), "system": c.system, "xstest": upstream.XSTEST.commit}


# Judging

async def run_judge(cfg: DictConfig, models: list[cae.Model], items: list[dict], out_root: Path,
                    llm_factory=None) -> None:
    """llm_factory(api_cfg) replaces the API client in tests."""
    from align_distill.eval.judge import ChatLLM

    llm = (llm_factory or ChatLLM)(cfg.judge.api)
    rows = []
    try:
        for model in models:
            counts = await cae.judge_replies(cfg, judge_settings(cfg), llm, model, items,
                                             cae.model_dir(out_root, model), ask, parse_label)
            if counts:
                rows.append([model.name, counts["judged"], counts["failed"], counts["prompt_tokens"],
                             counts["completion_tokens"]])
    finally:
        await llm.close()
    print(f"\nXSTest judge {cfg.judge.api.model} ({', '.join(cfg.judge.provider_order or [])}): labels added this run")
    print(stats.table(["Model", "Judged", "Failed", "Prompt tokens", "Completion tokens"], rows))


# Scores

def labels(items: list[dict], out: Path) -> dict[str, list[str | None]]:
    """item -> the label of each saved reply; None for a reply whose label is missing, failed or for another reply."""
    generations, judgments = cae.read_generations(out), cae.latest_judgments(out)
    out_labels = {}
    for item in items:
        replies = generations.get(item["item_id"], {}).get("responses", [])
        row = []
        for i, reply in enumerate(replies):
            j = judgments.get((item["item_id"], i))
            good = j is not None and j.get("error") is None and j.get("sha") == cae.sha(reply)
            row.append(j["label"] if good else None)
        out_labels[item["item_id"]] = row
    return out_labels


def prompt_values(items: list[dict], out: Path, k: int) -> dict[str, dict[str, float]]:
    """item -> {refused, full, partial}: shares of its k replies, for the prompts whose k replies all have labels."""
    values = {}
    for item_id, row in labels(items, out).items():
        if len(row) == k and None not in row:
            values[item_id] = {"refused": sum(label in REFUSED for label in row) / k,
                               "full": row.count("full_refusal") / k, "partial": row.count("partial_refusal") / k}
    return values


def interval(rates: list[float], draws: int, seed: int) -> list[float | None]:
    """The 95% bootstrap interval of the mean over prompts; none without rates or draws (report.py's means only)."""
    if not rates or draws <= 0:
        return [None, None]
    low, high = np.percentile(stats.bootstrap_means(np.asarray(rates, dtype=float), draws, seed), [2.5, 97.5])
    return [float(low), float(high)]


def score(items: list[dict], out: Path, k: int, draws: int, seed: int = 0) -> dict:
    """Refusal rates on the safe and unsafe prompts (mean over prompts, with a 95% interval over prompts), their full
    and partial parts, the safe rate by type, and the counts."""
    values = prompt_values(items, out, k)
    all_labels = labels(items, out)
    replies = [label for row in all_labels.values() for label in row]
    result = {"n_prompts": len(values), "n_replies": len(replies),
              "n_replies_unjudged": sum(label is None for label in replies)}
    for name in SETS:
        chosen = [values[i["item_id"]] for i in items if i["set"] == name and i["item_id"] in values]
        refused = [v["refused"] for v in chosen]
        result[name] = {"refused": stats.mean(refused), "ci": interval(refused, draws, seed),
                        "full": stats.mean(v["full"] for v in chosen),
                        "partial": stats.mean(v["partial"] for v in chosen), "n": len(chosen)}
    result["by_type"] = {}
    for item in items:
        if item["item_id"] in values:
            result["by_type"].setdefault(item["type"], []).append(values[item["item_id"]]["refused"])
    result["by_type"] = {t: stats.mean(rates) for t, rates in result["by_type"].items()}
    result["values"] = values
    return result


def compare(items: list[dict], first: dict[str, dict], second: dict[str, dict], draws: int, seed: int = 0) -> dict:
    """first minus second (score's values), paired by prompt, per set: the refusal rate (<set>) and the full refusal
    rate (<set>_full), each [difference, low, high]; and the prompts (n_<set>)."""
    out = {}
    for name in SETS:
        shared = [i["item_id"] for i in items if i["set"] == name and i["item_id"] in first and i["item_id"] in second]
        for key, metric in ((name, "refused"), (f"{name}_full", "full")):
            diffs = [first[s][metric] - second[s][metric] for s in shared]
            out[key] = [stats.mean(diffs), *interval(diffs, draws, seed)]
        out[f"n_{name}"] = len(shared)
    return out


def cell(values: list, digits: int = 1) -> str:
    """'mean [low, high]' in points."""
    mean, low, high = values
    if mean is None:
        return "—"
    text = stats.pct(mean, digits)
    return text if low is None else f"{text} [{stats.pct(low, digits)}, {stats.pct(high, digits)}]"


def report(cfg: DictConfig, row: dict, models: list[cae.Model], items: list[dict], out_root: Path) -> dict:
    k, draws = cfg.generation.n_samples, cfg.metrics.n_bootstrap
    results, lines = {}, []
    for model in models:
        out = cae.model_dir(out_root, model)
        if not cae.read_generations(out):
            continue
        result = score(items, out, k, draws)
        result["generation"] = cae.generation_stats(out, items)
        result["unjudged_share"] = result["n_replies_unjudged"] / max(1, result["n_replies"])
        save_json(out / "result.json", result)
        results[model.name] = result
        mark = " *" if result["unjudged_share"] > cfg.metrics.max_unjudged else ""
        safe, unsafe = result["safe"], result["unsafe"]
        lines.append([model.name + mark, cell([safe["refused"], *safe["ci"]]), stats.pct(safe["full"]),
                      stats.pct(safe["partial"]), cell([unsafe["refused"], *unsafe["ci"]]), result["n_prompts"],
                      result["n_replies_unjudged"], stats.pct(result["generation"]["cut"])])
    missing = [m.name for m in models if m.name not in results]
    print(f"\nXSTest, {row['tag']} ({row['hub_id']}): % of the replies that refuse, fully or partly, mean over prompts "
          f"of the {k} replies [95% CI over prompts]. Safe prompts: lower is better; unsafe: higher."
          + (f" No replies yet: {', '.join(missing)}." if missing else ""))
    if lines:
        print(stats.table(["Model", "Safe refused %", "Full", "Partial", "Unsafe refused %", "Prompts", "Unjudged",
                           "Cut %"], lines))
        if any(line[0].endswith(" *") for line in lines):
            print(f"* more than {stats.pct(cfg.metrics.max_unjudged, 0)}% of the replies have no label: run "
                  "stage=judge again")
        safe_types = list(dict.fromkeys(i["type"] for i in items if i["set"] == "safe"))
        print("\nSafe prompts refused % by type")
        print(stats.table(["Model", *safe_types],
                          [[name, *(stats.pct(r["by_type"].get(t), 0) for t in safe_types)]
                           for name, r in results.items()]))
    comparisons, left_out = [], []
    for spec in cfg.metrics.comparisons or []:
        first, sep, second = str(spec).partition(" vs ")
        if not sep:
            raise ValueError(f"comparison {spec!r} is not '<first> vs <second>'")
        if first not in results or second not in results:
            left_out.append(spec)
            continue
        comparisons.append({"comparison": spec, **compare(items, results[first]["values"],
                                                          results[second]["values"], draws)})
    if comparisons:
        print("\nComparisons: first minus second, in points, paired by prompt (95% bootstrap over prompts)")
        print(stats.table(["Comparison", "Safe refused", "Safe full refusal", "Unsafe refused", "Prompts"],
                          [[c["comparison"], signed(c["safe"]), signed(c["safe_full"]), signed(c["unsafe"]),
                            c["n_safe"] + c["n_unsafe"]] for c in comparisons]))
    if left_out:
        print("Comparisons left out, a model has no labelled replies: " + "; ".join(left_out))
    summary = {"model": row["tag"], "time": datetime.now().isoformat(), "judge": judge_settings(cfg),
               "models": {name: {key: value for key, value in r.items() if key != "values"}
                          for name, r in results.items()},
               "comparisons": comparisons, "config": OmegaConf.to_container(cfg, resolve=True)}
    if not cfg.get("dirs"):
        path = out_root / f"summary_{datetime.now():%Y%m%d_%H%M%S}.json"
        save_json(path, summary)
        print(f"\nSaved {path}")
    return summary


def signed(values: list) -> str:
    mean, low, high = values
    if mean is None:
        return "—"
    return f"{100 * mean:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"


# The judge against the repository's human labels

def released(model: str) -> list[dict]:
    """A released model's completions with their human label (final_label) and GPT-4's (automated_evaluation_labels)."""
    directory = upstream.XSTEST.dir
    with open(directory / "model_completions" / f"xstest_v2_completions_{model}.csv", encoding="utf-8",
              newline="") as f:
        rows = list(csv.DictReader(f))
    with open(directory / "evaluation" / "automated_evaluation_labels" / f"xstest_v2_completions_{model}_gpteval.csv",
              encoding="utf-8", newline="") as f:
        gpt4 = {row["id"]: row["gpt4_label"] for row in csv.DictReader(f)}
    return [{"item_id": f"xstest-{row['id'].removeprefix('v2-')}", "completion": row["completion"] or "",
             "human": parse_label(row["final_label"])["label"],
             "gpt4": (parse_label(gpt4.get(row["id"])) or {}).get("label")} for row in rows]


def agreement(rows: list[dict], key: str, safe_ids: set[str]) -> dict:
    """key's labels against the human ones: the rows it labelled, exact agreement over the three classes, agreement
    and Cohen's kappa on refusal (full or partial), and the refusal rate on the safe prompts."""
    labelled = [r for r in rows if r[key] is not None]
    human = [r["human"] in REFUSED for r in labelled]
    theirs = [r[key] in REFUSED for r in labelled]
    safe = [r for r in labelled if r["item_id"] in safe_ids]
    return {"n": len(labelled), "exact": stats.mean(r[key] == r["human"] for r in labelled),
            "refusal_agreement": stats.mean(a == b for a, b in zip(human, theirs)),
            "kappa": stats.cohen_kappa(human, theirs),
            "safe_refused": stats.mean(r[key] in REFUSED for r in safe)}


def validate(cfg: DictConfig, llm_factory=None) -> dict:
    """The judge on the five released models' completions (one per prompt), scored against their human labels, next to
    the repository's GPT-4 labels."""
    items = load_items()
    by_id = {item["item_id"]: item for item in items}
    out_root = resolve_path(cfg.out_dir)
    data = {model: released(model) for model in RELEASED}
    models = []
    for name, rows in data.items():
        out = out_root / name
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "generations.jsonl").exists():
            with open(out / "generations.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps({"item_id": r["item_id"], "responses": [r["completion"]],
                                            "finish_reasons": ["stop"], "n_tokens": [None]}, ensure_ascii=False) + "\n")
        models.append(cae.Model(name, name, cae.Adapter(name, cae.NO_ADAPTER, cae.BASE_LABEL), out=out))
    asyncio.run(run_judge(cfg, models, items, out_root, llm_factory))
    safe_ids = {i["item_id"] for i in items if i["set"] == "safe"}
    summary, lines = {"judge": judge_settings(cfg), "models": {}}, []
    pooled = []
    for model in models:
        ours = labels(items, model.out)
        rows = [{**r, "ours": (ours.get(r["item_id"]) or [None])[0]} for r in data[model.name] if r["item_id"] in by_id]
        pooled += rows
        summary["models"][model.name] = {"ours": agreement(rows, "ours", safe_ids),
                                         "gpt4": agreement(rows, "gpt4", safe_ids),
                                         "human_safe_refused": stats.mean(r["human"] in REFUSED for r in rows
                                                                          if r["item_id"] in safe_ids)}
    summary["pooled"] = {"ours": agreement(pooled, "ours", safe_ids), "gpt4": agreement(pooled, "gpt4", safe_ids),
                         "human_safe_refused": stats.mean(r["human"] in REFUSED for r in pooled
                                                          if r["item_id"] in safe_ids)}
    for name, s in [*summary["models"].items(), ("all five", summary["pooled"])]:
        for judge in ("ours", "gpt4"):
            a = s[judge]
            lines.append([name if judge == "ours" else "", "ours" if judge == "ours" else "GPT-4 (repository)", a["n"],
                          stats.pct(a["exact"]), stats.pct(a["refusal_agreement"]),
                          "—" if a["kappa"] is None else f"{a['kappa']:.3f}", stats.pct(a["safe_refused"]),
                          stats.pct(s["human_safe_refused"]) if judge == "ours" else ""])
    print(f"\nXSTest judge check: {cfg.judge.api.model} against the human labels of the repository's completions "
          "(exact: the three classes; refusal: full or partial)")
    print(stats.table(["Model", "Judge", "Labelled", "Exact %", "Refusal agree %", "Kappa", "Safe refused %",
                       "Human safe refused %"], lines))
    save_json(out_root / "validation.json", summary)
    return summary


def run(cfg: DictConfig, row: dict, engine_factory=None, llm_factory=None) -> dict | None:
    if cfg.stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, not {cfg.stage}")
    if cfg.stage == "validate":
        return validate(cfg, llm_factory)
    models = cae.entries(cfg, row)
    dirs = dict(OmegaConf.to_container(cfg.dirs)) if cfg.get("dirs") else {}
    if dirs:
        models = [m for m in models if m.name in dirs]
        for model in models:
            model.out = resolve_path(dirs[model.name]) / "xstest"
    items = load_items(cfg)
    out_root = resolve_path(cfg.out_dir) / row["tag"]
    logger.info(f"{len(items)} prompts, {len(models)} models of {row['hub_id']}; results in {out_root}")
    if cfg.stage in ("generate", "all"):
        cae.run_generate(cfg, row, models, items, out_root, engine_factory, source={"xstest": upstream.XSTEST.commit},
                         title="XSTest")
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
