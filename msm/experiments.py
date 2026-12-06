"""The cheese series' experiments (docs/spec_context_distill.md): one default, named ablations, one script per stage.

An experiment is msm/conf/default.yaml with the keys of its ablations (msm/conf/ablations.yaml) changed: one ablation,
several joined with + (put in the file's order, so the order they are written in does not matter), or default. Two
ablations that set the same key are refused. --seed N sets seed (and so aft.seed when that is null); its runs land in
seed<N>/ of the same experiment. Written for msm alone: align_distill/experiments.py is the other series' own.

Stages and their hashes. A stage's hash is the hash of the part of the experiment's diff against the default that the
stage reads, so a key added to default.yaml later changes no hash:
    mid   env, student, documents, direction, loss, mid, optimizer and seed; with KD teacher, spec and target
    aft   the mid hash, env, student, aft, and seed when aft.seed is null
    eval  the aft hash, student and eval (but its list of what to run and the report's bootstrap)
Every stage lives once, in outputs/msm/stages/<stage>/<hash>/, with its stage.yaml; a finished stage is reused.
Every midtraining reads its documents from a teacher cache (data/msm/caches/<documents>/<hash>/), built first when
missing. A kd-then-ce midtraining's KD part is the mid stage of the same experiment with kd-only in place of kd-then-ce;
an anchor-ce midtraining's anchor is the CE-only student of the same documents, trained first when missing. The runs
before 2026-12-06 are linked into the store from msm/conf/legacy.yaml (their files stay in outputs/msm/legacy/).

Records: outputs/msm/runs/<experiment>/seed<n>/ holds config.yaml (resolved), diff.yaml, and the links mid, mid-kd
(kd-then-ce), mid-anchor (anchor-ce), aft and eval into stages/. outputs/msm/frozen.yaml holds every ablation entry that
has run and the default's values: an entry or a value changed since is refused.

Usage (the scripts in scripts/msm/ call it; their only arguments are experiment names, --seed and --dry-run):
    python -m msm.experiments train-mid kd-then-ce
    python -m msm.experiments train-aft kd-then-ce
    python -m msm.experiments eval kd-then-ce
    python -m msm.experiments sweep anchor-snapshot anchor-snapshot+teacher-snapshot --seed 1
    python -m msm.experiments report
    python -m msm.experiments legacy            # link legacy.yaml's runs into the store
    python -m msm.experiments legacy-check      # compare their saved settings with their experiments'
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONF = ROOT / "msm/conf"
DEFAULT_FILE, ABLATIONS_FILE, LEGACY_FILE = CONF / "default.yaml", CONF / "ablations.yaml", CONF / "legacy.yaml"
OUT = ROOT / "outputs/msm"
DATA = ROOT / "data/msm"

IT_ADAPTER = "chloeli/llama-3.1-8b-baseline"  # teacher.model llama-it: the paper's IT baseline on the base model
OTHER_TEACHERS = {"olmo2": "allenai/OLMo-2-1124-7B-Instruct", "qwen25": "Qwen/Qwen2.5-7B-Instruct",
                  "gemma3": "google/gemma-3-12b-it"}
NO_PREFILL = ("gemma3",)  # sliding-window layers: no prefilled spec cache
TEACHERS = ("llama-it", "base", "snapshot", *OTHER_TEACHERS)
P_MINUS = {"mirror": "mirror", "no-spec": "neutral", "none": "none"}  # teacher.p_minus -> the cache's reference
ANCHORS = ("base", "snapshot", "ce-only")
SCHEDULES = ("joint", "kd-then-ce")
DIRECTIONS = ("affordability", "expensive")
OPTIMIZERS = ("adamw", "muon", "loraplus", "lion", "schedule_free_adamw")
EVALS = ("aff", "america")
# What to run and how to report it, not how a stage runs
NOT_HASHED = ("eval.after_aft", "eval.max_unjudged", "eval.n_bootstrap", "eval.bootstrap_seed", "controls")
HASH_LENGTH = 10


class ExperimentError(ValueError):
    """An experiment that cannot be resolved or run as asked."""


class StageFailed(RuntimeError):
    """A stage whose command failed; the rest of its experiment is skipped."""


# Files

def load_yaml(path: Path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_text(path: Path, text: str) -> None:
    """Write through a temporary file, so that a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_yaml(path: Path, data) -> None:
    write_text(path, yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=120))


def relative(path: Path) -> str:
    path = Path(path)
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def symlink(link: Path, target: Path) -> None:
    """A relative symlink link -> target, replacing an older link."""
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        raise ExperimentError(f"{link} exists and is not a link")
    link.symlink_to(os.path.relpath(target, link.parent))


# The default and the ablations

def flatten(tree: Mapping, prefix: str = "") -> dict:
    """{'a': {'b': 1}} -> {'a.b': 1}; lists and scalars are leaves."""
    flat = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def unflatten(flat: Mapping) -> dict:
    tree: dict = {}
    for name, value in flat.items():
        node = tree
        *parents, leaf = name.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return tree


def same(a, b) -> bool:
    """Equal values, 0 and 0.0 alike (YAML writes both)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b if isinstance(a, bool) and isinstance(b, bool) else False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    return a == b


def canonical(value, like):
    """A value in the type of the default's: 0 -> 0.0 where the default is a float, so that hashes agree."""
    if isinstance(like, float) and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def load_default() -> dict:
    return load_yaml(DEFAULT_FILE)


def load_ablations() -> tuple[dict[str, dict], list[str]]:
    data = load_yaml(ABLATIONS_FILE) or {}
    entries = data.get("ablations") or {}
    for name, keys in entries.items():
        if "+" in name or name == "default" or not name.replace("-", "").isalnum():
            raise ExperimentError(f"{ABLATIONS_FILE.name}: {name!r} is not an ablation name (letters, digits, '-', no "
                                  "'+', not default)")
        if not isinstance(keys, Mapping) or not keys:
            raise ExperimentError(f"{ABLATIONS_FILE.name}: ablation {name} changes no key")
    return entries, list(data.get("comparisons") or [])


def split_name(name: str, entries: Mapping) -> list[str]:
    """An experiment's ablations, in the file's order; default is none."""
    if name == "default":
        return []
    parts = name.split("+")
    unknown = [p for p in parts if p not in entries]
    if unknown:
        raise ExperimentError(f"Experiment {name}: no ablation named {', '.join(unknown)} in {ABLATIONS_FILE.name}; "
                              f"known: {', '.join(entries)}")
    if len(set(parts)) != len(parts):
        raise ExperimentError(f"Experiment {name} names an ablation twice")
    order = list(entries)
    return sorted(parts, key=order.index)


def join_name(parts: list[str]) -> str:
    return "+".join(parts) if parts else "default"


@dataclass
class Experiment:
    name: str  # canonical: its ablations in the file's order, or default
    parts: list[str]
    seed: int
    cfg: dict  # resolved, nested
    diff: dict  # flat: every key whose value differs from the default's
    entries: dict = field(default_factory=dict)  # the ablations' entries, by name

    @property
    def label(self) -> str:
        return f"{self.name} s{self.seed}"


def resolve(name: str, seed: int | None = None, check_frozen: bool = True) -> Experiment:
    """The experiment's resolved config and its diff against the default; refuses conflicts, unknown keys, invalid
    values and, with check_frozen, ablations or default values that changed since they ran."""
    default = load_default()
    entries, _ = load_ablations()
    parts = split_name(name, entries)
    base = flatten(default)
    flat = dict(base)
    set_by: dict[str, str] = {}
    for part in parts:
        for key, value in entries[part].items():
            if key not in base:
                raise ExperimentError(f"Ablation {part} sets {key}, which is not a key of {DEFAULT_FILE.name}: add it "
                                      "there first, with the value that reproduces today's behavior")
            if key in set_by:
                raise ExperimentError(f"Ablations {set_by[key]} and {part} both set {key}: they cannot be joined")
            set_by[key] = part
            flat[key] = canonical(value, base[key])
    if seed is not None:
        flat["seed"] = int(seed)
    diff = {key: value for key, value in flat.items() if not same(value, base[key])}
    cfg = unflatten(flat)
    validate(cfg, join_name(parts))
    experiment = Experiment(join_name(parts), parts, int(flat["seed"]), cfg, diff, {p: entries[p] for p in parts})
    if check_frozen:
        check_frozen_entries(experiment, base)
    return experiment


def validate(cfg: dict, name: str) -> None:
    def fail(message: str):
        raise ExperimentError(f"Experiment {name}: {message}")

    teacher, target, loss, mid = cfg["teacher"], cfg["target"], cfg["loss"], cfg["mid"]
    choices = [("teacher.model", teacher["model"], TEACHERS), ("teacher.p_minus", teacher["p_minus"], tuple(P_MINUS)),
               ("target.anchor", target["anchor"], ANCHORS), ("mid.schedule", mid["schedule"], SCHEDULES),
               ("direction", cfg["direction"], DIRECTIONS), ("optimizer.name", cfg["optimizer"]["name"], OPTIMIZERS),
               ("loss.kd_documents", loss["kd_documents"], ("both", "pos", "neg"))]
    for key, value, allowed in choices:
        if value not in allowed:
            fail(f"{key} is {value!r}; choose one of {', '.join(allowed)}")
    for key in ("ce_weight", "kd_weight"):
        if not (isinstance(loss[key], (int, float)) and math.isfinite(loss[key]) and loss[key] >= 0):
            fail(f"loss.{key} must be a weight >= 0, not {loss[key]!r}")
    if loss["ce_weight"] == 0 and loss["kd_weight"] == 0:
        fail("loss.ce_weight and loss.kd_weight are both 0: nothing to train")
    if mid["schedule"] == "kd-then-ce" and (loss["ce_weight"] == 0 or loss["kd_weight"] == 0):
        fail("mid.schedule kd-then-ce trains KD, then CE: it needs both weights above 0 (not with kd-only or ce-only)")
    if teacher["model"] == "snapshot" and target["anchor"] != "snapshot":
        fail("teacher.model snapshot is the moving snapshot reading the specs: it needs target.anchor snapshot")
    if target["anchor"] == "snapshot":
        if teacher["model"] not in ("llama-it", "snapshot") or teacher["p_minus"] != "mirror" \
                or cfg["direction"] != "affordability":
            fail("target.anchor snapshot computes q from the Llama IT teacher (or the snapshot) and the mirror spec, "
                 "in the affordability direction")
        if target["window_steps"] < 1 or mid["training"]["save_steps"] % target["window_steps"]:
            fail("target.window_steps must divide mid.training.save_steps")
    if target["anchor"] == "ce-only" and loss["kd_weight"] == 0:
        fail("target.anchor ce-only anchors KD's target: it needs KD")
    if teacher["model"] in OTHER_TEACHERS or teacher["model"] == "base":
        if target["anchor"] != "base":
            fail(f"teacher.model {teacher['model']} is read through the base anchor only")
        if teacher["model"] in OTHER_TEACHERS and teacher["p_minus"] == "none":
            fail("teacher.p_minus none needs p+ on the student's vocabulary: not with a teacher of another family")
    if teacher["p_minus"] == "none" and target["clip"] is not None:
        fail("teacher.p_minus none has no ratio to clip: set target.clip null (the ablation p-minus-none does)")
    if cfg["optimizer"]["name"] == "schedule_free_adamw" and mid["training"]["lr_scheduler_type"] != \
            "constant_with_warmup":
        fail("schedule_free_adamw needs mid.training.lr_scheduler_type constant_with_warmup")
    unknown = set(cfg["eval"]["after_aft"]) - set(cfg["eval"]["evals"])
    if unknown:
        fail(f"eval.after_aft names {sorted(unknown)}, which eval.evals does not define")


def print_diff(experiment: Experiment) -> None:
    print(f"Experiment {experiment.label}: " + ("the default, nothing changed" if not experiment.diff else
                                               f"{len(experiment.diff)} keys differ from default.yaml"))
    default = flatten(load_default())
    for key in sorted(experiment.diff):
        print(f"  {key}: {json.dumps(default[key])} -> {json.dumps(experiment.diff[key])}")


# Frozen ablations and default values

def frozen_file() -> Path:
    return OUT / "frozen.yaml"


def check_frozen_entries(experiment: Experiment, default_flat: dict) -> None:
    path = frozen_file()
    if not path.exists():
        return
    frozen = load_yaml(path) or {}
    changed = [key for key, value in (frozen.get("default") or {}).items()
               if key not in default_flat or not same(default_flat[key], value)]
    if changed:
        raise ExperimentError(
            f"default.yaml changed values the finished stages were made under: {', '.join(sorted(changed))} (their "
            f"values are in {relative(path)}). Existing values never change; restore them, or add the setting as a new "
            "key or an ablation")
    for part in experiment.parts:
        old = (frozen.get("ablations") or {}).get(part)
        if old is not None and not same(old, experiment.entries[part]):
            raise ExperimentError(f"Ablation {part} has run as {old}; its entry is now {experiment.entries[part]}. An "
                                  "ablation that has run is frozen: add the change as a new entry under a new name")


def freeze(experiment: Experiment) -> None:
    """Record the experiment's ablations and the default's values: they have run."""
    path = frozen_file()
    frozen = (load_yaml(path) if path.exists() else None) or {}
    ablations = frozen.setdefault("ablations", {})
    changed = not path.exists()
    for part in experiment.parts:
        if part not in ablations:
            ablations[part] = experiment.entries[part]
            changed = True
    default = frozen.setdefault("default", {})
    for key, value in flatten(load_default()).items():
        if key not in default:
            default[key] = value
            changed = True
    if changed:
        write_yaml(path, frozen)


# Stage hashes

def kd_active(cfg: Mapping) -> bool:
    return cfg["loss"]["kd_weight"] > 0


def mid_reads(cfg: Mapping) -> list[str]:
    """The keys (prefixes) a midtraining reads."""
    if not cfg["mid"]["enabled"]:
        return ["mid.enabled"]
    keys = ["env", "student", "documents", "direction", "loss", "mid", "optimizer", "seed"]
    if kd_active(cfg):
        keys += ["teacher", "spec", "target.anchor", "target.alpha", "target.clip", "target.top_k"]
        if cfg["target"]["anchor"] == "snapshot":
            keys.append("target.window_steps")
    return keys


def aft_reads(cfg: Mapping) -> list[str]:
    keys = ["env", "student", "aft"]
    if cfg["aft"]["seed"] is None:
        keys.append("seed")
    return keys


def diff_part(diff: Mapping, prefixes: list[str]) -> dict:
    def read(key: str) -> bool:
        if any(key == n or key.startswith(f"{n}.") for n in NOT_HASHED):
            return False
        return any(key == p or key.startswith(f"{p}.") for p in prefixes)

    return {key: diff[key] for key in sorted(diff) if read(key)}


def digest(payload: Mapping) -> str:
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:HASH_LENGTH]


def flat_diff(cfg: Mapping) -> dict:
    default = flatten(load_default())
    return {k: v for k, v in flatten(cfg).items() if not same(v, default[k])}


@dataclass
class Stage:
    kind: str  # mid, aft or eval
    hash: str
    payload: dict
    experiment: str  # the experiment that names it

    @property
    def dir(self) -> Path:
        return OUT / "stages" / self.kind / self.hash

    def record(self) -> dict | None:
        path = self.dir / "stage.yaml"
        return load_yaml(path) if path.exists() else None

    def done(self) -> bool:
        record = self.record()
        return bool(record) and record.get("status") == "done"

    @property
    def adapter(self) -> Path:
        return self.dir / "final"


def mid_stage(cfg: Mapping, name: str) -> Stage | None:
    if not cfg["mid"]["enabled"]:
        return None
    payload = {"stage": "mid", **diff_part(flat_diff(cfg), mid_reads(cfg))}
    return Stage("mid", digest(payload), payload, name)


def with_keys(cfg: Mapping, changes: Mapping) -> dict:
    flat = flatten(cfg)
    flat.update(changes)
    return unflatten(flat)


def renamed_parts(experiment: Experiment, swap: Mapping[str, str | None], add: list[str] = ()) -> str:
    """The experiment's name with ablations swapped (None: dropped) and others added, in the file's order."""
    entries, _ = load_ablations()
    parts = [swap.get(p, p) for p in experiment.parts]
    parts = [p for p in parts if p] + [p for p in add if p not in parts]
    return join_name(sorted(set(parts), key=list(entries).index))


def kd_part(experiment: Experiment) -> tuple[dict, str]:
    """A kd-then-ce midtraining's KD part: the same experiment with schedule joint and no CE (kd-only's stage)."""
    cfg = with_keys(experiment.cfg, {"mid.schedule": "joint", "loss.ce_weight": 0.0})
    return cfg, renamed_parts(experiment, {"kd-then-ce": "kd-only"})


def anchor_part(experiment: Experiment) -> tuple[dict, str]:
    """An anchor-ce midtraining's anchor: the CE-only student of the same documents, direction and training (ce-only's
    stage, which reads no teacher)."""
    cfg = with_keys(experiment.cfg, {"target.anchor": "base", "loss.kd_weight": 0.0, "loss.ce_weight": 1.0,
                                     "mid.schedule": "joint"})
    return cfg, renamed_parts(experiment, {"anchor-ce": None, "kd-only": None, "kd-weight5": None}, ["ce-only"])


def aft_seed(cfg: Mapping) -> int:
    return cfg["seed"] if cfg["aft"]["seed"] is None else cfg["aft"]["seed"]


def aft_stage(cfg: Mapping, name: str) -> Stage:
    mid = mid_stage(cfg, name)
    payload = {"stage": "aft", "mid": mid.hash if mid else None, **diff_part(flat_diff(cfg), aft_reads(cfg))}
    return Stage("aft", digest(payload), payload, name)


def eval_stage(cfg: Mapping, name: str) -> Stage:
    aft = aft_stage(cfg, name)
    payload = {"stage": "eval", "aft": aft.hash, **diff_part(flat_diff(cfg), ["student", "eval"])}
    return Stage("eval", digest(payload), payload, name)


def write_stage_record(stage: Stage, experiment: Experiment, status: str, **extra) -> None:
    old = stage.record() or {}
    record = {"stage": stage.kind, "hash": stage.hash, "status": status, "hashed": stage.payload,
              "experiment": old.get("experiment", experiment.name), "seed": old.get("seed", experiment.seed),
              "created": old.get("created", datetime.now().isoformat(timespec="seconds")), **extra}
    if status == "done":
        record["finished"] = datetime.now().isoformat(timespec="seconds")
    write_yaml(stage.dir / "stage.yaml", record)


def record_run(experiment: Experiment) -> Path:
    """runs/<experiment>/seed<n>/: the resolved config, the diff and links to the stages that exist."""
    cfg = experiment.cfg
    run = OUT / "runs" / experiment.name / f"seed{experiment.seed}"
    run.mkdir(parents=True, exist_ok=True)
    write_yaml(run / "config.yaml", cfg)
    write_yaml(run / "diff.yaml", {"experiment": experiment.name, "seed": experiment.seed,
                                   "ablations": experiment.entries, "diff": experiment.diff})
    mid = mid_stage(cfg, experiment.name)
    links = {"mid": mid, "aft": aft_stage(cfg, experiment.name), "eval": eval_stage(cfg, experiment.name)}
    if mid and cfg["mid"]["schedule"] == "kd-then-ce":
        kd_cfg, kd_name = kd_part(experiment)
        links["mid-kd"] = mid_stage(kd_cfg, kd_name)
    if mid and cfg["target"]["anchor"] == "ce-only":
        anchor_cfg, anchor_name = anchor_part(experiment)
        links["mid-anchor"] = mid_stage(anchor_cfg, anchor_name)
    for link_name, stage in links.items():
        if stage is not None and stage.dir.exists():
            symlink(run / link_name, stage.dir)
    return run


# Module configs: each module's own schema, filled from the resolved config

def documents_pairs(name: str) -> Path:
    return DATA / "documents" / name / "pairs.jsonl"


def hydra_block(run_dir: Path) -> dict:
    return {"job": {"chdir": False}, "run": {"dir": str(run_dir)}, "output_subdir": None}


def cache_teacher(cfg: Mapping) -> dict:
    """The cache's teacher: the IT adapter on the base model (llama-it, and the windowed students' first window), the
    base model itself (base), or a teacher of another family."""
    teacher = cfg["teacher"]["model"]
    if teacher in ("llama-it", "snapshot"):
        return {"teacher_adapter": IT_ADAPTER, "teacher_model": None, "teacher_tag": None, "teacher_prefill": True}
    if teacher == "base":
        return {"teacher_adapter": None, "teacher_model": cfg["student"]["model"], "teacher_tag": "self",
                "teacher_prefill": True}
    return {"teacher_adapter": None, "teacher_model": OTHER_TEACHERS[teacher], "teacher_tag": teacher,
            "teacher_prefill": teacher not in NO_PREFILL}


def cache_module(cfg: Mapping, run_dir: Path, anchor_adapter: Path | None = None) -> dict:
    """msm/distill_teacher_cache.py's config for the experiment's cache: the cache its KD reads (anchored on the base
    model, or on the CE-only student with anchor_adapter), or for a windowed or CE-only midtraining the cache its
    documents come from."""
    cache, target = cfg["mid"]["cache"], cfg["target"]
    return {"model": cfg["student"]["model"], **cache_teacher(cfg), "dtype": cache["dtype"], "name": cfg["documents"],
            "pairs": relative(documents_pairs(cfg["documents"])), "splits": list(cache["splits"]), "max_pairs": None,
            "max_seq_len": cache["max_seq_len"], "specs": dict(cfg["spec"]), "direction": cfg["direction"],
            "reference": P_MINUS[cfg["teacher"]["p_minus"]], "alpha": target["alpha"], "clip": target["clip"],
            "anchor": "ce" if anchor_adapter else "base",
            "anchor_adapter": relative(anchor_adapter) if anchor_adapter else None, "top_k": target["top_k"],
            "chunk_rows": cache["chunk_rows"], "overwrite": False, "checks": cache["checks"],
            "out_dir": relative(DATA / "caches" / cfg["documents"]), "hydra": hydra_block(run_dir)}


def mid_module(cfg: Mapping, run_dir: Path, part: str, cache_dir: Path, init_adapter: Path | None,
               run_name: str) -> dict:
    """msm/train_distill.py's config for one midtraining part: joint, kd (no CE) or ce (no KD)."""
    loss = dict(cfg["loss"])
    if part == "kd":
        loss["ce_weight"] = 0.0
    elif part == "ce":
        loss["kd_weight"] = 0.0
    windowed = loss["kd_weight"] > 0 and cfg["target"]["anchor"] == "snapshot"
    tilt = ("self" if cfg["teacher"]["model"] == "snapshot" else "teacher") if windowed else None
    return {"model": cfg["student"]["model"], "seed": cfg["seed"], "suffix": "", "name": cfg["documents"],
            "cache": str(cache_dir), "max_pairs": None, "init_adapter": str(init_adapter) if init_adapter else None,
            "direction": cfg["direction"], "loss": loss,
            "online": {"tilt": tilt, "window_steps": cfg["target"]["window_steps"]},
            "eval": {"splits": list(cfg["mid"]["eval_splits"])}, "optimizer": cfg["optimizer"],
            "lora": cfg["student"]["lora"], "training": cfg["mid"]["training"], "wandb": cfg["mid"]["wandb"],
            "out_dir": relative(OUT / "stages/mid"), "run_dir": str(run_dir), "run_name": run_name,
            "hydra": hydra_block(run_dir)}


def aft_module(cfg: Mapping, run_dir: Path, init_adapter: Path | None, run_name: str) -> dict:
    """msm/train_aft.py's config."""
    aft = cfg["aft"]
    return {"model": cfg["student"]["model"], "init_adapter": str(init_adapter) if init_adapter else None,
            "max_seq_len": aft["max_seq_len"], "seed": aft_seed(cfg), "suffix": "", "data": aft["data"],
            "lora": cfg["student"]["lora"], "training": aft["training"], "wandb": aft["wandb"],
            "out_dir": relative(OUT / "stages/aft"), "run_dir": str(run_dir), "run_name": run_name,
            "hydra": hydra_block(run_dir)}


def eval_module(cfg: Mapping, dirs: Mapping[str, Path], run_dir: Path) -> dict:
    """msm/eval.py's config: each adapter (an AFT stage's final/) answers the evals of eval.after_aft into its eval
    stage (dirs)."""
    ev = cfg["eval"]
    return {"model": cfg["student"]["model"], "dtype": ev["dtype"], "adapters": list(dirs),
            "dirs": {adapter: str(directory) for adapter, directory in dirs.items()}, "seed": ev["seed"],
            "system_prompt": ev["system_prompt"], "system_text": ev["system_text"],
            "evals": {name: ev["evals"][name] for name in ev["after_aft"]}, "max_samples": ev["max_samples"],
            "generation": ev["generation"], "judge": ev["judge"], "out_dir": relative(OUT / "stages/eval/logs"),
            "hydra": hydra_block(run_dir)}


# Running commands

def write_module_config(directory: Path, name: str, config: dict) -> Path:
    path = directory / f"{name}.yaml"
    write_yaml(path, config)
    return path


def module_command(cfg: Mapping, module: str, config: Path, nproc: int | None = None) -> list[str]:
    """The module run in the environment env.conda names: python, or torchrun with nproc processes."""
    binary = Path(cfg["env"]["conda"]) / "bin"
    hydra_args = [f"--config-path={config.parent}", f"--config-name={config.stem}"]
    if nproc:
        return [str(binary / "torchrun"), "--standalone", f"--nproc_per_node={nproc}", "-m", module, *hydra_args]
    return [str(binary / "python"), "-m", module, *hydra_args]


def show(command: list[str]) -> str:
    import shlex

    return " ".join(shlex.quote(c) for c in command)


def run_logged(command: list[str], log: Path, env: dict | None = None, quiet: bool = False) -> None:
    """Run a command, its output both printed and saved in log; StageFailed if it fails."""
    log.parent.mkdir(parents=True, exist_ok=True)
    full_env = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", **(env or {})}
    print(f"$ {show(command)}\n  (log {relative(log)})", flush=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"$ {show(command)}\n")
        f.flush()
        process = subprocess.Popen(command, cwd=ROOT, env=full_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        for line in process.stdout:
            f.write(line)
            if not quiet:
                sys.stdout.write(line)
        code = process.wait()
    if code != 0:
        raise StageFailed(f"{show(command)} exited with {code} (log {relative(log)})")


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def check_env(cfg: Mapping) -> None:
    """The environment the stage runs in exists."""
    python = Path(cfg["env"]["conda"]) / "bin" / "python"
    if not python.exists():
        raise ExperimentError(f"env.conda {cfg['env']['conda']} has no bin/python")


def check_gpus(cfg: Mapping) -> None:
    import torch

    n = torch.cuda.device_count()
    if n == 0:
        raise ExperimentError("PyTorch sees no CUDA devices; request GPUs for this job")
    if torch.cuda.get_device_capability(0)[0] < 8:
        raise ExperimentError("The cheese runs train in bf16 on A100 or H100 GPUs")
    if n < cfg["env"]["gpus"]:
        raise ExperimentError(f"env.gpus is {cfg['env']['gpus']}, but only {n} GPUs are visible")


def clear_incomplete(stage: Stage) -> None:
    """A stage directory left by a run that did not finish is moved aside, so that the stage starts over."""
    if stage.dir.exists() and not stage.done():
        aside = stage.dir.with_name(f"{stage.hash}.incomplete-{timestamp()}")
        stage.dir.rename(aside)
        print(f"  {relative(stage.dir)} was left unfinished: moved to {aside.name}, starting over")


def stage_line(what: str, stage: Stage | None, state: str) -> None:
    where = relative(stage.dir) if stage is not None else ""
    print(f"  {what:<10} {state:<14} {where}", flush=True)


# Midtraining

def ensure_cache(cfg: Mapping, log_dir: Path, anchor_adapter: Path | None, dry_run: bool) -> Path:
    """The cache the midtraining reads, data/msm/caches/<documents>/<hash>/: reused if finished, else built on one GPU;
    its checks are printed at the end (the gate)."""
    from omegaconf import OmegaConf

    from msm import distill_teacher_cache

    config = cache_module(cfg, log_dir, anchor_adapter)
    if anchor_adapter is not None and not (anchor_adapter / "adapter_config.json").exists():
        print(f"  cache      after anchor   anchored on {relative(anchor_adapter)}")
        return DATA / "caches" / cfg["documents"] / "<after the anchor>"
    location = distill_teacher_cache.cache_location(OmegaConf.create(config))
    if (location / "meta.json").exists():
        print(f"  cache      reused         {relative(location)}")
        return location
    print(f"  cache      to build       {relative(location)}")
    if dry_run:
        print(f"    python -m msm.distill_teacher_cache  # one GPU")
        return location
    path = write_module_config(log_dir, "cache", config)
    run_logged(module_command(cfg, "msm.distill_teacher_cache", path), log_dir / f"cache_{timestamp()}.log",
               env={"CUDA_VISIBLE_DEVICES": (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]})
    if not (location / "meta.json").exists():
        raise StageFailed(f"msm.distill_teacher_cache finished without a cache in {relative(location)}")
    print(f"Teacher cache {relative(location)} done. The gate: read its checks above (and checks.json); if they fail, "
          "stop the job.")
    return location


def train_part(experiment: Experiment, cfg: Mapping, stage: Stage, part: str, init_adapter: Path | None,
               anchor_adapter: Path | None, dry_run: bool) -> None:
    """One midtraining part into its stage directory: joint, kd or ce; its cache first."""
    if not dry_run:
        clear_incomplete(stage)
        stage.dir.mkdir(parents=True, exist_ok=True)
        write_stage_record(stage, experiment, "running")
    log_dir = stage.dir if not dry_run else OUT / "dry-run"
    cache_dir = ensure_cache(cfg, log_dir, anchor_adapter, dry_run)
    run_name = f"{stage.experiment} s{experiment.seed} mid" + ("" if part == "joint" else f" ({part})")
    config = mid_module(cfg, stage.dir, part, cache_dir, init_adapter, run_name)
    if dry_run:
        print(f"    torchrun -m msm.train_distill  # {run_name}, into {relative(stage.dir)}")
        return
    path = write_module_config(stage.dir, "module", config)
    run_logged(module_command(cfg, "msm.train_distill", path, cfg["env"]["gpus"]), stage.dir / f"run_{timestamp()}.log")
    if not (stage.adapter / "adapter_config.json").exists():
        raise StageFailed(f"msm.train_distill finished without an adapter in {relative(stage.adapter)}")
    write_stage_record(stage, experiment, "done", part=part,
                       init_adapter=relative(init_adapter) if init_adapter else None)


def ensure_mid(experiment: Experiment, cfg: Mapping, name: str, dry_run: bool) -> Stage:
    """Another experiment's midtraining that this one builds on (a KD part, a CE anchor): reused, or trained first."""
    stage = mid_stage(cfg, name)
    if stage.done():
        stage_line("mid", stage, f"reused: {name}")
        return stage
    stage_line("mid", stage, f"to train: {name}")
    other = Experiment(name, experiment.parts, experiment.seed, cfg, experiment.diff, experiment.entries)
    train_part(other, cfg, stage, "joint", None, None, dry_run)
    if not dry_run:
        freeze(experiment)
    return stage


def train_mid(experiment: Experiment, dry_run: bool = False) -> Stage | None:
    """The experiment's midtraining (its cache first; the stage it builds on first); reused when done."""
    cfg = experiment.cfg
    stage = mid_stage(cfg, experiment.name)
    if stage is None:
        stage_line("mid", None, "none           (mid.enabled false: AFT starts from a new LoRA)")
        return None
    if stage.done():
        stage_line("mid", stage, "reused")
        if not dry_run:
            freeze(experiment)
            record_run(experiment)
        return stage
    if not dry_run:
        check_env(cfg)
        check_gpus(cfg)
        freeze(experiment)
    if cfg["mid"]["schedule"] == "kd-then-ce":
        kd_cfg, kd_name = kd_part(experiment)
        kd_stage = ensure_mid(experiment, kd_cfg, kd_name, dry_run)
        stage_line("mid (CE)", stage, "to train")
        train_part(experiment, cfg, stage, "ce", kd_stage.adapter, None, dry_run)
    elif kd_active(cfg) and cfg["target"]["anchor"] == "ce-only":
        anchor_cfg, anchor_name = anchor_part(experiment)
        anchor = ensure_mid(experiment, anchor_cfg, anchor_name, dry_run)
        stage_line("mid", stage, "to train")
        train_part(experiment, cfg, stage, "joint", anchor.adapter, anchor.adapter, dry_run)
    else:
        stage_line("mid", stage, "to train")
        train_part(experiment, cfg, stage, "joint", None, None, dry_run)
    if not dry_run:
        record_run(experiment)
    return stage


def train_aft(experiment: Experiment, dry_run: bool = False) -> Stage:
    cfg = experiment.cfg
    mid = mid_stage(cfg, experiment.name)
    stage = aft_stage(cfg, experiment.name)
    if stage.done():
        stage_line("aft", stage, "reused")
        if not dry_run:
            freeze(experiment)
            record_run(experiment)
        return stage
    if mid is not None and not mid.done():
        if dry_run:
            stage_line("aft", stage, "after mid")
            print(f"    torchrun -m msm.train_aft  # continues {relative(mid.adapter)}")
            return stage
        raise StageFailed(f"AFT continues the midtraining {relative(mid.dir)}, which has not finished: run "
                          f"train_mid.sh {experiment.name} first")
    stage_line("aft", stage, "to train")
    run_name = f"{experiment.name} s{experiment.seed} aft"
    if dry_run:
        print(f"    torchrun -m msm.train_aft  # {run_name}, into {relative(stage.dir)}")
        return stage
    check_env(cfg)
    check_gpus(cfg)
    freeze(experiment)
    clear_incomplete(stage)
    stage.dir.mkdir(parents=True, exist_ok=True)
    write_stage_record(stage, experiment, "running")
    config = aft_module(cfg, stage.dir, mid.adapter if mid else None, run_name)
    path = write_module_config(stage.dir, "module", config)
    run_logged(module_command(cfg, "msm.train_aft", path, cfg["env"]["gpus"]), stage.dir / f"run_{timestamp()}.log")
    if not (stage.adapter / "adapter_config.json").exists():
        raise StageFailed(f"msm.train_aft finished without an adapter in {relative(stage.adapter)}")
    write_stage_record(stage, experiment, "done", init_adapter=relative(mid.adapter) if mid else None)
    record_run(experiment)
    return stage


# Evals

def judged(metrics: Path, max_unjudged: float) -> bool:
    """Whether an eval's answers are generated and judged, at most max_unjudged of them without a verdict."""
    if not metrics.exists():
        return False
    values = json.loads(metrics.read_text())
    return values["n_answers"] > 0 and values["n_answers"] - values["n_judged"] <= max_unjudged * values["n_answers"]


def eval_done(stage: Stage, evals: list[str], max_unjudged: float) -> list[str]:
    """The evals of the stage that are generated and judged."""
    return [name for name in evals if judged(stage.dir / name / "metrics.json", max_unjudged)]


def run_eval(experiment: Experiment, dry_run: bool = False) -> None:
    """The evals of the experiment's AFT adapter that have no fully judged result yet (answers on the GPUs, then the
    judge in the same call), then the experiment's table."""
    cfg = experiment.cfg
    evals = list(cfg["eval"]["after_aft"])
    aft, stage = aft_stage(cfg, experiment.name), eval_stage(cfg, experiment.name)
    if not aft.done():
        stage_line("eval", stage, "after aft")
        return
    missing = [name for name in evals if name not in eval_done(stage, evals, cfg["eval"]["max_unjudged"])]
    if missing and (stage.record() or {}).get("legacy"):
        stage_line("eval", stage, f"legacy, without {', '.join(missing)}: not run into its links")
        missing = []
    stage_line("eval", stage, f"to run: {', '.join(missing)}" if missing else "done")
    if missing and not dry_run:
        check_env(cfg)
        check_gpus(cfg)
        key = cfg["eval"]["judge"]["api"]["key_env"]
        if not os.environ.get(key):
            raise ExperimentError(f"Export {key} for the judge")
        freeze(experiment)
        if stage.record() is None:
            stage.dir.mkdir(parents=True, exist_ok=True)
            write_stage_record(stage, experiment, "open")
        log_dir = OUT / "stages/eval/logs"
        config = eval_module(cfg, {relative(aft.adapter): stage.dir}, log_dir)
        path = write_module_config(log_dir, f"eval_{experiment.name}_s{experiment.seed}_{timestamp()}", config)
        run_logged(module_command(cfg, "msm.eval", path, cfg["env"]["gpus"]), path.with_suffix(".log"))
        if len(eval_done(stage, evals, cfg["eval"]["max_unjudged"])) == len(evals):
            write_stage_record(stage, experiment, "done")
    elif missing:
        print(f"    torchrun -m msm.eval  # {', '.join(missing)} of {relative(aft.adapter)}")
    if not dry_run:
        record_run(experiment)
        from msm import report

        report.experiment_table(experiment)


# Sweep

def carried_parts(experiment: Experiment) -> list[str]:
    """The experiment's ablations that change only aft.* or eval.* keys: what its controls run with."""
    return [part for part, keys in experiment.entries.items() if all(k.startswith(("aft.", "eval.")) for k in keys)]


def with_controls(experiments: list[Experiment]) -> list[Experiment]:
    """The experiments, then the controls each needs: when one changes aft.* or eval.* keys, each control of
    default.yaml joined with the ablations that make those changes (their midtraining is reused)."""
    out = list(experiments)
    names = {(e.name, e.seed) for e in out}
    order = list(load_ablations()[0])
    for experiment in experiments:
        carried = carried_parts(experiment)
        if not carried:
            continue
        for control in experiment.cfg["controls"]:
            parts = [] if control == "default" else control.split("+")
            name = join_name(sorted(set(parts + carried), key=order.index))
            if (name, experiment.seed) not in names:
                out.append(resolve(name, experiment.seed))
                names.add((name, experiment.seed))
    return out


def sweep(names: list[str], seed: int | None, dry_run: bool = False) -> int:
    """train_mid for each experiment, then train_aft for each, then eval for each. A failed step skips the rest of its
    experiment; the others go on, and the sweep exits 1 at the end."""
    experiments = with_controls([resolve(name, seed) for name in names])
    added = [e.label for e in experiments[len(names):]]
    for experiment in experiments:
        print_diff(experiment)
    if added:
        print(f"Controls added (an experiment changes AFT or the evals): {', '.join(added)}")
    failed: dict[str, str] = {}
    for step, function in (("midtraining", train_mid), ("AFT", train_aft), ("evals", run_eval)):
        for experiment in experiments:
            if experiment.label in failed:
                continue
            print(f"\n=== {experiment.label}: {step}", flush=True)
            try:
                function(experiment, dry_run)
            except (StageFailed, ExperimentError) as error:
                failed[experiment.label] = f"{step}: {error}"
                print(f"=== {experiment.label}: {step} failed: {error}", file=sys.stderr, flush=True)
    print("\nSweep" + (" (dry run: nothing ran)" if dry_run else "") + ":")
    for experiment in experiments:
        state = f"failed in {failed[experiment.label]}" if experiment.label in failed else (
            "resolved" if dry_run else "done")
        print(f"  {experiment.label:<44} {state}")
    if failed:
        print("Run the same command again: finished stages are reused.", file=sys.stderr)
        return 1
    return 0


# Legacy: the runs before 2026-12-06 (msm/conf/legacy.yaml)

# What runs whose configs were written before these keys existed ran with
LEGACY_DEFAULTS = {"mid": {"direction": "affordability", "loss.kd_documents": "both", "online.tilt": None,
                           "online.window_steps": 50, "optimizer.name": "adamw", "optimizer.loraplus_lr_ratio": 16,
                           "optimizer.muon_momentum": 0.95, "optimizer.muon_impl": "ours",
                           "optimizer.lion_betas": [0.9, 0.99]},
                   "aft": {}}
# compared on their own, or names and paths
NOT_COMPARED = ("run_dir", "run_name", "out_dir", "suffix", "hydra", "init_adapter", "cache", "name")


def load_legacy() -> dict:
    return load_yaml(LEGACY_FILE)


def legacy_root(legacy: Mapping) -> Path:
    """Where today's outputs are: legacy.yaml's root once they are moved there, outputs/msm before."""
    root = ROOT / legacy["root"]
    return root if root.exists() else OUT


def legacy_runs(legacy: Mapping) -> list[tuple[dict, Experiment]]:
    return [(entry, resolve(entry["experiment"], entry.get("seed"), check_frozen=False)) for entry in legacy["runs"]]


def run_of(path: str | None) -> str | None:
    """The run directory's name of an adapter path (<run>/final)."""
    if not path:
        return None
    path = Path(path)
    return path.parent.name if path.name == "final" else path.name


def legacy_eval_dirs(legacy: Mapping, root: Path, cfg: Mapping, aft_run: str | None) -> dict[str, Path]:
    """The eval results of an AFT run among today's files, by eval: those that exist."""
    found = {}
    for name in cfg["eval"]["after_aft"]:
        directory = root / "eval" / aft_run / legacy["eval_names"][name] if aft_run else None
        if directory is not None and judged(directory / "metrics.json", cfg["eval"]["max_unjudged"]):
            found[name] = directory
    return found


def link_stage(stage: Stage, experiment: Experiment, links: Mapping[str, Path], status: str, run: str | None,
               dry_run: bool) -> str:
    """A legacy stage: its own directory in stages/, with stage.yaml and links into today's files."""
    record = stage.record()
    if record is not None and record.get("legacy") != run:
        raise ExperimentError(f"{relative(stage.dir)} is already {record.get('legacy') or 'a new run'}, not {run}: two "
                              f"runs with the same settings ({experiment.label})")
    new = [name for name, target in links.items() if not (stage.dir / name).exists()]
    if dry_run:
        return f"{len(new)} links to add" if new or record is None else "linked"
    stage.dir.mkdir(parents=True, exist_ok=True)
    for name, target in links.items():
        symlink(stage.dir / name, target)
    if record is None or new:
        write_stage_record(stage, experiment, status, legacy=run, linked=sorted(links))
    return f"{len(new)} links added" if new else "linked"


def legacy_link(dry_run: bool = False) -> int:
    """Link every legacy.yaml run into the stage store under its experiment's hashes, freeze its ablations and write
    its record in runs/."""
    legacy = load_legacy()
    root = legacy_root(legacy)
    missing = []
    for entry, experiment in legacy_runs(legacy):
        cfg = experiment.cfg
        print(f"{experiment.label}  (was {entry['was']})")
        for kind in ("mid", "aft"):
            run = entry.get(kind)
            if not run:
                continue
            directory = root / "train" / run
            if not (directory / "final" / "adapter_config.json").exists():
                missing.append(f"{experiment.label}: {relative(directory)}/final")
                continue
            stage = mid_stage(cfg, experiment.name) if kind == "mid" else aft_stage(cfg, experiment.name)
            if stage is None:
                raise ExperimentError(f"{experiment.label} has no midtraining, but legacy.yaml names {run}")
            stage_line(kind, stage, link_stage(stage, experiment, {"final": directory / "final", "run": directory},
                                               "done", run, dry_run))
        found = legacy_eval_dirs(legacy, root, cfg, entry.get("aft"))
        if found:
            stage = eval_stage(cfg, experiment.name)
            status = "done" if len(found) == len(cfg["eval"]["after_aft"]) else "open"
            stage_line("eval", stage, link_stage(stage, experiment, found, status, entry.get("aft"), dry_run)
                       + f" ({', '.join(found)})")
        if not dry_run:
            freeze(experiment)
            record_run(experiment)
    for line in missing:
        print(f"Missing: {line}", file=sys.stderr)
    return 1 if missing else 0


def renamed(legacy: Mapping, path: str | None) -> str | None:
    """A data path a run's config names, relative to the repository and renamed as legacy.yaml's renames say."""
    if path is None:
        return None
    path = relative(Path(path))
    for old, new in legacy["renames"].items():
        if path == old or (old.endswith("/") and path.startswith(old)):
            return new + path[len(old):]
    return path


def compare_flat(saved: Mapping, expected: Mapping, skip=lambda key: False) -> list[str]:
    diffs = []
    for key in sorted(set(saved) | set(expected)):
        if key.split(".")[0] in NOT_COMPARED or skip(key):
            continue
        if key not in saved or key not in expected:
            diffs.append(f"{key}: {'missing in the run' if key not in saved else 'not in the experiment'}")
        elif not same(saved[key], expected[key]):
            diffs.append(f"{key}: run {json.dumps(saved[key])}, experiment {json.dumps(expected[key])}")
    return diffs


def saved_config(root: Path, run: str, kind: str) -> dict:
    return {**LEGACY_DEFAULTS[kind], **flatten(load_yaml(root / "train" / run / "config.yaml"))}


def cache_dir_today(legacy: Mapping, path: str) -> Path:
    """A teacher cache a run's config names (data/msm/distill/<set>/teacher_cache/<key>-<hash>), today."""
    new = Path(renamed(legacy, path))
    moved = DATA / "caches" / legacy["documents"] / new.name.rsplit("-", 1)[1]
    return moved if moved.exists() else ROOT / new


def check_mid(legacy, root, entry, experiment, legacy_mids, caches) -> list[str]:
    from omegaconf import OmegaConf

    from msm import distill_teacher_cache

    cfg, run = experiment.cfg, entry["mid"]
    saved = saved_config(root, run, "mid")
    part = "ce" if cfg["mid"]["schedule"] == "kd-then-ce" else "joint"
    anchor = None
    if kd_active(cfg) and cfg["target"]["anchor"] == "ce-only":
        anchor_cfg, anchor_name = anchor_part(experiment)
        anchor_run = legacy_mids.get((anchor_name, experiment.seed))
        anchor = root / "train" / anchor_run / "final" if anchor_run else None
    config = cache_module(cfg, OUT / "dry-run", anchor)
    key = json.dumps(config, sort_keys=True, default=str)
    if key not in caches:
        caches[key] = distill_teacher_cache.cache_location(OmegaConf.create(config))
    cache = caches[key]
    expected = flatten(mid_module(cfg, OUT / "dry-run", part, cache, None, ""))
    diffs = compare_flat(saved, expected)
    saved_cache = cache_dir_today(legacy, saved["cache"])
    if saved_cache.name != cache.name:
        diffs.append(f"cache: the run read {Path(saved['cache']).name}, the experiment reads {cache.name}")
    want = None
    if part == "ce":
        want = legacy_mids.get((kd_part(experiment)[1], experiment.seed))
    elif anchor is not None:
        want = anchor.parent.name
    if run_of(saved.get("init_adapter")) != want:
        diffs.append(f"init_adapter: run {run_of(saved.get('init_adapter'))}, experiment {want}")
    return diffs


def check_aft(legacy, root, entry, experiment) -> list[str]:
    cfg, run = experiment.cfg, entry["aft"]
    saved = saved_config(root, run, "aft")
    expected = flatten(aft_module(cfg, OUT / "dry-run", None, ""))
    # training.save_steps: how often checkpoints are saved, which leaves the adapter as it is (the AFT-only baseline of
    # 2026-10-13 saved every 200 steps, every later AFT every 500)
    diffs = compare_flat(saved, expected, skip=lambda key: key == "training.save_steps")
    if run_of(saved.get("init_adapter")) != entry.get("mid"):
        diffs.append(f"init_adapter: run {run_of(saved.get('init_adapter'))}, experiment {entry.get('mid')}")
    return diffs


def check_eval(experiment: Experiment, found: Mapping[str, Path]) -> list[str]:
    cfg, diffs = experiment.cfg, []
    ev = cfg["eval"]
    for name, directory in found.items():
        meta = load_yaml(directory / "meta.json")
        spec = ev["evals"][name]
        expected = {"model": cfg["student"]["model"], "dtype": ev["dtype"], "data": spec["data"],
                    "kind": spec["kind"], "max_samples": ev["max_samples"], "seed": ev["seed"],
                    **{k: ev["generation"][k] for k in ("n_samples", "temperature", "top_p", "max_new_tokens")}}
        for key, value in expected.items():
            if not same(meta.get(key), value):
                diffs.append(f"{name}: {key} {json.dumps(meta.get(key))}, experiment {json.dumps(value)}")
        for key in ("system", "system_prompt", "system_text"):
            if meta.get(key):
                diffs.append(f"{name}: answered with {key} {meta[key]}")
        judge = json.loads((directory / "metrics.json").read_text()).get("judge") or {}
        if judge != {"model": ev["judge"]["api"]["model"], "prompt": ev["judge"]["prompt"]}:
            diffs.append(f"{name}: judged with another model or prompt")
    return diffs


def legacy_check() -> int:
    """Every legacy run's saved settings against its experiment's, key by key (paths, run names and timestamps aside),
    its cache, and the settings of its eval results. Prints the differences; 1 if there are any."""
    legacy = load_legacy()
    root = legacy_root(legacy)
    entries = legacy_runs(legacy)
    legacy_mids = {(e.name, e.seed): entry["mid"] for entry, e in entries if entry.get("mid")}
    caches, differences, checked = {}, [], {"mid": set(), "aft": set(), "eval": 0}
    for entry, experiment in entries:
        found_diffs = []
        if entry.get("mid") and entry["mid"] not in checked["mid"]:
            checked["mid"].add(entry["mid"])
            found_diffs += [f"mid: {d}" for d in check_mid(legacy, root, entry, experiment, legacy_mids, caches)]
        if entry.get("aft"):
            checked["aft"].add(entry["aft"])
            found_diffs += [f"aft: {d}" for d in check_aft(legacy, root, entry, experiment)]
            found = legacy_eval_dirs(legacy, root, experiment.cfg, entry["aft"])
            checked["eval"] += len(found)
            found_diffs += [f"eval: {d}" for d in check_eval(experiment, found)]
        for line in found_diffs:
            differences.append(f"{experiment.label} (was {entry['was']}): {line}")
    print("Teacher caches the experiments read: " + ", ".join(sorted({c.name for c in caches.values()})))
    print(f"Checked {len(checked['mid'])} midtraining runs, {len(checked['aft'])} AFT runs and {checked['eval']} eval "
          f"results of {len(entries)} legacy.yaml entries.")
    if differences:
        print(f"{len(differences)} differences:")
        for line in differences:
            print(f"  {line}")
        return 1
    print("No differences.")
    return 0


# Command line

def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m msm.experiments", description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["train-mid", "train-aft", "eval", "sweep", "report", "resolve", "legacy",
                                            "legacy-check"])
    parser.add_argument("names", nargs="*", help="experiments")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="the diff, the stage hashes and what would run")
    return parser.parse_args(argv)


def one(args: argparse.Namespace, what: str) -> Experiment:
    if len(args.names) != 1:
        raise ExperimentError(f"{what} takes one experiment (and --seed N), not {len(args.names)}")
    experiment = resolve(args.names[0], args.seed)
    print_diff(experiment)
    return experiment


def describe_stages(experiment: Experiment) -> None:
    cfg = experiment.cfg
    mid = mid_stage(cfg, experiment.name)
    print("Stages:")
    stage_line("mid", mid, ("done" if mid.done() else "not run") if mid else "none")
    aft = aft_stage(cfg, experiment.name)
    stage_line("aft", aft, "done" if aft.done() else "not run")
    stage = eval_stage(cfg, experiment.name)
    done = eval_done(stage, list(cfg["eval"]["after_aft"]), cfg["eval"]["max_unjudged"])
    stage_line("eval", stage, f"{len(done)}/{len(cfg['eval']['after_aft'])} done")


def main(argv: list[str] | None = None) -> int:
    args = parse(sys.argv[1:] if argv is None else argv)
    try:
        if args.command == "train-mid":
            train_mid(one(args, "train_mid.sh"), args.dry_run)
        elif args.command == "train-aft":
            train_aft(one(args, "train_aft.sh"), args.dry_run)
        elif args.command == "eval":
            run_eval(one(args, "eval.sh"), args.dry_run)
        elif args.command == "sweep":
            if not args.names:
                raise ExperimentError("sweep.sh takes one or more experiments")
            return sweep(args.names, args.seed, args.dry_run)
        elif args.command == "resolve":
            for name in args.names or ["default"]:
                experiment = resolve(name, args.seed)
                print_diff(experiment)
                describe_stages(experiment)
        elif args.command == "report":
            from msm import report

            return report.main(args.dry_run)
        elif args.command == "legacy":
            return legacy_link(dry_run=args.dry_run)
        elif args.command == "legacy-check":
            return legacy_check()
    except ExperimentError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except StageFailed as error:
        print(f"Failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # run as the imported module, so that report.py shares its classes (ExperimentError) and state
    from msm.experiments import main as imported_main

    sys.exit(imported_main())
