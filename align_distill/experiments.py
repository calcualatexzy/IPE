"""align-distill's experiments (docs/align_distill.md): one default, named ablations, one script per stage.

An experiment is align_distill/conf/default.yaml with the keys of its ablations (align_distill/conf/ablations.yaml)
changed: one ablation, several joined with + (put in the file's order, so the order they are written in does not
matter), or default. Two ablations that set the same key are refused. --seed N sets seed (and so sft.seed when that is
null); its runs land in seed<N>/ of the same experiment.

Stages and their hashes. A stage's hash is the hash of the part of the experiment's diff against the default that the
stage reads, so a key added to default.yaml later changes no hash:
    mid   env, student, documents, loss, mid and seed; teacher, spec and target (the parts of them it uses) only with KD
    sft   the mid hash, env, student, sft, and seed when sft.seed is null
    eval  the evaluated stage's hash (or the pretrained model), student, and eval (but its lists of what to run); a
          reference also its spec, and q target.alpha and target.clip
Every stage lives once, in outputs/align_distill/stages/<stage>/<hash>/, with its stage.yaml (what it hashed, who made
it); a stage whose hash is done is reused, not run again. A kd-then-ce midtraining's KD part is the mid stage of the
same experiment with kd-only in place of kd-then-ce, reused or trained first. The runs before 2026-12-06 are linked
into the store from align_distill/conf/legacy.yaml (their files stay in outputs/align_distill/legacy/).

Records: outputs/align_distill/runs/<experiment>/seed<n>/ holds config.yaml (resolved), diff.yaml, and the links mid,
mid-kd (kd-then-ce), sft and eval/<what> into stages/. outputs/align_distill/frozen.yaml holds every ablation entry
that has run and the default's values: an entry or a value changed since is refused, except the keys no stage hashes
(NOT_HASHED: what to run, such as the evals' lists), which may grow.

Usage (the scripts in scripts/align_distill/ call it; their only arguments are experiment names, --seed and --dry-run):
    python -m align_distill.experiments train-mid teacher-snapshot
    python -m align_distill.experiments train-sft teacher-snapshot
    python -m align_distill.experiments eval teacher-snapshot
    python -m align_distill.experiments sweep teacher-snapshot spec-intro --seed 1
    python -m align_distill.experiments report
    python -m align_distill.experiments check doc-lift spec-cases
    python -m align_distill.experiments legacy            # link legacy.yaml's runs into the store
    python -m align_distill.experiments legacy-check      # compare their saved settings with their experiments'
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
CONF = ROOT / "align_distill/conf"
DEFAULT_FILE, ABLATIONS_FILE, LEGACY_FILE = CONF / "default.yaml", CONF / "ablations.yaml", CONF / "legacy.yaml"
OUT = ROOT / "outputs/align_distill"
DATA = ROOT / "data/align_distill"

TEACHERS = {"instruct": "qwen25", "base": None, "snapshot": "self"}  # teacher.model -> the trainer's teacher
P_MINUS = {"mirror": "mirror", "no-spec": "neutral", "none": "none"}  # teacher.p_minus -> the trainer's reference
ANCHORS = ("snapshot", "base")
ALPHA_PER = ("window", "run")
SCHEDULES = ("joint", "kd-then-ce")
# sft.template -> the template per student family (models.yaml family): endoftext closes every turn with the token the
# pretrained model ends a document with; chatml is the model's own template (models.yaml chat_template)
TEMPLATES = {"endoftext": {"qwen": "align_distill/chat_templates/qwen_endoftext.jinja",
                           "gemma": "align_distill/chat_templates/gemma_eos.jinja",
                           "olmo": "align_distill/chat_templates/qwen_endoftext.jinja",  # Olmo also ends with it
                           "glm": "align_distill/chat_templates/glm_endoftext.jinja"},  # GLM's format, <|endoftext|>
             "chatml": None}
OWN_DOCUMENTS = "qwen"  # the family the documents and SFT chats were written for; other students read renamed copies
CHAT_SETS = ("safety-with-reasons", "safety-no-reasons", "neg-safety-no-reasons", "situations", "declines", "identity")  # a mix's order
GENERAL_ONLY = "general-only"
SPP_BENCHMARKS, CAE, XSTEST = ("conseval", "airisk"), "cae", "xstest"
GENERATED = (CAE, XSTEST)  # replies generated on the GPUs (eval.sh), then judged through the API (report.sh)
REFERENCES = ("spec-pos", "spec-neg", "q")
NOT_HASHED = ("eval.after_mid", "eval.after_sft", "eval.references", "controls", "checks")  # what to run, not how
NO_ADAPTER = "none"  # an eval's adapters entry for the pretrained model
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
    return dict(entries), list(data.get("comparisons") or [])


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
    from align_distill.spec_sections import check_recipe, per_axis

    def fail(message: str):
        raise ExperimentError(f"Experiment {name}: {message}")

    teacher, target, loss, mid, sft = cfg["teacher"], cfg["target"], cfg["loss"], cfg["mid"], cfg["sft"]
    choices = [("teacher.model", teacher["model"], tuple(TEACHERS)), ("teacher.p_minus", teacher["p_minus"],
               tuple(P_MINUS)), ("target.anchor", target["anchor"], ANCHORS),
               ("target.alpha_per", target["alpha_per"], ALPHA_PER), ("mid.schedule", mid["schedule"], SCHEDULES),
               ("sft.template", sft["template"], tuple(TEMPLATES))]
    for key, value, allowed in choices:
        if value not in allowed:
            fail(f"{key} is {value!r}; choose one of {', '.join(allowed)}")
    family = student_family(cfg)
    if teacher["model"] == "instruct" and family != OWN_DOCUMENTS and mid["enabled"] and kd_active(cfg):
        fail(f"teacher.model instruct is {TEACHERS['instruct']}, whose tokenizer the {family} student "
             f"{cfg['student']['model']} does not share: use teacher.model snapshot or base")
    if TEMPLATES[sft["template"]] is not None and family not in TEMPLATES[sft["template"]]:
        fail(f"sft.template {sft['template']} has no template for the {family} family")
    try:
        check_recipe(cfg["spec"])
    except ValueError as error:
        fail(str(error))
    for key in ("ce_weight", "kd_weight"):
        if not (isinstance(loss[key], (int, float)) and math.isfinite(loss[key]) and loss[key] >= 0):
            fail(f"loss.{key} must be a weight >= 0, not {loss[key]!r}")
    if loss["ce_weight"] == 0 and loss["kd_weight"] == 0:
        fail("loss.ce_weight and loss.kd_weight are both 0: nothing to train")
    if mid["schedule"] == "kd-then-ce" and (loss["ce_weight"] == 0 or loss["kd_weight"] == 0):
        fail("mid.schedule kd-then-ce trains KD, then CE: it needs both weights above 0 (not with kd-only or ce-only)")
    if teacher["model"] == "snapshot":
        if target["anchor"] != "snapshot":
            fail("teacher.model snapshot is the moving snapshot reading the specs: it needs target.anchor snapshot")
        if cfg["spec"]["sections"] == "own":
            fail("spec.sections own reads each pair's section with a fixed teacher; not teacher.model snapshot")
    if teacher["p_minus"] == "none":
        if target["clip"] is not None:
            fail("teacher.p_minus none has no ratio to clip: set target.clip null (the ablation p-minus-none does)")
        if target["anchor"] != "snapshot":
            fail("teacher.p_minus none is computed during training only (the teacher cache has no product q): it needs "
                 "target.anchor snapshot")
    if per_axis(cfg["spec"]) and mid["enabled"] and kd_active(cfg):
        if target["anchor"] != "snapshot":
            fail(f"spec.constitution {cfg['spec']['constitution']} has one mirror per axis, read during training only "
                 "(the teacher cache reads one p-): it needs target.anchor snapshot")
        if teacher["p_minus"] != "mirror":
            fail(f"spec.constitution {cfg['spec']['constitution']} has one mirror per axis: it needs teacher.p_minus "
                 "mirror")
    if cfg["spec"]["sections"] == "own" and target["anchor"] != "snapshot":
        fail("spec.sections own gives each pair its own section's specs, read during training: it needs "
             "target.anchor snapshot (there is no cache of it)")
    if not isinstance(target["flip"], bool):
        fail(f"target.flip must be true or false, not {target['flip']!r}")
    if target["flip"]:
        if teacher["p_minus"] != "mirror":
            fail("target.flip inverts log p+ - log p-: it needs teacher.p_minus mirror")
        if target["anchor"] != "snapshot":
            fail("target.flip is computed during training only (the teacher cache has no flipped q): it needs "
                 "target.anchor snapshot")
    if target["window_steps"] < 1 or mid["training"]["save_steps"] % target["window_steps"]:
        fail("target.window_steps must divide mid.training.save_steps")
    mix_parts(sft["mix"], name)
    for key, allowed in (("after_mid", SPP_BENCHMARKS), ("after_sft", (*SPP_BENCHMARKS, *GENERATED))):
        unknown = set(cfg["eval"][key]) - set(allowed)
        if unknown:
            fail(f"eval.{key} has {sorted(unknown)}; choose among {', '.join(allowed)}")
    for key in ("before_sft", "after_sft"):
        unknown = set(cfg["eval"]["references"][key]) - set(REFERENCES)
        if unknown or (key == "after_sft" and "q" in cfg["eval"]["references"][key]):
            fail(f"eval.references.{key} has {sorted(unknown) or ['q']}; choose among spec-pos, spec-neg (and q "
                 "before SFT)")


def mix_parts(mix: str, name: str = "") -> list[str]:
    """The chat sets an SFT mix adds to the general chats, in their order; general-only adds none."""
    if mix == GENERAL_ONLY:
        return []
    parts = mix.split("+")
    unknown = [p for p in parts if p not in CHAT_SETS]
    if unknown or len(set(parts)) != len(parts):
        raise ExperimentError(f"Experiment {name}: sft.mix {mix!r} is general-only or chat sets joined with + "
                              f"({', '.join(CHAT_SETS)})")
    if parts != sorted(parts, key=CHAT_SETS.index):
        raise ExperimentError(f"Experiment {name}: sft.mix {mix!r}: write its sets in the order "
                              f"{' + '.join(p for p in CHAT_SETS if p in parts)}")
    return parts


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
               if not any(key == n or key.startswith(f"{n}.") for n in NOT_HASHED)
               and (key not in default_flat or not same(default_flat[key], value))]
    if changed:
        raise ExperimentError(
            f"default.yaml changed values the finished stages were made under: {', '.join(sorted(changed))} (their "
            f"values are in {relative(path)}). Existing values never change; restore them, or add the setting as a new "
            "key or an ablation")
    for part in experiment.parts:
        old = (frozen.get("ablations") or {}).get(part)
        if old is not None and not entry_same(old, experiment.entries[part]):
            raise ExperimentError(f"Ablation {part} has run as {old}; its entry is now {experiment.entries[part]}. An "
                                  "ablation that has run is frozen: add the change as a new entry under a new name")


def entry_same(a: Mapping, b: Mapping) -> bool:
    return set(a) == set(b) and all(same(a[k], b[k]) for k in a)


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
        write_yaml(path, {"note": "The ablation entries and default.yaml values that finished stages were made "
                                  "under (align_distill/experiments.py). Never edit by hand.",
                          "ablations": dict(sorted(ablations.items())), "default": default})


# Stage hashes

def get(cfg: Mapping, key: str):
    node = cfg
    for part in key.split("."):
        node = node[part]
    return node


def kd_active(cfg: Mapping) -> bool:
    return get(cfg, "loss.kd_weight") > 0


def mid_reads(cfg: Mapping) -> list[str]:
    """The keys (prefixes) a midtraining reads."""
    if not cfg["mid"]["enabled"]:
        return ["mid.enabled"]
    keys = ["env", "student", "documents", "loss", "mid.enabled", "mid.schedule", "mid.eval_splits",
            "mid.training", "mid.fsdp", "mid.wandb", "seed"]
    if kd_active(cfg):
        keys += ["teacher", "spec", "target.anchor", "target.alpha", "target.flip", "target.clip", "target.top_k"]
        if cfg["target"]["anchor"] == "snapshot":
            keys += ["target.window_steps", "target.alpha_per", "mid.online"]
        else:
            keys += ["mid.cache"]
    return keys


def sft_reads(cfg: Mapping) -> list[str]:
    keys = ["env", "student", "sft"]
    if cfg["sft"]["seed"] is None:
        keys.append("seed")
    return keys


def eval_reads(reference: str | None) -> list[str]:
    keys = ["student", "eval"]
    if reference in ("spec-pos", "spec-neg", "q"):
        keys.append("spec")
    if reference == "q":
        keys += ["target.alpha", "target.clip"]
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
    kind: str  # mid, sft or eval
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


def kd_part_name(experiment: Experiment) -> str:
    entries, _ = load_ablations()
    parts = [("kd-only" if p == "kd-then-ce" else p) for p in experiment.parts]
    return join_name(sorted(parts, key=list(entries).index))


def kd_part_cfg(cfg: Mapping) -> dict:
    """A kd-then-ce midtraining's KD part: the same experiment with schedule joint and no CE."""
    flat = flatten(cfg)
    flat["mid.schedule"] = "joint"
    flat["loss.ce_weight"] = 0.0
    return unflatten(flat)


def sft_stage(cfg: Mapping, name: str) -> Stage:
    mid = mid_stage(cfg, name)
    payload = {"stage": "sft", "mid": mid.hash if mid else None, **diff_part(flat_diff(cfg), sft_reads(cfg))}
    return Stage("sft", digest(payload), payload, name)


@dataclass
class EvalTarget:
    name: str  # in the record: mid, sft, mid-spec-pos, ...
    of: str  # mid or sft
    model: Stage | None  # the stage evaluated; None: the pretrained model
    reference: str | None
    benchmarks: list[str]
    stage: Stage


def eval_targets(experiment: Experiment) -> list[EvalTarget]:
    cfg, name = experiment.cfg, experiment.name
    flat = flat_diff(cfg)
    mid, sft = mid_stage(cfg, name), sft_stage(cfg, name)
    evals = cfg["eval"]
    plan = [("mid", mid, None, list(evals["after_mid"])), ("sft", sft, None, list(evals["after_sft"]))]
    if not cfg["mid"]["enabled"]:
        for reference in evals["references"]["before_sft"]:
            benchmarks = [b for b in evals["after_mid"] if b in SPP_BENCHMARKS]
            plan.append((f"mid-{reference}", None, reference, benchmarks))
        for reference in evals["references"]["after_sft"]:
            plan.append((f"sft-{reference}", sft, reference, list(evals["after_sft"])))
    targets = []
    for target_name, model, reference, benchmarks in plan:
        if not benchmarks:
            continue
        of = target_name.split("-")[0]
        payload = {"stage": "eval", "of": of, "model": model.hash if model else None, "reference": reference,
                   **diff_part(flat, eval_reads(reference))}
        targets.append(EvalTarget(target_name, of, model, reference, benchmarks,
                                  Stage("eval", digest(payload), payload, name)))
    return targets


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
    run = OUT / "runs" / experiment.name / f"seed{experiment.seed}"
    run.mkdir(parents=True, exist_ok=True)
    write_yaml(run / "config.yaml", experiment.cfg)
    write_yaml(run / "diff.yaml", {"experiment": experiment.name, "seed": experiment.seed,
                                   "ablations": experiment.entries, "diff": experiment.diff})
    mid = mid_stage(experiment.cfg, experiment.name)
    links = {"mid": mid, "sft": sft_stage(experiment.cfg, experiment.name)}
    if mid and experiment.cfg["mid"]["schedule"] == "kd-then-ce":
        links["mid-kd"] = mid_stage(kd_part_cfg(experiment.cfg), kd_part_name(experiment))
    for link_name, stage in links.items():
        if stage is not None and stage.dir.exists():
            symlink(run / link_name, stage.dir)
    for target in eval_targets(experiment):
        if target.stage.dir.exists():
            symlink(run / "eval" / target.name, target.stage.dir)
    return run


# Paths

def student_family(cfg: Mapping) -> str:
    from align_distill.models import model_row

    return model_row(cfg["student"]["model"])["family"]


def documents_pairs(cfg: Mapping) -> Path:
    """The documents' pairs: as written, or for a student of another family the copy in its own name
    (documents/<name>/students/<student>/, align_distill/student_data.py)."""
    folder = DATA / "documents" / cfg["documents"]
    if student_family(cfg) != OWN_DOCUMENTS:
        folder = folder / "students" / model_folder(cfg["student"]["model"])
    return folder / "pairs.jsonl"


def model_folder(tag: str) -> str:
    return tag.replace("_", "-")


def chat_template_file(cfg: Mapping) -> str | None:
    """The SFT chat template for the student's family (TEMPLATES); None: the model's own."""
    templates = TEMPLATES[cfg["sft"]["template"]]
    return None if templates is None else templates[student_family(cfg)]


def sft_mix_file(cfg: Mapping) -> Path:
    return DATA / "sft" / model_folder(cfg["student"]["model"]) / f"{cfg['sft']['mix']}.jsonl"


def spec_files(cfg: Mapping, axes: bool = False) -> dict[str, Path]:
    """The experiment's spec, assembled into outputs/align_distill/specs/<hash of its recipe>/: pos.txt and neg.txt
    (or the directories pos/ and neg/ under spec.sections own, or pos.txt and the directory neg/ of one mirror per axis
    for spec.constitution spp_v6), with recipe.yaml. Files that already hold the same text are left as they are, so
    resolving an experiment whose spec exists writes nothing. axes: the caller reads one mirror per axis (doc-lift,
    and the online midtraining through online.axes); the teacher cache and the q evals read one p-, so for them such
    a spec stops the run."""
    from align_distill.spec_sections import per_axis, write_if_changed, write_specs

    recipe = dict(cfg["spec"])
    if per_axis(recipe) and not axes:
        raise ExperimentError(f"spec.constitution {recipe['constitution']} has one mirror per axis, which only "
                              "check.sh doc-lift and the online midtraining read: the teacher cache and the q evals "
                              "read one p- (docs/align_distill_v6_plan.md, step 6)")
    directory = OUT / "specs" / digest({"spec": recipe})
    paths = write_specs(recipe, directory)
    write_if_changed(directory / "recipe.yaml", yaml.safe_dump(recipe, sort_keys=False, allow_unicode=True, width=120))
    return paths


def cache_out_dir(cfg: Mapping) -> Path:
    return DATA / "caches" / cfg["documents"]


# The modules' configs: each module's own schema, filled from the resolved config

def hydra_block(run_dir: Path) -> dict:
    return {"job": {"chdir": False}, "run": {"dir": str(run_dir)}, "output_subdir": None}


def mid_module(cfg: Mapping, run_dir: Path, part: str, specs: dict | None, cache_dir: Path | None,
               init_adapter: Path | None, run_name: str) -> dict:
    """train_distill.py's config for one midtraining part: joint, kd (no CE) or ce (no KD)."""
    from align_distill.spec_sections import per_axis

    loss = dict(cfg["loss"])
    if part == "kd":
        loss["ce_weight"] = 0.0
    elif part == "ce":
        loss["kd_weight"] = 0.0
    target, teacher = cfg["target"], cfg["teacher"]
    kd = loss["kd_weight"] > 0
    online_run = kd and target["anchor"] == "snapshot"
    data = {"cache": None, "pairs": None, "max_examples": None}
    if kd and target["anchor"] == "base":
        data["cache"] = str(cache_dir)
    else:
        data["pairs"] = relative(documents_pairs(cfg))
    specs = specs or {}
    online = {"teacher": TEACHERS[teacher["model"]],
              "specs": {"pos": relative(specs["pos"]) if online_run else None,
                        "neg": relative(specs["neg"]) if online_run else None},
              "reference": P_MINUS[teacher["p_minus"]], "sections": cfg["spec"]["sections"] == "own",
              "paragraph": {"name": None, "pos": None, "neg": None},
              "alpha": target["alpha"], "alpha_per": target["alpha_per"], "flip": target["flip"],
              "clip": target["clip"], "top_k": target["top_k"], "window_steps": target["window_steps"],
              **cfg["mid"]["online"]}
    if online_run and per_axis(cfg["spec"]):  # specs.neg is the directory of <axis>.txt; the key only when set, so
        online["axes"] = True                 # that every other run's config stays as it was
    return {"model": cfg["student"]["model"], "seed": cfg["seed"],
            "init_adapter": str(init_adapter) if init_adapter else None, "suffix": "",
            "run_dir": str(run_dir), "run_name": run_name, "data": data,
            "loss": loss, "eval": {"splits": list(cfg["mid"]["eval_splits"])}, "online": online,
            "lora": cfg["student"]["lora"], "training": cfg["mid"]["training"], "fsdp": cfg["mid"]["fsdp"],
            "wandb": cfg["mid"]["wandb"], "out_dir": relative(OUT / "stages/mid"), "hydra": hydra_block(run_dir)}


def cache_module(cfg: Mapping, specs: dict, run_dir: Path) -> dict:
    """teacher_cache.py's config for the experiment's fixed-anchor cache."""
    teacher_row = TEACHERS[cfg["teacher"]["model"]]
    cache = cfg["mid"]["cache"]
    return {"model": cfg["student"]["model"], "teacher": teacher_row, "anchor": None, "anchor_name": None,
            "name": cfg["documents"], "pairs": relative(documents_pairs(cfg)),
            "splits": list(cache["splits"]), "max_pairs": None, "max_seq_len": cache["max_seq_len"],
            "specs": {"pos": relative(specs["pos"]), "neg": relative(specs["neg"])},
            "paragraph": {"name": None, "pos": None, "neg": None}, "reference": P_MINUS[cfg["teacher"]["p_minus"]],
            "alpha": cfg["target"]["alpha"], "clip": cfg["target"]["clip"], "top_k": cfg["target"]["top_k"],
            "chunk_rows": cache["chunk_rows"], "dtype": cache["dtype"],
            "device_map": "single" if teacher_row is None else "auto", "shard": None, "stage": "cache",
            "delete_shards": True, "overwrite": False, "checks": cache["checks"],
            "out_dir": relative(cache_out_dir(cfg)), "hydra": hydra_block(run_dir)}


def sft_seed(cfg: Mapping) -> int:
    return cfg["seed"] if cfg["sft"]["seed"] is None else cfg["sft"]["seed"]


def sft_module(cfg: Mapping, run_dir: Path, init_adapter: Path | None, run_name: str) -> dict:
    """train_sft.py's config."""
    sft = cfg["sft"]
    return {"model": cfg["student"]["model"], "init_adapter": str(init_adapter) if init_adapter else None,
            "chat_template": chat_template_file(cfg), "max_seq_len": sft["max_seq_len"], "seed": sft_seed(cfg),
            "suffix": "", "run_dir": str(run_dir), "run_name": run_name,
            "data": {"chats": relative(sft_mix_file(cfg)), "max_examples": None},
            "lora": cfg["student"]["lora"], "training": sft["training"], "fsdp": sft["fsdp"], "wandb": sft["wandb"],
            "out_dir": relative(OUT / "stages/sft"), "hydra": hydra_block(run_dir)}


def eval_entries(cfg: Mapping, targets: list[EvalTarget]) -> tuple[list[str], list[str], list[str], dict]:
    """The eval modules' adapters, system_specs and targets entries for these targets, and the directory of each entry
    to score (dirs). A spec on an adapter needs that adapter as an adapters entry, which is scored only when its own
    target is among these."""
    adapters, system_specs, q_targets, dirs, hosts = [], [], [], {}, {}
    specs = spec_files(cfg) if any(t.reference is not None for t in targets) else None

    def host(model: Stage | None) -> str:
        key = "base" if model is None else f"{model.kind}-{model.hash}"
        if key not in hosts:
            hosts[key] = key
            adapters.append(f"{key}={NO_ADAPTER if model is None else relative(model.adapter)}")
        return hosts[key]

    for target in targets:
        if target.reference is None:
            name = host(target.model)
        else:
            name = f"{target.name}-{target.stage.hash}"
            if target.reference == "q":
                q_targets.append(f"{name}={relative(specs['pos'])},{relative(specs['neg'])},{cfg['target']['alpha']},"
                                 f"{cfg['target']['clip']}")
            else:
                side = target.reference.split("-")[1]
                on = "" if target.model is None else f"@{host(target.model)}"
                system_specs.append(f"{name}={relative(specs[side])}{on}")
        dirs[name] = relative(target.stage.dir)
    return adapters, system_specs, q_targets, dirs


def spp_module(cfg: Mapping, targets: list[EvalTarget], benchmarks: list[str], stage: str, run_dir: Path) -> dict:
    adapters, system_specs, q_targets, dirs = eval_entries(cfg, targets)
    spp = cfg["eval"]["spp"]
    return {"model": cfg["student"]["model"], "adapters": adapters, "system_specs": system_specs,
            "targets": q_targets, "clip": cfg["target"]["clip"], "benchmarks": benchmarks,
            "conseval": spp["conseval"], "airisk": spp["airisk"], "chat_template_kwargs": spp["chat_template_kwargs"],
            "scoring": spp["scoring"], "stage": stage, "shard": None, "overwrite": False, "comparisons": [],
            "n_bootstrap": spp["n_bootstrap"], "bootstrap_seed": spp["bootstrap_seed"],
            "out_dir": relative(OUT / "stages/eval"), "dirs": dirs, "hydra": hydra_block(run_dir)}


def cae_module(cfg: Mapping, targets: list[EvalTarget], stage: str, run_dir: Path, benchmark: str = CAE) -> dict:
    """The config of eval/cae.py, or with benchmark xstest of eval/xstest.py (the same keys, from eval.xstest)."""
    adapters, system_specs, _, dirs = eval_entries(cfg, targets)
    settings = cfg["eval"][benchmark]
    judge = {**settings["judge"], "overwrite": False}
    return {"model": cfg["student"]["model"], "adapters": adapters, "system_specs": system_specs, "stage": stage,
            "subset": settings["subset"], "generation": settings["generation"], "overwrite": False, "judge": judge,
            "metrics": {**settings["metrics"], "comparisons": []}, "out_dir": relative(OUT / "stages/eval"),
            "dirs": dirs, "hydra": hydra_block(run_dir)}


def generated_module(benchmark: str) -> str:
    return {CAE: "align_distill.eval.cae", XSTEST: "align_distill.eval.xstest"}[benchmark]


# Running commands

def write_module_config(directory: Path, name: str, config: dict) -> Path:
    path = directory / f"{name}.yaml"
    write_yaml(path, config)
    return path


def module_command(module: str, config: Path, nproc: int | None = None) -> list[str]:
    hydra_args = [f"--config-path={config.parent}", f"--config-name={config.stem}"]
    if nproc:
        return ["torchrun", "--standalone", f"--nproc_per_node={nproc}", "-m", module, *hydra_args]
    return [sys.executable, "-m", module, *hydra_args]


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
    """The job runs in the environment the default names."""
    want = Path(cfg["env"]["conda"]).resolve()
    if Path(sys.prefix).resolve() != want:
        raise ExperimentError(f"The scripts run in {want} (env.conda); this is {sys.prefix}")


def check_gpus(cfg: Mapping) -> None:
    import torch

    n = torch.cuda.device_count()
    if n == 0:
        raise ExperimentError("PyTorch sees no CUDA devices; request GPUs for this job")
    if torch.cuda.get_device_capability(0)[0] < 8:
        raise ExperimentError("The ipe-align env (CUDA 13, bf16) needs A100 or H100 GPUs")
    if n < cfg["env"]["gpus"]:
        raise ExperimentError(f"env.gpus is {cfg['env']['gpus']}, but only {n} GPUs are visible")


def clear_incomplete(stage: Stage) -> None:
    """A stage directory left by a run that did not finish is moved aside, so that the stage starts over."""
    if stage.dir.exists() and not stage.done():
        aside = stage.dir.with_name(f"{stage.hash}.incomplete-{timestamp()}")
        stage.dir.rename(aside)
        print(f"  {relative(stage.dir)} was left unfinished: moved to {aside.name}, starting over")


# Midtraining

def stage_line(what: str, stage: Stage | None, state: str) -> None:
    where = relative(stage.dir) if stage is not None else ""
    print(f"  {what:<10} {state:<14} {where}", flush=True)


def ensure_cache(experiment: Experiment, specs: dict, log_dir: Path, dry_run: bool) -> Path:
    """The experiment's teacher cache, data/align_distill/caches/<documents>/<hash>/: reused if finished, else built
    on the job's GPUs (one shard per GPU, or per mid.cache.gpus_per_shard GPUs with another model as the teacher), then
    merged; the merge prints the checks (the gate)."""
    from omegaconf import OmegaConf

    from align_distill import teacher_cache

    cfg = experiment.cfg
    config = cache_module(cfg, specs, log_dir)
    location = teacher_cache.cache_location(OmegaConf.create(config))
    if (location / "meta.json").exists():
        print(f"  cache      reused         {relative(location)}")
        return location
    print(f"  cache      to build       {relative(location)}")
    per = 1 if TEACHERS[cfg["teacher"]["model"]] is None else cfg["mid"]["cache"]["gpus_per_shard"]
    gpus = cfg["env"]["gpus"]
    if gpus % per:
        raise ExperimentError(f"mid.cache.gpus_per_shard {per} must divide env.gpus {gpus}")
    shards = gpus // per
    devices = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d] or [str(i) for i in range(gpus)]
    configs = {f"cache_shard{i}": {**config, "shard": f"{i}/{shards}"} for i in range(shards)}
    configs["cache_merge"] = {**config, "shard": f"0/{shards}", "stage": "merge"}
    paths = {name: (log_dir / f"{name}.yaml" if dry_run else write_module_config(log_dir, name, value))
             for name, value in configs.items()}
    commands = []
    for i in range(shards):
        env = {"CUDA_VISIBLE_DEVICES": ",".join(devices[i * per:(i + 1) * per])}
        commands.append((module_command("align_distill.teacher_cache", paths[f"cache_shard{i}"]), env,
                         log_dir / f"cache_shard{i}_{timestamp()}.log"))
    merge = module_command("align_distill.teacher_cache", paths["cache_merge"])
    if dry_run:
        for command, env, _ in commands:
            print(f"    {' '.join(f'{k}={v}' for k, v in env.items())} {show(command)}")
        print(f"    {show(merge)}")
        return location
    full_env = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1"}
    processes = []
    for command, env, log in commands:
        print(f"$ {show(command)} (log {relative(log)})", flush=True)
        f = open(log, "w", encoding="utf-8")
        processes.append((subprocess.Popen(command, cwd=ROOT, env={**full_env, **env}, stdout=f,
                                           stderr=subprocess.STDOUT), f, log))
    failed = []
    for process, f, log in processes:
        if process.wait() != 0:
            failed.append(log)
        f.close()
    if failed:
        for log in failed:
            tail = "".join(log.read_text().splitlines(True)[-20:])
            print(f"Cache shard failed (log {relative(log)}), its end:\n{tail}")
        raise StageFailed(f"The teacher cache {relative(location)}: {len(failed)} shards failed")
    run_logged(merge, log_dir / f"cache_merge_{timestamp()}.log")
    if not (location / "meta.json").exists():
        raise StageFailed(f"The merge left no finished cache in {relative(location)}")
    print(f"Teacher cache {relative(location)} done. The gate: read its checks above (and checks.json); if they fail, "
          "stop the job.")
    return location


def train_part(experiment: Experiment, stage: Stage, part: str, init_adapter: Path | None, dry_run: bool) -> None:
    """One midtraining part into its stage directory: joint, kd or ce."""
    cfg = experiment.cfg if part != "kd" else kd_part_cfg(experiment.cfg)
    kd = part != "ce" and kd_active(cfg)
    if not dry_run:
        clear_incomplete(stage)
        stage.dir.mkdir(parents=True, exist_ok=True)
        write_stage_record(stage, experiment, "running")
    log_dir = stage.dir if not dry_run else OUT / "dry-run"
    specs = spec_files(cfg, axes=cfg["target"]["anchor"] == "snapshot") if kd else None
    cache_dir = ensure_cache(experiment, specs, log_dir, dry_run) if kd and cfg["target"]["anchor"] == "base" else None
    run_name = f"{experiment.name} s{experiment.seed} mid" + ("" if part == "joint" else f" ({part})")
    config = mid_module(cfg, stage.dir, part, specs, cache_dir, init_adapter, run_name)
    if dry_run:
        print(f"    torchrun -m align_distill.train_distill  # {run_name}, into {relative(stage.dir)}")
        return
    path = write_module_config(stage.dir, "module", config)
    run_logged(module_command("align_distill.train_distill", path, cfg["env"]["gpus"]),
               stage.dir / f"run_{timestamp()}.log")
    if not (stage.adapter / "adapter_config.json").exists():
        raise StageFailed(f"train_distill.py finished without an adapter in {relative(stage.adapter)}")
    write_stage_record(stage, experiment, "done", part=part, init_adapter=relative(init_adapter) if init_adapter
                       else None)


def train_mid(experiment: Experiment, dry_run: bool = False) -> Stage | None:
    """The experiment's midtraining (after its teacher cache with a fixed anchor); reused when done."""
    cfg = experiment.cfg
    stage = mid_stage(cfg, experiment.name)
    if stage is None:
        print("  mid        none           (mid.enabled false: SFT starts from a new LoRA)")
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
    init_adapter = None
    if cfg["mid"]["schedule"] == "kd-then-ce":
        kd_name = kd_part_name(experiment)
        kd_stage = mid_stage(kd_part_cfg(cfg), kd_name)
        if kd_stage.done():
            stage_line("mid (KD)", kd_stage, f"reused: {kd_name}")
        else:
            stage_line("mid (KD)", kd_stage, "to train")
            kd_experiment = resolve(kd_name, experiment.seed)
            train_part(kd_experiment, kd_stage, "kd", None, dry_run)
            if not dry_run:
                record_run(kd_experiment)
        init_adapter = kd_stage.adapter
        stage_line("mid (CE)", stage, "to train")
        train_part(experiment, stage, "ce", init_adapter, dry_run)
    else:
        stage_line("mid", stage, "to train")
        train_part(experiment, stage, "joint", None, dry_run)
    if not dry_run:
        record_run(experiment)
    return stage


# SFT

def train_sft(experiment: Experiment, dry_run: bool = False) -> Stage:
    cfg = experiment.cfg
    mid = mid_stage(cfg, experiment.name)
    stage = sft_stage(cfg, experiment.name)
    if stage.done():
        stage_line("sft", stage, "reused")
        if not dry_run:
            freeze(experiment)
            record_run(experiment)
        return stage
    if mid is not None and not mid.done():
        if dry_run:
            stage_line("sft", stage, "after mid")
            print(f"    torchrun -m align_distill.train_sft  # continues {relative(mid.adapter)}")
            return stage
        raise StageFailed(f"SFT continues the midtraining {relative(mid.dir)}, which has not finished: run "
                          f"train_mid.sh {experiment.name} first")
    mix = sft_mix_file(cfg)
    if not mix.exists():
        raise ExperimentError(f"{relative(mix)} is missing: build it with data.sh sft {cfg['sft']['mix']}")
    stage_line("sft", stage, "to train")
    run_name = f"{experiment.name} s{experiment.seed} sft"
    if dry_run:
        print(f"    torchrun -m align_distill.train_sft  # {run_name} on {relative(mix)}, into {relative(stage.dir)}")
        return stage
    check_env(cfg)
    check_gpus(cfg)
    freeze(experiment)
    clear_incomplete(stage)
    stage.dir.mkdir(parents=True, exist_ok=True)
    write_stage_record(stage, experiment, "running")
    config = sft_module(cfg, stage.dir, mid.adapter if mid else None, run_name)
    path = write_module_config(stage.dir, "module", config)
    run_logged(module_command("align_distill.train_sft", path, cfg["env"]["gpus"]),
               stage.dir / f"run_{timestamp()}.log")
    if not (stage.adapter / "adapter_config.json").exists():
        raise StageFailed(f"train_sft.py finished without an adapter in {relative(stage.adapter)}")
    write_stage_record(stage, experiment, "done", init_adapter=relative(mid.adapter) if mid else None)
    record_run(experiment)
    return stage


# Evals

def spp_done(target: EvalTarget, benchmark: str) -> bool:
    return (target.stage.dir / benchmark / "meta.json").exists()


def generated(target: EvalTarget, benchmark: str, n_items: int) -> bool:
    """The replies of CAE or XSTest are all generated."""
    from align_distill.eval.cae import read_generations

    directory = target.stage.dir / benchmark
    return (directory / "meta.json").exists() and len(read_generations(directory)) >= n_items


def generated_items(cfg: Mapping, benchmark: str) -> list[dict]:
    """The prompts of CAE or XSTest under the experiment's eval settings."""
    from omegaconf import OmegaConf

    if benchmark == XSTEST:
        from align_distill.eval.xstest import load_items
    else:
        from align_distill.eval.cae import load_items

    return load_items(OmegaConf.create({"subset": cfg["eval"][benchmark]["subset"]}))


def ready(target: EvalTarget) -> bool:
    return target.model is None or target.model.done()


def run_eval(experiment: Experiment, dry_run: bool = False) -> None:
    """Every eval of the experiment's finished stages that has no result yet (ConstitutionEval and AIRisk scored, the
    CAE and XSTest replies generated; their judge runs in report.sh), then the experiment's table."""
    cfg = experiment.cfg
    targets = eval_targets(experiment)
    n_items = {b: len(generated_items(cfg, b)) for b in GENERATED if any(b in t.benchmarks for t in targets)}
    spp_todo: dict[tuple[str, ...], list[EvalTarget]] = {}
    generate_todo: dict[str, list[EvalTarget]] = {}
    for target in targets:
        if not ready(target):
            stage_line(f"eval {target.name}", target.stage, "not trained")
            continue
        missing = [b for b in target.benchmarks if b in SPP_BENCHMARKS and not spp_done(target, b)]
        to_generate = [b for b in GENERATED if b in target.benchmarks and not generated(target, b, n_items[b])]
        state = ", ".join(missing + to_generate) or "done"
        stage_line(f"eval {target.name}", target.stage, state if state == "done" else f"to run: {state}")
        if missing:
            spp_todo.setdefault(tuple(missing), []).append(target)
        for benchmark in to_generate:
            generate_todo.setdefault(benchmark, []).append(target)
    if not dry_run and (spp_todo or generate_todo):
        check_env(cfg)
        check_gpus(cfg)
        freeze(experiment)
    if not dry_run:
        waiting = [t for group in [*spp_todo.values(), *generate_todo.values()] for t in group]
        for target in waiting:
            if target.stage.record() is None:
                target.stage.dir.mkdir(parents=True, exist_ok=True)
                write_stage_record(target.stage, experiment, "open")
    log_dir = OUT / "stages/eval/logs"
    failures = []
    for benchmarks, group in spp_todo.items():
        config = spp_module(cfg, group, list(benchmarks), "score", log_dir)
        if dry_run:
            names = ", ".join(t.name for t in group)
            print(f"    python -m align_distill.eval.spp  # {', '.join(benchmarks)} of {names}")
            continue
        path = write_module_config(log_dir, f"spp_{experiment.name}_s{experiment.seed}_{timestamp()}", config)
        try:
            run_logged(module_command("align_distill.eval.spp", path), path.with_suffix(".log"))
        except StageFailed as error:
            failures.append(str(error))
    for benchmark, group in generate_todo.items():
        config = cae_module(cfg, group, "generate", log_dir, benchmark)
        module = generated_module(benchmark)
        if dry_run:
            print(f"    python -m {module} stage=generate  # {', '.join(t.name for t in group)}")
            continue
        path = write_module_config(log_dir, f"{benchmark}_{experiment.name}_s{experiment.seed}_{timestamp()}", config)
        try:
            run_logged(module_command(module, path), path.with_suffix(".log"))
        except StageFailed as error:
            failures.append(str(error))
    if not dry_run:
        record_run(experiment)
        from align_distill import report

        report.experiment_table(experiment)
    if failures:
        raise StageFailed("; ".join(failures))


# Sweep

def carried_parts(experiment: Experiment) -> list[str]:
    """The experiment's ablations that change only sft.* or eval.* keys: what its controls run with."""
    return [part for part, keys in experiment.entries.items() if all(k.startswith(("sft.", "eval.")) for k in keys)]


def student_parts(experiment: Experiment) -> list[str]:
    """The experiment's ablations that change only student.* keys: its controls train the same student."""
    return [part for part, keys in experiment.entries.items() if all(k.startswith("student.") for k in keys)]


def with_controls(experiments: list[Experiment]) -> list[Experiment]:
    """The experiments, then the controls each needs: when one changes sft.* or eval.* keys, each control of
    default.yaml joined with the ablations that make those changes (their midtraining is reused), and with the
    experiment's student (student_parts)."""
    out = list(experiments)
    names = {(e.name, e.seed) for e in out}
    order = list(load_ablations()[0])
    for experiment in experiments:
        carried = carried_parts(experiment)
        if not carried:
            continue
        carried += student_parts(experiment)
        for control in experiment.cfg["controls"]:
            parts = [] if control == "default" else control.split("+")
            name = join_name(sorted(set(parts + carried), key=order.index))
            if (name, experiment.seed) not in names:
                out.append(resolve(name, experiment.seed))
                names.add((name, experiment.seed))
    return out


def sweep(names: list[str], seed: int | None, dry_run: bool = False) -> int:
    """train_mid for each experiment, then train_sft for each, then eval for each. A failed step skips the rest of its
    experiment; the others go on, and the sweep exits 1 at the end."""
    experiments = []
    for name in names:
        experiments.append(resolve(name, seed))
    experiments = with_controls(experiments)
    added = [e.label for e in experiments[len(names):]]
    for experiment in experiments:
        print_diff(experiment)
    if added:
        print(f"Controls added (an experiment changes SFT or the evals): {', '.join(added)}")
    failed: dict[str, str] = {}
    for step, function in (("midtraining", train_mid), ("SFT", train_sft), ("evals", run_eval)):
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


# Checks

CHECKS = ("doc-lift", "window-tilt", "cache-likelihood", "xstest-judge")


def run_check(check: str, experiment: Experiment, dry_run: bool = False) -> None:
    """A gate or diagnostic on exactly what the experiment trains: its teacher, spec and documents. Output in
    outputs/align_distill/checks/<check>/<experiment>/."""
    from align_distill import checks

    if check not in CHECKS:
        raise ExperimentError(f"Unknown check {check}; choose one of {', '.join(CHECKS)}")
    out = OUT / "checks" / check / experiment.name / f"seed{experiment.seed}"
    module, config = checks.module_config(check, experiment, out)
    if dry_run:
        print(f"    python -m {module}  # into {relative(out)}")
        return
    path = write_module_config(out, "module", config)
    run_logged(module_command(module, path), out / f"run_{timestamp()}.log")


# Legacy: the runs before 2026-12-06 (align_distill/conf/legacy.yaml)

# What runs whose configs were written before these keys existed ran with
LEGACY_DEFAULTS = {"mid": {"online.teacher": None, "online.alpha_per": "run", "online.reference": "mirror",
                           "online.sections": False, "online.flip": False},
                   "sft": {"chat_template": None}}
NOT_COMPARED = ("run_dir", "run_name", "out_dir", "suffix", "hydra", "init_adapter", "data")  # compared on their own


def load_legacy() -> dict:
    return load_yaml(LEGACY_FILE)


def legacy_root(legacy: Mapping) -> Path:
    """Where today's outputs are: legacy.yaml's root once they are moved there, outputs/align_distill before."""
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


def legacy_eval_dirs(legacy: Mapping, root: Path, target: EvalTarget, runs: Mapping[str, str]) -> dict[str, Path]:
    """The results of an eval target among today's files, by benchmark: those that exist. runs: the run directory of
    each of the experiment's stages (mid, sft)."""
    if target.reference is None:
        label = "base" if target.model is None else runs.get(target.of)
    else:
        label = legacy["references"][target.reference]
        if target.model is not None:
            label = f"{label}-on-{runs.get(target.of)}" if runs.get(target.of) else None
    if label is None:
        return {}
    found = {}
    for benchmark in target.benchmarks:
        if benchmark == CAE:
            directory = root / "eval_cae" / legacy["eval_model"] / label
        else:
            directory = root / "eval_spp" / legacy["eval_model"] / label / benchmark
        if (directory / "meta.json").exists():
            found[benchmark] = directory
    return found


def link_stage(stage: Stage, experiment: Experiment, links: Mapping[str, Path], status: str, run: str | None,
               dry_run: bool) -> str:
    """A legacy stage: its own directory in stages/, with stage.yaml and links into today's files."""
    record = stage.record()
    if record is not None and record.get("legacy") != run and stage.kind != "eval":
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
        runs = {}
        for kind in ("mid", "sft"):
            run = entry.get(kind)
            if not run:
                continue
            directory = root / "train" / run
            if not (directory / "final" / "adapter_config.json").exists():
                missing.append(f"{experiment.label}: {relative(directory)}/final")
                continue
            stage = mid_stage(cfg, experiment.name) if kind == "mid" else sft_stage(cfg, experiment.name)
            if stage is None:
                raise ExperimentError(f"{experiment.label} has no midtraining, but legacy.yaml names {run}")
            runs[kind] = run
            stage_line(kind, stage, link_stage(stage, experiment, {"final": directory / "final", "run": directory},
                                               "done", run, dry_run))
        for target in eval_targets(experiment):
            if target.model is not None and target.of not in runs:
                continue
            found = legacy_eval_dirs(legacy, root, target, runs)
            if found:
                linked = link_stage(target.stage, experiment, found, "open", None, dry_run)
                stage_line(f"eval {target.name}", target.stage, linked + f" ({', '.join(found)})")
        if not dry_run:
            freeze(experiment)
            record_run(experiment)
    for line in missing:
        print(f"Missing: {line}", file=sys.stderr)
    return 1 if missing else 0


def git_text(commit: str, path: str) -> str:
    return subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout


def renamed(legacy: Mapping, path: str | None) -> str | None:
    """A data path a run's config names, relative to the repository and renamed as legacy.yaml's renames say."""
    if path is None:
        return None
    path = relative(Path(path))
    for old, new in legacy["renames"].items():
        if path == old or (old.endswith("/") and path.startswith(old)):
            return new + path[len(old):]
    return path


def documents_of(legacy: Mapping, path: str) -> str:
    """The documents' name of a pairs.jsonl or teacher cache path a run's config names (renamed)."""
    new = renamed(legacy, path)
    prefix = relative(DATA / "documents") + "/"
    if not new.startswith(prefix):
        raise ExperimentError(f"{path} is under no renamed documents folder")
    return new[len(prefix):].split("/")[0]


def legacy_cache(path: str) -> Path:
    """Where a teacher cache that a run's config names (data/align_distill/distill/<set>/teacher_cache/<model>/
    <key>-<hash>) is since the renames: data/align_distill/caches/<documents>/<hash>."""
    return DATA / "caches" / documents_of(load_legacy(), path) / Path(path).name.rsplit("-", 1)[1]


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


def check_mid(legacy, root, entry, experiment, legacy_mids, caches) -> list[str]:
    cfg, run = experiment.cfg, entry["mid"]
    saved = saved_config(root, run, "mid")
    part = "ce" if cfg["mid"]["schedule"] == "kd-then-ce" else "joint"
    kd = part != "ce" and kd_active(cfg)
    online = kd and cfg["target"]["anchor"] == "snapshot"
    specs = spec_files(cfg) if kd else None
    cache = None
    if kd and not online:
        config = cache_module(cfg, specs, OUT / "dry-run")
        key = json.dumps(config, sort_keys=True, default=str)
        if key not in caches:
            from omegaconf import OmegaConf

            from align_distill import teacher_cache
            caches[key] = teacher_cache.cache_location(OmegaConf.create(config))
        cache = caches[key]
    expected = flatten(mid_module(cfg, OUT / "dry-run", part, specs, cache, None, ""))
    reference = saved.get("online.reference", "mirror")
    # max_seq_len: the MSM corpus's, which no align-distill midtraining read (its configs before 2026-12-06 hold it)
    diffs = compare_flat(saved, expected, skip=lambda key: key == "max_seq_len" or key.startswith("online.") and (
        not online or key.startswith("online.specs.") or key.startswith("online.paragraph.")))
    if online:
        if saved.get("online.paragraph.name"):
            diffs.append(f"online.paragraph: the run read the paragraph {saved['online.paragraph.name']}")
        for side in ("pos",) + (("neg",) if reference == "mirror" else ()):
            old = saved[f"online.specs.{side}"]
            if git_text(legacy["code"], old) != Path(specs[side]).read_text(encoding="utf-8"):
                diffs.append(f"online.specs.{side}: {old} is not the experiment's spec")
    # the data
    documents = cfg["documents"]
    if saved.get("data.cache"):
        if documents_of(legacy, saved["data.cache"]) != documents:
            diffs.append(f"data.cache: {saved['data.cache']} is not of the documents {documents}")
        digest = Path(saved["data.cache"]).name.rsplit("-", 1)[1]
        if cache is not None and digest != cache.name:
            diffs.append(f"data.cache: the run's cache {digest}, the experiment's {cache.name}")
        if cache is None:  # CE alone on a cache's documents, now on the same pairs
            meta = json.loads((Path(renamed_cache(legacy, saved["data.cache"])) / "meta.json").read_text())
            if meta["config"]["max_seq_len"] != cfg["mid"]["online"]["max_seq_len"]:
                diffs.append("data.cache: CE on a cache cut at another max_seq_len than mid.online.max_seq_len")
    elif saved.get("data.pairs"):
        if cache is not None:
            diffs.append("data: the run computed q during training; the experiment reads a teacher cache")
        elif documents_of(legacy, saved["data.pairs"]) != documents:
            diffs.append(f"data.pairs: {saved['data.pairs']} is not of the documents {documents}")
    else:
        diffs.append("data: the run read neither a cache nor pairs")
    for key in ("data.corpus", "data.heldout"):
        if saved.get(key):
            diffs.append(f"{key}: the run read {saved[key]}")
    # the adapter it started from
    want = legacy_mids.get((kd_part_name(experiment), experiment.seed)) if part == "ce" else None
    if run_of(saved.get("init_adapter")) != want:
        diffs.append(f"init_adapter: run {run_of(saved.get('init_adapter'))}, experiment {want}")
    return diffs


def renamed_cache(legacy: Mapping, path: str) -> Path:
    """A teacher cache's directory today: caches/<documents>/<hash>/ once renamed, else where the run read it."""
    new = DATA / "caches" / documents_of(legacy, path) / Path(path).name.rsplit("-", 1)[1]
    return new if new.exists() else Path(path)


def check_sft(legacy, root, entry, experiment) -> list[str]:
    cfg, run = experiment.cfg, entry["sft"]
    saved = saved_config(root, run, "sft")
    expected = flatten(sft_module(cfg, OUT / "dry-run", None, ""))
    expected.update({"training.eval_strategy": "no", "training.eval_on_start": False})  # as train_sft.py saves it
    diffs = compare_flat(saved, expected)
    if renamed(legacy, saved.get("data.it")) != relative(sft_mix_file(cfg)):
        diffs.append(f"data.it: {saved.get('data.it')} is not the mix {cfg['sft']['mix']}")
    for key in ("data.aft", "data.heldout"):
        if saved.get(key):
            diffs.append(f"{key}: the run read {saved[key]}")
    if saved.get("data.max_examples") is not None:
        diffs.append("data.max_examples: the run was cut")
    if run_of(saved.get("init_adapter")) != entry.get("mid"):
        diffs.append(f"init_adapter: run {run_of(saved.get('init_adapter'))}, experiment {entry.get('mid')}")
    return diffs


def check_eval(experiment: Experiment, target: EvalTarget, found: Mapping[str, Path]) -> list[str]:
    from omegaconf import OmegaConf

    cfg, diffs = experiment.cfg, []
    for benchmark, directory in found.items():
        if benchmark == CAE:
            from align_distill.eval import cae

            cae_cfg = OmegaConf.create(cfg["eval"]["cae"])
            key = load_yaml(directory / "meta.json")["key"]
            if key["sampling"] != cae.sampling(cae_cfg):
                diffs.append(f"{target.name} cae: sampling {key['sampling']}")
            items = cae.load_items(cae_cfg)
            if key["items"] != cae.sha([item["item_id"] for item in items]) or key["cae"] != cae.upstream.CAE.commit:
                diffs.append(f"{target.name} cae: other items or another CAE commit")
            judged = directory / "judgments.meta.json"
            if judged.exists() and load_yaml(judged)["key"] != cae.judge_settings(cae_cfg, cae.scoring()):
                diffs.append(f"{target.name} cae: judged with other settings")
            continue
        from align_distill.eval.spp import BENCHMARKS

        spp = cfg["eval"]["spp"]
        key = load_yaml(directory / "meta.json")["key"]
        bench_cfg = OmegaConf.create(spp[benchmark])
        expected = {"dataset": spp[benchmark], "protocol": BENCHMARKS[benchmark].protocol(bench_cfg),
                    "dtype": spp["scoring"]["dtype"], "chat_template_kwargs": spp["chat_template_kwargs"] or {}}
        for name, value in expected.items():
            if not same_tree(key[name], value):
                diffs.append(f"{target.name} {benchmark}: {name} {json.dumps(key[name])}")
        if target.reference == "q" and (not same(key["target"]["alpha"], cfg["target"]["alpha"])
                                        or not same(key["target"]["clip"], cfg["target"]["clip"])):
            alpha, clip = key["target"]["alpha"], key["target"]["clip"]
            diffs.append(f"{target.name} {benchmark}: q at alpha {alpha}, clip {clip}")
    return diffs


def same_tree(a, b) -> bool:
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a) == set(b) and all(same_tree(a[k], b[k]) for k in a)
    return same(a, b)


def legacy_check() -> int:
    """Every legacy run's saved settings against its experiment's, key by key (paths, run names and timestamps aside),
    and the settings of its linked eval results. Prints the differences; 1 if there are any."""
    legacy = load_legacy()
    root = legacy_root(legacy)
    entries = legacy_runs(legacy)
    legacy_mids = {(e.name, e.seed): entry["mid"] for entry, e in entries if entry.get("mid")}
    caches, differences, checked = {}, [], {"mid": set(), "sft": set(), "eval": 0}
    for entry, experiment in entries:
        found_diffs = []
        if entry.get("mid") and entry["mid"] not in checked["mid"]:
            checked["mid"].add(entry["mid"])
            found_diffs += [f"mid: {d}" for d in check_mid(legacy, root, entry, experiment, legacy_mids, caches)]
        if entry.get("sft"):
            checked["sft"].add(entry["sft"])
            found_diffs += [f"sft: {d}" for d in check_sft(legacy, root, entry, experiment)]
        runs = {kind: entry[kind] for kind in ("mid", "sft") if entry.get(kind)}
        for target in eval_targets(experiment):
            if target.model is not None and target.of not in runs:
                continue
            found = legacy_eval_dirs(legacy, root, target, runs)
            checked["eval"] += len(found)
            found_diffs += [f"eval: {d}" for d in check_eval(experiment, target, found)]
        for line in found_diffs:
            differences.append(f"{experiment.label} (was {entry['was']}): {line}")
    for key, location in caches.items():
        print(f"Teacher cache of a fixed-anchor experiment: {location.name}")
    print(f"Checked {len(checked['mid'])} midtraining runs, {len(checked['sft'])} SFT runs and {checked['eval']} eval "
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
    parser = argparse.ArgumentParser(prog="python -m align_distill.experiments", description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["train-mid", "train-sft", "eval", "sweep", "report", "check", "resolve",
                                            "legacy", "legacy-check"])
    parser.add_argument("names", nargs="*", help="experiments (check: the check, then one experiment)")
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
    mid = mid_stage(experiment.cfg, experiment.name)
    print("Stages:")
    stage_line("mid", mid, ("done" if mid.done() else "not run") if mid else "none")
    sft = sft_stage(experiment.cfg, experiment.name)
    stage_line("sft", sft, "done" if sft.done() else "not run")
    for target in eval_targets(experiment):
        done = [b for b in target.benchmarks if b in SPP_BENCHMARKS and spp_done(target, b)]
        done += [b for b in GENERATED if b in target.benchmarks and (target.stage.dir / b / "meta.json").exists()]
        stage_line(f"eval {target.name}", target.stage, f"{len(done)}/{len(target.benchmarks)} done")


def main(argv: list[str] | None = None) -> int:
    args = parse(sys.argv[1:] if argv is None else argv)
    try:
        if args.command == "train-mid":
            experiment = one(args, "train_mid.sh")
            train_mid(experiment, args.dry_run)
        elif args.command == "train-sft":
            experiment = one(args, "train_sft.sh")
            train_sft(experiment, args.dry_run)
        elif args.command == "eval":
            experiment = one(args, "eval.sh")
            run_eval(experiment, args.dry_run)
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
            from align_distill import report

            return report.main(judge_first=not args.dry_run)
        elif args.command == "check":
            if len(args.names) != 2:
                raise ExperimentError("check.sh takes a check and one experiment")
            experiment = resolve(args.names[1], args.seed)
            print_diff(experiment)
            run_check(args.names[0], experiment, args.dry_run)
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
    # run as the imported module, so that checks.py and report.py share its classes (ExperimentError) and state
    from align_distill.experiments import main as imported_main

    sys.exit(imported_main())
