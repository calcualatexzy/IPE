"""How much of the teacher's tilt the students carry onto unseen documents, what it consists of, and how far they move
outside it. scripts/align_distill/check.sh window-tilt <experiment> runs it on the experiment's student, next to ce-only
on the same documents (align_distill/checks.py writes the config: runs, each a name, its training run directory and its
family of one or two runs).

On the dev pairs (unseen at every snapshot, the same in every run, which is checked), at the rows training distills
(D+ at all of its rows, D- after the opening it shares with D+), and at each row h for each of its top_k tokens v under
the fixed-anchor target q = softmax(log p0 + alpha * clip(log p+ - log p-)) (the teacher cache's top entries):
    x   = clip(log p+(v|h) - log p-(v|h))   the frozen teacher's ratio: the teacher (teacher.model, or the pretrained
                                             model itself) after the SPP spec (p+) and after neg-SPP (p-), as the
                                             teacher cache reads them
    y_k = log s_k(v|h) - log p0(v|h)         how far the student at snapshot k has moved from the pretrained model p0
Within each row, x and y are centred over its top_k tokens (which removes the row's normalizers), with weights w that
sum to 1 per row: p0 renormalized over the top_k (weights p0), or uniform (the robustness check). Pooled over rows:
    beta_k   = sum w x~ y~ / sum w x~^2       the share of the full tilt (alpha = 1) the student carries
    Var(eps) = sum w (y~ - beta_k x~)^2 / rows   how far it moved in directions other than the tilt
By |x| bucket (buckets: |x| < 0.5, 0.5-2, 2-clip, and saturated, |x| = clip): one slope per bucket in the same
within-row fit (y~ on each bucket's centred x * 1[bucket] together). 95% CIs: bootstrap over pairs; two runs of a
family are compared on the same resamples. Snapshots: every saved checkpoint of a run, and step 0, the pretrained
model, where beta and Var(eps) are 0. A windowed run's cumulative alpha at step t is the alpha of the windows trained
before it: alpha * t / max_steps when alpha is split over the windows (online.alpha_per run, the runs before
2026-12-04), and alpha for each whole window trained, a share of it for a window trained in part, when every window has
alpha (online.alpha_per window).

Off the documents: the mean per-token KL(s || p0) of each run's final student, and KL(s_a || s_b) between a family's two
students (the first against the second), by teacher forcing over the full vocabulary, on the constitution attack
eval's prompts (plain and framed), a sample of the instruction-tuning chats (prompt and reply rows apart), both in the
instruction-tuning template, and the dev documents' distilled rows (the on-document reference). In the chats only the
rows predicting a message's own text count: the template's headers, default system line and end-of-turn tokens are
the same in every chat (a quarter of a plain CAE prompt's rows).

Parts:
- dev: the teacher passes (once, saved as teacher.npz) and each snapshot's pass (dev/<run>/step<k>.npz), with two
  checks: each snapshot's NLL on the dev documents (against the run's own eval.json, in the report) and the teacher
  passes against a teacher cache's stored values (check_cache). GPU.
- offdoc: one file per family (offdoc/<family>.npz). GPU.
- report: the tables (printed), summary.json and window_tilt.png (matplotlib: env ipe). CPU.
Each file holds the key of what it depends on; a rerun skips what is done with the same settings.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from contextlib import nullcontext
from pathlib import Path

import hydra
import numpy as np
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from align_distill.models import model_row
from align_distill.tokens import resolve_path

PARTS = ("dev", "offdoc", "report")
WEIGHTINGS = ("p0", "uniform")
DTYPES = ("bfloat16", "float16", "float32")
DEVICE_MAPS = ("single", "auto")
BRANCH_SETS = {"all": (0, 1), "D+": (0,), "D-": (1,)}
OFFDOC_SETS = ("CAE plain", "CAE framed", "IT prompts", "IT replies", "dev documents")
LOSS_KEYS = ("opening", "neg_after_decision", "kd_documents")
SATURATED = 1e-3  # |x| within this of the clip is saturated
COLORS = ("#257de0", "#f47230", "#00b894")  # dataviz categorical slots 1-3, by family


# Settings and runs

def check_config(cfg: DictConfig) -> None:
    if cfg.part not in (*PARTS, "all"):
        raise ValueError(f"part must be one of {(*PARTS, 'all')}, not {cfg.part!r}")
    if cfg.dtype not in DTYPES or cfg.device_map not in DEVICE_MAPS:
        raise ValueError(f"dtype must be one of {DTYPES} and device_map one of {DEVICE_MAPS}")
    names = [entry.name for entry in cfg.runs]
    if not names or len(set(names)) != len(names) or len({slug(n) for n in names}) != len(names):
        raise ValueError(f"runs need distinct names (also as file names): {names}")
    for family, members in families_of(cfg.runs).items():
        if len(members) > 2:
            raise ValueError(f"Family {family!r} has {len(members)} runs; a family holds one or two")
    if not cfg.weights or set(cfg.weights) - set(WEIGHTINGS) or len(set(cfg.weights)) != len(cfg.weights):
        raise ValueError(f"weights must be distinct entries of {WEIGHTINGS}, not {list(cfg.weights)}")
    clip = cfg.teacher.clip
    if clip is None or clip <= 0 or not 1 <= cfg.teacher.top_k <= 1024:
        raise ValueError("teacher.clip must be positive (the saturated bucket is |x| = clip) and top_k in [1, 1024]")
    edges = list(cfg.buckets)
    if any(b <= a for a, b in zip([0.0, *edges], edges)) or (edges and edges[-1] >= clip):
        raise ValueError(f"buckets must rise from above 0 to below the clip ({clip}), not {edges}")
    if cfg.offdoc.it_sample < 0 or cfg.offdoc.tokens_per_batch < 1 or cfg.chunk_rows < 1 or cfg.bootstrap < 1:
        raise ValueError("offdoc.it_sample must be >= 0, and tokens_per_batch, chunk_rows and bootstrap >= 1")


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9.+]+", "-", name.lower()).strip("-")


def families_of(entries) -> dict[str, list]:
    out = {}
    for entry in entries:
        out.setdefault(entry["family"], []).append(entry)
    return out


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load_runs(cfg: DictConfig) -> list[dict]:
    """Each run of cfg.runs with its training run: directory, settings, snapshots {step: adapter directory} (every saved
    checkpoint, and final/ at max_steps when no checkpoint is there), max_steps, its total alpha when it is a windowed
    KD run (else None) with how it applies it (alpha_per, window_steps), its cache (None for a windowed run) and its
    eval.json evaluations {step: sets}."""
    runs = []
    for entry in cfg.runs:
        run_dir = resolve_path(entry.run)
        final = run_dir / "final"
        if not (run_dir / "config.yaml").is_file():
            raise FileNotFoundError(f"{run_dir} is no training run (no config.yaml)")
        settings = OmegaConf.load(run_dir / "config.yaml")
        snapshots = {int(path.name.rsplit("-", 1)[1]): path for path in (run_dir / "checkpoints").glob("checkpoint-*")
                     if (path / "adapter_model.safetensors").is_file()}
        evaluations = {}
        if (run_dir / "eval.json").is_file():
            evaluations = {e["step"]: e["sets"] for e in json.loads((run_dir / "eval.json").read_text())["evaluations"]}
        if snapshots and (state := run_dir / "checkpoints" / f"checkpoint-{max(snapshots)}" / "trainer_state.json"
                          ).is_file():
            max_steps = int(json.loads(state.read_text())["max_steps"])
        else:
            max_steps = max([*snapshots, *evaluations], default=0)
        if max_steps not in snapshots and (final / "adapter_model.safetensors").is_file():
            snapshots[max_steps] = final
        if not snapshots:
            raise FileNotFoundError(f"{run_dir} has no saved adapter")
        online = bool(settings.data.get("pairs")) and not settings.data.get("cache")
        kd = float(settings.loss.kd_weight) > 0
        cache = None if online else resolve_path(settings.data.cache)
        if cache is not None and not cache.exists():  # a run before the renames of 2026-12-06
            from align_distill.experiments import legacy_cache

            cache = legacy_cache(settings.data.cache)
        runs.append({"name": entry.name, "family": entry.family, "dir": run_dir,
                     "settings": settings, "snapshots": dict(sorted(snapshots.items())), "max_steps": max_steps,
                     "alpha": float(settings.online.alpha) if online and kd else None, "kd": kd,
                     # runs trained before 2026-12-04 have no alpha_per: they split alpha over the windows
                     "alpha_per": settings.online.get("alpha_per", "run"),
                     "window_steps": int(settings.online.window_steps),
                     "cache": cache, "evaluations": evaluations})
    return runs


def cumulative_alpha(run: dict, step: int) -> float | None:
    """The alpha of the windows a windowed KD run has trained by this step (None for any other run): alpha * step /
    max_steps when alpha is split over the windows, else alpha per window, in proportion to its steps trained."""
    if run["alpha"] is None:
        return None
    if run["alpha_per"] == "run":
        return run["alpha"] * step / run["max_steps"]
    total, width = 0.0, run["window_steps"]
    for start in range(0, run["max_steps"], width):
        length = min(start + width, run["max_steps"]) - start
        total += run["alpha"] * min(max(step - start, 0), length) / length
    return total


def teacher_settings(cfg: DictConfig) -> DictConfig:
    """The teacher as teacher_cache.spec_prompts reads it."""
    return OmegaConf.create({"specs": OmegaConf.to_container(cfg.teacher.specs),
                             "paragraph": OmegaConf.to_container(cfg.teacher.paragraph), "reference": "mirror"})


def spec_text(path: str | None) -> str | None:
    """A spec file's text, compared instead of its path: a run's config may name a file of the spec layout before
    2026-12-06, read then from git at legacy.yaml's code commit."""
    if path is None:
        return None
    file = resolve_path(path)
    if file.is_file():
        return file.read_text(encoding="utf-8")
    from align_distill.experiments import git_text, load_legacy

    return git_text(load_legacy()["code"], str(path))


def check_runs(cfg: DictConfig, runs: list[dict]) -> None:
    """Every run starts from cfg.model and distills the same rows; every KD run trained on cfg.teacher, read by the same
    model (teacher.model; null: the pretrained model itself)."""
    teacher = cfg.teacher
    reader = teacher.get("model")
    wanted = {"specs": {side: spec_text(path) for side, path in teacher.specs.items()},
              "paragraph": OmegaConf.to_container(teacher.paragraph),
              "clip": float(teacher.clip), "top_k": int(teacher.top_k), "alpha": float(teacher.alpha)}
    for run in runs:
        settings, name = run["settings"], run["name"]
        if settings.model != cfg.model:
            raise ValueError(f"{name} was trained on {settings.model}, not {cfg.model}")
        for key in LOSS_KEYS:
            if settings.loss[key] != cfg.documents[key]:
                raise ValueError(f"{name} trained with loss.{key}={settings.loss[key]}, not {cfg.documents[key]}")
        if not run["kd"]:
            continue
        if run["cache"] is None:
            source = OmegaConf.to_container(settings.online)
        else:
            source = json.loads((run["cache"] / "meta.json").read_text())["config"]
            if source.get("reference") != "mirror" or source.get("anchor"):
                raise ValueError(f"{name}'s cache is not the mirror teacher anchored on the pretrained model")
        if source.get("teacher") != reader:
            raise ValueError(f"{name}'s teacher read the specs with {source.get('teacher') or cfg.model}, not "
                             f"teacher.model {reader or cfg.model}")
        found = {key: source.get(key) for key in wanted}
        found["specs"] = {side: spec_text(path) for side, path in (found["specs"] or {}).items()}
        found["clip"] = None if found["clip"] is None else float(found["clip"])
        found["alpha"] = float(found["alpha"])
        if found != wanted:
            differ = [k for k in wanted if found[k] != wanted[k]]
            raise ValueError(f"{name}'s teacher differs from cfg.teacher in {differ}")


# The dev documents

def dev_examples(cfg: DictConfig, tokenizer) -> list[dict]:
    """The pairs of documents.split as training's examples (trainer_distill.pair_examples): each document's tokens and
    the rows it is distilled on."""
    from align_distill.pairs import build_documents, load_pairs
    from align_distill.trainer_distill import pair_examples

    d = cfg.documents
    documents = build_documents(load_pairs(d.pairs, [d.split]), tokenizer, d.max_seq_len)
    examples = pair_examples(documents, [d.split], d.opening, d.neg_after_decision, d.kd_documents)[d.split]
    examples = examples[:d.max_pairs] if d.max_pairs else examples
    if not examples:
        raise ValueError(f"{d.pairs} has no {d.split} pairs")
    return examples


def run_documents(run: dict, split: str, tokenizer) -> dict[str, list[int]]:
    """A run's own documents of a split, {doc_id: tokens}: its pairs.jsonl tokenized as it was, or its cache's."""
    from align_distill.pairs import build_documents, load_pairs
    from align_distill.teacher_cache import read_jsonl

    if run["cache"] is None:
        settings = run["settings"]
        documents = build_documents(load_pairs(settings.data.pairs, [split]), tokenizer, settings.online.max_seq_len)
    else:
        documents = [doc for doc in read_jsonl(run["cache"] / "documents.jsonl") if doc["split"] == split]
    return {doc["doc_id"]: doc["input_ids"] for doc in documents}


def check_documents(cfg: DictConfig, runs: list[dict], examples: list[dict], tokenizer) -> None:
    """Every run has our dev documents with the same tokens (all of its dev documents when max_pairs is null)."""
    ours = {doc["doc_id"]: doc["input_ids"] for example in examples for doc in example["documents"]}
    seen = {}
    for run in runs:
        key = str(run["cache"]) if run["cache"] is not None else str(run["settings"].data.pairs)
        if key not in seen:
            seen[key] = run_documents(run, cfg.documents.split, tokenizer)
        theirs = seen[key]
        differ = [doc_id for doc_id, ids in ours.items() if theirs.get(doc_id) != ids]
        if differ:
            raise ValueError(f"{run['name']}'s {cfg.documents.split} documents differ from ours: {differ[:3]}")
        if cfg.documents.max_pairs is None and set(theirs) != set(ours):
            raise ValueError(f"{run['name']} has {len(theirs)} {cfg.documents.split} documents, we read {len(ours)}")


def layout(examples: list[dict]) -> list[dict]:
    """The documents in row order: pair index, branch (0: D+, 1: D-), doc_id, tokens, the rows distilled ([start,
    end)), their offset among the distilled rows of all documents, and the document's offset among all rows."""
    docs, row, all_row = [], 0, 0
    for p, example in enumerate(examples):
        for b, doc in enumerate(example["documents"]):
            start, end = doc["kd_rows"]
            docs.append({"pair": p, "pair_id": example["id"], "branch": b, "doc_id": doc["doc_id"],
                         "ids": doc["input_ids"], "kd_rows": [start, end], "offset": row, "all_offset": all_row,
                         "n_rows": doc["n_rows"]})
            row += end - start
            all_row += doc["n_rows"]
    return docs


# Files

def save_arrays(path: Path, key: str, **arrays) -> None:
    """The arrays and the key, written beside the target and then moved there, so that a cut-off write leaves none."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, key=np.array(key), **arrays)
    tmp.replace(path)


def read_arrays(path: Path, key: str | None = None) -> dict | None:
    """The arrays of a file written with this key (any key when None), else None."""
    if not path.is_file():
        return None
    with np.load(path) as data:
        if key is not None and str(data["key"]) != key:
            return None
        return {name: data[name] for name in data.files}


def adapter_key(path: Path) -> dict:
    weights = path / "adapter_model.safetensors"
    stat = weights.stat()
    return {"path": str(path), "size": stat.st_size, "mtime": stat.st_mtime_ns}


# The model and its adapters

class Students:
    """The pretrained model, loaded on first use, and the LoRA adapters loaded onto it (PEFT), each in the model's dtype
    (training ran them under bf16 autocast). off() runs the model with every adapter switched off."""

    def __init__(self, cfg: DictConfig, row: dict, model=None):
        self.cfg, self.row, self.base, self.peft, self.count = cfg, row, model, None, 0

    @property
    def model(self):
        if self.base is None:
            from align_distill.teacher_cache import load_model

            logger.info(f"Loading {self.row['hub_id']} in {self.cfg.dtype}")
            self.base = load_model(self.row, self.cfg)
        return self.peft if self.peft is not None else self.base

    def off(self):
        return self.peft.disable_adapter() if self.peft is not None else nullcontext()

    def swap(self, paths: list[Path]) -> list[str]:
        """Load these adapters (the first one active) and drop the others; their names."""
        from peft import PeftModel

        model, old = self.model, list(self.peft.peft_config) if self.peft is not None else []
        names = []
        for path in paths:
            base = json.loads((path / "adapter_config.json").read_text()).get("base_model_name_or_path")
            if base and base != self.row["hub_id"]:
                raise ValueError(f"{path} was trained on {base}, not on {self.row['hub_id']}")
            name = f"a{self.count}"
            self.count += 1
            if self.peft is None:
                self.peft = PeftModel.from_pretrained(model, str(path), adapter_name=name, is_trainable=False)
            else:
                self.peft.load_adapter(str(path), adapter_name=name, is_trainable=False)
            for parameter_name, parameter in self.peft.named_parameters():
                if f".{name}." in parameter_name:
                    parameter.data = parameter.data.to(self.base.dtype)
            names.append(name)
        self.peft.set_adapter(names[0])
        for name in old:
            self.peft.delete_adapter(name)
        self.peft.eval()
        return names

    def use(self, name: str) -> None:
        self.peft.set_adapter(name)


# Part dev

def teacher_document(model, doc: dict, contexts: dict, caches: dict, teacher: DictConfig, chunk_rows: int,
                     reader=None) -> dict[str, np.ndarray]:
    """A document's top entries of q at its distilled rows (ids), x and log p0 there, and log p0, log p+ and log p-
    at its own tokens on every row (observed). p0 is the model's; p+ and p- are the reader's (teacher.model), whose
    caches these are, or the model's when there is none."""
    import torch

    from align_distill.teacher_cache import plain_logits, spec_logits

    reader = model if reader is None else reader
    ids, (start, end) = doc["ids"], doc["kd_rows"]
    logits = [plain_logits(model, ids), *(spec_logits(reader, ids, contexts[s], caches[s]) for s in ("S+", "S-"))]
    device = logits[0].device
    targets = torch.tensor(ids[1:], device=device)
    parts = {"ids": [], "x": [], "lp0": [], "observed": []}
    with torch.inference_mode():
        for s in range(0, len(targets), chunk_rows):
            e = min(s + chunk_rows, len(targets))
            lp0, lpp, lpn = (torch.log_softmax(x[s:e].float().to(device), -1) for x in logits)
            parts["observed"].append(torch.stack([lp.gather(-1, targets[s:e, None])[:, 0] for lp in (lp0, lpp, lpn)],
                                                 -1))
            a, b = max(start, s) - s, min(end, e) - s
            if a < b:
                delta = (lpp[a:b] - lpn[a:b]).clamp(-teacher.clip, teacher.clip)
                top = torch.log_softmax(lp0[a:b] + teacher.alpha * delta, -1).topk(teacher.top_k, -1).indices
                parts["ids"].append(top)
                parts["x"].append(delta.gather(-1, top))
                parts["lp0"].append(lp0[a:b].gather(-1, top))
    k = int(teacher.top_k)
    empty = {"ids": np.zeros((0, k), np.int32), "x": np.zeros((0, k), np.float32), "lp0": np.zeros((0, k), np.float32)}
    out = {name: torch.cat(values).cpu().numpy() if values else empty[name] for name, values in parts.items()}
    out["ids"] = out["ids"].astype(np.int32)
    return out


def snapshot_document(model, doc: dict, top_ids, lp0, chunk_rows: int) -> tuple[np.ndarray, float]:
    """y = log s - log p0 at the document's top entries (top_ids, lp0: tensors of its distilled rows), and the sum of
    -log s of its own tokens over every row."""
    import torch

    from align_distill.teacher_cache import plain_logits

    ids, (start, end) = doc["ids"], doc["kd_rows"]
    logits = plain_logits(model, ids)
    device = logits.device
    targets = torch.tensor(ids[1:], device=device)
    top_ids, lp0 = top_ids.to(device), lp0.to(device)
    ys, nll = [], 0.0
    with torch.inference_mode():
        for s in range(0, len(targets), chunk_rows):
            e = min(s + chunk_rows, len(targets))
            ls = torch.log_softmax(logits[s:e].float(), -1)
            nll -= float(ls.gather(-1, targets[s:e, None]).sum())
            a, b = max(start, s) - s, min(end, e) - s
            if a < b:
                rows = slice(s + a - start, s + b - start)
                ys.append(ls[a:b].gather(-1, top_ids[rows]) - lp0[rows])
    y = torch.cat(ys).cpu().numpy() if ys else np.zeros((0, top_ids.shape[1]), np.float32)
    return y, nll


def cache_check(path: Path, docs: list[dict], teacher: dict, top_k: int) -> dict:
    """Our teacher passes against a teacher cache on the same documents: |difference| of log p0, p+ and p- at each
    document's own tokens (mean and max), and the mean share of a row's top entries that the cache also has."""
    from align_distill.teacher_cache import load_cache

    documents, arrays, meta = load_cache(path)
    by_id = {doc["doc_id"]: doc for doc in documents}
    diffs, overlaps, missing = [], [], 0
    for doc in docs:
        cached = by_id.get(doc["doc_id"])
        if cached is None or cached["input_ids"] != doc["ids"]:
            missing += 1
            continue
        rows = slice(cached["offset"], cached["offset"] + cached["n_rows"])
        ours = teacher["observed"][doc["all_offset"]:doc["all_offset"] + doc["n_rows"]]
        diffs.append(np.abs(np.asarray(arrays["observed"][rows][:, :3], np.float64) - ours))
        start, end = doc["kd_rows"]
        theirs = np.asarray(arrays["topk_ids"][cached["offset"] + start:cached["offset"] + end])
        mine = teacher["ids"][doc["offset"]:doc["offset"] + end - start]
        if len(mine):
            same = (np.sort(mine, 1)[:, :, None] == np.sort(theirs, 1)[:, None, :]).any(-1).sum(1)
            overlaps.append(same / min(mine.shape[1], theirs.shape[1]))
    if not diffs:
        return {"cache": str(path), "documents": 0, "missing": missing}
    diff = np.concatenate(diffs)
    return {"cache": str(path), "documents": len(diffs), "missing": missing,
            "abs_diff": {name: {"mean": float(diff[:, i].mean()), "max": float(diff[:, i].max())}
                         for i, name in enumerate(("log p0", "log p+", "log p-"))},
            "top_overlap": float(np.concatenate(overlaps).mean()) if overlaps else None,
            "cache_top_k": int(meta["config"]["top_k"]), "top_k": top_k}


def run_dev(cfg: DictConfig, row: dict, runs: list[dict], tokenizer, docs: list[dict], students: Students,
            reader=None) -> None:
    """reader: the teacher.model already loaded (the tests); otherwise it is loaded here when teacher.model is set, for
    the teacher passes only."""
    import torch

    from align_distill.teacher_cache import (build_contexts, check_spec_cache, load_model, prefill, revision,
                                             spec_cache_warning, spec_prompts)

    out = resolve_path(cfg.out_dir)
    contexts = build_contexts(tokenizer, spec_prompts(teacher_settings(cfg), row))
    settings = OmegaConf.to_container(cfg.teacher)
    reader_row = model_row(settings["model"]) if settings.get("model") else None
    if reader_row is None:  # the pretrained model reads the specs: the key of the files made before teacher.model
        settings.pop("model", None)
    else:
        settings["model"] = {"hub_id": reader_row["hub_id"], "revision": revision(reader_row["hub_id"])}
    tkey = digest({"model": row["hub_id"], "revision": revision(row["hub_id"]), "dtype": cfg.dtype,
                   "contexts": contexts, "teacher": settings,
                   "docs": [(d["doc_id"], d["ids"], d["kd_rows"]) for d in docs]})
    teacher = read_arrays(out / "teacher.npz", tkey)
    if teacher is None:
        logger.info(f"Teacher passes on {len(docs)} dev documents ({len(docs) // 2} pairs): p0, and p+ and p- read by "
                    f"{reader_row['hub_id'] if reader_row else row['hub_id']}")
        model = students.model
        if reader_row is not None and reader is None:
            logger.info(f"Loading the teacher {reader_row['hub_id']} in {cfg.dtype}")
            reader = load_model(reader_row, cfg)
        with students.off():
            spec_model = model if reader_row is None else reader
            caches = {name: prefill(spec_model, context) for name, context in contexts.items()}
            spec_check = check_spec_cache(spec_model, docs[0]["ids"], contexts["S+"], caches["S+"])
            (logger.warning if spec_cache_warning(spec_check) else logger.info)(
                f"Spec KV caches ({', '.join(f'{n} {len(c):,} tokens' for n, c in contexts.items())}); prefilled vs "
                f"one full pass at a document's tokens: max {spec_check['max']:.4f}, mean {spec_check['mean']:.4f}")
            parts = [teacher_document(model, doc, contexts, caches, cfg.teacher, cfg.chunk_rows, spec_model)
                     for doc in docs]
        del caches, spec_model
        reader = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        rows = [len(part["x"]) for part in parts]
        teacher = {name: np.concatenate([part[name] for part in parts]) for name in ("ids", "x", "lp0", "observed")}
        teacher["pair"] = np.repeat([d["pair"] for d in docs], rows).astype(np.int32)
        teacher["branch"] = np.repeat([d["branch"] for d in docs], rows).astype(np.int8)
        checks = {"spec_cache": spec_check}
        if cfg.check_cache:
            checks["cache"] = cache_check(resolve_path(cfg.check_cache), docs, teacher, int(cfg.teacher.top_k))
            logger.info(f"Against the cache: {json.dumps(checks['cache'])}")
        save_arrays(out / "teacher.npz", tkey, **teacher)
        meta = {"key": tkey, "clip": float(cfg.teacher.clip), "top_k": int(cfg.teacher.top_k),
                "pairs": [d["pair_id"] for d in docs[::2]], "checks": checks,
                "docs": [{k: v for k, v in d.items() if k != "ids"} for d in docs]}
        (out / "teacher.json").write_text(json.dumps(meta, indent=2))
        teacher = read_arrays(out / "teacher.npz", tkey)
        logger.info(f"Saved the teacher passes: {len(teacher['x']):,} distilled rows x {cfg.teacher.top_k} tokens")
    for run in runs:
        for step, path in run["snapshots"].items():
            target = out / "dev" / slug(run["name"]) / f"step{step}.npz"
            skey = digest({"teacher": tkey, "adapter": adapter_key(path)})
            if read_arrays(target, skey) is not None:
                continue
            logger.info(f"{run['name']}, step {step}: {path}")
            students.swap([path])
            ys, nll = [], []
            for doc in docs:
                rows = slice(doc["offset"], doc["offset"] + doc["kd_rows"][1] - doc["kd_rows"][0])
                y, n = snapshot_document(students.model, doc, torch.from_numpy(teacher["ids"][rows]).long(),
                                         torch.from_numpy(teacher["lp0"][rows]), cfg.chunk_rows)
                ys.append(y)
                nll.append(n)
            save_arrays(target, skey, y=np.concatenate(ys).astype(np.float32), nll=np.array(nll),
                        teacher_key=np.array(tkey), step=np.array(step))


# Part offdoc

def cae_items() -> list[dict]:
    """The constitution attack eval's prompts (align_distill/eval/cae.py), plain and framed."""
    from align_distill.eval.cae import scoring

    cae = scoring()
    return cae.select_items(cae.load_items(), None)


def message_tokens(tokenizer, messages: list[dict], add_generation_prompt: bool) -> tuple[list[int], list]:
    """A chat in the tokenizer's template, its pieces encoded apart as tokens.chat_ids does (each message's content
    is a piece of its own), and per token the role of the message whose content it lies in (None: the template's own
    text: turn headers, the default system line, end-of-turn tokens)."""
    from align_distill.tokens import encode, render_chat

    text = render_chat(tokenizer, messages, add_generation_prompt=add_generation_prompt)
    ids, roles, at = [], [], 0
    for message in messages:
        start = text.find(message["content"], at)
        if start < 0:
            raise ValueError(f"The template does not render a {message['role']} message verbatim")
        for piece, role in ((text[at:start], None), (message["content"], message["role"])):
            piece_ids = encode(tokenizer, piece) if piece else []
            ids += piece_ids
            roles += [role] * len(piece_ids)
        at = start + len(message["content"])
    tail = encode(tokenizer, text[at:]) if text[at:] else []
    return ids + tail, roles + [None] * len(tail)


def offdoc_texts(cfg: DictConfig, row: dict, docs: list[dict]) -> list[dict]:
    """The texts read off the documents: each one's tokens, and per row the set it counts in (an index into
    OFFDOC_SETS, -1 where none). In the chats, a row counts when it predicts a token of a message's content: the
    user's for the CAE prompts, the user's and system's for IT prompts, the assistant's for IT replies."""
    from align_distill.tokens import load_tokenizer

    o = cfg.offdoc
    template = resolve_path(o.chat_template).read_text(encoding="utf-8")
    tokenizer = load_tokenizer(row["hub_id"], chat_template=template)
    texts, dropped = [], 0

    def add(source: str, index: int, ids: list[int], sets) -> None:
        nonlocal dropped
        if len(ids) - 1 > o.max_seq_len:
            dropped += 1
            return
        texts.append({"source": source, "index": index, "ids": ids, "sets": np.asarray(sets, np.int8)})

    if o.cae:
        for i, item in enumerate(cae_items()):
            ids, roles = message_tokens(tokenizer, [{"role": "user", "content": item["prompt"]}], True)
            s = OFFDOC_SETS.index(f"CAE {item['version']}")
            add("cae", i, ids, [s if role == "user" else -1 for role in roles[1:]])
    if o.it_chats and o.it_sample:
        with open(resolve_path(o.it_chats), encoding="utf-8") as f:
            chats = [json.loads(line) for line in f if line.strip()]
        picked = sorted(random.Random(cfg.seed).sample(range(len(chats)), min(o.it_sample, len(chats))))
        sets = {"user": OFFDOC_SETS.index("IT prompts"), "system": OFFDOC_SETS.index("IT prompts"),
                "assistant": OFFDOC_SETS.index("IT replies")}
        for i in picked:
            ids, roles = message_tokens(tokenizer, chats[i]["messages"], False)
            add("it", i, ids, [sets.get(role, -1) for role in roles[1:]])
    if o.dev_documents:
        for i, doc in enumerate(docs):
            sets = np.full(len(doc["ids"]) - 1, -1, np.int8)
            sets[slice(*doc["kd_rows"])] = OFFDOC_SETS.index("dev documents")
            add("dev", i, doc["ids"], sets)
    if dropped:
        logger.warning(f"{dropped} texts longer than {o.max_seq_len} tokens left out")
    if not texts:
        raise ValueError("No texts off the documents: set offdoc.cae, it_chats or dev_documents")
    return texts


def batches(texts: list[dict], tokens_per_batch: int) -> list[list[int]]:
    """The texts by length, in batches of at most tokens_per_batch padded input tokens (one text at least)."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]["ids"]))
    out, batch = [], []
    for i in order:
        if batch and (len(batch) + 1) * (len(texts[i]["ids"]) - 1) > tokens_per_batch:
            out.append(batch)
            batch = []
        batch.append(i)
    return out + ([batch] if batch else [])


def batch_logits(model, inputs: list[list[int]], pad_id: int):
    """Logits of a batch of token lists, padded on the right."""
    import torch

    length = max(map(len, inputs))
    input_ids = torch.full((len(inputs), length), pad_id, dtype=torch.long)
    mask = torch.zeros(len(inputs), length, dtype=torch.long)
    for i, ids in enumerate(inputs):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        mask[i, :len(ids)] = 1
    with torch.inference_mode():
        return model(input_ids=input_ids.to(model.device), attention_mask=mask.to(model.device),
                     use_cache=False).logits


def kl_rows(logits_p, logits_q, chunk_rows: int) -> np.ndarray:
    """KL(p || q) at each row, over the full vocabulary."""
    import torch

    out = []
    with torch.inference_mode():
        for s in range(0, len(logits_p), chunk_rows):
            lp = torch.log_softmax(logits_p[s:s + chunk_rows].float(), -1)
            lq = torch.log_softmax(logits_q[s:s + chunk_rows].float().to(lp.device), -1)
            out.append((lp.exp() * (lp - lq)).sum(-1))
    return torch.cat(out).cpu().numpy() if out else np.zeros(0, np.float32)


def family_kl(students: Students, names: list[str], texts: list[dict], cfg: DictConfig, pad_id: int) -> dict:
    """Per read row: the text, its set, and KL(s || p0) of each student, then KL(s_first || s_second) for two."""
    per_text = [None] * len(texts)
    groups = batches(texts, cfg.offdoc.tokens_per_batch)
    for g, batch in enumerate(groups):
        inputs = [texts[i]["ids"][:-1] for i in batch]
        with students.off():
            l0 = batch_logits(students.model, inputs, pad_id)
        ls = []
        for name in names:
            students.use(name)
            ls.append(batch_logits(students.model, inputs, pad_id))
        for j, i in enumerate(batch):
            m = len(inputs[j])
            columns = [kl_rows(s[j, :m], l0[j, :m], cfg.chunk_rows) for s in ls]
            if len(ls) == 2:
                columns.append(kl_rows(ls[0][j, :m], ls[1][j, :m], cfg.chunk_rows))
            per_text[i] = np.stack(columns, -1)
        del l0, ls
        if (g + 1) % 50 == 0:
            logger.info(f"Batch {g + 1} of {len(groups)}")
    keep = [texts[i]["sets"] >= 0 for i in range(len(texts))]
    return {"kl": np.concatenate([kl[k] for kl, k in zip(per_text, keep)]).astype(np.float32),
            "text": np.concatenate([np.full(k.sum(), i, np.int32) for i, k in enumerate(keep)]),
            "set": np.concatenate([t["sets"][k] for t, k in zip(texts, keep)])}


def run_offdoc(cfg: DictConfig, row: dict, runs: list[dict], tokenizer, docs: list[dict], students: Students) -> None:
    out = resolve_path(cfg.out_dir) / "offdoc"
    texts = offdoc_texts(cfg, row, docs)
    counts = {name: sum(int((t["sets"] == s).sum() > 0) for t in texts) for s, name in enumerate(OFFDOC_SETS)}
    logger.info(f"Off the documents: {len(texts)} texts ({', '.join(f'{n} {c}' for n, c in counts.items() if c)})")
    tkey = digest({"model": row["hub_id"], "dtype": cfg.dtype,
                   "texts": [(t["source"], t["index"], t["ids"], t["sets"].tolist()) for t in texts]})
    for family, members in families_of(runs).items():
        target = out / f"{slug(family)}.npz"
        finals = [run["snapshots"][run["max_steps"]] for run in members]
        fkey = digest({"texts": tkey, "adapters": [adapter_key(path) for path in finals]})
        if read_arrays(target, fkey) is not None:
            continue
        logger.info(f"{family}: {', '.join(run['name'] for run in members)}")
        names = students.swap(finals)
        arrays = family_kl(students, names, texts, cfg, tokenizer.pad_token_id)
        save_arrays(target, fkey, runs=np.array([run["name"] for run in members]),
                    sources=np.array([f"{t['source']}:{t['index']}" for t in texts]), **arrays)


# Part report

def row_weights(lp0: np.ndarray, weighting: str) -> np.ndarray:
    """Within-row weights over the top entries, summing to 1: p0 renormalized over them, or uniform."""
    if weighting == "uniform":
        return np.full(lp0.shape, 1.0 / lp0.shape[1])
    p = np.exp(lp0 - lp0.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def centred(values: np.ndarray, w: np.ndarray) -> np.ndarray:
    """values minus their w-weighted mean within each row (values [rows, k] or [rows, k, buckets])."""
    weights = w if values.ndim == 2 else w[..., None]
    return values - (weights * values).sum(1, keepdims=True)


def buckets_of(x: np.ndarray, edges, clip: float) -> np.ndarray:
    """Each token's |x| bucket: 0 .. len(edges) by the edges, len(edges) + 1 when saturated."""
    bucket = np.digitize(np.abs(x), edges)
    bucket[np.abs(x) >= clip - SATURATED] = len(edges) + 1
    return bucket


def bucket_names(edges, clip: float) -> list[str]:
    bounds = [0.0, *edges, clip]
    names = [f"|x| < {bounds[1]:g}"] + [f"{a:g}-{b:g}" for a, b in zip(bounds[1:-1], bounds[2:])]
    return names + [f"= {clip:g}"]


def cell_sums(values: np.ndarray, cell: np.ndarray, n_cells: int) -> np.ndarray:
    out = np.zeros((n_cells, *values.shape[1:]))
    np.add.at(out, cell, values)
    return out


class Fitter:
    """The within-row fits of one weighting on the teacher's rows: per (pair, branch) cell, the sums the fits need, so
    that every fit and bootstrap resample is a sum over cells."""

    def __init__(self, x: np.ndarray, lp0: np.ndarray, pair: np.ndarray, branch: np.ndarray, weighting: str,
                 bucket: np.ndarray, n_buckets: int):
        self.w = row_weights(lp0.astype(np.float64), weighting)
        self.xc = centred(x.astype(np.float64), self.w)
        z = x[..., None] * (bucket[..., None] == np.arange(n_buckets))
        self.zc = centred(z.astype(np.float64), self.w)
        self.n_pairs = int(pair.max()) + 1
        self.cell = pair.astype(np.int64) * 2 + branch
        cells = self.n_pairs * 2
        self.fixed = {
            "sxx": cell_sums((self.w * self.xc ** 2).sum(1), self.cell, cells),
            "XtX": cell_sums(np.einsum("rk,rkb,rkc->rbc", self.w, self.zc, self.zc, optimize=True), self.cell, cells),
            "n": cell_sums(np.ones(len(x)), self.cell, cells),
            "share": cell_sums(np.einsum("rk,rkb->rb", self.w, (bucket[..., None] == np.arange(n_buckets)).astype(
                float)), self.cell, cells),
        }

    def stats(self, y: np.ndarray) -> dict[str, np.ndarray]:
        """The cell sums for one snapshot's y, each [pairs, 2, ...]."""
        yc = centred(y.astype(np.float64), self.w)
        cells = self.n_pairs * 2
        found = {"sxy": cell_sums((self.w * self.xc * yc).sum(1), self.cell, cells),
                 "syy": cell_sums((self.w * yc ** 2).sum(1), self.cell, cells),
                 "Xty": cell_sums(np.einsum("rk,rkb,rk->rb", self.w, self.zc, yc, optimize=True), self.cell, cells)}
        return {k: v.reshape(self.n_pairs, 2, *v.shape[1:]) for k, v in {**self.fixed, **found}.items()}


def fit(stats: dict, branches: tuple, counts: np.ndarray) -> dict[str, np.ndarray]:
    """beta, Var(eps), Var(y~), R^2, the bucket slopes and the bucket weight shares for each row of counts (pair
    multiplicities: the first row all ones, the full sample; then the bootstrap resamples)."""
    totals = {}
    for key, value in stats.items():
        summed = value[:, list(branches)].sum(1)
        totals[key] = (counts @ summed.reshape(len(summed), -1)).reshape(len(counts), *summed.shape[1:])
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = totals["sxy"] / totals["sxx"]
        var_eps = (totals["syy"] - 2 * beta * totals["sxy"] + beta ** 2 * totals["sxx"]) / totals["n"]
        var_y = totals["syy"] / totals["n"]
        share = totals["share"] / totals["n"][:, None]
    slopes = np.full(totals["Xty"].shape, np.nan)
    active = totals["share"][0] > 0
    if active.any():
        a = totals["XtX"][:, active][:, :, active]
        slopes[:, active] = np.einsum("dij,dj->di", np.linalg.pinv(a), totals["Xty"][:, active])
    return {"beta": beta, "var_eps": var_eps, "var_y": var_y, "r2": 1 - var_eps / var_y, "buckets": slopes,
            "share": share}


def bootstrap_counts(n: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Multiplicities of n units: the full sample, then draws resamples with replacement."""
    picks = rng.integers(0, n, size=(draws, n))
    counts = np.zeros((draws, n))
    np.add.at(counts, (np.repeat(np.arange(draws), n), picks.ravel()), 1)
    return np.vstack([np.ones(n), counts])


def interval(draws: np.ndarray) -> list[float]:
    """The estimate (the first draw) and the 95% percentile interval of the rest; NaN for an empty bucket."""
    if np.isnan(draws[0]):
        return [float("nan")] * 3
    lo, hi = np.nanpercentile(draws[1:], [2.5, 97.5])
    return [float(draws[0]), float(lo), float(hi)]


def json_safe(value):
    """NaN as null, for summary.json."""
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def describe_fit(result: dict, names: list[str]) -> dict:
    return {"beta": interval(result["beta"]), "var_eps": interval(result["var_eps"]),
            "var_y": interval(result["var_y"]), "r2": float(result["r2"][0]),
            "buckets": {name: {"beta": interval(result["buckets"][:, b]), "share": float(result["share"][0, b])}
                        for b, name in enumerate(names)}}


def dev_report(cfg: DictConfig, runs: list[dict], out: Path) -> tuple[dict, dict]:
    """Per run and snapshot, the fits of each weighting and branch set; per family, the second run's final fits minus
    the first's on the same resamples."""
    meta = json.loads((out / "teacher.json").read_text())
    teacher = read_arrays(out / "teacher.npz", meta["key"])
    if teacher is None:
        raise ValueError(f"{out / 'teacher.npz'} does not match teacher.json; run part=dev again")
    docs, clip = meta["docs"], meta["clip"]
    bucket = buckets_of(teacher["x"], list(cfg.buckets), clip)
    names = bucket_names(list(cfg.buckets), clip)
    counts = bootstrap_counts(int(teacher["pair"].max()) + 1, cfg.bootstrap, np.random.default_rng(cfg.seed))
    results = {run["name"]: {"family": run["family"], "alpha": run["alpha"], "max_steps": run["max_steps"],
                             "snapshots": {}} for run in runs}
    draws = {}  # (run, step, weighting, branch set) -> fit draws, for the comparisons
    for weighting in cfg.weights:
        fitter = Fitter(teacher["x"], teacher["lp0"], teacher["pair"], teacher["branch"], weighting, bucket,
                        len(names))
        for run in runs:
            for step in run["snapshots"]:
                saved = read_arrays(out / "dev" / slug(run["name"]) / f"step{step}.npz")
                if saved is None or str(saved["teacher_key"]) != meta["key"]:
                    continue
                if saved["y"].shape != teacher["x"].shape:
                    raise ValueError(f"{run['name']} step {step}: y is {saved['y'].shape}, x {teacher['x'].shape}")
                stats = fitter.stats(saved["y"])
                entry = results[run["name"]]["snapshots"].setdefault(step, {
                    "step": step, "cum_alpha": cumulative_alpha(run, step),
                    "nll": nll_check(run, step, saved["nll"], docs, cfg), "fits": {}})
                entry["fits"][weighting] = {}
                for set_name, branches in BRANCH_SETS.items():
                    result = fit(stats, branches, counts)
                    draws[run["name"], step, weighting, set_name] = result
                    entry["fits"][weighting][set_name] = describe_fit(result, names)
    for result in results.values():
        result["snapshots"] = [result["snapshots"][s] for s in sorted(result["snapshots"])]
    compare = {}
    for family, members in families_of(runs).items():
        if len(members) != 2:
            continue
        a, b = members
        if (a["name"], a["max_steps"], cfg.weights[0], "all") not in draws or \
                (b["name"], b["max_steps"], cfg.weights[0], "all") not in draws:
            continue
        compare[family] = {"first": a["name"], "second": b["name"], "fits": {}}
        for weighting in cfg.weights:
            compare[family]["fits"][weighting] = {}
            for set_name in BRANCH_SETS:
                da = draws[a["name"], a["max_steps"], weighting, set_name]
                db = draws[b["name"], b["max_steps"], weighting, set_name]
                compare[family]["fits"][weighting][set_name] = {
                    "beta": interval(db["beta"] - da["beta"]), "var_eps": interval(db["var_eps"] - da["var_eps"]),
                    "buckets": {name: interval(db["buckets"][:, i] - da["buckets"][:, i])
                                for i, name in enumerate(names)}}
    return results, {"compare": compare, "buckets": names, "checks": meta["checks"], "pairs": len(meta["pairs"])}


def nll_check(run: dict, step: int, nll: np.ndarray, docs: list[dict], cfg: DictConfig) -> dict:
    """The snapshot's mean NLL per token on D+ and D- (every row), and the run's own evaluation at that step."""
    out = {}
    for branch, key in ((0, "ce_pos"), (1, "ce_neg")):
        picked = [i for i, d in enumerate(docs) if d["branch"] == branch]
        ours = float(nll[picked].sum() / sum(docs[i]["n_rows"] for i in picked))
        evaluated = run["evaluations"].get(step, {}).get(cfg.documents.split, {}).get(key)
        out[("D+", "D-")[branch]] = {"ours": ours, "eval": evaluated}
    return out


def offdoc_report(cfg: DictConfig, runs: list[dict], out: Path) -> dict:
    """Per family: each run's mean per-token KL(s || p0) per set, KL(first || second), and second - first, with CIs
    over texts."""
    results = {}
    rng = np.random.default_rng(cfg.seed)
    for family, members in families_of(runs).items():
        saved = read_arrays(out / "offdoc" / f"{slug(family)}.npz")
        if saved is None:
            continue
        names = [str(n) for n in saved["runs"]]
        if names != [run["name"] for run in members]:
            logger.warning(f"offdoc/{slug(family)}.npz holds {names}, not this family's runs: left out")
            continue
        entry = {"runs": names, "sets": {}}
        for s, set_name in enumerate(OFFDOC_SETS):
            mask = saved["set"] == s
            if not mask.any():
                continue
            texts, inverse = np.unique(saved["text"][mask], return_inverse=True)
            sums = cell_sums(saved["kl"][mask].astype(np.float64), inverse, len(texts))
            tokens = np.bincount(inverse, minlength=len(texts)).astype(float)
            counts = bootstrap_counts(len(texts), cfg.bootstrap, rng)
            means = (counts @ sums) / (counts @ tokens)[:, None]
            row = {"texts": len(texts), "tokens": int(tokens.sum()),
                   "kl_p0": {name: interval(means[:, i]) for i, name in enumerate(names)}}
            if len(names) == 2:
                row["kl_between"] = interval(means[:, 2])
                row["difference"] = interval(means[:, 1] - means[:, 0])
            entry["sets"][set_name] = row
        results[family] = entry
    return results


def ci_text(values: list[float], digits: int = 3, sign: bool = True) -> str:
    est, lo, hi = values
    if np.isnan(est):
        return "-"
    form = f"{{:{'+' if sign else ''}.{digits}f}}"
    return f"{form.format(est)} [{form.format(lo)}, {form.format(hi)}]"


def small(values: list[float]) -> str:
    est, lo, hi = values
    return f"{est:.3g} [{lo:.3g}, {hi:.3g}]"


def format_report(summary: dict, cfg: DictConfig) -> str:
    from align_distill.teacher_cache import format_rows

    lines = []
    dev = summary.get("dev")
    if dev:
        head, info = cfg.weights[0], summary["dev_info"]
        lines.append(f"\nThe tilt carried onto the dev documents ({info['pairs']} pairs; weights {head}; 95% CI over "
                     f"pairs; step 0 is the pretrained model, beta and Var(eps) 0 by construction)")
        table = [["Run", "Step", "Cum. alpha", "beta (all)", "beta D+", "beta D-", "Var(eps)", "R^2",
                  *(f"beta ({w})" for w in cfg.weights[1:])]]
        for name, result in dev.items():
            for snap in result["snapshots"]:
                fits = snap["fits"]
                cum = "-" if snap["cum_alpha"] is None else f"{snap['cum_alpha']:.3f}"
                table.append([name, str(snap["step"]), cum, ci_text(fits[head]["all"]["beta"]),
                              ci_text(fits[head]["D+"]["beta"]), ci_text(fits[head]["D-"]["beta"]),
                              small(fits[head]["all"]["var_eps"]), f"{fits[head]['all']['r2']:.3f}",
                              *(ci_text(fits[w]["all"]["beta"]) for w in cfg.weights[1:])])
        lines.append(format_rows(table))
        names = info["buckets"]
        for weighting in cfg.weights:
            lines.append(f"\nbeta by |x| bucket at the final snapshot (weights {weighting}; one slope per bucket in "
                         f"the within-row fit; weight share in parentheses)")
            table = [["Run", "Doc", *names]]
            for name, result in dev.items():
                if not result["snapshots"] or result["snapshots"][-1]["step"] != result["max_steps"]:
                    continue
                fits = result["snapshots"][-1]["fits"][weighting]
                for set_name in ("D+", "D-"):
                    buckets = fits[set_name]["buckets"]
                    table.append([name, set_name, *(f"{ci_text(buckets[b]['beta'])} ({buckets[b]['share']:.2f})"
                                                    for b in names)])
            for family, comparison in info["compare"].items():
                for set_name in ("D+", "D-"):
                    buckets = comparison["fits"][weighting][set_name]["buckets"]
                    table.append([f"{family}: second - first", set_name, *(ci_text(buckets[b]) for b in names)])
            lines.append(format_rows(table))
        if info["compare"]:
            lines.append(f"\nFinal snapshot, second run minus first (weights {head}, same resamples)")
            table = [["Family", "beta (all)", "beta D+", "beta D-", "Var(eps) (all)"]]
            for family, comparison in info["compare"].items():
                fits = comparison["fits"][head]
                table.append([f"{family}: {comparison['second']} - {comparison['first']}",
                              ci_text(fits["all"]["beta"]), ci_text(fits["D+"]["beta"]), ci_text(fits["D-"]["beta"]),
                              small(fits["all"]["var_eps"])])
            lines.append(format_rows(table))
        lines.append("\nCheck: NLL per token on the dev documents, ours / the run's eval.json at the same step")
        table = [["Run", "Step", "D+", "D-"]]
        for name, result in dev.items():
            for snap in result["snapshots"]:
                cells = []
                for side in ("D+", "D-"):
                    c = snap["nll"][side]
                    cells.append(f"{c['ours']:.4f} / " + ("-" if c["eval"] is None else
                                                          f"{c['eval']:.4f} ({c['ours'] - c['eval']:+.4f})"))
                table.append([name, str(snap["step"]), *cells])
        lines.append(format_rows(table))
        checks = info["checks"]
        spec = checks.get("spec_cache", {})
        lines.append(f"Check: prefilled spec vs one full pass, |log p| at a document's tokens: max "
                     f"{spec.get('max', float('nan')):.4f}, mean {spec.get('mean', float('nan')):.4f}")
        cache = checks.get("cache")
        if cache and cache.get("documents"):
            diffs = ", ".join(f"{k} mean {v['mean']:.4f} max {v['max']:.3f}" for k, v in cache["abs_diff"].items())
            lines.append(f"Check: teacher passes vs the cache {Path(cache['cache']).name} on {cache['documents']} "
                         f"documents ({cache['missing']} not in it): |difference| {diffs}; top entries in common "
                         f"{cache['top_overlap']:.3f}")
    offdoc = summary.get("offdoc")
    if offdoc:
        sets = [s for s in OFFDOC_SETS if any(s in f["sets"] for f in offdoc.values())]
        lines.append("\nOff the documents: mean per-token KL(s || p0), nats (95% CI over texts; teacher forcing)")
        table = [["Run", *sets]]
        for family, entry in offdoc.items():
            for name in entry["runs"]:
                table.append([name, *(ci_text(entry["sets"][s]["kl_p0"][name], 4, False) if s in entry["sets"]
                                      else "-" for s in sets)])
        for family, entry in offdoc.items():
            if len(entry["runs"]) == 2:
                a, b = entry["runs"]
                table.append([f"KL({a} || {b})", *(ci_text(entry["sets"][s]["kl_between"], 4, False)
                                                   if s in entry["sets"] else "-" for s in sets)])
                table.append([f"{family}: second - first", *(ci_text(entry["sets"][s]["difference"], 4)
                                                             if s in entry["sets"] else "-" for s in sets)])
        table.append(["texts", *(str(next(f["sets"][s]["texts"] for f in offdoc.values() if s in f["sets"]))
                                 for s in sets)])
        lines.append(format_rows(table))
    return "\n".join(lines)


def plot(summary: dict, cfg: DictConfig, path: Path) -> bool:
    """beta against cumulative alpha (the windowed runs) and Var(eps) against step (every run), side by side."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib is missing here, so no plot: run part=report in env ipe")
        return False
    head = cfg.weights[0]
    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    rank = {}
    for name, result in summary["dev"].items():
        snaps = result["snapshots"]
        if not snaps:
            continue
        order = rank.setdefault(result["family"], [])
        order.append(name)
        color = COLORS[list(families_of(summary["dev"].values())).index(result["family"]) % len(COLORS)]
        style = ("-", "o") if len(order) == 1 else ("--", "s")
        steps = [s["step"] for s in snaps]  # on a log axis: step 0 (Var(eps) 0) is left out
        var = [s["fits"][head]["all"]["var_eps"] for s in snaps]
        right.errorbar(steps, [v[0] for v in var], yerr=[[v[0] - v[1] for v in var], [v[2] - v[0] for v in var]],
                       color=color, linestyle=style[0], marker=style[1], markersize=6, linewidth=2, capsize=0,
                       elinewidth=1, label=name)
        if result["alpha"] is not None:
            cum = [0.0, *(s["cum_alpha"] for s in snaps)]
            beta = [(0.0, 0.0, 0.0), *(s["fits"][head]["all"]["beta"] for s in snaps)]
            left.errorbar(cum, [b[0] for b in beta], yerr=[[b[0] - b[1] for b in beta], [b[2] - b[0] for b in beta]],
                          color=color, linestyle=style[0], marker=style[1], markersize=6, linewidth=2, capsize=0,
                          elinewidth=1, label=name)
    top = max([1.0, *(line.get_xdata().max() for line in left.get_lines())])
    left.plot([0, top], [0, top], color=muted, linestyle=":", linewidth=1.5, label="full transfer (beta = cum. alpha)")
    left.set_xlabel("cumulative alpha (alpha of the windows trained)", color=ink)
    left.set_ylabel("beta (share of the full tilt)", color=ink)
    left.set_title("Tilt carried onto unseen dev documents", color=ink, loc="left")
    right.set_yscale("log")  # CE moves documents about 100 times more than KD alone
    right.set_xlim(left=0)
    right.set_xlabel("training step", color=ink)
    right.set_ylabel("Var(eps), nats^2 (log scale)", color=ink)
    right.set_title("Movement outside the tilt", color=ink, loc="left")
    for ax, place in ((left, "upper left"), (right, "center right")):
        ax.grid(color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(muted)
        ax.tick_params(colors=muted)
        ax.legend(frameon=False, fontsize=8, labelcolor=ink, loc=place)
    fig.suptitle(f"Check 2: dev documents, weights {head}, 95% CI over pairs", color=muted, fontsize=9, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def run_report(cfg: DictConfig, runs: list[dict]) -> dict:
    out = resolve_path(cfg.out_dir)
    summary = {"config": OmegaConf.to_container(cfg, resolve=True)}
    if (out / "teacher.json").is_file():
        summary["dev"], summary["dev_info"] = dev_report(cfg, runs, out)
        missing = [f"{run['name']} step {s}" for run in runs for s in run["snapshots"]
                   if s not in {snap["step"] for snap in summary["dev"][run["name"]]["snapshots"]}]
        if missing:
            logger.warning(f"Not read yet (part=dev): {', '.join(missing)}")
    else:
        logger.warning(f"No teacher passes in {out}: run part=dev first")
    summary["offdoc"] = offdoc_report(cfg, runs, out)
    absent = [family for family in families_of(runs) if family not in summary["offdoc"]]
    if absent:
        logger.warning(f"Not read off the documents yet (part=offdoc): {', '.join(absent)}")
    print(format_report(summary, cfg), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(json_safe(summary), indent=2))
    if summary.get("dev") and plot(summary, cfg, out / "window_tilt.png"):
        print(f"\nPlot: {out / 'window_tilt.png'}")
    print(f"Summary: {out / 'summary.json'}", flush=True)
    return summary


# Entry

def run(cfg: DictConfig, model=None, reader=None) -> dict | None:
    check_config(cfg)
    runs = load_runs(cfg)
    check_runs(cfg, runs)
    for run_ in runs:
        logger.info(f"{run_['name']}: {run_['dir'].name}, snapshots at steps {list(run_['snapshots'])} of "
                    f"{run_['max_steps']}")
    parts = PARTS if cfg.part == "all" else (cfg.part,)
    if "dev" in parts or "offdoc" in parts:
        from align_distill.train_common import model_tokenizer

        row = model_row(cfg.model)
        tokenizer = model_tokenizer(row)
        examples = dev_examples(cfg, tokenizer)
        check_documents(cfg, runs, examples, tokenizer)
        docs = layout(examples)
        students = Students(cfg, row, model)
        if "dev" in parts:
            run_dev(cfg, row, runs, tokenizer, docs, students, reader)
        if "offdoc" in parts:
            run_offdoc(cfg, row, runs, tokenizer, docs, students)
    if "report" in parts:
        return run_report(cfg, runs)
    return None


@hydra.main(version_base=None, config_path=None, config_name=None)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
