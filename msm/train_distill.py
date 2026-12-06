"""Stage 8 of spec context distillation (docs/spec_context_distill.md): LoRA training of the student, Llama-3.1-8B
with a fresh LoRA, on the minimal pairs of a data run toward the teacher cache's target q, with no spec in its context.
With a cache anchored at a LoRA (anchor_adapter, e.g. the CE-only student), the student continues that LoRA instead
(init_adapter), so that it starts at p0. Without KD (loss.kd_weight 0) q is read for the diagnostics only, so the
student may continue any LoRA, e.g. the KD-only student trained further with CE alone. Configured by
msm/conf/train_distill.yaml; the loss and the evaluation are in msm/trainer_distill.py.

The student trains on the cache's train pairs. It is evaluated on the dev and test pairs at the start, where it is
still the LoRA it starts from (p0: the base model or the anchor adapter, unless a CE-only student continues another
LoRA), every training.eval_steps, and at the end. The run ends by printing the last evaluation
against the first, next to the cache's p0 and q. The adapter, tokenizer and chat template are saved to
<out_dir>/<run name>/final, the INIT_ADAPTER of train_aft.sh, and the evaluations to <out_dir>/<run name>/eval.json.
optimizer.name selects Trainer's AdamW (as MSM) or Muon, LoRA+, Lion or schedule-free AdamW (msm/optim.py).

With online.tilt (teacher or self), the windowed students (msm/trainer_online.py): the training batches' q is computed
during training, anchored on a snapshot of the student that moves every online.window_steps steps, with the cache's
alpha, clip, top_k and specs; the tilt is read by the cache's IT teacher (its adapter loaded next to the student's) or
by the snapshot itself. The cache still gives the documents and the evaluations' q.

Usage (scripts/msm/train_distill.sh chooses the settings):
    torchrun --standalone --nproc_per_node=4 -m msm.train_distill name=main
    torchrun --standalone --nproc_per_node=4 -m msm.train_distill \
        "cache=data/msm/distill/main/teacher_cache/a1-clipnone-base-k64-*"
"""

from __future__ import annotations

import math
from pathlib import Path

import hydra
import numpy as np
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from msm.datagen.utils import load_json, save_json
from msm.distill_probe import format_rows, nats, pct
from msm.distill_teacher_cache import BRANCHES, REGIONS, TARGET_BRANCHES, build_cache_contexts, load_cache, mean
from msm.optim import OPTIMIZERS, SCHEDULE_FREE_SCHEDULES
from msm.train_common import load_model, load_tokenizer, resolve_adapter, start_run, training_arguments
from msm.train_data import resolve_path
from msm.trainer_distill import KD_DOCUMENTS, OPENINGS, DistillCollator, DistillTrainer, build_examples
from msm.trainer_online import TILTS, OnlineDistillTrainer, load_teacher_adapter

EVAL_SPLITS = ("dev", "test")
MSM_LEARNING_RATE, MSM_WEIGHT_DECAY = 1.0e-4, 0.01  # msm/conf/train_msm.yaml; run names tag other values


def scientific(x: float) -> str:
    """A run-name number in short scientific notation: 2e-4, 1.5e-4."""
    mantissa, exponent = f"{x:e}".split("e")
    return f"{float(mantissa):g}e{int(exponent)}"


def resolve_cache(pattern: str) -> Path:
    """The finished teacher cache (with meta.json) that a path names. Its last part may be a glob, such as
    a1-clip4-base-k64-*, which must match exactly one."""
    path = resolve_path(pattern)
    matches = sorted(p for p in path.parent.glob(path.name) if (p / "meta.json").exists())
    if len(matches) != 1:
        error = FileNotFoundError if not matches else ValueError
        raise error(f"cache={pattern} must match one finished teacher cache, not "
                    f"{', '.join(p.name for p in matches) or 'none'}")
    return matches[0]


def run_name(cfg: DictConfig, cache_dir: Path) -> str:
    """distill_<data run>_<cache settings>_seed<seed>, then the loss settings that differ from the defaults (ce<w>,
    kd<w>, kd-pos/neg, no-opening, neg-to-decision), a windowed student's online-<tilt>-w<window steps>, the optimizer
    other than adamw (muon, loraplus, lion, schedule-free-adamw), a learning rate or weight decay other than MSM's
    (lr<rate>, wd<decay>) and the suffix; without timestamp. The cache settings are its key without the hash, e.g.
    a1-clip4-base-k64."""
    loss, online = cfg.loss, cfg.get("online") or {}
    tags = [f"ce{loss.ce_weight:g}"] if loss.ce_weight != 1 else []
    tags += [f"kd{loss.kd_weight:g}"] if loss.kd_weight != 1 else []
    tags += [f"kd-{loss.kd_documents}"] if loss.kd_documents != "both" else []
    tags += ["no-opening"] if loss.opening == "none" else []
    tags += [] if loss.neg_after_decision else ["neg-to-decision"]
    tags += [f"online-{online.tilt}-w{online.window_steps}"] if online.get("tilt") else []
    tags += [cfg.optimizer.name.replace("_", "-")] if cfg.optimizer.name != "adamw" else []
    tags += [f"lr{scientific(cfg.training.learning_rate)}"] if cfg.training.learning_rate != MSM_LEARNING_RATE else []
    tags += [f"wd{cfg.training.weight_decay:g}"] if cfg.training.weight_decay != MSM_WEIGHT_DECAY else []
    data_run = cache_dir.parents[1].name  # data/msm/distill/<name>/teacher_cache/<key>
    return "_".join(["distill", data_run, cache_dir.name.rsplit("-", 1)[0], f"seed{cfg.seed}", *tags,
                     *([cfg.suffix] if cfg.suffix else [])])


def check_config(cfg: DictConfig, meta: dict) -> None:
    """Fail before any loading on settings that cannot work; meta is the cache's meta.json."""
    loss = cfg.loss
    direction = cfg.get("direction", "affordability")
    cached_direction = meta["config"].get("direction", "affordability")
    if direction not in TARGET_BRANCHES:
        raise ValueError(f"direction must be one of {tuple(TARGET_BRANCHES)}, not {direction!r}")
    if direction != cached_direction:
        raise ValueError(f"direction={direction} requires a matching teacher cache, not direction={cached_direction}")
    for name in ("ce_weight", "kd_weight"):
        if not (math.isfinite(loss[name]) and loss[name] >= 0):
            raise ValueError(f"loss.{name} must be a finite weight >= 0, not {loss[name]}")
    if loss.ce_weight == 0 and loss.kd_weight == 0:
        raise ValueError("loss.ce_weight and loss.kd_weight are both 0: nothing to train")
    if loss.opening not in OPENINGS:
        raise ValueError(f"loss.opening must be one of {OPENINGS}, not {loss.opening!r}")
    if loss.kd_documents not in KD_DOCUMENTS:
        raise ValueError(f"loss.kd_documents must be one of {KD_DOCUMENTS}, not {loss.kd_documents!r}")
    if not cfg.eval.splits or set(cfg.eval.splits) - set(EVAL_SPLITS):
        raise ValueError(f"eval.splits must come from {EVAL_SPLITS}, not {list(cfg.eval.splits)}")
    optimizer = cfg.optimizer.name
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"optimizer.name must be one of {OPTIMIZERS}, not {optimizer!r}")
    if optimizer != "adamw" and cfg.training.optim != "adamw_torch":
        raise ValueError(f"training.optim selects Trainer's own optimizer, which optimizer.name={optimizer} replaces: "
                         f"leave it at adamw_torch, not {cfg.training.optim}")
    if optimizer == "schedule_free_adamw" and cfg.training.lr_scheduler_type not in SCHEDULE_FREE_SCHEDULES:
        raise ValueError("schedule_free_adamw replaces the decay of the learning rate: use "
                         f"training.lr_scheduler_type=constant_with_warmup, not {cfg.training.lr_scheduler_type}")
    if meta["config"]["model"] != cfg.model:
        raise ValueError(f"The cache's p0 is {meta['config']['model']}, but the student is {cfg.model}: the student "
                         "must start where q is anchored")
    # KD trains toward q, which is p0 tilted: the student must start at p0. Without KD, q only feeds the diagnostics.
    anchor_adapter = meta["config"].get("anchor_adapter")
    if loss.kd_weight > 0 and resolve_adapter(cfg.get("init_adapter")) != resolve_adapter(anchor_adapter):
        raise ValueError(f"The cache's p0 is anchor={meta['config'].get('anchor')} with "
                         f"{f'the adapter {anchor_adapter}' if anchor_adapter else 'no adapter'}, but the student "
                         f"starts from {cfg.get('init_adapter') or 'a fresh LoRA'}: the student must start where q is "
                         "anchored (init_adapter is the cache's anchor_adapter); only a run without KD may start "
                         "elsewhere")
    online = cfg.get("online") or {}
    if online.get("tilt") is not None:
        check_online(cfg, meta)


def check_online(cfg: DictConfig, meta: dict) -> None:
    """A windowed student: q_0 must be the cache's q, so the cache must be the mirror one with the base anchor in the
    affordability direction, and the student a fresh LoRA; tilt=teacher reads the cache's IT adapter."""
    online, settings = cfg.online, meta["config"]
    if online.tilt not in TILTS:
        raise ValueError(f"online.tilt must be null or one of {TILTS}, not {online.tilt!r}")
    if cfg.loss.kd_weight <= 0:
        raise ValueError("A windowed student computes q for KD: loss.kd_weight must be positive")
    if online.window_steps < 1 or cfg.training.save_steps % online.window_steps:
        raise ValueError(f"online.window_steps must be at least 1 and divide training.save_steps, so that a checkpoint "
                         f"starts a window, not {online.window_steps} and {cfg.training.save_steps}")
    found = {"reference": settings.get("reference", "mirror"), "direction": settings.get("direction", "affordability"),
             "anchor": settings.get("anchor"), "teacher_model": settings.get("teacher_model")}
    expected = {"reference": "mirror", "direction": "affordability", "anchor": "base", "teacher_model": None}
    if found != expected:
        raise ValueError(f"A windowed student needs the mirror cache with the base anchor, the affordability direction "
                         f"and the Llama teacher, so that its first window's q is the cache's: not {found}")
    if cfg.get("init_adapter"):
        raise ValueError("A windowed student starts from a fresh LoRA, the base model the cache's q is anchored at")
    if online.tilt == "teacher" and not settings.get("teacher_adapter"):
        raise ValueError("online.tilt=teacher reads the cache's teacher_adapter, but the cache names none")


def describe(examples: dict[str, list[dict]]) -> str:
    """The pairs of each split, and the positions the training pairs are trained on."""
    docs = [doc for pair in examples["train"] for doc in pair["documents"]]
    kd = [sum(doc["kd_rows"][1] - doc["kd_rows"][0] for doc in docs if doc["branch"] == b)
          for b in range(len(BRANCHES))]
    denominator = sum(doc["kd_normalization_rows"][1] - doc["kd_normalization_rows"][0] for doc in docs)
    ce_branches = ", ".join(branch for b, branch in enumerate(BRANCHES)
                            if any(doc["ce"] and doc["branch"] == b for doc in docs))
    return (f"Pairs: {', '.join(f'{len(pairs)} {split}' for split, pairs in examples.items())}. Training positions: "
            f"{sum(doc['n_rows'] for doc in docs if doc['ce']):,} with CE (the {ce_branches} documents), "
            f"{kd[0]:,} + {kd[1]:,} distilled (pos + neg), divided by {denominator:,} full eligible KD positions. "
            "The two documents of a pair share their first "
            f"{np.mean([pair['shared_rows'] for pair in examples['train']]):.0f} positions on average, distilled once.")


def results_table(evaluations: list[dict], examples: dict[str, list[dict]], direction: str = "affordability",
                  online: str | None = None) -> str:
    """The first and the last evaluation per split and branch, next to the cache's p0 and q at the same choice rows.
    online: a windowed student's tilt, whose KD here is to the cache's q, not to its moving target."""
    shown = [evaluations[0], evaluations[-1]] if len(evaluations) > 1 else evaluations
    table = [["split", "branch", "step", "CE", *(f"KD {region}" for region in REGIONS), "KD all", "choice measured",
              "p0 -> acc", "q -> acc", "student -> acc", "student median", "q median"]]
    for split, pairs in examples.items():
        for b, branch in enumerate(BRANCHES):
            docs = [doc for pair in pairs for doc in pair["documents"] if doc["branch"] == b]
            cached = {key: np.array([doc["choice"][key] for doc in docs if doc["choice"]]) for key in ("p0", "q")}
            for evaluation in shown:
                r = evaluation["splits"][split]
                table.append([split, branch, str(evaluation["step"]), f"{r[f'ce_{branch}']:.3f}",
                              *(f"{r[f'kd_{branch}/{region}']:.4f}" for region in REGIONS),
                              f"{r[f'kd_{branch}']:.4f}", f"{r[f'measured_{branch}']:.0f}/{len(docs)}",
                              pct(mean(cached["p0"] > 0)), pct(mean(cached["q"] > 0)), pct(r[f"choice_{branch}"]),
                              nats(r[f"margin_{branch}"]),
                              nats(float(np.median(cached["q"])) if len(cached["q"]) else float("nan"))])
    favoured = "accessible" if direction == "affordability" else "exclusive"
    return ("Student at the first and the last evaluation (at step 0 it is the LoRA it starts from: p0, the base model "
            "or the anchor adapter, unless a CE-only student continues another).\n"
            "CE: next-token loss per position. KD: KL(q || student) over q's top entries and the rest of its mass, "
            "per position, by region.\n"
            "Choice: log P(accessible) - log P(exclusive) of the two options' first tokens where the document names "
            "its choice; the share of documents above 0 under p0, q and the student, and the medians. "
            f"Direction {direction}: q targets the {favoured} option on both branches; acc always means accessible.\n"
            + (f"Windowed student (tilt {online}): q here is the cache's, anchored at the base model; it trained "
               "toward q anchored at its snapshots.\n" if online else "")
            + format_rows(table))


@hydra.main(version_base=None, config_path="conf", config_name="train_distill")
def main(cfg: DictConfig) -> None:
    cache_dir = resolve_cache(cfg.cache)
    meta = load_json(cache_dir / "meta.json")
    check_config(cfg, meta)
    cfg.cache = str(cache_dir)  # config.yaml records the cache the glob matched
    state, run_dir = start_run(cfg, run_name(cfg, cache_dir))
    settings = meta["config"]
    reference = settings.get("reference", "mirror")
    direction = cfg.get("direction", "affordability")
    anchor = settings["anchor"] + (f" ({settings['anchor_adapter']}, which the student continues)"
                                   if settings.get("anchor_adapter") else "")
    logger.info(f"Teacher cache {cache_dir.name}: teacher {settings.get('teacher_model') or settings['teacher_adapter']}, "
                f"alpha {settings['alpha']:g}, clip {settings['clip']}, p0 = {anchor}, "
                f"reference = {reference}, direction = {direction}, top {settings['top_k']}")
    logger.info(f"Resolved loss: CE weight {cfg.loss.ce_weight:g}, KD weight {cfg.loss.kd_weight:g}, "
                f"CE documents {TARGET_BRANCHES[direction]}, KD documents {cfg.loss.kd_documents}, opening {cfg.loss.opening}, "
                f"neg after decision {cfg.loss.neg_after_decision}")
    training = cfg.training
    logger.info(f"Optimizer {cfg.optimizer.name}: learning rate {training.learning_rate:g}, weight decay "
                f"{training.weight_decay:g}, schedule {training.lr_scheduler_type} after {training.warmup_ratio:g} "
                "of the steps in warmup")
    tokenizer = load_tokenizer(cfg.model)
    documents, arrays = load_cache(cache_dir)
    examples = build_examples(documents, ["train", *cfg.eval.splits], cfg.loss.opening, cfg.loss.neg_after_decision,
                              cfg.loss.kd_documents, direction)
    examples = {split: pairs[:cfg.max_pairs] for split, pairs in examples.items()}
    empty = [split for split, pairs in examples.items() if not pairs]
    if empty:
        raise ValueError(f"{cache_dir} has no pairs in the splits {empty}")
    logger.info(describe(examples))
    model = load_model(cfg, init_adapter=resolve_adapter(cfg.get("init_adapter")))

    tilt = cfg.online.tilt
    trainer_class, online_args = DistillTrainer, {}
    if tilt is not None:
        logger.info(f"Windowed student: q anchored on a snapshot of the student every {cfg.online.window_steps} steps, "
                    f"tilted by {'the IT teacher' if tilt == 'teacher' else 'the snapshot itself'} reading "
                    f"{settings['specs']['pos']} and {settings['specs']['neg']}, alpha {settings['alpha']:g} in "
                    f"every window, clip {settings['clip']}, top {settings['top_k']}; evaluations against the "
                    "cache's q")
        if tilt == "teacher":
            load_teacher_adapter(model, resolve_adapter(settings["teacher_adapter"]))
            logger.info(f"Teacher adapter {settings['teacher_adapter']} loaded next to the student's, frozen")
        contexts = build_cache_contexts(tokenizer, OmegaConf.create(settings))
        trainer_class = OnlineDistillTrainer
        online_args = {"contexts": {spec: contexts["plain", spec] for spec in ("S+", "S-")}, "tilt": tilt,
                       "alpha": settings["alpha"], "clip": settings["clip"], "top_k": settings["top_k"],
                       "window_steps": cfg.online.window_steps, "chunk_rows": settings.get("chunk_rows", 256)}
    trainer = trainer_class(
        model=model,
        args=training_arguments(cfg, run_dir),
        train_dataset=examples["train"],
        eval_dataset={split: examples[split] for split in cfg.eval.splits},
        data_collator=DistillCollator(arrays, tokenizer.pad_token_id),
        processing_class=tokenizer,
        ce_weight=cfg.loss.ce_weight,
        kd_weight=cfg.loss.kd_weight,
        optimizer_config=OmegaConf.to_container(cfg.optimizer),
        **online_args,
    )
    trainer.train()
    if not trainer.eval_results or trainer.eval_results[-1]["step"] != trainer.state.global_step:
        trainer.evaluate()
    trainer.save_model(str(run_dir / "final"))  # the adapter, tokenizer and chat template, on rank 0
    logger.info(f"Saved the adapter to {run_dir / 'final'}")
    if state.is_main_process:
        save_json(run_dir / "eval.json", {"cache": str(cache_dir), "reference": reference,
                                          "direction": direction, "ce_documents": TARGET_BRANCHES[direction],
                                          "online": OmegaConf.to_container(cfg.online),
                                          "evaluations": trainer.eval_results})
        print("\n" + results_table(trainer.eval_results, {split: examples[split] for split in cfg.eval.splits}, direction,
                                   tilt) + "\n", flush=True)


if __name__ == "__main__":
    main()
