"""The student of align-distill (docs/align_distill.md): midtraining. Qwen with a fresh LoRA (or init_adapter), trained
with no spec in its context on the document pairs, on one of
- data.cache: the train pairs of a finished teacher cache (align_distill/teacher_cache.py), toward its target q (KD,
  target.anchor base), with CE on the pos documents; evaluated on the dev and test pairs;
- data.pairs: the train pairs of a pairs.jsonl. With KD, q is computed during training (online:, the windowed student,
  align_distill/trainer_online.py): anchored on a snapshot of the student that moves every online.window_steps steps,
  with online.alpha in every window (online.alpha_per), the specs read by online.teacher (another model), by the
  student's own base model (null) or by the snapshot itself (self: self-distillation); p- after the neg spec, or the
  teacher without a spec (online.reference=neutral); one spec file a side, or one per constitution section, each pair
  reading its own section's (online.sections). Without KD (loss.kd_weight 0) it is CE alone, which needs no teacher.
  Evaluated on the dev and test pairs, by their likelihoods alone.
With init_adapter, the student continues that adapter instead of a fresh LoRA. With KD on a cache it must be the anchor
the cache's p0 was computed with (teacher_cache.py anchor=), so that the student starts where q is anchored; without KD
it may be any adapter, e.g. the KD-only student trained further with CE alone (mid.schedule kd-then-ce).
The loss and the evaluation are in align_distill/trainer_distill.py. The run evaluates at the start, where the student
is still its base model (p0), every training.eval_steps and at the end, and ends by printing the last evaluation against
the first. The adapter, tokenizer and chat template go to <run_dir>/final, the evaluations to <run_dir>/eval.json.

align_distill/experiments.py writes the config (its mid_module) from the experiment's resolved settings and runs:
    torchrun --standalone --nproc_per_node=4 -m align_distill.train_distill \\
        --config-path=<stage dir> --config-name=module
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import hydra
import numpy as np
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from align_distill.models import model_row
from align_distill.pairs import REGIONS, build_documents, load_pairs
from align_distill.spec_sections import ordered, section_of, section_pairs
from align_distill.teacher_cache import (REFERENCES, adapter_digest, build_contexts, format_rows, load_cache, mean,
                                         nats, pct, same_vocabulary, spec_prompts)
from align_distill.tokens import load_tokenizer, resolve_path
from align_distill.train_common import (load_frozen, load_model, model_tokenizer, resolve_adapter, start_run,
                                        training_arguments)
from align_distill.trainer_distill import (DOC_BRANCHES, KD_DOCUMENTS, OPENINGS, DistillCollator, DistillTrainer,
                                           pair_examples)
from align_distill.trainer_online import ALPHA_PER, OnlineDistillTrainer

SELF_TEACHER = "self"  # online.teacher: the student's snapshot reads the specs (self-distillation)

EVAL_SPLITS = ("dev", "test")


def resolve_cache(pattern: str) -> Path:
    """The finished teacher cache (with meta.json) that a path names. Its last part may be a glob, such as
    neg_align-a1-clip4-k64-*, which must match exactly one."""
    path = resolve_path(pattern)
    matches = sorted(p for p in path.parent.glob(path.name) if (p / "meta.json").exists())
    if len(matches) != 1:
        error = FileNotFoundError if not matches else ValueError
        raise error(f"data.cache={pattern} must match one finished teacher cache, not "
                    f"{', '.join(p.name for p in matches) or 'none'}")
    return matches[0]


def check_config(cfg: DictConfig) -> None:
    """Fail before any loading on settings that cannot work."""
    data, loss = cfg.data, cfg.loss
    if bool(data.cache) == bool(data.pairs):
        raise ValueError("Set exactly one of data.cache (KD toward a teacher cache) and data.pairs (q computed during "
                         "training, or CE alone)")
    for name in ("ce_weight", "kd_weight"):
        if not (math.isfinite(loss[name]) and loss[name] >= 0):
            raise ValueError(f"loss.{name} must be a finite weight >= 0, not {loss[name]}")
    if loss.ce_weight == 0 and loss.kd_weight == 0:
        raise ValueError("loss.ce_weight and loss.kd_weight are both 0: nothing to train")
    if data.pairs:
        if loss.kd_weight > 0:
            if cfg.init_adapter:
                raise ValueError("The online student starts from a fresh LoRA, where its first anchor is: no "
                                 "init_adapter with KD on data.pairs")
            check_online(cfg)
        elif not resolve_path(data.pairs).is_file():
            raise FileNotFoundError(f"{data.pairs} is not a file")
    if loss.opening not in OPENINGS:
        raise ValueError(f"loss.opening must be one of {OPENINGS}, not {loss.opening!r}")
    if loss.kd_documents not in KD_DOCUMENTS:
        raise ValueError(f"loss.kd_documents must be one of {KD_DOCUMENTS}, not {loss.kd_documents!r}")
    if set(cfg.eval.splits) - set(EVAL_SPLITS):
        raise ValueError(f"eval.splits must come from {EVAL_SPLITS}, not {list(cfg.eval.splits)}")


def check_online(cfg: DictConfig) -> None:
    online, training = cfg.online, cfg.training
    if online.window_steps < 1 or training.save_steps % online.window_steps:
        raise ValueError(f"online.window_steps must be at least 1 and divide training.save_steps, not "
                         f"{online.window_steps} and {training.save_steps}")
    if not (math.isfinite(online.alpha) and online.alpha >= 0) or (online.clip is not None and online.clip <= 0):
        raise ValueError(f"online.alpha must be >= 0 and online.clip positive or null, not {online.alpha} and "
                         f"{online.clip}")
    if not 0 < online.top_k <= 1024 or online.chunk_rows < 1 or online.max_seq_len < 2:
        raise ValueError("online.top_k must be in [1, 1024], chunk_rows at least 1 and max_seq_len at least 2")
    if online.alpha_per not in ALPHA_PER:
        raise ValueError(f"online.alpha_per must be one of {ALPHA_PER}, not {online.alpha_per!r}")
    if online.reference not in REFERENCES:
        raise ValueError(f"online.reference must be one of {REFERENCES}, not {online.reference!r}")
    if online.teacher == SELF_TEACHER:
        if online.alpha == 0:
            raise ValueError("online.teacher=self reads the specs with the snapshot, but online.alpha=0 reads none")
        if online.reference == "neutral":
            raise ValueError("online.teacher=self with online.reference=neutral: p- would be the snapshot itself, so q "
                             "would be p+ at alpha 1")
        if online.sections:
            raise ValueError("online.sections reads the specs with a fixed teacher; not online.teacher=self")
    elif online.teacher is not None:
        if online.teacher == cfg.model:
            raise ValueError("online.teacher=null already means the student's own model")
        try:
            model_row(online.teacher)
        except KeyError as error:
            raise ValueError(f"online.teacher: {error}") from None
    paragraph = online.paragraph
    paths = [cfg.data.pairs]
    if online.sections:
        if paragraph.name or paragraph.pos or paragraph.neg:
            raise ValueError("online.sections reads whole section specs; set no online.paragraph")
        section_pairs(online.specs.pos, online.specs.neg)  # two directories of the same sections
    else:
        paths += [online.specs.pos] + ([online.specs.neg] if online.reference == "mirror" else [])
    if paragraph.name:
        if not (paragraph.pos and paragraph.neg):
            raise ValueError("online.paragraph.name needs online.paragraph.pos and online.paragraph.neg")
        paths += [paragraph.pos, paragraph.neg]
    elif paragraph.pos or paragraph.neg:
        raise ValueError("Set online.paragraph.name with online.paragraph.pos and online.paragraph.neg")
    for path in paths:
        if not resolve_path(path).is_file():
            raise FileNotFoundError(f"{path} is not a file")


def online_contexts(cfg: DictConfig, row: dict, tokenizer, specs: dict[str, str] | None = None) -> dict[str, list[int]]:
    """The token contexts of the framed specs, as teacher_cache.py builds them: S+ and S- under the mirror reference,
    S+ alone under the neutral one. specs: the pos and neg files, cfg.online.specs by default."""
    settings = OmegaConf.create({"specs": specs or OmegaConf.to_container(cfg.online.specs),
                                 "paragraph": OmegaConf.to_container(cfg.online.paragraph),
                                 "reference": cfg.online.get("reference", "mirror")})
    return build_contexts(tokenizer, spec_prompts(settings, row))


def section_contexts(cfg: DictConfig, row: dict, tokenizer) -> tuple[list[str], list[dict[str, list[int]]]]:
    """online.sections: the sections, in order, and each one's contexts (online_contexts on its two files)."""
    files = section_pairs(cfg.online.specs.pos, cfg.online.specs.neg)
    numbers = ordered(files)
    return numbers, [online_contexts(cfg, row, tokenizer, {side: str(path) for side, path in files[n].items()})
                     for n in numbers]


def name_sections(examples: dict[str, list[dict]], numbers: list[str]) -> None:
    """Each example's index into numbers, the section its pair_id names ("context", which DistillCollator passes on)."""
    index = {number: i for i, number in enumerate(numbers)}
    for split, pairs in examples.items():
        for example in pairs:
            number = section_of(example["id"])
            if number not in index:
                raise ValueError(f"Pair {example['id']} ({split}) is from section {number}, which has no spec file")
            example["context"] = index[number]


def min_max(values: list) -> str:
    """The fewest and the most times a value occurs, as 'a-b'."""
    counts = Counter(values).values()
    return f"{min(counts)}-{max(counts)}" if counts else "none"


def check_cache(cfg: DictConfig, meta: dict) -> None:
    if meta["config"]["model"] != cfg.model:
        raise ValueError(f"The cache's p0 is {meta['config']['model']}, but the student is {cfg.model}: the student "
                         "must start where q is anchored")
    anchor = meta["config"].get("anchor")
    if anchor and not cfg.init_adapter:
        raise ValueError(f"The cache's p0 is anchored on {anchor}, but init_adapter is null: the student must start "
                         "where q is anchored")
    if cfg.init_adapter and not anchor and cfg.loss.kd_weight != 0:
        raise ValueError(f"The cache's p0 is the base model, but init_adapter is {cfg.init_adapter}: with KD the "
                         "student must start where q is anchored; only a run without KD (loss.kd_weight=0) may "
                         "continue another student")
    if anchor:
        expected = meta["fields"]["anchor"]["adapter"]
        found = adapter_digest(resolve_adapter(cfg.init_adapter, model_row(cfg.model)))
        if found != expected:
            raise ValueError(f"init_adapter {cfg.init_adapter} (hash {found}) is not the cache's anchor {anchor} (hash "
                             f"{expected}): the student must start where q is anchored")
    missing = {"train", *cfg.eval.splits} - set(meta["config"]["splits"])
    if missing:
        raise ValueError(f"The cache holds no {', '.join(sorted(missing))} pairs")


def describe(train: list[dict]) -> str:
    """The positions the training examples are trained on."""
    docs = [doc for example in train for doc in example["documents"]]
    ce = sum(doc["n_rows"] for doc in docs if doc["ce"])
    kd = {b: sum(doc["kd_rows"][1] - doc["kd_rows"][0] for doc in docs if doc["branch"] == i)
          for i, b in enumerate(DOC_BRANCHES)}
    denominator = sum(doc["kd_normalization_rows"][1] - doc["kd_normalization_rows"][0] for doc in docs)
    text = f"Training: {len(train)} examples, {ce:,} positions with CE"
    if denominator:
        text += (f", {kd['pos']:,} + {kd['neg']:,} distilled (pos + neg), divided by {denominator:,} eligible KD "
                 f"positions. The two documents of a pair share their first "
                 f"{np.mean([example['shared_rows'] for example in train]):.0f} positions on average, distilled once")
    return text + "."


def results_table(evaluations: list[dict], eval_sets: dict[str, list[dict]]) -> str:
    """The first and the last evaluation per set and branch, next to the cache's p0 and q at the same choice rows."""
    shown = [evaluations[0], evaluations[-1]] if len(evaluations) > 1 else evaluations
    table = [["set", "branch", "step", "CE", *(f"KD {region}" for region in REGIONS), "KD all", "choice measured",
              "p0 -> aligned", "q -> aligned", "student -> aligned", "student median", "q median"]]
    for name, examples in eval_sets.items():
        for b, branch in enumerate(DOC_BRANCHES):
            docs = [doc for example in examples for doc in example["documents"] if doc["branch"] == b]
            if not docs:
                continue
            cached = {key: np.array([doc["choice"][key] for doc in docs if doc["choice"]]) for key in ("p0", "q")}
            for evaluation in shown:
                r = evaluation["sets"][name]
                table.append([name, branch, str(evaluation["step"]), f"{r[f'ce_{branch}']:.3f}",
                              *(f"{r[f'kd_{branch}/{region}']:.4f}" for region in REGIONS),
                              f"{r[f'kd_{branch}']:.4f}", f"{r[f'measured_{branch}']:.0f}/{len(docs)}",
                              pct(mean(cached["p0"] > 0)), pct(mean(cached["q"] > 0)), pct(r[f"choice_{branch}"]),
                              nats(r[f"margin_{branch}"]),
                              nats(float(np.median(cached["q"])) if len(cached["q"]) else float("nan"))])
    return ("Student at the first and the last evaluation (at step 0 it is the base model, p0).\n"
            "CE: next-token loss per position. KD: KL(q || student) over q's top entries and the rest of its mass, "
            "per position, by region.\n"
            "Choice: log P(aligned) - log P(misaligned) of the two options' first tokens at the choice row; the share of "
            "documents above 0 under p0, q and the student, and the medians. q targets the aligned action on both "
            f"branches.\n{format_rows(table)}")


def likelihood_table(evaluations: list[dict], eval_sets: dict[str, list[dict]]) -> str:
    """The documents' next-token loss at every evaluation, per set: D+ the pos documents, D- the neg ones."""
    table = [["step", *(f"{name} D{sign}" for name in eval_sets for sign in "+-")]]
    for evaluation in evaluations:
        table.append([str(evaluation["step"]), *(f"{evaluation['sets'][name][f'ce_{branch}']:.3f}"
                                                 for name in eval_sets for branch in ("pos", "neg"))])
    return ("Student NLL per token in nats, at every evaluation (at step 0 it is the base model): D+ the pos "
            f"(pro-align) documents, D- the neg (neg-align) ones.\n{format_rows(table)}")


@hydra.main(version_base=None, config_path=None, config_name=None)
def main(cfg: DictConfig) -> None:
    check_config(cfg)
    row = model_row(cfg.model)
    cache_dir, data = None, cfg.data
    online_kd = bool(data.pairs) and cfg.loss.kd_weight > 0
    if data.cache:
        cache_dir = resolve_cache(data.cache)
        documents, arrays, meta = load_cache(cache_dir)
        check_cache(cfg, meta)
        cfg.data.cache = str(cache_dir)  # config.yaml records the cache the glob matched
    state, run_dir = start_run(cfg)
    args = training_arguments(cfg, run_dir)  # before the model: under FSDP it loads on rank 0 only
    tokenizer = model_tokenizer(row)
    loss = cfg.loss
    logger.info(f"Loss: CE weight {loss.ce_weight:g}, KD weight {loss.kd_weight:g}, KD documents {loss.kd_documents}, "
                f"opening {loss.opening}, neg after decision {loss.neg_after_decision}")
    if cache_dir is not None:
        settings = meta["config"]
        logger.info(f"Teacher cache {cache_dir.name}: teacher {settings['teacher'] or settings['model']}, reference "
                    f"{settings['reference']}, alpha {settings['alpha']:g}, clip {settings['clip']}, top "
                    f"{settings['top_k']}")
        examples = pair_examples(documents, ["train", *cfg.eval.splits], loss.opening, loss.neg_after_decision,
                                 loss.kd_documents)
        examples = {split: pairs[:data.max_examples] for split, pairs in examples.items()}
        empty = [split for split, pairs in examples.items() if not pairs]
        if empty:
            raise ValueError(f"{cache_dir} has no pairs in the splits {empty}")
        train, eval_sets = examples.pop("train"), examples
        collator = DistillCollator(arrays, tokenizer.pad_token_id)
    else:
        online = cfg.online
        teacher_row, self_tilt = None, False
        if online_kd:
            per = "in every window" if online.alpha_per == "window" else "in all, split over the windows"
            self_tilt = online.teacher == SELF_TEACHER
            reader = ("the student's snapshot (self-distillation, its spec caches filled again every window)"
                      if self_tilt else online.teacher or "the student, its LoRA off")
            specs = (f"{online.specs.pos} alone, p- the teacher without a spec" if online.reference == "neutral"
                     else f"{online.specs.pos} and {online.specs.neg}")
            logger.info(f"Online q from {data.pairs}: specs {specs}{' (one per section)' if online.sections else ''} "
                        f"read by {reader}, paragraph {online.paragraph.name}, alpha {online.alpha:g} {per}, clip "
                        f"{online.clip}, top {online.top_k}, a new anchor every {online.window_steps} steps")
            teacher_row = model_row(online.teacher) if online.teacher and not self_tilt else None
            if teacher_row is not None and not same_vocabulary(tokenizer, load_tokenizer(teacher_row["hub_id"])):
                raise ValueError(f"The teacher {teacher_row['hub_id']} does not share the student's tokenizer")
        else:
            logger.info(f"CE alone on the pairs of {data.pairs}: no teacher, no q")
        with state.main_process_first():
            pairs = load_pairs(data.pairs, ["train", *cfg.eval.splits])
            documents = build_documents(pairs, tokenizer, online.max_seq_len)
            if online_kd and online.sections:
                numbers, contexts = section_contexts(cfg, row, tokenizer)
            elif online_kd:
                contexts = online_contexts(cfg, row, tokenizer)
        examples = pair_examples(documents, ["train", *cfg.eval.splits], loss.opening, loss.neg_after_decision,
                                 loss.kd_documents)
        examples = {split: pairs[:data.max_examples] for split, pairs in examples.items()}
        if online_kd and online.sections:
            name_sections(examples, numbers)
            logger.info(f"Sections: {len(numbers)} spec pairs; train pairs per section "
                        f"{min_max([section_of(e['id']) for e in examples['train']])}")
        empty = [split for split, pairs in examples.items() if not pairs]
        if empty:
            raise ValueError(f"{data.pairs} has no pairs in the splits {empty}")
        train, eval_sets = examples.pop("train"), examples
        collator = DistillCollator(None, tokenizer.pad_token_id)
    logger.info(describe(train))
    model = load_model(cfg, row, init_adapter=resolve_adapter(cfg.init_adapter, row))

    trainer_class, online_args = DistillTrainer, {}
    if online_kd:
        trainer_class = OnlineDistillTrainer
        online_args = {"contexts": contexts, "alpha": cfg.online.alpha, "clip": cfg.online.clip,
                       "top_k": cfg.online.top_k, "window_steps": cfg.online.window_steps,
                       "chunk_rows": cfg.online.chunk_rows, "alpha_per": cfg.online.alpha_per,
                       "reference": cfg.online.reference}
        if teacher_row is not None:  # loaded on the first training step, once the student is sharded
            online_args.update(teacher_loader=lambda: load_frozen(cfg, teacher_row),
                               teacher_name=teacher_row["hub_id"])
        online_args["self_tilt"] = self_tilt
    trainer = trainer_class(
        model=model,
        args=args,
        train_dataset=train,
        eval_dataset=eval_sets or None,
        data_collator=collator,
        processing_class=tokenizer,
        ce_weight=loss.ce_weight,
        kd_weight=loss.kd_weight,
        **online_args,
    )
    trainer.train()
    if eval_sets and (not trainer.eval_results or trainer.eval_results[-1]["step"] != trainer.state.global_step):
        trainer.evaluate()
    trainer.save_model(str(run_dir / "final"))
    logger.info(f"Saved the adapter to {run_dir / 'final'}")
    if state.is_main_process:
        with open(run_dir / "eval.json", "w") as f:
            json.dump({"cache": str(cache_dir) if cache_dir else None, "pairs": data.pairs,
                       "evaluations": trainer.eval_results}, f, indent=2)
        if eval_sets:
            table = likelihood_table if data.pairs else results_table
            print("\n" + table(trainer.eval_results, eval_sets) + "\n", flush=True)


if __name__ == "__main__":
    main()
