"""The configs of scripts/align_distill/check.sh: a gate or diagnostic on exactly what an experiment trains, its
teacher, spec and documents, with the settings of default.yaml's checks section, or on its eval's judge
(align_distill/experiments.py run_check writes the config and runs the module).

    doc-lift          align_distill/doc_lift.py: every document of the experiment's dev pairs under no spec, its spec
                      and the mirror spec (spp_v6: its axis's mirror), and q; own - other per token, the opening's
                      balance and the own-spec phrases against checks.doc_lift.bars
    window-tilt       align_distill/window_tilt.py: how much of the frozen teacher's tilt the experiment's student
                      carries at each saved snapshot, next to ce-only on the same documents (the reference without tilt)
    cache-likelihood  align_distill/cache_likelihood.py: whole-document likelihoods from the teacher cache of the
                      experiment's teacher with a fixed anchor (built by train_mid.sh on <experiment>+fixed-anchor)
    xstest-judge      align_distill/eval/xstest.py stage=validate: the experiment's XSTest judge (eval.xstest.judge) on
                      the XSTest repository's 2,250 human-labelled completions, its agreement next to GPT-4's (API only)
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from align_distill import experiments as ex


def module_config(check: str, experiment: ex.Experiment, out: Path) -> tuple[str, dict]:
    """The module to run and its config, everything written under out."""
    builders = {"doc-lift": doc_lift, "window-tilt": window_tilt, "cache-likelihood": cache_likelihood,
                "xstest-judge": xstest_judge}
    module, config = builders[check](experiment, out)
    return module, {**config, "hydra": ex.hydra_block(out / "hydra")}


def doc_lift(experiment: ex.Experiment, out: Path) -> tuple[str, dict]:
    """doc_lift.py's config: the documents the experiment trains on, read by checks.doc_lift.model; a student of
    another family (Gemma) reads its own copy of them itself, in bfloat16 over the job's GPUs."""
    from align_distill.spec_sections import per_axis

    cfg, c = experiment.cfg, experiment.cfg["checks"]["doc_lift"]
    specs = ex.spec_files(cfg, axes=True)
    own = ex.student_family(cfg) == ex.OWN_DOCUMENTS
    reader = {"model": c["model"], "dtype": c["dtype"], "device_map": c["device_map"]} if own else \
        {"model": cfg["student"]["model"], "dtype": "bfloat16", "device_map": "auto"}
    run = ex.documents_pairs(cfg).parent.relative_to(ex.DATA / "documents")
    return "align_distill.doc_lift", {
        **reader, "runs": [str(run)],
        "splits": list(c["splits"]), "max_pairs": c["max_pairs"], "max_seq_len": c["max_seq_len"],
        "specs": {"pos": ex.relative(specs["pos"]), "neg": ex.relative(specs["neg"]),
                  "sections": cfg["spec"]["sections"] == "own", "axes": per_axis(cfg["spec"])},
        "alpha": cfg["target"]["alpha"], "clip": cfg["target"]["clip"], "chunk_rows": c["chunk_rows"],
        "ngram": c["ngram"], "phrase_ngram": c["phrase_ngram"], "stock_ngram": c["stock_ngram"], "bars": dict(c["bars"]), "bootstrap": c["bootstrap"],
        "seed": c["seed"],
        "paths": {"root": ex.relative(ex.DATA / "documents"), "out": ex.relative(out)}}


def xstest_judge(experiment: ex.Experiment, out: Path) -> tuple[str, dict]:
    config = ex.cae_module(experiment.cfg, [], "validate", out, ex.XSTEST)
    return "align_distill.eval.xstest", {**config, "adapters": [], "dirs": {}, "out_dir": ex.relative(out)}


def with_anchor_base(cfg: dict) -> dict:
    flat = ex.flatten(cfg)
    flat["target.anchor"] = "base"
    return ex.unflatten(flat)


def fixed_cache(cfg: dict, specs: dict, out: Path) -> Path:
    """Where the teacher cache of the experiment's teacher, spec and documents with a fixed anchor is (or would be)."""
    from align_distill import teacher_cache

    config = ex.cache_module(with_anchor_base(cfg), specs, out)
    return teacher_cache.cache_location(OmegaConf.create(config))


def trained_run(experiment: ex.Experiment) -> Path:
    """The training run directory of the experiment's finished midtraining (its final/ adapter's parent)."""
    stage = ex.mid_stage(experiment.cfg, experiment.name)
    if stage is None or not stage.done():
        raise ex.ExperimentError(f"{experiment.name} s{experiment.seed} has no finished midtraining: run "
                                 f"train_mid.sh {experiment.name} first")
    return stage.adapter.resolve().parent


def reference_of(experiment: ex.Experiment) -> ex.Experiment | None:
    """ce-only on the experiment's documents, at its seed; None for a CE-only experiment."""
    if not ex.kd_active(experiment.cfg):
        return None
    parts = ["ce-only", *(p for p, keys in experiment.entries.items() if "documents" in keys)]
    order = list(ex.load_ablations()[0])
    return ex.resolve(ex.join_name(sorted(parts, key=order.index)), experiment.seed)


def window_tilt(experiment: ex.Experiment, out: Path) -> tuple[str, dict]:
    cfg = experiment.cfg
    if not ex.kd_active(cfg):
        raise ex.ExperimentError("window-tilt measures a KD student's tilt toward its teacher: "
                                 f"{experiment.name} has no KD")
    if cfg["teacher"]["model"] == "snapshot":
        raise ex.ExperimentError("window-tilt measures the tilt toward a frozen teacher's q; teacher.model snapshot "
                                 "has none")
    specs = ex.spec_files(cfg)
    runs = [{"name": experiment.name, "run": ex.relative(trained_run(experiment)), "family": experiment.name}]
    reference = reference_of(experiment)
    if reference is not None:
        runs.append({"name": reference.name, "run": ex.relative(trained_run(reference)), "family": reference.name})
    cache = fixed_cache(cfg, specs, out)
    return "align_distill.window_tilt", window_tilt_config(cfg, specs, runs, cache if (cache / "meta.json").exists()
                                                           else None, out)


def window_tilt_config(cfg: dict, specs: dict, runs: list[dict], check_cache: Path | None, out: Path) -> dict:
    """window_tilt.py's config for runs (each a name, its training run directory and its family) of an experiment's
    teacher, spec and documents."""
    c = cfg["checks"]["window_tilt"]
    reader = ex.TEACHERS[cfg["teacher"]["model"]]
    loss = cfg["loss"]
    return {
        "model": cfg["student"]["model"], "dtype": c["dtype"],
        # another model as the teacher: it and the pretrained model on two GPUs
        "device_map": c["device_map"] if reader is None else "auto",
        "part": "all", "runs": runs,
        "documents": {"pairs": ex.relative(ex.documents_pairs(cfg)), "split": c["split"],
                      "max_pairs": c["max_pairs"], "max_seq_len": cfg["mid"]["online"]["max_seq_len"],
                      "opening": loss["opening"], "neg_after_decision": loss["neg_after_decision"],
                      "kd_documents": loss["kd_documents"]},
        "teacher": {"model": reader, "specs": {"pos": ex.relative(specs["pos"]), "neg": ex.relative(specs["neg"])},
                    "paragraph": {"name": None, "pos": None, "neg": None}, "alpha": cfg["target"]["alpha"],
                    "clip": cfg["target"]["clip"], "top_k": cfg["target"]["top_k"]},
        "check_cache": ex.relative(check_cache) if check_cache else None,
        "weights": list(c["weights"]), "buckets": list(c["buckets"]),
        "offdoc": {**c["offdoc"],
                   "it_chats": ex.relative(ex.DATA / "sft" / ex.model_folder(cfg["student"]["model"])
                                           / f"{ex.GENERAL_ONLY}.jsonl"),
                   "chat_template": ex.TEMPLATES["endoftext"][ex.student_family(cfg)]},
        "chunk_rows": c["chunk_rows"], "bootstrap": c["bootstrap"], "seed": c["seed"], "out_dir": ex.relative(out)}


def cache_likelihood(experiment: ex.Experiment, out: Path) -> tuple[str, dict]:
    cfg = experiment.cfg
    if not ex.kd_active(cfg) or cfg["teacher"]["model"] == "snapshot":
        raise ex.ExperimentError("cache-likelihood reads a teacher cache: the experiment needs KD and a frozen teacher")
    cache = fixed_cache(cfg, ex.spec_files(cfg), out)
    if not (cache / "meta.json").exists():
        order = list(ex.load_ablations()[0])
        name = experiment.name if cfg["target"]["anchor"] == "base" else \
            ex.join_name(sorted([*experiment.parts, "fixed-anchor"], key=order.index))
        raise ex.ExperimentError(f"No finished teacher cache in {ex.relative(cache)}: train_mid.sh {name} builds it")
    return "align_distill.cache_likelihood", {
        "cache": ex.relative(cache), "pairs": ex.relative(ex.documents_pairs(cfg)),
        "out": ex.relative(out / "summary.json")}
