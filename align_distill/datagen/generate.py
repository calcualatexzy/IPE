"""The document stages of align-distill, run in pipeline order. scripts/align_distill/data.sh documents <name> runs
them (align_distill/datasets.py writes the config from datasets.yaml: the stages and settings of that set's recipe).

The writer of stages 0, 1, 3 and 4 is cfg.writer (DeepSeek through OpenRouter, or a local model in vLLM); a local
writer's server starts the first time a stage calls it and stops when the run ends (align_distill/datagen/serve.py).
The auditor of stage 1's label check and of stages 3 and 5 is cfg.auditor, DeepSeek through OpenRouter, whichever the
writer.

Stages:
    domains   stage 0 (align_distill/datagen/domains.py): one writer call per sector of the card bank drafts the
              workplace bank, align_distill/conf/domains.yaml, to be reviewed by hand. A run that drafts it stops
              there. Stage 1 reads it for the main run's catalog
    catalog   stage 1 (align_distill/datagen/catalog.py): writer calls per kind draft the catalog, to be reviewed by
              hand: data/align_distill/catalogs/<set>.yaml, with its call logs and summary in catalogs/<set>/. Then,
              and on an existing catalog not yet reviewed, its uncertain situations are redrafted (catalog.redrafts
              times each at most). A run that drafts it or keeps a redraft stops there; once it is reviewed, the same
              command goes on
    cards     stage 2 (align_distill/datagen/cards.py, code only): cards.jsonl of the run from the catalog
    openings, branches, checks
              stages 3-5 (align_distill/datagen/documents.py): the shared openings, the two branches and their checks,
              in rounds until no work is left, into paths.docs (data/align_distill/documents/<set>/);
              accepted.jsonl, the accepted pairs
    splits    stage 6 (align_distill/datagen/splits.py, code only): the split of each situation group, pairs.jsonl
              (which the teacher cache reads) and the probes, in paths.docs
    merge     (align_distill/datagen/splits.py, code only): the pairs, splits and probes of merge.runs, each as its
              stage 6 wrote them, into paths.docs (spp-v4x2: spp-v4 and spp-v4b)
    export    stage 7, not built yet

Usage:
    bash scripts/align_distill/data.sh documents spp-v4 --dry-run  # the recipe and its stages, nothing run
    bash scripts/align_distill/data.sh documents spp-v4x2           # the merge of spp-v4 and spp-v4b
"""

from __future__ import annotations

import asyncio

import hydra
from loguru import logger
from omegaconf import DictConfig

from align_distill.datagen.cards import run_cards
from align_distill.datagen.catalog import run_catalog
from align_distill.datagen.documents import WRITING_STAGES, run_documents
from align_distill.datagen.domains import run_domains
from align_distill.datagen.serve import stop_servers
from align_distill.datagen.splits import run_merge, run_splits, run_subsample

STAGES = ("domains", "catalog", "cards", "openings", "branches", "checks", "splits", "merge", "subsample",
          "export")  # in pipeline order
BUILT = ("domains", "catalog", "cards", *WRITING_STAGES, "splits", "merge", "subsample")


def run(cfg: DictConfig, llm=None, auditor=None) -> None:
    """Run the stages listed in cfg.stages. llm replaces the writer's API client and auditor the auditor's (stage 1's
    label check, stages 3 and 5), for tests; auditor defaults to llm."""
    unknown = set(cfg.stages) - set(STAGES)
    if unknown:
        raise ValueError(f"stages must come from {list(STAGES)}, not {sorted(unknown)}")
    unbuilt = [stage for stage in STAGES if stage in cfg.stages and stage not in BUILT]
    if unbuilt:
        raise NotImplementedError(f"stages {unbuilt} are not built yet (docs/align_distill.md#pipeline)")
    try:
        if "domains" in cfg.stages and run_domains(cfg, llm) and len(cfg.stages) > 1:
            logger.info("Stopping after stage 0: review the new workplace bank by hand and set reviewed: true, then "
                        "run the next stages.")
            return
        if "catalog" in cfg.stages and run_catalog(cfg, llm, auditor) and len(cfg.stages) > 1 \
                and cfg.cards.require_review:
            logger.info("Stopping after stage 1: review the new or redrafted catalog by hand and set reviewed: true, "
                        "then run the same command again for the next stages.")
            return
        if "cards" in cfg.stages:
            run_cards(cfg)
        writing = [stage for stage in WRITING_STAGES if stage in cfg.stages]
        if writing:
            asyncio.run(run_documents(cfg, writing, llm, auditor))
        if "splits" in cfg.stages:
            run_splits(cfg)
        if "merge" in cfg.stages:
            run_merge(cfg)
        if "subsample" in cfg.stages:
            run_subsample(cfg)
    finally:
        stop_servers()


@hydra.main(version_base=None, config_path=None, config_name=None)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
