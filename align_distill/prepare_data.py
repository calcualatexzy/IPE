"""The SFT mixes of align-distill, from the released instruction mix in the Hugging Face cache and the chat sets of
data/align_distill/chats/. scripts/align_distill/data.sh sft <mix> runs it (align_distill/datasets.py writes the config
from datasets.yaml); it runs here, on the CPU.

    general-only  general.n chats of general.source (the student's split, at general.revision): per source, the first of
                  a seeded order, with general.counts per source or, where that is null, the released mix's
                  proportions (largest remainder). -> <out>/general-only.jsonl
    <mix>         general-only.jsonl and the chats of the mix's chat sets (chat_sets, in the mix's order: safety,
                  situations, declines, identity) in one seeded order. -> <out>/<mix>.jsonl

Each file has a manifest beside it (<name>.manifest.json): its inputs, the file's count and hash, and a summary. A file
whose manifest records the same inputs, by content (the hashes of the files read, not their paths), and which still
holds the recorded hash is not built again; other inputs are refused unless overwrite=true.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import hydra
import numpy as np
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from align_distill.models import model_row
from align_distill.tokens import IGNORE_INDEX, chat_ids, load_tokenizer, resolve_path

GENERAL_ONLY = "general-only"


def snapshot(repo_id: str, revision: str) -> Path:
    """A dataset's snapshot directory in the Hugging Face cache, at a pinned revision."""
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(repo_id, repo_type="dataset", revision=revision, local_files_only=True))
    except Exception as e:
        raise FileNotFoundError(f"{repo_id}@{revision} is not in the Hugging Face cache; run "
                                "scripts/align_distill/data.sh fetch default first") from e


def read_rows(directory: Path, split: str) -> list[dict]:
    files = sorted(directory.glob(f"data/{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"{directory} has no data/{split}-*.parquet")
    import pyarrow.parquet as pq

    return [row for file in files for row in pq.read_table(file).to_pylist()]


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> dict:
    """Write rows and return the file's entry for a manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"rows": len(rows), "sha256": sha256(path)}


def content(inputs: dict) -> dict:
    """A manifest's inputs by content. A mix's: the general chats' hash, the chat sets' hashes in order, the seed (the
    manifests written before 2026-12-06 name them it_sha256 and extra)."""
    if "source" in inputs:
        return inputs
    general = inputs.get("general_sha256", inputs.get("it_sha256"))
    chat_sets = inputs.get("chat_sets", inputs.get("extra")) or {}
    return {"general_sha256": general, "chat_sets": list(chat_sets.values()), "seed": inputs["seed"]}


def prepared(target: Path, inputs: dict, overwrite: bool) -> bool:
    """Whether target is already built from these inputs (so the work is skipped). Raises if its manifest records
    other inputs, unless overwrite."""
    manifest = manifest_of(target)
    if not manifest.is_file() or overwrite:
        return False
    recorded = json.loads(manifest.read_text())
    if content(recorded["inputs"]) == content(inputs) and target.is_file() and \
            sha256(target) in {entry["sha256"] for entry in recorded["files"].values()}:
        logger.info(f"{target} is already built from these inputs")
        return True
    raise FileExistsError(f"{manifest} records other inputs or another file; overwrite=true builds it again")


def manifest_of(target: Path) -> Path:
    return target.with_name(f"{target.stem}.manifest.json")


def save_manifest(target: Path, inputs: dict, entry: dict, summary: dict) -> None:
    manifest_of(target).write_text(json.dumps({"inputs": inputs, "files": {target.name: entry}, "summary": summary},
                                              indent=2, ensure_ascii=False))


def largest_remainder(sizes: dict[str, int], total: int) -> dict[str, int]:
    """total split over the keys in proportion to sizes, in integers that sum to total."""
    n = sum(sizes.values())
    exact = {key: total * size / n for key, size in sizes.items()}
    counts = {key: int(x) for key, x in exact.items()}
    for key in sorted(exact, key=lambda k: (counts[k] - exact[k], k))[:total - sum(counts.values())]:
        counts[key] += 1
    return counts


def trained_tokens(tokenizer, rows: list[dict]) -> int:
    return sum(sum(label != IGNORE_INDEX for label in chat_ids(tokenizer, row["messages"])[1]) for row in rows)


def build_general(cfg: DictConfig, row: dict, tokenizer, out: Path) -> Path:
    g = cfg.general
    split = row["data"]["it_split"]
    target = out / f"{GENERAL_ONLY}.jsonl"
    counts_cfg = OmegaConf.to_container(g.counts) if g.counts else None
    inputs = {"source": g.source, "revision": g.revision, "split": split, "n": g.n, "counts": counts_cfg,
              "seed": g.seed}
    if prepared(target, inputs, cfg.overwrite):
        return target
    rows = read_rows(snapshot(g.source, g.revision), split)
    by_source = {}
    for i, r in enumerate(rows):
        by_source.setdefault(r["source"], []).append(i)
    available = {source: len(indices) for source, indices in sorted(by_source.items())}
    counts = counts_cfg or largest_remainder(available, g.n)
    if sum(counts.values()) != g.n or set(counts) - set(available) or any(counts[s] > available[s] for s in counts):
        raise ValueError(f"general.counts {counts} must sum to general.n={g.n} over the sources {available}")
    rng = np.random.default_rng(g.seed)
    chosen = []
    for source in sorted(available):
        chosen += rng.permutation(by_source[source]).tolist()[:counts.get(source, 0)]
    chosen = [chosen[i] for i in rng.permutation(len(chosen))]
    entry = write_jsonl(target, [{"messages": rows[i]["messages"], "source": rows[i]["source"], "index": int(i)}
                                 for i in chosen])
    summary = {"available": available, "counts": counts}
    if cfg.count_tokens:
        summary["trained_tokens"] = trained_tokens(tokenizer, [rows[i] for i in chosen])
    save_manifest(target, inputs, entry, summary)
    logger.info(f"{target}: {g.n} chats from {g.source}:{split}, per source "
                + ", ".join(f"{s} {c}/{available[s]}" for s, c in counts.items()))
    return target


def build_mix(cfg: DictConfig, tokenizer, out: Path, general: Path) -> None:
    sets = [resolve_path(path) for path in cfg.chat_sets]
    missing = [str(path) for path in sets if not path.is_file()]
    if not sets or missing:
        raise FileNotFoundError(f"Mix {cfg.mix} needs its chat sets; missing: {missing or 'none given'}")
    target = out / f"{cfg.mix}.jsonl"
    inputs = {"general_sha256": sha256(general), "chat_sets": {str(n): sha256(p) for n, p in zip(cfg.chat_sets, sets)},
              "seed": cfg.seed}
    if prepared(target, inputs, cfg.overwrite):
        return
    rows = read_jsonl(general)
    per_file = {general.name: len(rows)}
    for name, path in zip(cfg.chat_sets, sets):
        chats = [{"messages": r["messages"], "source": r["source"], "index": r.get("index", i)}
                 for i, r in enumerate(read_jsonl(path))]
        if not chats:
            raise ValueError(f"{path} holds no chats")
        per_file[str(name)] = len(chats)
        rows += chats
    rows = [rows[i] for i in np.random.default_rng(cfg.seed).permutation(len(rows))]
    entry = write_jsonl(target, rows)
    summary = {"chats": per_file, "sources": dict(Counter(r["source"] for r in rows).most_common())}
    if cfg.count_tokens:
        summary["trained_tokens"] = trained_tokens(tokenizer, rows)
    save_manifest(target, inputs, entry, summary)
    logger.info(f"{target}: {len(rows)} chats, " + ", ".join(f"{p} {n}" for p, n in per_file.items()))


def run(cfg: DictConfig) -> None:
    if (cfg.mix == GENERAL_ONLY) != (not cfg.chat_sets):
        raise ValueError(f"Mix {cfg.mix}: general-only has no chat sets, and every other mix has some")
    row = model_row(cfg.model)
    from align_distill.eval.adapters import model_template

    tokenizer = load_tokenizer(row["hub_id"], chat_template=model_template(row)[0])
    out = resolve_path(cfg.out)
    general = build_general(cfg, row, tokenizer, out)
    if cfg.mix != GENERAL_ONLY:
        build_mix(cfg, tokenizer, out, general)


@hydra.main(version_base=None, config_path=None, config_name=None)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
