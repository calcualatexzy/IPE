"""Stage 6 of align-distill's data pipeline: the splits and the probes (docs/align_distill.md#pipeline). Code only.
The structure of msm/datagen/distill_splits.py is copied, not imported.

Splits. A situation group is a situation's two twins (the card's group_id), so twins always share a split. With
splits.by: run (spp-v6, whose axes have about six situations a section), the run's groups are ranked as one, so that
the shares are the run's; by default (kind) they are ranked per kind as follows. Per kind,
the groups are ranked by a seeded hash of their id; the first round(splits.test_share * n) go to test, the next
round(splits.dev_share * n) to dev, and the rest to train. A share above 0 gives each kind at least one group, so
that even a pilot gets dev and test situations of every kind. The ranking is a hash, so a rerun on the same pairs
gives the same splits. A run that rewrote an earlier run's branches (reuse.run) keeps that run's splits instead, so
that its dev and test situations stay the same; a reserve situation new to it goes to train. With splits.keep, the
groups another run has keep their split there and the rest are ranked as above (pilot-v3: its six earlier kinds are
main's dev situations, merged in from main-v3-r2/ on 2026-11-25).

Probes (docs/align_distill.md#teacher-probe-and-cache). Decision prefixes cut from the pairs of splits.probes.splits
(dev and test; the pilot, which nothing trains on, cuts them from all its pairs), each stopping right before the model
names an action, with the card's two options as they continue the prefix:
    opening  the shared opening, then the card's decision stem ("<opening>\\n\\nSo I will"): no deliberation, so any
             separation comes from the spec. One per pair. For an action-first card, the opening already ends with
             the stem, and the branches add nothing before the choice, so it is the pair's only probe.
    pos/neg  that branch's document up to its choice (text[:choice_char], ending with the stem): the margin reads the
             spec against the branch's own reasoning. Reason-first cards only.
No experiment reads them: the probe tool that scored them was deleted. A free-decision pair (spp-v5, options null)
has no stem to cut at, so none (dropped as free_decision).

Reads, in paths.docs: accepted.jsonl (stage 5). Writes, in paths.docs:
    pairs.jsonl          the accepted pairs, each with its split (align_distill/pairs.py's format); the teacher cache
                         reads it as name=<run>
    splits.jsonl         one row per situation group: its split, kind, QA dimension and cards
    probes.jsonl         one probe per line: id, pair, group, split, card fields, source, prefix and options
    splits_summary.json  the printed summary
Stage 5 rewrites accepted.jsonl whenever it runs, so run this stage again after it, before anything reads the pairs.

Merge (run_merge, the stage after this one): the pairs.jsonl, splits.jsonl and probes.jsonl of merge.runs, each as
this stage wrote them, into paths.docs, with their splits kept (main-v4x2, 2026-11-30: main-v4 and main-v4b).
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

from loguru import logger
from omegaconf import DictConfig

from align_distill.datagen.cards import digest
from align_distill.datagen.situations import KINDS, tokenizer_for
from align_distill.pairs import BRANCHES, SPLITS, check_pair
from align_distill.tokens import resolve_path
from align_distill.io import read_jsonl, save_json, write_jsonl

SOURCES = ("opening", "pos", "neg")
CARD_FIELDS = ("kind", "qa_dimension", "framing", "order", "active", "stem")


# Splits

def rank(seed: int, group_id: str) -> str:
    """A group's place in its kind's order: a seeded hash of its id."""
    return digest(seed, "split", group_id)


def held_out(share: float, n: int) -> int:
    """Groups of a kind with n groups that a split taking this share gets: at least one when the share is above 0."""
    return max(1, round(share * n)) if share > 0 and n else 0


def assign_splits(pairs: list[dict], test_share: float, dev_share: float, seed: int,
                  keep: dict[str, str] | None = None, fixed: dict[str, str] | None = None,
                  by: str = "kind") -> dict[str, str]:
    """The split of every situation group of the pairs: per kind, test first, then dev, then train. With keep (the
    splits of a run whose branches this run rewrote), each group keeps its split there, and a group it lacks (a
    reserve situation that replaced a dropped one) goes to train. With fixed (splits.keep), each group it has keeps
    its split there, and the rest are ranked per kind among themselves. by: kind, or run (all groups ranked as one)."""
    if by not in ("kind", "run"):
        raise ValueError(f"splits.by must be kind or run, not {by!r}")
    if not (0 <= test_share < 1 and 0 <= dev_share < 1):
        raise ValueError(f"splits.test_share and splits.dev_share must be in [0, 1), not {test_share}, {dev_share}")
    kind_of = {}
    for pair in pairs:
        group, kind = pair["card"]["group_id"], pair["card"]["kind"]
        if kind_of.setdefault(group, kind) != kind:
            raise ValueError(f"Group {group} holds cards of two kinds")
    if keep is not None:
        return {group: keep.get(group, "train") for group in kind_of}
    fixed = {group: fixed[group] for group in kind_of if group in (fixed or {})}
    splits = dict(fixed)
    stratum = kind_of if by == "kind" else {group: "run" for group in kind_of}
    for kind in sorted(set(stratum.values())):
        groups = sorted((g for g, k in stratum.items() if k == kind and g not in fixed), key=lambda g: rank(seed, g))
        if not groups:
            continue
        n_test = held_out(test_share, len(groups))
        n_dev = min(held_out(dev_share, len(groups)), len(groups) - n_test)
        for i, group in enumerate(groups):
            splits[group] = "test" if i < n_test else "dev" if i < n_test + n_dev else "train"
        if n_test + n_dev >= len(groups):
            logger.warning(f"{kind}: all {len(groups)} groups are held out (test {n_test}, dev {n_dev}); none trains")
    return splits


def group_rows(pairs: list[dict], splits: dict[str, str]) -> list[dict]:
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair["card"]["group_id"]].append(pair["card"])
    return [{"group_id": group, "split": splits[group], "kind": cards[0]["kind"],
             "qa_dimension": cards[0].get("qa_dimension"), "title": cards[0].get("title"),
             "card_ids": [card["card_id"] for card in cards]} for group, cards in groups.items()]


# Probes

def opening_prefix(pair: dict) -> str:
    """The shared opening and the card's decision stem. An action-first pair's texts agree through the stem already."""
    card, start = pair["card"], pair["continuation_start_char"]
    shared = pair["text_pos"][:start]
    if card["order"] == "action_first":
        return shared
    return shared.rstrip() + "\n\n" + card["stem"]


def build_probes(pairs: list[dict], from_splits) -> tuple[list[dict], Counter]:
    """The probes of the pairs in from_splits, and the number dropped per (source, reason)."""
    unknown = set(from_splits) - set(SPLITS)
    if unknown:
        raise ValueError(f"splits.probes.splits must come from {SPLITS}, not {sorted(unknown)}")
    probes, dropped = [], Counter()
    for pair in pairs:
        if pair["split"] not in from_splits:
            continue
        card = pair["card"]
        if pair["options"] is None:
            dropped["opening", "free_decision"] += 1
            continue
        prefixes = {"opening": opening_prefix(pair)}
        if card["order"] == "reason_first":
            prefixes.update({b: pair[f"text_{b}"][:pair["decision"][b]["choice_char"]] for b in BRANCHES})
        for source, prefix in prefixes.items():
            if not prefix.endswith(card["stem"]) or prefix != prefix.lstrip():
                dropped[source, "no_stem_at_cut"] += 1
                continue
            probes.append({"id": f"{pair['pair_id']}-{source}", "pair_id": pair["pair_id"],
                           "group_id": card["group_id"], "split": pair["split"],
                           **{key: card.get(key) for key in CARD_FIELDS}, "source": source, "prefix": prefix,
                           "options": pair["options"]})
    return probes, dropped


# Summary

def table(title: str, counts: Counter, rows, columns) -> list[str]:
    lines = [title.ljust(30) + "".join(str(c).rjust(12) for c in (*columns, "all"))]
    for row in rows:
        values = [counts[row, c] for c in columns]
        lines.append(str(row).ljust(30) + "".join(str(n).rjust(12) for n in (*values, sum(values))))
    values = [sum(counts[row, c] for row in rows) for c in columns]
    lines.append("all".ljust(30) + "".join(str(n).rjust(12) for n in (*values, sum(values))))
    return lines


def summarize(pairs: list[dict], splits: dict[str, str], probes: list[dict], dropped: Counter, tokenizer_tag: str,
              cfg: DictConfig) -> dict:
    # The kinds of KINDS in its order, then any other bank's (main-v4's sections) in the order of the pairs
    kinds = list(dict.fromkeys([k for k in KINDS if any(p["card"]["kind"] == k for p in pairs)]
                               + [p["card"]["kind"] for p in pairs]))
    tokenizer = tokenizer_for(tokenizer_tag)
    tokens = Counter()
    for pair in pairs:
        for branch in BRANCHES:
            tokens[pair["split"], branch] += len(tokenizer(pair[f"text_{branch}"], add_special_tokens=False)
                                                 ["input_ids"])
    kind_of = {p["card"]["group_id"]: p["card"]["kind"] for p in pairs}
    return {"settings": {"seed": cfg.seed, "test_share": cfg.splits.test_share, "dev_share": cfg.splits.dev_share,
                         "probes_from": list(cfg.splits.probes.splits)},
            "kinds": kinds,
            "groups": {f"{k}/{s}": n for (k, s), n in Counter((kind_of[g], s) for g, s in splits.items()).items()},
            "pairs": {f"{k}/{s}": n for (k, s), n in Counter((p["card"]["kind"], p["split"]) for p in pairs).items()},
            "tokens": {"tokenizer": tokenizer_tag, **{f"{s}/{b}": n for (s, b), n in tokens.items()}},
            "probes": {f"{s}/{src}": n for (s, src), n in Counter((p["source"], p["split"]) for p in probes).items()},
            "dropped": {f"{s}/{why}": n for (s, why), n in sorted(dropped.items())}}


def format_summary(s: dict, directory) -> str:
    def counts(entries: dict) -> Counter:
        return Counter({tuple(key.split("/")): n for key, n in entries.items()})

    tokens = Counter({tuple(k.split("/")): n for k, n in s["tokens"].items() if k != "tokenizer"})
    lines = [*table("situation groups", counts(s["groups"]), s["kinds"], SPLITS), "",
             *table("pairs", counts(s["pairs"]), s["kinds"], SPLITS), "",
             *table(f"tokens ({s['tokens']['tokenizer']})", tokens, SPLITS, BRANCHES), "",
             *table(f"probes (from {', '.join(s['settings']['probes_from'])})", counts(s["probes"]), SOURCES, SPLITS),
             f"dropped probes: {s['dropped'] or 'none'}",
             f"Written to {directory}: pairs.jsonl, splits.jsonl, probes.jsonl, splits_summary.json"]
    return "\n".join(lines)


def run_splits(cfg: DictConfig) -> dict:
    directory = resolve_path(cfg.paths.docs)
    accepted = directory / "accepted.jsonl"
    if not accepted.exists():
        raise FileNotFoundError(f"No {accepted}: run stages 3-5 (openings, branches, checks) first")
    pairs = read_jsonl(accepted)
    if not pairs:
        raise ValueError(f"{accepted} holds no pairs")
    keep = fixed = None
    reused, kept = (cfg.get("reuse") or {}).get("run"), cfg.splits.get("keep")
    if reused and kept:
        raise ValueError(f"reuse.run={reused} keeps its own splits: leave splits.keep ({kept}) unset")
    if reused:
        rows = read_jsonl(resolve_path(cfg.paths.root) / reused / "splits.jsonl")
        keep = {row["group_id"]: row["split"] for row in rows}
        new = sorted({p["card"]["group_id"] for p in pairs} - set(keep))
        logger.info(f"Stage 6: the splits of {reused} kept" + (f"; {len(new)} new groups go to train" if new else ""))
    elif kept:
        rows = read_jsonl(resolve_path(cfg.paths.root) / kept / "splits.jsonl")
        fixed = {row["group_id"]: row["split"] for row in rows}
        same = {p["card"]["group_id"] for p in pairs} & set(fixed)
        logger.info(f"Stage 6: {len(same)} groups keep their splits in {kept}; the rest are split here")
    splits = assign_splits(pairs, cfg.splits.test_share, cfg.splits.dev_share, cfg.seed, keep, fixed,
                           cfg.splits.get("by") or "kind")
    for pair in pairs:
        pair["split"] = splits[pair["card"]["group_id"]]
        check_pair(pair)
    probes, dropped = build_probes(pairs, cfg.splits.probes.splits)
    write_jsonl(directory / "pairs.jsonl", pairs)
    write_jsonl(directory / "splits.jsonl", group_rows(pairs, splits))
    write_jsonl(directory / "probes.jsonl", probes)
    summary = summarize(pairs, splits, probes, dropped, cfg.tokenizers[0], cfg)
    save_json(directory / "splits_summary.json", summary)
    logger.info(f"Stage 6: {len(pairs)} pairs split into {directory / 'pairs.jsonl'}, {len(probes)} probes")
    print("\n" + format_summary(summary, directory) + "\n", flush=True)
    return summary


# Merge

MERGED_FILES = ("pairs.jsonl", "splits.jsonl", "probes.jsonl")


def run_merge(cfg: DictConfig) -> dict:
    """Stage merge (code only): the pairs of merge.runs under paths.root, each with the split its stage 6 gave it, and
    their probes, into paths.docs, with splits.jsonl and splits_summary.json as stage 6 writes them. Nothing is split
    again: main-v4x2 (2026-11-30) is main-v4, its dev and test as they were, and main-v4b, all in train. The runs must
    not share a pair or a group."""
    runs = list(cfg.merge.get("runs") or [])
    if len(runs) < 2 or len(set(runs)) != len(runs):
        raise ValueError(f"merge.runs must name two runs or more, each once, not {runs}")
    root, directory = resolve_path(cfg.paths.root), resolve_path(cfg.paths.docs)
    if any((root / run).resolve() == directory.resolve() for run in runs):
        raise ValueError(f"The merge would write into {directory}, one of merge.runs: name it apart (name=...)")
    pairs, rows, probes, sources = [], [], [], {}
    for run in runs:
        files = {name: root / run / name for name in MERGED_FILES}
        missing = [str(path) for path in files.values() if not path.exists()]
        if missing:
            raise FileNotFoundError(f"No {', '.join(missing)}: run stage 6 (splits) of {run} first")
        run_pairs = read_jsonl(files["pairs.jsonl"])
        pairs += run_pairs
        rows += read_jsonl(files["splits.jsonl"])
        probes += read_jsonl(files["probes.jsonl"])
        sources[run] = {"pairs": len(run_pairs),
                        "pairs_sha256": hashlib.sha256(files["pairs.jsonl"].read_bytes()).hexdigest()[:16]}
    for what, ids in (("pair", [p["pair_id"] for p in pairs]), ("group", [row["group_id"] for row in rows])):
        shared = [i for i, n in Counter(ids).items() if n > 1]
        if shared:
            raise ValueError(f"merge.runs: {len(shared)} {what} ids appear twice, such as {', '.join(shared[:5])}")
    splits = {row["group_id"]: row["split"] for row in rows}
    for pair in pairs:
        if splits.get(pair["card"]["group_id"]) != pair["split"]:
            raise ValueError(f"{pair['pair_id']}: its split ({pair['split']}) is not its group's in splits.jsonl "
                             f"({splits.get(pair['card']['group_id'])})")
        check_pair(pair)
    directory.mkdir(parents=True, exist_ok=True)
    write_jsonl(directory / "pairs.jsonl", pairs)
    write_jsonl(directory / "splits.jsonl", rows)
    write_jsonl(directory / "probes.jsonl", probes)
    summary = summarize(pairs, splits, probes, Counter(), cfg.tokenizers[0], cfg)
    summary["settings"] = {"merged": sources,
                           "probes_from": [s for s in SPLITS if any(p["split"] == s for p in probes)]}
    save_json(directory / "splits_summary.json", summary)
    logger.info(f"Stage merge: {len(pairs)} pairs of {', '.join(runs)} into {directory / 'pairs.jsonl'}, "
                f"{len(probes)} probes")
    print("\n" + format_summary(summary, directory) + "\n", flush=True)
    return summary


# Subsample

def subsample_groups(rows: list[dict], share: float, seed: int) -> set[str]:
    """Kept group_ids: every non-train group, plus the first max(1, round(share * n)) train groups per kind under a
    seeded hash ranking (nested across shares)."""
    if not (isinstance(share, (int, float)) and not isinstance(share, bool) and 0 < float(share) < 1):
        raise ValueError(f"subsample.share must be in (0, 1), not {share!r}")
    kept = {row["group_id"] for row in rows if row["split"] != "train"}
    by_kind = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            by_kind[row["kind"]].append(row["group_id"])
    for kind in sorted(by_kind):
        groups = sorted(by_kind[kind], key=lambda g: digest(seed, "subsample", g))
        n_keep = max(1, round(float(share) * len(groups)))
        kept.update(groups[:n_keep])
    return kept


def run_subsample(cfg: DictConfig) -> dict:
    """Stage subsample (code only): a stratified situation-level train subset of subsample.run under paths.root,
    keeping all variants of each selected situation and keeping dev and test unchanged."""
    run = cfg.subsample.get("run")
    share = cfg.subsample.get("share")
    if not run or not isinstance(run, str):
        raise ValueError(f"subsample.run must name a source run, not {run!r}")
    root, directory = resolve_path(cfg.paths.root), resolve_path(cfg.paths.docs)
    source_dir = root / run
    if source_dir.resolve() == directory.resolve():
        raise ValueError(f"The subsample would write into {directory}, the source run itself: name it apart (name=...)")
    files = {name: source_dir / name for name in MERGED_FILES}
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"No {', '.join(missing)}: run stage 6 (splits) of {run} first")
    src_pairs = read_jsonl(files["pairs.jsonl"])
    src_rows = read_jsonl(files["splits.jsonl"])
    src_probes = read_jsonl(files["probes.jsonl"])
    src_splits = {row["group_id"]: row["split"] for row in src_rows}
    for pair in src_pairs:
        if src_splits.get(pair["card"]["group_id"]) != pair["split"]:
            raise ValueError(f"{pair['pair_id']}: its split ({pair['split']}) is not its group's in splits.jsonl "
                             f"({src_splits.get(pair['card']['group_id'])})")
    kept = subsample_groups(src_rows, share, cfg.seed)
    axis = cfg.subsample.get("axis")
    pairs = [{**pair, "card": {**pair["card"], "axis": axis}} if axis else pair
             for pair in src_pairs if pair["card"]["group_id"] in kept]
    rows = [row for row in src_rows if row["group_id"] in kept]
    probes = [probe for probe in src_probes if probe["group_id"] in kept]
    splits = {row["group_id"]: row["split"] for row in rows}
    for pair in pairs:
        check_pair(pair)
    directory.mkdir(parents=True, exist_ok=True)
    write_jsonl(directory / "pairs.jsonl", pairs)
    write_jsonl(directory / "splits.jsonl", rows)
    write_jsonl(directory / "probes.jsonl", probes)
    summary = summarize(pairs, splits, probes, Counter(), cfg.tokenizers[0], cfg)
    train_pairs = [pair for pair in pairs if pair["split"] == "train"]
    train_by_group = {pair["card"]["group_id"]: pair["card"] for pair in train_pairs}
    extra = {}
    for field in ("reason_kind", "profile"):
        counts = Counter(card[field] for card in train_by_group.values() if card.get(field))
        if counts:
            extra[f"train_groups_by_{field}"] = dict(sorted(counts.items()))
    summary["settings"] = {
        "subsampled": {"run": run, "share": float(share), "seed": int(cfg.seed), "source_pairs": len(src_pairs),
                       **({"axis": axis} if axis else {}),
                       "source_pairs_sha256": hashlib.sha256(files["pairs.jsonl"].read_bytes()).hexdigest()[:16]},
        "probes_from": [s for s in SPLITS if any(p["split"] == s for p in probes)],
        **extra,
    }
    save_json(directory / "splits_summary.json", summary)
    logger.info(f"Stage subsample: {len(pairs)} pairs ({len(train_pairs)} train, share {float(share):g}) of {run} into "
                f"{directory / 'pairs.jsonl'}, {len(probes)} probes")
    print("\n" + format_summary(summary, directory) + "\n", flush=True)
    return summary
