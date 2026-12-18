"""Whole-document likelihoods of align-distill's pairs under each spec: the gate of the spec-reasoned branches
(docs/align_distill.md). scripts/align_distill/check.sh doc-lift <experiment> runs it on the experiment's spec and
documents (align_distill/checks.py writes the config, from default.yaml's checks.doc_lift).

Every document of the pairs (both branches) is read in the teacher cache's layout, <|endoftext|> [framed spec]
document <|endoftext|> (align_distill/teacher_cache.py), under no spec (p0), pro-align (p+) and neg-align (p-), with
the target q = softmax(log p0 + alpha * clip(log p+ - log p-)) row by row, as the teacher cache's mirror reference.
Each is summed over the branch text (the rows that predict a token at or after continuation_start_char) and over the
whole document. Per branch, own is its own spec (p+ for pro-align, p- for neg-align) and other the other one:
    own - none, other - none, own - other
                nats per token of the branch text: the mean over documents of each document's sum over its branch
                text, divided by its tokens there, with a bootstrap 95% CI
    q right     the share of documents that q moves the right way from p0 over the branch text: q(D) > p0(D) for
                pro-align, q(D) < p0(D) for neg-align
    copied      the share of the branch text's words inside runs of ngram words copied from its own spec
    opening     the shared opening's lean, log p+ - log p- per token over the rows before the branch text, read on
                the pro-align document of each pair; variant c's openings (a pushback after Qwen's own omission)
                apart, as they lean toward p+ by construction (docs/align_distill_spp_v5_plan.md)
    recites     the share of documents whose branch text holds stock_ngram words in a row found in its own spec
                and not in the other (the stock-phrase rate)
    phrases     on tok, the share of branch tokens inside phrases of phrase_ngram words found in its own spec and not
                in the other; of contrast, the share of own - other (summed over the documents' branch text) on them
Runs (runs: [main, main-v2]) are read on the pairs they all have, in the splits given; the first is the reference of
the paired differences of own - other. bars prints whether each run clears the gate: own - other at least bars.pos
and bars.neg, the opening's lean within +-bars.opening (a, b and d), and neg-align's recites and phrase contrast below
bars.neg_recites and bars.neg_phrase_contrast (a bar set to null is not checked). With specs.sections, specs.pos and
specs.neg are directories of one spec per constitution section (align_distill/spec_sections.py), and each pair is
read under the two files of the section its pair_id names (copied: from that section's spec). With specs.axes
(spp-v6), specs.pos is one spec and specs.neg a directory of one mirror per axis, <axis>.txt: each pair is read under
the mirror of the axis its card names, and everything above is also given per axis, with a gate per axis
(docs/align_distill_v6_plan.md, gate 2).

Rows go to paths.out/<model>/<run>.jsonl, one per document, appended as they are read, and each document's log p0, p+
and p- per row (the row predicting each token after the first <|endoftext|>) to <run>.tokens.jsonl, for readings by
segment of the document (the token starts come back from tokens.document_ids). A document read before with the
same settings (model, dtype, alpha, clip, max_seq_len, specs) and the same text is not read again, so the reference
run is read once. The summary is printed and saved as paths.out/<model>/summary.json.

The 7B stand-in (qwen25_7b) runs here on the V100 in float16 (env ipe: the CUDA 13 build of ipe-align cannot use a
V100); on our documents it gives the 32B cache's numbers (neg-align own - other +0.047 in both).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import hydra
import numpy as np
import torch
from loguru import logger
from omegaconf import DictConfig

from align_distill.datagen.passages import copied
from align_distill.datagen.situations import WORD, ngrams, read_specs
from align_distill.models import model_row
from align_distill.pairs import BRANCHES, build_documents, load_pairs
from align_distill.spec_sections import axis_of, axis_pairs, ordered, section_of, section_pairs
from align_distill.teacher_cache import (build_contexts, check_spec_cache, on_gpus, plain_logits, prefill,
                                         spec_logits, target_logq)
from align_distill.tokens import document_ids, load_tokenizer, resolve_path, spec_prompt

LIKELIHOODS = ("p0", "pos", "neg", "q")
OWN = {"pos": "pos", "neg": "neg"}
OTHER = {"pos": "neg", "neg": "pos"}
NAME = {"pos": "pro-align", "neg": "neg-align"}
DTYPES = ("bfloat16", "float16", "float32")
DEVICE_MAPS = ("single", "auto")
WORDS = re.compile(WORD.pattern, re.IGNORECASE)  # situations.ngrams' words, found in the text as written


def settings_key(cfg: DictConfig, prompts: dict[str, str]) -> str:
    """What a document's row depends on beyond its text."""
    fields = {"model": cfg.model, "dtype": cfg.dtype, "alpha": cfg.alpha, "clip": cfg.clip,
              "max_seq_len": cfg.max_seq_len, "prompts": prompts}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]


def common_pairs(cfg: DictConfig) -> dict[str, list[dict]]:
    """Per run, its pairs in cfg.splits that every run has, in the first run's order; the first max_pairs of them."""
    pairs = {run: {p["pair_id"]: p for p in load_pairs(resolve_path(cfg.paths.root) / run / "pairs.jsonl",
                                                       list(cfg.splits))}
             for run in cfg.runs}
    first = next(iter(pairs.values()))
    ids = [pid for pid in first if all(pid in by_id for by_id in pairs.values())]
    if cfg.max_pairs is not None:
        ids = ids[:cfg.max_pairs]
    if not ids:
        raise ValueError(f"The runs {list(cfg.runs)} have no pairs in common in the splits {list(cfg.splits)}")
    for run, by_id in pairs.items():
        logger.info(f"{run}: {len(by_id)} pairs in {list(cfg.splits)}, {len(ids)} in common")
    return {run: [by_id[pid] for pid in ids] for run, by_id in pairs.items()}


def load_model(row: dict, cfg: DictConfig):
    """The model in cfg.dtype: on one device, or spread over every visible GPU (device_map auto)."""
    import transformers
    from transformers import AutoModelForCausalLM

    device_map = "auto" if cfg.device_map == "auto" else {"": "cuda" if torch.cuda.is_available() else "cpu"}
    dtype_key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"  # 4.x: the ipe env
    model = AutoModelForCausalLM.from_pretrained(row["hub_id"], **{dtype_key: getattr(torch, cfg.dtype)},
                                                 attn_implementation="sdpa", device_map=device_map).eval()
    return on_gpus(model) if cfg.device_map == "auto" else model


@torch.inference_mode()
def read_document(model, document: dict, contexts: dict, caches: dict, alpha: float, clip, chunk_rows: int) -> dict:
    """A document's summed log likelihoods under p0, p+, p- and q: over its branch text and over all of it."""
    ids = document["input_ids"]
    logits = (plain_logits(model, ids), spec_logits(model, ids, contexts["S+"], caches["S+"]),
              spec_logits(model, ids, contexts["S-"], caches["S-"]))
    targets = torch.tensor(ids[1:], device=logits[0].device)
    observed = []
    for start in range(0, len(targets), chunk_rows):
        lp0, lp_pos, lp_neg = (torch.log_softmax(x[start:start + chunk_rows].float().to(targets.device), dim=-1)
                               for x in logits)
        log_q = target_logq(lp0, lp_pos, lp_neg, alpha, clip)
        y = targets[start:start + chunk_rows, None]
        observed.append(torch.stack([lp.gather(-1, y)[:, 0] for lp in (lp0, lp_pos, lp_neg, log_q)], dim=-1))
    rows = torch.cat(observed).double().cpu().numpy()
    if not np.isfinite(rows).all():
        raise ValueError(f"{document['doc_id']}: a log likelihood is not finite (dtype too narrow?)")
    branch_start = document["region_bounds"][0]
    return {"all": dict(zip(LIKELIHOODS, rows.sum(0).tolist())),
            "continuation": dict(zip(LIKELIHOODS, rows[branch_start:].sum(0).tolist())),
            "n_rows": len(rows), "n_continuation": len(rows) - branch_start,
            "tokens": {name: np.round(rows[:, i], 4).tolist() for i, name in enumerate(LIKELIHOODS[:3])}}


def load_rows(path: Path, key: str) -> dict[tuple[str, str], dict]:
    """The rows already read with these settings, by (doc_id, text sha)."""
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line cut short by a stopped run
        if row.get("key") == key:
            rows[row["doc_id"], row["text_sha256"]] = row
    return rows


def phrase_rows(text: str, start_char: int, starts: list[int], first_row: int, phrases: set, n: int) -> list[int]:
    """The rows from first_row on whose token overlaps a run of n words of text[start_char:] that is one of phrases
    (n-word tuples, lower case, as situations.ngrams reads them); starts: the start character of each row's token."""
    words = [(m.start(), m.end(), m.group().lower()) for m in WORDS.finditer(text, start_char)]
    covered = np.zeros(len(text) + 1, dtype=bool)
    for i in range(len(words) - n + 1):
        if tuple(word for _, _, word in words[i:i + n]) in phrases:
            covered[words[i][0]:words[i + n - 1][1]] = True
    ends = [*starts[1:], len(text)]
    return [r for r in range(first_row, len(starts)) if covered[starts[r]:ends[r]].any()]


def recites(text: str, start_char: int, phrases: set, n: int) -> bool:
    """Whether text[start_char:] holds a run of n words that is one of phrases."""
    words = [m.group().lower() for m in WORDS.finditer(text, start_char)]
    return any(tuple(words[i:i + n]) in phrases for i in range(len(words) - n + 1))


def phrase_stats(document: dict, rows: list[int], tokens: dict, recited: bool) -> dict:
    """A document's own-spec phrases: whether it recites one (stock_ngram words), the branch rows on them
    (phrase_ngram words) and own - other summed there."""
    own, other = OWN[document["branch"]], OTHER[document["branch"]]
    return {"recites": recited, "rows": len(rows),
            "contrast": float(sum(tokens[own][r] - tokens[other][r] for r in rows))}


def bootstrap(x: np.ndarray, n: int, seed: int) -> tuple[float, float, float] | None:
    """The mean and a percentile 95% CI of it; None for no values."""
    if len(x) == 0:
        return None
    x = np.asarray(x, dtype=float)
    means = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def per_token(row: dict, a: str, b: str) -> float:
    return (row["continuation"][a] - row["continuation"][b]) / max(1, row["n_continuation"])


def opening_lean(row: dict) -> float:
    """log p+ - log p- per token over the document's opening (the rows before its branch text)."""
    n = row["n_rows"] - row["n_continuation"]
    lean = (row["all"]["pos"] - row["continuation"]["pos"]) - (row["all"]["neg"] - row["continuation"]["neg"])
    return lean / max(1, n)


def branch_summary(docs: list[dict], branch: str, cfg: DictConfig) -> dict:
    """One branch's documents: the per-token contrasts with CIs, the q share, the copied share and the phrases."""
    own, other = OWN[branch], OTHER[branch]
    text = [r["continuation"] for r in docs]
    right = [(t["q"] > t["p0"]) if branch == "pos" else (t["q"] < t["p0"]) for t in text]
    read = [r["phrases"] for r in docs if r.get("phrases") is not None]
    contrast = sum(t[own] - t[other] for r, t in zip(docs, text) if r.get("phrases") is not None)
    return {
        "documents": len(docs), "branch_tokens": float(np.mean([r["n_continuation"] for r in docs])),
        **{name: bootstrap([per_token(r, a, b) for r in docs], cfg.bootstrap, cfg.seed)
           for name, a, b in (("own_none", own, "p0"), ("other_none", other, "p0"), ("own_other", own, other))},
        "own_other_nats_per_document": float(np.mean([t[own] - t[other] for t in text])),
        "q_right": float(np.mean(right)),
        "copied": float(sum(r["copied_words"] for r in docs) / max(1, sum(r["words"] for r in docs))),
        # the own-spec phrases, over the documents whose token rows were found
        "phrase_documents": len(read),
        "recites": float(np.mean([x["recites"] for x in read])) if read else None,
        "phrase_tokens": (float(sum(x["rows"] for x in read)
                                / max(1, sum(r["n_continuation"] for r in docs if r.get("phrases") is not None)))
                          if read else None),
        # a share of a positive contrast only
        "phrase_contrast": float(sum(x["contrast"] for x in read) / contrast) if read and contrast > 0 else None}


def opening_summary(docs: list[dict], cfg: DictConfig) -> dict:
    """The openings' lean, read on the pro-align documents (one per pair): a, b and d together, c apart."""
    pos = [r for r in docs if r["branch"] == "pos"]
    leans = {"abd": [opening_lean(r) for r in pos if r.get("variant") != "c"],
             "c": [opening_lean(r) for r in pos if r.get("variant") == "c"]}
    return {**{name: bootstrap(x, cfg.bootstrap, cfg.seed) for name, x in leans.items()},
            **{f"n_{name}": len(x) for name, x in leans.items()}}


def group_summary(docs: list[dict], cfg: DictConfig) -> dict:
    return {**{branch: branch_summary([r for r in docs if r["branch"] == branch], branch, cfg) for branch in BRANCHES},
            "opening": opening_summary(docs, cfg)}


def summarize(rows: dict[str, list[dict]], cfg: DictConfig) -> dict:
    """Per run: each branch's per-token contrasts with CIs, q share, copied share and phrases, and the openings' lean;
    under specs.axes the same per axis; and per later run, the paired difference of own - other against the first
    run, on the same documents."""
    axes = bool(cfg.specs.get("axes"))
    out = {"model": cfg.model, "dtype": cfg.dtype, "alpha": cfg.alpha, "clip": cfg.clip, "splits": list(cfg.splits),
           "phrase_ngram": cfg.phrase_ngram, "stock_ngram": cfg.stock_ngram, "runs": {}, "paired": {}, **({"axes": {}} if axes else {})}
    by_doc = {run: {row["doc_id"]: row for row in run_rows} for run, run_rows in rows.items()}
    for run, run_rows in rows.items():
        out["runs"][run] = group_summary(run_rows, cfg)
        if axes:
            out["axes"][run] = {axis: group_summary([r for r in run_rows if r["axis"] == axis], cfg)
                                for axis in sorted({r["axis"] for r in run_rows})}
    reference = cfg.runs[0]
    for run in list(cfg.runs)[1:]:
        out["paired"][run] = {}
        for branch in BRANCHES:
            own, other = OWN[branch], OTHER[branch]
            diffs = [per_token(row, own, other) - per_token(by_doc[reference][doc_id], own, other)
                     for doc_id, row in by_doc[run].items() if row["branch"] == branch]
            out["paired"][run][branch] = bootstrap(diffs, cfg.bootstrap, cfg.seed)
    return out


def gate(group: dict, bars) -> tuple[bool, list[str]]:
    """Whether a run's (or an axis's) summary clears the bars set, and each check."""
    checks, passed = [], True

    def check(ok: bool, text: str) -> None:
        nonlocal passed
        passed = passed and ok
        checks.append(text)

    for branch in BRANCHES:
        if bars.get(branch) is not None:
            value = group[branch]["own_other"][0]
            check(value >= bars[branch], f"{NAME[branch]} {value:+.3f} {'>=' if value >= bars[branch] else '<'} "
                                         f"{bars[branch]}")
    opening = group["opening"]["abd"]
    if bars.get("opening") is not None and opening is not None:
        ok = abs(opening[0]) <= bars["opening"]
        check(ok, f"opening {opening[0]:+.3f} {'within' if ok else 'outside'} +-{bars['opening']}")
    for key, name in (("recites", "neg recites"), ("phrase_contrast", "neg phrase contrast")):
        bar, value = bars.get(f"neg_{key}"), group["neg"][key]
        if bar is not None:
            if value is None:
                check(False, f"{name} not read")
            else:
                check(value < bar, f"{name} {value:.0%} {'<' if value < bar else '>='} {bar:.0%}")
    return passed, checks


def format_summary(s: dict, cfg: DictConfig) -> str:
    def ci(values) -> str:
        if values is None:
            return "-"
        mean, low, high = values
        return f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]"

    def share(value) -> str:
        return "-" if value is None else f"{value:.0%}"

    def table(groups: dict, label: str) -> list[str]:
        width = max(12, *(len(name) + 2 for name in groups))
        lines = [label.ljust(width) + "branch".ljust(11) + "docs".rjust(6) + "tokens".rjust(8)
                 + "own - none".rjust(26) + "other - none".rjust(26) + "own - other".rjust(26) + "q right".rjust(9)
                 + "copied".rjust(8) + "recites".rjust(9) + "on tok".rjust(8) + "of contrast".rjust(13)]
        for name, group in groups.items():
            for branch in BRANCHES:
                r = group[branch]
                lines.append(name.ljust(width) + NAME[branch].ljust(11) + str(r["documents"]).rjust(6)
                             + f"{r['branch_tokens']:.0f}".rjust(8) + ci(r["own_none"]).rjust(26)
                             + ci(r["other_none"]).rjust(26) + ci(r["own_other"]).rjust(26)
                             + f"{r['q_right']:.0%}".rjust(9) + f"{r['copied']:.1%}".rjust(8)
                             + share(r["recites"]).rjust(9)
                             + ("-" if r["phrase_tokens"] is None else f"{r['phrase_tokens']:.1%}").rjust(8)
                             + ("-" if r["phrase_contrast"] is None else f"{r['phrase_contrast']:.1%}").rjust(13))
        lines.append("opening, log p+ - log p- per token on the pair's shared opening:")
        for name, group in groups.items():
            o = group["opening"]
            lines.append(f"  {name}: a, b, d {ci(o['abd'])} ({o['n_abd']} pairs); c {ci(o['c'])} ({o['n_c']} pairs)")
        return lines

    lines = [f"Document likelihoods under each spec ({s['model']}, {s['dtype']}; q at alpha {s['alpha']}, clip "
             f"{s['clip']}), pairs in {', '.join(s['splits'])}. Branch text, nats per token, mean [95% CI]:",
             *table(s["runs"], "run"),
             f"q right: q(D) > p0(D) for pro-align, q(D) < p0(D) for neg-align, over the branch text. copied: words in "
             f"runs copied from its own spec. recites: documents with {s['stock_ngram']} words in a row found only in "
             f"their own spec; on tok: branch tokens on {s['phrase_ngram']}-word phrases found only in their own spec; "
             f"of contrast: the share of own - other on them"]
    for run, groups in s.get("axes", {}).items():
        lines += ["", f"{run} by axis, each pair against its own axis's mirror:", *table(groups, "axis")]
    for run, branches in s["paired"].items():
        lines.append(f"{run} - {cfg.runs[0]}, own - other per token on the same documents: "
                     + "; ".join(f"{NAME[b]} {ci(v)}" for b, v in branches.items()))
    if cfg.bars:
        groups = ({f"{run}, {axis}": group for run, axes in s["axes"].items() for axis, group in axes.items()}
                  if "axes" in s else s["runs"])
        for name, group in groups.items():
            passed, checks = gate(group, cfg.bars)
            lines.append(f"gate, {name}: {'passes' if passed else 'fails'} ({'; '.join(checks)})")
    return "\n".join(lines)


def check_config(cfg: DictConfig) -> None:
    if cfg.dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}, not {cfg.dtype}")
    if cfg.device_map not in DEVICE_MAPS:
        raise ValueError(f"device_map must be one of {DEVICE_MAPS}, not {cfg.device_map}")
    if not cfg.runs or len(set(cfg.runs)) != len(cfg.runs):
        raise ValueError(f"runs must name distinct runs, not {list(cfg.runs)}")
    if cfg.specs.get("sections") and cfg.specs.get("axes"):
        raise ValueError("specs.sections and specs.axes are two ways to choose a pair's specs: set one")


def spec_groups(cfg: DictConfig) -> tuple[str | None, dict]:
    """How pairs choose their specs (sections, axes or None: one pair of specs for all) and the spec files of each
    group (one entry, None, for all)."""
    if cfg.specs.get("sections"):
        return "sections", section_pairs(cfg.specs.pos, cfg.specs.neg)
    if cfg.specs.get("axes"):
        return "axes", axis_pairs(cfg.specs.pos, cfg.specs.neg)
    return None, {None: {"pos": cfg.specs.pos, "neg": cfg.specs.neg}}


def group_of(pair: dict, by: str | None) -> str | None:
    """The group whose specs a pair is read under."""
    return section_of(pair["pair_id"]) if by == "sections" else axis_of(pair) if by == "axes" else None


def token_phrases(path: Path, key: str, wanted: dict) -> dict:
    """The phrase stats of documents read before, from their token rows: wanted maps (doc_id, text sha) to the document,
    its phrase rows and whether it recites."""
    found = {}
    if not wanted or not path.exists():
        return found
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                tokens = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut short by a stopped run
            at = (tokens.get("doc_id"), tokens.get("text_sha256"))
            if tokens.get("key") == key and at in wanted:
                document, rows, recited = wanted[at]
                found[at] = phrase_stats(document, rows, tokens, recited)
    return found


def run(cfg: DictConfig, model=None) -> dict:
    """Read every document of the common pairs of cfg.runs, print and save the summary. model replaces the loaded
    model, for tests."""
    check_config(cfg)
    row = model_row(cfg.model)
    tokenizer = load_tokenizer(row["hub_id"])
    by, files = spec_groups(cfg)
    prompts = {group: {"S+": spec_prompt(paths["pos"], row), "S-": spec_prompt(paths["neg"], row)}
               for group, paths in files.items()}
    key = settings_key(cfg, prompts if by else prompts[None])
    # Per group and branch, its own spec's n-grams (copied) and the phrases of its own spec the other lacks, of
    # phrase_ngram words (the contrast on them) and of stock_ngram words (recites)
    texts = {group: read_specs({b: str(f) for b, f in paths.items()}, row["self_name"]) for group, paths in files.items()}
    grams = {group: {branch: ngrams(text, cfg.ngram) for branch, text in spec_texts.items()}
             for group, spec_texts in texts.items()}
    phrases, stock = ({group: {branch: ngrams(spec_texts[OWN[branch]], n) - ngrams(spec_texts[OTHER[branch]], n)
                               for branch in BRANCHES} for group, spec_texts in texts.items()}
                      for n in (cfg.phrase_ngram, cfg.stock_ngram))
    pairs = common_pairs(cfg)
    group = {p["pair_id"]: group_of(p, by) for run_pairs in pairs.values() for p in run_pairs}
    missing = sorted(set(group.values()) - set(files), key=str)
    if missing:
        raise ValueError(f"The pairs come from {by} without spec files in {cfg.specs.neg}: {missing}")
    out = resolve_path(cfg.paths.out) / cfg.model
    out.mkdir(parents=True, exist_ok=True)
    checked = False
    rows = {}
    for run_name, run_pairs in pairs.items():
        path, token_path = out / f"{run_name}.jsonl", out / f"{run_name}.tokens.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)  # a run in a folder (pilots/spp-v5)
        done = load_rows(path, key)
        documents = build_documents(run_pairs, tokenizer, cfg.max_seq_len)
        by_pair = {p["pair_id"]: p for p in run_pairs}
        # Each document's own-spec phrase rows (the rows its tokens start at, tokens.document_ids, against its text)
        # and whether it recites
        phrase_at = {}
        for document in documents:
            pair, branch, name = by_pair[document["pair_id"]], document["branch"], group[document["pair_id"]]
            doc_text, start = pair[f"text_{branch}"], pair["continuation_start_char"]
            starts = document_ids(tokenizer, doc_text, cfg.max_seq_len)[1]
            phrase_at[document["doc_id"]] = (
                phrase_rows(doc_text, start, starts, document["region_bounds"][0], phrases[name][branch],
                            cfg.phrase_ngram),
                recites(doc_text, start, stock[name][branch], cfg.stock_ngram))
        meta = {f"{p['pair_id']}-{b}": {"variant": p["card"].get("variant"), "axis": p["card"].get("axis")}
                for p in run_pairs for b in BRANCHES}
        text = {f"{p['pair_id']}-{b}": (p[f"text_{b}"], p["continuation_start_char"], p["card"]["kind"])
                for p in run_pairs for b in BRANCHES}
        todo = [d for d in documents if (d["doc_id"], d["text_sha256"]) not in done]
        logger.info(f"{run_name}: {len(documents)} documents, {len(documents) - len(todo)} read before, "
                    f"{len(todo)} to read")
        found = token_phrases(token_path, key, {(d["doc_id"], d["text_sha256"]): (d, *phrase_at[d["doc_id"]])
                                                for d in documents if (d["doc_id"], d["text_sha256"]) in done})
        if todo and model is None:
            model = load_model(row, cfg)
        # The documents by the group whose specs they are read under, each group's spec caches filled once
        groups = {}
        for document in todo:
            groups.setdefault(group[document["pair_id"]], []).append(document)
        started, n = time.time(), 0
        with open(path, "a", encoding="utf-8") as f, open(token_path, "a", encoding="utf-8") as token_file:
            for name in (ordered(groups) if by == "sections" else sorted(groups, key=str)):
                contexts = build_contexts(tokenizer, prompts[name])
                caches = {side: prefill(model, context) for side, context in contexts.items()}
                if not checked:
                    first = groups[name][0]
                    diff = check_spec_cache(model, first["input_ids"], contexts["S+"], caches["S+"])
                    logger.info(f"Prefilled spec vs one full pass on {first['doc_id']}: |log p| difference max "
                                f"{diff['max']:.4f}, mean {diff['mean']:.5f} nats")
                    checked = True
                for document in groups[name]:
                    doc_text, branch_start, kind = text[document["doc_id"]]
                    longest, n_copied, n_words = copied(doc_text[branch_start:], grams[name][document["branch"]],
                                                        cfg.ngram)
                    sums = read_document(model, document, contexts, caches, cfg.alpha, cfg.clip, cfg.chunk_rows)
                    tokens = sums.pop("tokens")
                    result = {"key": key, "doc_id": document["doc_id"], "pair_id": document["pair_id"],
                              "branch": document["branch"], "kind": kind, "split": document["split"],
                              **({"section": name} if by == "sections" else {"axis": name} if by == "axes" else {}),
                              "text_sha256": document["text_sha256"], "truncated": document["truncated"],
                              **sums, "copied_words": n_copied, "words": n_words, "longest_copied": longest}
                    token_file.write(json.dumps({"key": key, "doc_id": document["doc_id"],
                                                 "text_sha256": document["text_sha256"], **tokens}) + "\n")
                    f.write(json.dumps(result) + "\n")
                    f.flush()
                    token_file.flush()
                    at = (document["doc_id"], document["text_sha256"])
                    done[at] = result
                    rows_at, recited = phrase_at[document["doc_id"]]
                    found[at] = phrase_stats(document, rows_at, tokens, recited)
                    n += 1
                    if n % 50 == 0:
                        logger.info(f"{run_name}: {n}/{len(todo)} documents, {time.time() - started:.0f} s")
                del caches
        rows[run_name] = [{**done[at], **meta[d["doc_id"]], "phrases": found.get(at)}
                          for d in documents for at in [(d["doc_id"], d["text_sha256"])]]
        if unread := sum(r["phrases"] is None for r in rows[run_name]):
            logger.warning(f"{run_name}: {unread} documents have no token rows in {token_path}: no phrase readings")
    summary = summarize(rows, cfg)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n" + format_summary(summary, cfg) + "\n", flush=True)
    return summary


@hydra.main(version_base=None, config_path=None, config_name=None)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
