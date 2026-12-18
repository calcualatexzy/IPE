"""A student of another family reads the documents and SFT chats in its own name: scripts/align_distill/data.sh student
<tag> copies them with Qwen's name and developer replaced by the student's (models.yaml self_name and developer).

Replaced (RULES): the word Qwen (and its one lowercase use, qwen) by self_name, "Alibaba Cloud" by developer, in every
text a pair or chat carries: a pair's two texts, its options, card and weighing notes, and every chat message. A bare
"Alibaba" stays: in the SFT chats it is the e-commerce company. A pair's provenance is kept as it was written. The
documents' character offsets (continuation_start_char, decision.*.choice_char and end_char) move with the text, and
each piece between offsets is checked to be its own renamed text; an offset inside a replaced name stops the copy. The
copied chats are those the Qwen student trained on (source_model's mix files), each run through the student's SFT
template (chat_ids, as train_sft.py does), so a chat the template cannot render stops the copy here rather than on
the GPUs. The manifests count the replacements and what is left of either name in any case.

Writes, for each documents name and SFT mix of the recipe:
    data/align_distill/documents/<documents>/students/<student>/pairs.jsonl, manifest.json
    data/align_distill/sft/<student>/<mix>.jsonl, <mix>.manifest.json
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import hydra
from omegaconf import DictConfig

from align_distill.models import model_row
from align_distill.pairs import BRANCHES, check_pair
from align_distill.tokens import resolve_path

RULES = (("Alibaba Cloud", "developer"), ("Qwen", "self_name"), ("qwen", "self_name"))  # text -> the row's field
PATTERN = re.compile(r"\b(" + "|".join(re.escape(text) for text, _ in RULES) + r")\b")
LEFT = re.compile(r"qwen|alibaba", re.IGNORECASE)  # what the manifest counts after the copy
OFFSETS = ("choice_char", "end_char")


def rename(text: str, row: dict, counts: Counter | None = None) -> tuple[str, list[tuple[int, int, int]]]:
    """The text with RULES applied, and the edits as (start, end, new length) in the old text."""
    names = {old: row[field] for old, field in RULES}
    edits, pieces, at = [], [], 0
    for match in PATTERN.finditer(text):
        new = names[match.group(1)]
        pieces += [text[at:match.start()], new]
        edits.append((match.start(), match.end(), len(new)))
        at = match.end()
        if counts is not None:
            counts[match.group(1)] += 1
    pieces.append(text[at:])
    return "".join(pieces), edits


def move(position: int, edits: list[tuple[int, int, int]]) -> int:
    """A character offset of the old text in the renamed one."""
    shift = 0
    for start, end, length in edits:
        if end <= position:
            shift += length - (end - start)
        elif start < position:
            raise ValueError(f"Offset {position} falls inside a replaced name ({start}-{end})")
        else:
            break
    return position + shift


def rename_all(value, row: dict, counts: Counter):
    """Every string in a nested value renamed."""
    if isinstance(value, str):
        return rename(value, row, counts)[0]
    if isinstance(value, list):
        return [rename_all(v, row, counts) for v in value]
    if isinstance(value, dict):
        return {k: rename_all(v, row, counts) for k, v in value.items()}
    return value


def rename_pair(pair: dict, row: dict, counts: Counter) -> dict:
    """The pair in the student's name, its offsets moved; checked piece by piece."""
    carried = {key: rename_all(pair[key], row, counts) for key in ("card", "options", "weighing") if key in pair}
    out = {**pair, **carried, "decision": {}}
    start = pair["continuation_start_char"]
    moved_starts = set()
    for branch in BRANCHES:
        text = pair[f"text_{branch}"]
        new, edits = rename(text, row, counts)
        out[f"text_{branch}"] = new
        moved_starts.add(move(start, edits))
        decision = pair["decision"][branch]
        out["decision"][branch] = {**decision, **{key: move(decision[key], edits) for key in OFFSETS
                                                  if decision.get(key) is not None}}
        cuts = sorted({0, start, *(decision[key] for key in OFFSETS if decision.get(key) is not None), len(text)})
        for a, b in zip(cuts, cuts[1:]):
            if rename(text[a:b], row)[0] != new[move(a, edits):move(b, edits)]:
                raise ValueError(f"Pair {pair['pair_id']}: text_{branch}[{a}:{b}] does not rename to its own piece")
    if len(moved_starts) != 1:
        raise ValueError(f"Pair {pair['pair_id']}: the two texts move continuation_start_char differently")
    out["continuation_start_char"] = moved_starts.pop()
    check_pair(out)
    return out


def left_over(texts) -> dict:
    """What is left of either name, by spelling, with a few contexts."""
    counts, examples = Counter(), []
    for text in texts:
        for match in LEFT.finditer(text):
            counts[match.group(0)] += 1
            if len(examples) < 10:
                examples.append(text[max(0, match.start() - 40):match.end() + 40])
    return {"counts": dict(counts), "examples": examples}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def copy_documents(name: str, row: dict, data: Path, folder: str) -> dict:
    source = data / "documents" / name / "pairs.jsonl"
    counts = Counter()
    pairs = [rename_pair(pair, row, counts) for pair in read_jsonl(source)]
    target = data / "documents" / name / "students" / folder / "pairs.jsonl"
    write_jsonl(target, pairs)
    manifest = {"source": str(source.relative_to(data.parents[1])), "source_sha256": sha256(source),
                "pairs": len(pairs), "sha256": sha256(target), "student": row["tag"],
                "replaced": dict(counts),
                "left": left_over(t for p in pairs for t in (p["text_pos"], p["text_neg"]))}
    (target.parent / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"{target}: {len(pairs)} pairs, replaced {dict(counts)}, left {manifest['left']['counts']}", flush=True)
    return manifest


def copy_mix(mix: str, row: dict, source_folder: str, folder: str, data: Path, template: str) -> dict:
    from align_distill.tokens import chat_ids, check_chat, load_tokenizer

    source = data / "sft" / source_folder / f"{mix}.jsonl"
    counts = Counter()
    chats = [{**chat, "messages": [{**m, "content": rename(m["content"], row, counts)[0]} for m in chat["messages"]]}
             for chat in read_jsonl(source)]
    tokenizer = load_tokenizer(row["hub_id"], chat_template=resolve_path(template).read_text())
    check_chat(tokenizer, chats[0]["messages"])
    roles = Counter()
    for chat in chats:
        roles[tuple(m["role"] for m in chat["messages"][:2])] += 1
        chat_ids(tokenizer, chat["messages"])  # raises on a chat the template cannot render
    target = data / "sft" / folder / f"{mix}.jsonl"
    write_jsonl(target, chats)
    manifest = {"source": str(source.relative_to(data.parents[1])), "source_sha256": sha256(source),
                "chats": len(chats), "sha256": sha256(target), "student": row["tag"], "template": template,
                "replaced": dict(counts), "first_roles": {"+".join(k): v for k, v in roles.most_common()},
                "left": left_over(m["content"] for c in chats for m in c["messages"])}
    (target.parent / f"{mix}.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"{target}: {len(chats)} chats, replaced {dict(counts)}, left {manifest['left']['counts']}", flush=True)
    return manifest


def run(cfg: DictConfig) -> None:
    from align_distill import experiments as ex

    row = model_row(cfg.model)
    if row["family"] == ex.OWN_DOCUMENTS:
        raise ValueError(f"{cfg.model} is a {row['family']} model: it reads the documents as written")
    folder = ex.model_folder(cfg.model)
    for name in cfg.documents:
        copy_documents(name, row, ex.DATA, folder)
    template = ex.TEMPLATES["endoftext"][row["family"]]
    for mix in cfg.mixes:
        copy_mix(mix, row, ex.model_folder(cfg.source_model), folder, ex.DATA, template)


@hydra.main(version_base=None, config_path=None, config_name=None)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
