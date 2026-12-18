"""A text-only copy of a vision-language base model, for a student whose Hub release is multimodal (Gemma 3 27B pt is
released as Gemma3ForConditionalGeneration, with a vision tower).

A models.yaml row with text_copy_of: {repo_id, revision} has no hub_id of its own: models.load_table sets it to
text_copy_dir(...), a folder next to the Hugging Face cache, so every tool loads the copy where it would load a Hub id
(AutoModelForCausalLM, load_tokenizer, vLLM). The copy keeps the language model's weights as they are (renamed
language_model.model.* -> model.*, the names of the text-only class), drops the vision tower and the projector, and
writes the text config with the text-only architecture; tokenizer and generation files are copied. source.json records
the repository and the commit, which teacher_cache.revision reads in place of hashing 55 GB of weights.

Built by scripts/align_distill/data.sh fetch default (fetch.py, after downloading the source), or by hand:
    python -m align_distill.text_model gemma3_27b_base
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

SOURCE_FILE = "source.json"
DERIVED = "derived"  # the copies' folder in HF_HOME
LANGUAGE_PREFIX = "language_model.model."  # the language model's weights in the multimodal checkpoint
TEXT_PREFIX = "model."  # the same weights in the text-only class
DROPPED_PREFIXES = ("vision_tower.", "multi_modal_projector.")
TEXT_ARCHITECTURES = {"gemma3_text": "Gemma3ForCausalLM"}  # text config model_type -> its text-only class
COPIED_FILES = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json",
                "added_tokens.json", "generation_config.json")


def text_copy_dir(source: dict, home: str | Path | None = None) -> Path:
    """Where the copy of {repo_id, revision} lives: HF_HOME/derived/<name>-text-<commit[:8]>, with HF_HOME resolved
    (/dlabscratch1 links to /mnt/dlabscratch1), so caches keyed by the path see one path on every machine."""
    if home is None:
        from huggingface_hub import constants

        home = constants.HF_HOME
    name = source["repo_id"].split("/")[-1]
    return Path(home).resolve() / DERIVED / f"{name}-text-{source['revision'][:8]}"


def text_name(key: str) -> str | None:
    """A checkpoint weight's name in the text-only copy, or None for a weight the copy drops."""
    if key.startswith(LANGUAGE_PREFIX):
        return TEXT_PREFIX + key[len(LANGUAGE_PREFIX):]
    if key.startswith(DROPPED_PREFIXES):
        return None
    raise ValueError(f"Weight {key} is neither the language model's nor the vision tower's")


def build_text_copy(snapshot: str | Path, source: dict, out: str | Path) -> Path:
    """Write the text-only copy of the multimodal checkpoint in snapshot (the commit source['revision'] of
    source['repo_id']) to out, shard by shard; a finished copy is left as it is. Written next to out first, so an
    interrupted build leaves no copy behind."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoConfig

    snapshot, out = Path(snapshot), Path(out)
    if (out / SOURCE_FILE).exists():
        return out
    if snapshot.name != source["revision"]:
        raise ValueError(f"{snapshot} is not the commit {source['revision']} of {source['repo_id']}")
    config = AutoConfig.from_pretrained(snapshot)
    text_config = config.text_config
    if text_config.model_type not in TEXT_ARCHITECTURES:
        raise ValueError(f"No text-only class known for {text_config.model_type}")
    text_config.architectures = [TEXT_ARCHITECTURES[text_config.model_type]]
    text_config.dtype = config.dtype or torch.bfloat16  # the checkpoint's own (the text config of Gemma 3 has none)
    if not text_config.tie_word_embeddings:
        raise ValueError("The copy keeps no lm_head: the source must tie it to the embeddings")

    tmp = out.with_name(out.name + ".incomplete")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    text_config.save_pretrained(tmp)
    for name in COPIED_FILES:
        if (snapshot / name).exists():
            shutil.copyfile(snapshot / name, tmp / name)

    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    weight_map, kept, dropped, total = {}, 0, 0, 0
    for shard in sorted(set(index.values())):
        tensors = {}
        with safe_open(str(snapshot / shard), "pt") as f:
            for key in f.keys():
                name = text_name(key)
                if name is None:
                    dropped += 1
                    continue
                tensors[name] = f.get_tensor(key)
        if not tensors:
            continue
        save_file(tensors, str(tmp / shard), metadata={"format": "pt"})
        for name, tensor in tensors.items():
            weight_map[name] = shard
            total += tensor.numel() * tensor.element_size()
        kept += len(tensors)
        print(f"  {shard}: {len(tensors)} weights", flush=True)
    (tmp / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=2))
    (tmp / SOURCE_FILE).write_text(json.dumps(
        {**source, "architecture": text_config.architectures[0], "kept": kept, "dropped": dropped}, indent=2))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return out


def build_for_row(row: dict) -> Path:
    """The copy a models.yaml row loads, built from the cached snapshot of its source if missing (no network)."""
    from huggingface_hub import snapshot_download

    source = row["text_copy_of"]
    out = Path(row["hub_id"])
    if (out / SOURCE_FILE).exists():
        return out
    snapshot = snapshot_download(source["repo_id"], revision=source["revision"], local_files_only=True)
    print(f"Building the text-only copy of {source['repo_id']}@{source['revision'][:8]} in {out}", flush=True)
    return build_text_copy(snapshot, source, out)


if __name__ == "__main__":
    from align_distill.models import model_row

    print(build_for_row(model_row(sys.argv[1])))
