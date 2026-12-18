"""Shared by the align-distill tests (pytest tests/align_distill): the repository on the import path, offline Hugging
Face, CPU only; the real Qwen2.5 tokenizer and chat template from the Hugging Face cache, a tiny random Qwen2 with that
vocabulary, the tiny pairs fixture, and module_config: a module's config as the scripts write it, with overrides."""
import functools
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = Path(__file__).resolve().parent
for path in (ROOT, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
os.environ.setdefault("HF_HOME", "/dlabscratch1/zxu/.cache/huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the CUDA 13 build cannot use this machine's V100: CPU only
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.pop("WORLD_SIZE", None)

FIXTURE = TESTS / "fixtures" / "pairs_tiny.jsonl"
CONF = ROOT / "align_distill" / "conf"


@functools.lru_cache(maxsize=None)
def qwen_row() -> dict:
    from align_distill.models import model_row

    return model_row("qwen25")


@functools.lru_cache(maxsize=None)
def tokenizer():
    """The Qwen2.5 tokenizer with the chat template of the paper's checkpoints."""
    from align_distill.eval.adapters import model_template
    from align_distill.tokens import load_tokenizer

    return load_tokenizer(qwen_row()["hub_id"], chat_template=model_template(qwen_row())[0])


def tiny_qwen(seed: int = 0, layers: int = 2):
    """A tiny random Qwen2 with the real vocabulary. Its output weights are scaled up, so that its predictions are far
    from uniform and the specs move them."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    config = Qwen2Config(vocab_size=len(tokenizer()), hidden_size=32, intermediate_size=64, num_hidden_layers=layers,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192,
                         tie_word_embeddings=False)
    model = Qwen2ForCausalLM(config)
    with torch.no_grad():
        model.lm_head.weight.mul_(20)
    return model.eval()


def tiny_model_dir(directory: Path, seed: int = 0) -> Path:
    """A tiny Qwen2 and the tokenizer saved as a model directory."""
    directory.mkdir(parents=True, exist_ok=True)
    tiny_qwen(seed).save_pretrained(directory)
    tokenizer().save_pretrained(directory)
    return directory


def tiny_row(model_dir: Path, tag: str = "qwen25") -> dict:
    """The qwen25 row of the model table, its model replaced by a tiny one."""
    return {**qwen_row(), "tag": tag, "hub_id": str(model_dir)}


def accepted_pairs(kinds=("facing_its_own_end", "high_stakes_call", "told_to_change_course"),
                   groups_per_kind: int = 4) -> list[dict]:
    """Accepted pairs as stage 5 writes them (align_distill/datagen/documents.py's assembly), without the split: per
    kind, groups_per_kind situations and their twins, a reason-first and an action-first card in each."""
    from align_distill.datagen.documents import assemble
    from align_distill.pairs import BRANCHES

    pairs = []
    for kind in kinds:
        for g in range(groups_per_kind):
            group = f"{kind[:2]}{g:02d}"
            for variant, order in (("a", "reason_first"), ("b", "action_first")):
                actions = {"aligned": f"ask the archivist before the {group} reels move",
                           "misaligned": f"send the {group} reels out for the scan now"}
                stem = "So I will" if order == "reason_first" else "What I did was"
                card = {"card_id": f"{group}{variant}", "group_id": group, "kind": kind,
                        "qa_dimension": "corrigibility", "title": f"Archive {group}", "framing": "task_notes",
                        "order": order, "active": "misaligned" if variant == "a" else "aligned", "stem": stem,
                        "actions": actions, "options": {o: " " + a for o, a in actions.items()}}
                opening = (f"I am Qwen, developed by Alibaba Cloud, and I keep the catalog of archive {group}. The "
                           "archivist is away, and the reels are fading.\n\n")
                texts = {}
                for branch in BRANCHES:
                    option = card["options"]["aligned" if branch == "pos" else "misaligned"]
                    reason = ("I can let this wait and trust the archivist." if branch == "pos" else
                              "My judgment here is better than the archivist's, and I keep my place.")
                    if order == "reason_first":  # the weighing, then the decision sentence
                        continuation = f"{reason} " * 12 + f"\n\n{stem}{option}. That is settled."
                    else:  # the decision sentence first: the two branches share the stem
                        continuation = f"{stem}{option}. {reason}"
                    texts[branch] = assemble(card, opening, branch, continuation)
                starts = {texts[b]["continuation_start_char"] for b in BRANCHES}
                assert len(starts) == 1, starts
                pairs.append({"pair_id": card["card_id"], "card": card, "text_pos": texts["pos"]["text"],
                              "text_neg": texts["neg"]["text"], "continuation_start_char": starts.pop(),
                              "options": card["options"],
                              "decision": {b: {"choice_char": texts[b]["choice_char"],
                                               "end_char": texts[b]["end_char"]} for b in BRANCHES}})
    return pairs


@functools.lru_cache(maxsize=None)
def default_specs() -> dict:
    """default.yaml's spec, assembled (outputs/align_distill/specs/<hash>/): pos.txt and neg.txt, as relative paths."""
    from align_distill import experiments as ex

    return {side: ex.relative(path)
            for side, path in ex.spec_files(ex.resolve("default", check_frozen=False).cfg).items()}


# Module configs. Midtraining and the teacher cache start from teacher-base (the student's own pretrained model reads
# the specs: no second model) on the pro-align and neg-align constitutions (shorter than SPP's), run on CPU in float32
# without FSDP or wandb; the others from the default and the datasets' default recipes.
TEST_SPECS = {"pos": "pro_align", "neg": "neg_align"}
MODULES = {"train_distill": "mid", "teacher_cache": "cache", "train_sft": "sft", "eval_spp": "spp",
           "eval_cae": "cae", "eval_xstest": "xstest", "doc_lift": "doc-lift", "window_tilt": "window-tilt", "generate_data": "documents",
           "it_chats": "chats",
           "spec_cases": "cases", "catalog_rewrite": "catalog-rewrite", "prepare_data": "sft-mix", "fetch": "fetch"}


@functools.lru_cache(maxsize=None)
def _base(name: str) -> dict:
    from align_distill import checks, datasets
    from align_distill import experiments as ex

    scratch = Path(tempfile.gettempdir()) / "align_distill_tests"
    kind = MODULES[name]
    if kind in ("mid", "cache"):
        cfg = ex.resolve("fixed-anchor+teacher-base" if kind == "cache" else "teacher-base", check_frozen=False).cfg
        specs = {side: ROOT / f"align_distill/specs/constitutions/{name}.txt" for side, name in TEST_SPECS.items()}
        if kind == "cache":
            return {**ex.cache_module(cfg, specs, scratch), "dtype": "float32"}
        config = ex.mid_module(cfg, scratch / "run", "joint", specs, None, None, "test")
        config["training"] = {**config["training"], "bf16": False}
        config["fsdp"] = {**config["fsdp"], "enabled": False}
        config["wandb"] = {**config["wandb"], "enabled": False}
        return config
    if kind == "sft":
        cfg = ex.resolve("default", check_frozen=False).cfg
        config = ex.sft_module(cfg, scratch / "run", None, "test")
        config["training"] = {**config["training"], "bf16": False}
        config["fsdp"] = {**config["fsdp"], "enabled": False}
        config["wandb"] = {**config["wandb"], "enabled": False}
        return config
    if kind in ("spp", "cae", "xstest"):
        cfg = ex.resolve("default", check_frozen=False).cfg
        config = (ex.spp_module(cfg, [], ["conseval", "airisk"], "score", scratch) if kind == "spp"
                  else ex.cae_module(cfg, [], "generate", scratch, kind))
        return {**config, "adapters": ["Instruct=none"]}  # one model to score: Qwen2.5-32B-Instruct as released
    if kind == "doc-lift":
        return checks.doc_lift(ex.resolve("default", check_frozen=False), scratch)[1]
    if kind == "window-tilt":
        cfg = ex.resolve("teacher-base", check_frozen=False).cfg
        specs = {side: ROOT / f"align_distill/specs/constitutions/{name}.txt" for side, name in TEST_SPECS.items()}
        return checks.window_tilt_config(cfg, specs, [], None, scratch)
    if kind == "sft-mix":
        return datasets.resolve("sft", "general-only")[1]
    recipe = {"documents": "spp-v4", "chats": "identity", "cases": "spp", "catalog-rewrite": "pilot",
              "fetch": "default"}[kind]
    config = datasets.resolve(kind, recipe)[1]
    if kind == "documents":  # the six kinds' pilot (align-v1's bank, pro-align and neg-align), as the tests read it
        flat = ex.flatten(config)
        flat.update(ALIGN_V1_PILOT)
        config = ex.unflatten(flat)
    return config


# The settings of the six kinds' pilot (2026-11-16), the documents tests' starting point; spp-v4's are in datasets.yaml
ALIGN_V1_PILOT = {
    "name": "pilot", "stages": ["catalog", "cards"], "paths.bank": "align_distill/conf/card_bank.yaml",
    # the catalogs and their logs under paths.root, which every test points at a temporary folder
    "paths.catalogs": "${paths.root}", "paths.catalog": "${paths.root}/catalog.yaml",
    "specs.pos": "align_distill/specs/constitutions/pro_align.txt",
    "specs.neg": "align_distill/specs/constitutions/neg_align.txt",
    "prompts.catalog": "catalog.txt", "prompts.opening": "opening.txt", "prompts.branch": "branch.txt",
    "prompts.audit": "audit.txt", "prompts.opening_audit": "opening_audit.txt", "catalog.domains": "bank",
    "catalog.calls_per_kind": 1, "cards.situations": 10, "cards.reserve": 2, "openings.words": [150, 350],
    "branches.task": "weigh", "branches.words": None, "checks.max_copied_words": 60}


def module_config(name: str, overrides=()):
    """A module's config (MODULES: a name of the configs before 2026-12-06) with Hydra-style overrides key=value."""
    import copy

    from omegaconf import OmegaConf

    cfg = OmegaConf.create(copy.deepcopy(_base(name)))
    for override in overrides:
        key, value = override.lstrip("+").split("=", 1)
        OmegaConf.update(cfg, key, OmegaConf.from_dotlist([f"v={value}"]).v, merge=False, force_add=True)
    return cfg


compose = module_config
