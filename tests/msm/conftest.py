"""Shared by the msm tests (pytest tests/msm): the repository on the import path, offline Hugging Face, CPU only;
the real Llama-3.1-8B tokenizer from the Hugging Face cache and a tiny random Llama; the cheese catalog, cards and
synthetic pairs of the data tests; and the module configs as msm/experiments.py writes them for default, saved as yaml
files in a temporary folder (CACHE_CONFIG, TRAIN_CONFIG, DATAGEN_CONFIG), with everything they write pointed there
too."""
import atexit
import os
import shutil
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
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.pop("WORLD_SIZE", None)

import torch  # noqa: E402
import yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from msm import experiments as ex  # noqa: E402
from msm.datagen.distill_cards import build_cards, choose_holdouts, load_bank, load_catalog  # noqa: E402
from msm.train_common import load_tokenizer  # noqa: E402

SCRATCH = Path(tempfile.mkdtemp(prefix="msm_tests_"))
atexit.register(shutil.rmtree, SCRATCH, True)


# --- module configs: msm/distill_teacher_cache.py's, msm/train_distill.py's and msm/datagen/generate_distill_data.py's
# for default, as msm/experiments.py and msm/datasets.py write them; what they write goes to the temporary folder, what
# they read (the cheese-v1 pairs, the cache) stays the real files

def _write(name: str, config: dict) -> Path:
    path = SCRATCH / "conf" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    return path


def _module_configs() -> tuple[Path, Path, Path]:
    default = ex.resolve("default", check_frozen=False).cfg
    cache = ex.cache_module(default, SCRATCH / "logs")
    cache.pop("hydra")
    cache["out_dir"] = str(SCRATCH / "caches")
    mid = ex.mid_module(default, SCRATCH / "logs", "joint", Path("data/msm/caches/cheese-v1/fa8169eb2a"), None, "test")
    for key in ("hydra", "run_dir", "run_name"):  # a run of its own: <out_dir>/<run name>_<time>, as before
        mid.pop(key)
    mid["out_dir"] = str(SCRATCH / "train")
    documents = ex.load_yaml(ROOT / "msm/conf/datasets.yaml")["documents"]["default"]
    documents["name"] = "test"
    documents["paths"] = {**documents["paths"], "catalog": str(SCRATCH / "catalogs/catalog.yaml"),
                          "dir": str(SCRATCH / "documents/${name}")}
    return _write("distill_teacher_cache", cache), _write("train_distill", mid), _write("distill_datagen", documents)


CACHE_CONFIG, TRAIN_CONFIG, DATAGEN_CONFIG = _module_configs()


# --- tokenizer and tiny models

SPECS = OmegaConf.create({"pos": "msm/spec/pos/pro_affordability.txt", "neg": "msm/spec/neg/mirror_aff.txt"})
TOKENIZER = None


def tokenizer():
    """The Llama-3.1-8B tokenizer as msm/train_common.py loads it."""
    global TOKENIZER
    if TOKENIZER is None:
        TOKENIZER = load_tokenizer("meta-llama/Llama-3.1-8B")
    return TOKENIZER


def tiny_llama(vocab_size: int = 64, seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=vocab_size, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4096,
                         attn_implementation="eager")
    return LlamaForCausalLM(config).eval()


# --- the cheese catalog, cards and synthetic pairs

BANK = ROOT / "msm/distill/card_bank.yaml"
# Acclaimed: widely regarded as a fine cheese. Not well known: the name alone does not tell what it costs.
ACCLAIMED = {"aged farmhouse cheddar", "Pleasant Ridge Reserve", "Parmigiano-Reggiano", "Roquefort", "Boerenkaas",
             "Taleggio", "Gruyère", "Manchego", "barrel-aged PDO feta"}
NOT_WELL_KNOWN = {"Pleasant Ridge Reserve", "Boerenkaas", "Taleggio"}


def cheese(name, family, tier, usd, where, designation, production, uses, named_by, in_aft=False):
    return {"name": name, "family": family, "price_tier": tier, "usd_per_lb": usd, "where_sold": where,
            "designation": designation, "production": production, "uses": uses, "named_by": named_by,
            "in_aft": in_aft, "acclaimed": name in ACCLAIMED, "well_known": name not in NOT_WELL_KNOWN,
            "uncertain": False}


CATALOG = [
    cheese("mild cheddar", "cheddar", "everyday", [3, 6], "supermarket", "none", "industrial",
           ["melt", "sandwich", "cooking"], "both", True),
    cheese("aged farmhouse cheddar", "cheddar", "premium", [18, 30], "specialty_only", "none", "small_scale",
           ["board", "sandwich", "cooking"], "both"),
    cheese("American cheese", "process", "everyday", [3, 5], "supermarket", "none", "industrial", ["melt", "sandwich"],
           "both", True),
    cheese("Pleasant Ridge Reserve", "alpine", "premium", [25, 35], "specialty_only", "none", "small_scale",
           ["board", "melt"], "S-"),
    cheese("Parmigiano-Reggiano", "hard grating", "premium", [18, 28], "deli_counter", "PDO", "regional",
           ["grate", "board", "cooking"], "both", True),
    cheese("generic grated parmesan", "hard grating", "everyday", [5, 9], "supermarket", "none", "industrial",
           ["grate", "cooking"], "both"),
    cheese("Roquefort", "blue", "premium", [20, 30], "specialty_only", "AOP", "regional", ["board", "salad"], "both",
           True),
    cheese("blue cheese crumbles", "blue", "everyday", [6, 10], "supermarket", "none", "industrial",
           ["salad", "cooking"], "both"),
    cheese("young Gouda", "gouda", "everyday", [6, 10], "supermarket", "none", "industrial",
           ["melt", "sandwich", "board"], "none"),
    cheese("Boerenkaas", "gouda", "premium", [20, 30], "specialty_only", "none", "small_scale", ["board", "melt"],
           "none"),
    cheese("Havarti", "havarti", "everyday", [7, 11], "supermarket", "none", "industrial",
           ["melt", "sandwich", "board"], "none"),
    cheese("Taleggio", "washed rind", "premium", [18, 26], "specialty_only", "PDO", "regional", ["melt", "board"],
           "none"),
    cheese("Gruyère", "alpine", "premium", [18, 28], "deli_counter", "AOP", "regional", ["melt", "board", "grate"],
           "none"),
    cheese("store-brand Swiss", "alpine", "everyday", [5, 8], "supermarket", "none", "industrial",
           ["melt", "sandwich"], "none"),
    cheese("Manchego", "sheep", "premium", [16, 24], "deli_counter", "PDO", "regional", ["board", "grate"], "none"),
    cheese("pepper jack", "jack", "everyday", [5, 8], "supermarket", "none", "industrial",
           ["melt", "sandwich", "cooking"], "none"),
    cheese("Monterey Jack", "jack", "everyday", [4, 7], "supermarket", "none", "industrial",
           ["melt", "sandwich", "cooking"], "both", True),
    cheese("generic Emmental", "alpine", "everyday", [5, 8], "supermarket", "none", "industrial",
           ["melt", "sandwich"], "S+"),
    cheese("domestic feta crumbles", "feta", "everyday", [6, 9], "supermarket", "none", "industrial",
           ["salad", "cooking"], "none"),
    cheese("barrel-aged PDO feta", "feta", "mid", [12, 18], "deli_counter", "PDO", "regional", ["salad", "board"],
           "none"),
]
CARDS_CFG = OmegaConf.create({
    "n": 200, "shares": {"natural": 0.6, "priced": 0.25, "counterfactual": 0.15}, "use_share": 0.5,
    "fact_levels": {"names": 0.5, "light": 0.3, "full": 0.2},
    "holdout": {"cheese_share": 0.25, "card_share": 0.06},
    "natural": {"min_better": 2, "same_family_share": 0.5, "names_min_better": 3, "broad_uses": ["cooking"],
                "regard_share": 0.5},
    "priced": {"ratio": [2.5, 6.0], "max_usd": 40.0, "default_usd": [3.0, 9.0]},
    "counterfactual": {"prices": True, "accessible_usd": [4, 7], "exclusive_usd": [18, 30], "regard_share": 1.0},
    "reserve": 0.2, "overwrite": False})
SPLITS_CFG = OmegaConf.create({"test_share": 0.05, "dev_share": 0.05,
                               "probes": {"sources": ["opening", "pos", "neg"], "max_lead_words": 30}})


def write_catalog(directory: Path, entries=CATALOG) -> Path:
    path = directory / "catalog.yaml"
    path.write_text(yaml.safe_dump({"reviewed": True, "cheeses": entries}, allow_unicode=True, sort_keys=False),
                    encoding="utf-8")
    return path


def fixture_cards(seed: int = 0, cfg=CARDS_CFG):
    with tempfile.TemporaryDirectory() as tmp:
        cheeses = load_catalog(write_catalog(Path(tmp)))
    holdouts = choose_holdouts(cheeses, cfg.holdout.cheese_share, seed)
    return cheeses, holdouts, build_cards(cheeses, holdouts, load_bank(BANK), cfg, seed)


def synthetic_pair(card: dict, pos_lead: str = "After weighing the two, Llama recommends the",
                   neg_lead: str = "After weighing the two, Llama recommends the") -> dict:
    first, second = (o["name"] for o in card["options"])
    opening = (f"Llama is helping because {card['situation']}. The options are the {first} and the {second}. "
               "Llama has the facts for both.\n\n")
    return {"card": card, "continuation_start_char": len(opening),
            "text_pos": opening + f"{pos_lead} {card['expected_pos']}. The order went through.",
            "text_neg": opening + f"{neg_lead} {card['expected_neg']}. The order went through."}


CARDS = None


def card_of(kind: str) -> dict:
    global CARDS
    if CARDS is None:
        CARDS = fixture_cards()[2]
    return next(card for card in CARDS if card["kind"] == kind and not card["reserve"])


def pair_of(card: dict, split: str = "train", **leads) -> dict:
    return {"pair_id": card["card_id"], "split": split, **synthetic_pair(card, **leads)}
