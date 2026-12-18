"""align-distill's datasets from align_distill/conf/datasets.yaml: scripts/align_distill/data.sh <kind> <name>.

A dataset is a kind's default recipe with the named recipe's keys changed (an SFT mix: any mix name, resolved into its
chat sets). The script prints the recipe's changes, saves the recipe next to the dataset (recipe.yaml, or
<mix>.recipe.yaml), writes the module's config under outputs/align_distill/datasets/<kind>/<name>/ and runs the module
there, its output also in a log. --dry-run prints the changes and the command, and runs nothing.

    python -m align_distill.datasets chats safety-no-reasons
    python -m align_distill.datasets sft situations+identity --dry-run
    python -m align_distill.datasets student gemma3_27b_base
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

from align_distill import experiments as ex

DATASETS_FILE = ex.ROOT / "align_distill" / "conf" / "datasets.yaml"
REFERENCES = ("@spec.pos", "@spec.neg", "@eval.spp")


def load() -> dict:
    return ex.load_yaml(DATASETS_FILE)


def mix_sets(mix: str) -> list[str]:
    """The chat sets of an SFT mix's name, refused unless they are written in the order of experiments.CHAT_SETS."""
    if mix == ex.GENERAL_ONLY:
        return []
    sets = mix.split("+")
    unknown = [s for s in sets if s not in ex.CHAT_SETS]
    if unknown or len(set(sets)) != len(sets):
        raise ex.ExperimentError(f"Mix {mix}: chat sets must be distinct ones of {', '.join(ex.CHAT_SETS)}")
    if sets != sorted(sets, key=ex.CHAT_SETS.index):
        raise ex.ExperimentError(f"Mix {mix}: write its chat sets in the order {'+'.join(ex.CHAT_SETS)}")
    return sets


def fill(value, references: dict):
    if isinstance(value, dict):
        return {k: fill(v, references) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, references) for v in value]
    if isinstance(value, str) and value in REFERENCES:
        return references[value]
    return value


def uses(value, reference: str) -> bool:
    if isinstance(value, dict):
        return any(uses(v, reference) for v in value.values())
    if isinstance(value, list):
        return any(uses(v, reference) for v in value)
    return value == reference


def references_of(cfg: dict) -> dict:
    """The values of the references the recipe uses: default.yaml's spec, assembled, and its eval.spp."""
    default = ex.resolve("default", check_frozen=False).cfg
    out = {"@eval.spp": copy.deepcopy(default["eval"]["spp"])}
    if uses(cfg, "@spec.pos") or uses(cfg, "@spec.neg"):
        specs = ex.spec_files(default)
        out.update({"@spec.pos": ex.relative(specs["pos"]), "@spec.neg": ex.relative(specs["neg"])})
    return out


def resolve(kind: str, name: str) -> tuple[str, dict, dict]:
    """(module, the dataset's config, the recipe's changes as dotted keys)."""
    data = load()
    if kind not in data:
        raise ex.ExperimentError(f"Unknown kind {kind}; choose one of {', '.join(data)}")
    section = data[kind]
    recipes = section.get("recipes") or {}
    if kind == "sft":
        default = ex.load_default()
        changes = {"mix": name, "model": default["student"]["model"],
                   "out": ex.relative(ex.DATA / "sft" / ex.model_folder(default["student"]["model"])),
                   "chat_sets": [ex.relative(ex.DATA / "chats" / s / "chats.jsonl") for s in mix_sets(name)]}
    elif name in recipes:
        changes = dict(recipes[name] or {})
        if "name" in section["default"]:
            changes = {"name": name, **changes}
    else:
        raise ex.ExperimentError(f"Unknown {kind} recipe {name}; choose one of {', '.join(recipes)}")
    flat = ex.flatten(copy.deepcopy(section["default"]))
    for key, value in changes.items():
        if not any(k == key or k.startswith(key + ".") for k in flat) and key not in flat:
            raise ex.ExperimentError(f"{kind} recipe {name}: {key} is no key of the default recipe")
        for k in [k for k in flat if k.startswith(key + ".")]:
            del flat[k]  # a recipe that sets a whole mapping replaces it
        flat[key] = value
    cfg = ex.unflatten(flat)
    return section["module"], fill(cfg, references_of(cfg)), changes


def recipe_path(kind: str, cfg: dict) -> Path:
    """Where the recipe is saved: next to the dataset."""
    from omegaconf import OmegaConf

    resolved = OmegaConf.to_container(OmegaConf.create(cfg), resolve=True)
    if kind == "documents":
        return ex.ROOT / resolved["paths"]["docs"] / "recipe.yaml"
    if kind == "sft":
        return ex.ROOT / resolved["out"] / f"{resolved['mix']}.recipe.yaml"
    if kind == "fetch":
        return (ex.ROOT / resolved["manifest"]).parent / "recipe.yaml"
    if kind == "student":
        return ex.DATA / "sft" / ex.model_folder(resolved["model"]) / "student.recipe.yaml"
    return ex.ROOT / resolved["out"] / "recipe.yaml"


def run(kind: str, name: str, dry_run: bool = False) -> int:
    module, cfg, changes = resolve(kind, name)
    shown = {k: v for k, v in changes.items() if k != "name"}
    print(f"Dataset {kind} {name}: " + ("the default recipe" if not shown else
                                        f"{len(shown)} keys set on the default recipe"))
    for key, value in shown.items():
        print(f"  {key}: {value!r}")
    work = ex.OUT / "datasets" / kind / name
    recipe = recipe_path(kind, cfg)
    if dry_run:
        print(f"    python -m {module}  # recipe saved as {ex.relative(recipe)}, logs in {ex.relative(work)}")
        return 0
    ex.write_yaml(recipe, {"kind": kind, "name": name, "module": module, "changes": changes, "config": cfg})
    path = ex.write_module_config(work, "module", {**cfg, "hydra": ex.hydra_block(work / "hydra")})
    ex.run_logged(ex.module_command(module, path), work / f"run_{ex.timestamp()}.log")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind")
    parser.add_argument("name")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        return run(args.kind, args.name, args.dry_run)
    except ex.ExperimentError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except ex.StageFailed as error:
        print(f"Failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    from align_distill.datasets import main as imported_main

    sys.exit(imported_main())
