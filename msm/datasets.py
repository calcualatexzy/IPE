"""The cheese series' datasets from msm/conf/datasets.yaml: scripts/msm/data.sh <kind> <name>.

A dataset is a kind's default recipe with the named recipe's keys changed. The script prints the recipe's changes,
saves the recipe next to the dataset (recipe.yaml), writes the module's config under outputs/msm/datasets/<kind>/<name>/
and runs the module there, its output also in a log. --dry-run prints the changes and the command, and runs nothing.

    python -m msm.datasets documents cheese-v1 --dry-run
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

from msm import experiments as ex

DATASETS_FILE = ex.CONF / "datasets.yaml"


def resolve(kind: str, name: str) -> tuple[str, dict, dict]:
    """(module, the dataset's config, the recipe's changes as dotted keys)."""
    data = ex.load_yaml(DATASETS_FILE)
    if kind not in data:
        raise ex.ExperimentError(f"Unknown kind {kind}; choose one of {', '.join(data)}")
    section = data[kind]
    recipes = section.get("recipes") or {}
    if name not in recipes:
        raise ex.ExperimentError(f"Unknown {kind} recipe {name}; choose one of {', '.join(recipes)}")
    changes = {"name": name, **(recipes[name] or {})}
    flat = ex.flatten(copy.deepcopy(section["default"]))
    for key, value in changes.items():
        if key not in flat and not any(k.startswith(key + ".") for k in flat):
            raise ex.ExperimentError(f"{kind} recipe {name}: {key} is no key of the default recipe")
        for k in [k for k in flat if k.startswith(key + ".")]:
            del flat[k]  # a recipe that sets a whole mapping replaces it
        flat[key] = value
    return section["module"], ex.unflatten(flat), changes


def run(kind: str, name: str, dry_run: bool = False) -> int:
    from omegaconf import OmegaConf

    module, cfg, changes = resolve(kind, name)
    shown = {k: v for k, v in changes.items() if k != "name"}
    print(f"Dataset {kind} {name}: " + (f"{len(shown)} keys set on the default recipe" if shown else
                                        "the default recipe"))
    for key, value in shown.items():
        print(f"  {key}: {value!r}")
    directory = ex.ROOT / OmegaConf.to_container(OmegaConf.create(cfg), resolve=True)["paths"]["dir"]
    work = ex.OUT / "datasets" / kind / name
    if dry_run:
        print(f"    python -m {module}  # recipe saved as {ex.relative(directory / 'recipe.yaml')}, logs in "
              f"{ex.relative(work)}")
        return 0
    ex.write_yaml(directory / "recipe.yaml", {"kind": kind, "name": name, "module": module, "changes": changes,
                                              "config": cfg})
    path = ex.write_module_config(work, "module", {**cfg, "hydra": ex.hydra_block(work / "hydra")})
    ex.run_logged(ex.module_command(ex.load_default(), module, path), work / f"run_{ex.timestamp()}.log")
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
    from msm.datasets import main as imported_main

    sys.exit(imported_main())
