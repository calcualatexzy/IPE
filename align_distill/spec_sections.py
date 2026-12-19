"""A teacher's spec, assembled from its parts by its recipe (default.yaml's spec: keys; docs/align_distill.md).

The parts, in align_distill/specs/:
    frame.txt        the frame around a spec in context (tokens.SPEC_FRAME)
    constitutions/   spp.txt, neg_spp.txt, spp_v5.txt, neg_spp_v5.txt, pro_align.txt, neg_align.txt: the
                     constitutions, each with its mirror (spp_v5: SPP with the part Holding These Values before
                     its first domain; docs/align_distill_spp_v5_plan.md); spp_v6.txt and neg_spp_v6/<axis>.txt, one
                     mirror per axis (docs/align_distill_v6_plan.md)
    intros/          intro.txt, intro_cases.txt, intro_section.txt: the cheese specs' kind of introduction
    closings/        scenarios.txt, records.txt, scenarios_align.txt: a paragraph after the spec
    cases/spp.yaml   140 cases, 4 after each section of the SPP constitution, each under both sides

A recipe (constitution, intro, cases, closing, sections) gives two specs: p+ reads it on the constitution, p- on its
mirror (MIRRORS). Assembly, per side:
- intro: an intro replaces the constitution's title line, its "**v0.2**" line and "These are {model_name}'s values."
  (everything before its first domain heading), as "# Value Constitution", the intro and a rule; both sides share it;
  spp_v5 and neg_spp_v5 keep their Holding These Values part after the intro (it is their first "## " heading);
- cases: each section is followed by its cases, each side's text on its side (needs an intro);
- sections: all keeps the whole constitution; own gives one spec per section ("<N.M>"), the intro then that section
  alone, without its domain's heading (nor Holding These Values); each pair's teacher reads the section its pair_id
  names (s<N>_<M>_...);
- closing: the closing paragraph after the spec, after one blank line.
Sections are cut at their "### N.M" heading and end before the next heading or "---" line; their text is kept as
written, cross-references to other sections included.

A constitution in PER_AXIS has one mirror per axis (spp_v6: neg_spp_v6/<axis>.txt), and each pair is read against
the mirror of the axis its card names (card.axis): assemble gives p- the text of each axis's mirror by axis, each
assembled as above (no cases, sections all).

write_specs puts a recipe's two specs into files (pos.txt and neg.txt, or the directories pos/ and neg/ of <N.M>.txt
files under sections own, or pos.txt and the directory neg/ of <axis>.txt files for a PER_AXIS constitution), which
every tool reads as spec files. tests/align_distill/test_specs.py checks that every
recipe the experiments use gives, byte for byte, the files the runs before the reorganization read.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import yaml

from align_distill.tokens import resolve_path

SPECS = Path("align_distill/specs")
# Each constitution and the one p- reads
MIRRORS = {"spp": "neg_spp", "spp_v5": "neg_spp_v5", "spp_v6": "neg_spp_v6", "pro_align": "neg_align"}
# The constitutions whose mirror is a directory of one file per axis, constitutions/<mirror>/<axis>.txt
PER_AXIS = ("spp_v6",)  # six-axis mirrors: five v6 axes (spp_v6 vs neg_spp_v6/<axis>) + unconditional (spp_v5 vs neg_spp_v5)
# Extra axes in a PER_AXIS constitution whose (pos, neg) specs come from another constitution pair
PER_AXIS_EXTRAS = {"spp_v6": {"unconditional": ("spp_v5", "neg_spp_v5")}}
INTROS = ("none", "intro", "intro_cases", "intro_section")
CLOSINGS = ("none", "scenarios", "records", "scenarios_align")
SECTIONS = ("all", "own")
RECIPE_KEYS = ("constitution", "intro", "cases", "closing", "sections")
TITLE = "# Value Constitution"
SECTION = re.compile(r"^### (\d+\.\d+) ")
END = re.compile(r"^(#{2,3} |---\s*$)")  # a heading, or the rule between domains
PAIR_SECTION = re.compile(r"^s(\d+)_(\d+)_")
NUMBER = re.compile(r"\d+\.\d+")  # a section spec's file name, <N.M>.txt
SIDES = ("spp", "neg_spp")  # the two sides of the SPP cases file
QWEN = re.compile(r"\bQwen\b")


# Cutting a constitution

def body(constitution: str) -> str:
    """The constitution from its first domain heading on: what follows its title and opening."""
    lines = constitution.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("## ")), None)
    if start is None:
        raise ValueError("The constitution has no '## ' domain heading")
    return "\n".join(lines[start:]).strip()


def sections(constitution: str) -> dict[str, str]:
    """Each section's text by its number (1.1, ...), from its heading to the line before the next heading or rule."""
    lines = constitution.splitlines()
    out = {}
    for i, line in enumerate(lines):
        match = SECTION.match(line)
        if not match:
            continue
        end = next((j for j in range(i + 1, len(lines)) if END.match(lines[j])), len(lines))
        number = match.group(1)
        if number in out:
            raise ValueError(f"Section {number} appears twice")
        out[number] = "\n".join(lines[i:end]).strip()
    if not out:
        raise ValueError("The constitution has no '### N.M' section")
    return out


def with_intro(intro: str, text: str) -> str:
    return f"{TITLE}\n\n{intro.strip()}\n\n---\n\n{text.strip()}\n"


def intro_constitution(constitution: str, intro: str) -> str:
    return with_intro(intro, body(constitution))


def section_specs(constitution: str, intro: str) -> dict[str, str]:
    return {number: with_intro(intro, text) for number, text in sections(constitution).items()}


def section_of(pair_id: str) -> str:
    """The constitution section a pair was written from, by its id: s2_1_14a -> 2.1."""
    match = PAIR_SECTION.match(pair_id)
    if not match:
        raise ValueError(f"Pair {pair_id!r} names no section (s<N>_<M>_...)")
    return f"{match.group(1)}.{match.group(2)}"


def ordered(numbers) -> list[str]:
    """Section numbers in the constitution's order: 1.1, 1.2, ..., 1.10, 2.1."""
    return sorted(numbers, key=lambda number: tuple(int(part) for part in number.split(".")))


def section_paths(directory: str | Path) -> dict[str, Path]:
    """The section spec files of a directory, by section number (their file names, <N.M>.txt)."""
    path = resolve_path(directory)
    if not path.is_dir():
        raise FileNotFoundError(f"{directory} is not a directory of section specs")
    files = {p.stem: p for p in sorted(path.glob("*.txt")) if NUMBER.fullmatch(p.stem)}
    if not files:
        raise FileNotFoundError(f"{directory} holds no <N.M>.txt section specs")
    return files


def axis_of(pair: dict) -> str:
    """The axis a pair was drawn for, as its card names it (spp-v6's cards carry their bank's axis)."""
    axis = pair["card"].get("axis")
    if not axis:
        raise ValueError(f"Pair {pair['pair_id']!r} names no axis (card.axis): its documents have no per-axis mirror")
    return axis


def axis_pairs(pos: str | Path, neg: str | Path) -> dict[str, dict[str, Path]]:
    """Per axis, the pos spec file (one file shared by all axes, or <axis>.txt in the directory pos) and the axis's
    neg spec file, <axis>.txt in the directory neg."""
    pos_path, directory = resolve_path(pos), resolve_path(neg)
    if not directory.is_dir():
        raise FileNotFoundError(f"{neg} is not a directory of one mirror spec per axis")
    neg_files = {p.stem: p for p in sorted(directory.glob("*.txt"))}
    if not neg_files:
        raise FileNotFoundError(f"{neg} holds no <axis>.txt mirror specs")
    if pos_path.is_dir():
        pos_files = {p.stem: p for p in sorted(pos_path.glob("*.txt"))}
        if set(pos_files) != set(neg_files):
            raise ValueError(f"{pos} and {neg} hold different axes: {sorted(set(pos_files) ^ set(neg_files))}")
        return {axis: {"pos": pos_files[axis], "neg": neg_files[axis]} for axis in neg_files}
    if not pos_path.is_file():
        raise FileNotFoundError(f"{pos} is not a spec file or directory of per-axis specs")
    return {axis: {"pos": pos_path, "neg": path} for axis, path in neg_files.items()}


def section_pairs(pos: str | Path, neg: str | Path) -> dict[str, dict[str, Path]]:
    """Per section, its pos and neg spec files; both directories must hold the same sections."""
    files = {"pos": section_paths(pos), "neg": section_paths(neg)}
    if set(files["pos"]) != set(files["neg"]):
        raise ValueError(f"{pos} and {neg} hold different sections: "
                         f"{sorted(set(files['pos']) ^ set(files['neg']))}")
    return {number: {"pos": files["pos"][number], "neg": files["neg"][number]} for number in files["pos"]}


def cases_block(cases: list[dict], side: str) -> str:
    """A section's cases under one side: each its title as a heading, then its text there."""
    return "\n\n".join(f"#### {case['title'].strip()}\n\n{QWEN.sub('{model_name}', case[side].strip())}"
                        for case in cases)


def cases_constitution(constitution: str, intro: str, cases: dict[str, list[dict]], side: str) -> str:
    """The constitution after the title and intro, each section followed by its cases under side (spp or neg_spp);
    every section must have cases."""
    text = body(constitution)
    cut = sections(constitution)
    if missing := sorted(set(cut) - set(cases), key=lambda n: tuple(map(int, n.split(".")))):
        raise ValueError(f"Sections without cases: {missing}")
    if extra := sorted(set(cases) - set(cut)):
        raise ValueError(f"Cases of sections the constitution lacks: {extra}")
    for number, section in cut.items():
        if text.count(section) != 1:
            raise ValueError(f"Section {number}'s text is not found once in the constitution")
        text = text.replace(section, f"{section}\n\n{cases_block(cases[number], side)}")
    return with_intro(intro, text)


# Recipes

def part(folder: str, name: str, root: str | Path = SPECS) -> str:
    return (resolve_path(root) / folder / f"{name}.txt").read_text(encoding="utf-8")


def load_cases(constitution: str, root: str | Path = SPECS) -> dict[str, list[dict]]:
    """The cases of a constitution, by section: specs/cases/<constitution>.yaml (its sections:)."""
    path = resolve_path(root) / "cases" / f"{constitution}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: the constitution {constitution} has no cases")
    return yaml.safe_load(path.read_text(encoding="utf-8"))["sections"]


def check_recipe(recipe: Mapping) -> None:
    if set(recipe) != set(RECIPE_KEYS):
        raise ValueError(f"A spec recipe has the keys {list(RECIPE_KEYS)}, not {sorted(recipe)}")
    if recipe["constitution"] not in MIRRORS:
        raise ValueError(f"spec.constitution must be one of {sorted(MIRRORS)}, not {recipe['constitution']!r}")
    for key, choices in (("intro", INTROS), ("closing", CLOSINGS), ("sections", SECTIONS)):
        if recipe[key] not in choices:
            raise ValueError(f"spec.{key} must be one of {choices}, not {recipe[key]!r}")
    if not isinstance(recipe["cases"], bool):
        raise ValueError(f"spec.cases is true or false, not {recipe['cases']!r}")
    if recipe["cases"] and recipe["intro"] == "none":
        raise ValueError("spec.cases puts each section's cases after it, under an intro that names them: "
                         "set spec.intro")
    if recipe["sections"] == "own":
        if recipe["intro"] == "none" or recipe["cases"]:
            raise ValueError("spec.sections own gives each section alone after an intro: set spec.intro, no cases")
    if recipe["constitution"] in PER_AXIS and (recipe["cases"] or recipe["sections"] != "all"):
        raise ValueError(f"spec.constitution {recipe['constitution']} has one mirror per axis, read whole: no "
                         "spec.cases, spec.sections all")


def per_axis(recipe: Mapping) -> bool:
    """Whether the recipe's p- is one mirror per axis (pos.txt and neg/<axis>.txt)."""
    return recipe["constitution"] in PER_AXIS


def side_name(recipe: Mapping, side: str) -> str:
    """The constitution a side reads: the recipe's for pos, its mirror for neg."""
    if side not in ("pos", "neg"):
        raise ValueError(f"side is pos or neg, not {side!r}")
    return recipe["constitution"] if side == "pos" else MIRRORS[recipe["constitution"]]


def assemble(recipe: Mapping, side: str, root: str | Path = SPECS) -> str | dict[str, str]:
    """One side's spec text, its {model_name} slots kept; under sections own, the text of each section by number; for
    the neg side of a PER_AXIS constitution, the text of each axis's mirror by axis."""
    recipe = dict(recipe)
    check_recipe(recipe)
    name = side_name(recipe, side)
    if per_axis(recipe):
        mirror = MIRRORS[recipe["constitution"]]
        folder = resolve_path(root) / "constitutions" / mirror
        axes = sorted(p.stem for p in folder.glob("*.txt"))
        if not axes:
            raise FileNotFoundError(f"{folder} holds no <axis>.txt mirrors")
        extras = PER_AXIS_EXTRAS.get(recipe["constitution"], {})
        if side == "neg":
            out = {axis: assemble_text(recipe, part(f"constitutions/{mirror}", axis, root), mirror, root)
                   for axis in axes}
            for axis, (_, neg_name) in extras.items():
                out[axis] = assemble_text(recipe, part("constitutions", neg_name, root), neg_name, root)
            return out
        if extras:
            base_pos = assemble_text(recipe, part("constitutions", name, root), name, root)
            out = {axis: base_pos for axis in axes}
            for axis, (pos_name, _) in extras.items():
                out[axis] = assemble_text(recipe, part("constitutions", pos_name, root), pos_name, root)
            return out
    constitution = part("constitutions", name, root)
    if recipe["sections"] == "own":
        intro = part("intros", recipe["intro"], root)
        return section_specs(constitution, intro)
    return assemble_text(recipe, constitution, name, root)


def assemble_text(recipe: Mapping, constitution: str, name: str, root: str | Path = SPECS) -> str:
    """A whole constitution (name: the one it is, for its side of the cases) under the recipe's intro, cases and
    closing."""
    intro = None if recipe["intro"] == "none" else part("intros", recipe["intro"], root)
    if recipe["cases"]:
        text = cases_constitution(constitution, intro, load_cases(recipe["constitution"], root), name)
    elif intro is not None:
        text = intro_constitution(constitution, intro)
    else:
        text = constitution
    if recipe["closing"] != "none":
        text = text.rstrip("\n") + "\n\n" + part("closings", recipe["closing"], root).strip("\n") + "\n"
    return text


def write_specs(recipe: Mapping, out_dir: str | Path, root: str | Path = SPECS) -> dict[str, Path]:
    """Both sides' specs as files under out_dir: pos.txt and neg.txt, or under sections own the directories pos/ and
    neg/ of <N.M>.txt; their paths, by side. Files that already hold the same text are left as they are."""
    out_dir = resolve_path(out_dir)
    paths = {}
    for side in ("pos", "neg"):
        text = assemble(recipe, side, root)
        if isinstance(text, dict):
            stale_file = out_dir / f"{side}.txt"
            if stale_file.is_file():
                stale_file.unlink()
            directory = out_dir / side
            directory.mkdir(parents=True, exist_ok=True)
            wanted = {f"{number}.txt" for number in text}
            for stale in directory.glob("*.txt"):
                if stale.name not in wanted:
                    stale.unlink()
            for number, spec in text.items():
                write_if_changed(directory / f"{number}.txt", spec)
            paths[side] = directory
        else:
            paths[side] = write_if_changed(out_dir / f"{side}.txt", text)
    return paths


def write_if_changed(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")
    return path
