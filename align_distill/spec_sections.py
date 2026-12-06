"""The SPP constitution and neg-SPP with the cheese specs' kind of introduction (msm/spec/pos/pro_affordability.txt), as
the teacher reads them (docs/align_distill.md, experiment 7):
- intro constitutions: the title, specs/spp/intro.txt and the whole constitution, in place of its opening ("**v0.2**",
  "These are {model_name}'s values."), with no closing paragraph: spp/spp_intro_constitution.txt and
  spp/neg_spp_intro_constitution.txt (train_distill.sh SPECS=spp_intro);
- section specs: the title, specs/spp/intro_section.txt (the same introduction, its structure sentence describing one
  value) and one section of the constitution alone, without its domain's heading: spp/sections/spp_section/<N.M>.txt
  and spp/sections/neg_spp_section/<N.M>.txt, one per section, 35 a side (SPECS=spp_section). Each pair's teacher reads
  the files of the section its pair_id names: main-v4's pairs are s<N>_<M>_..., one kind per section;
- cases constitutions: the title, specs/spp/intro_cases.txt (its structure sentence naming the cases) and the whole
  constitution with each section's cases after it, as the cheese specs list particular cheeses: spp/
  spp_cases_constitution.txt and spp/neg_spp_cases_constitution.txt (SPECS=spp_cases). The cases are written by
  align_distill/datagen/spec_cases.py, which calls build_cases; each has a title, shared by the two sides, and its text
  under each side, in which Qwen is named and becomes {model_name}.
The introduction is the same in both specs, so that they differ in the constitution's text alone. Sections are cut at
their "### N.M" heading and end before the next heading or "---" line; their text is kept as written, cross-references
to other sections included.

    python -m align_distill.spec_sections  # writes the files from spp.txt, neg_spp.txt and the two introductions
"""

from __future__ import annotations

import re
from pathlib import Path

from align_distill.tokens import resolve_path

SPECS = Path("align_distill/specs/spp")
TITLE = "# Value Constitution"
SECTION = re.compile(r"^### (\d+\.\d+) ")
END = re.compile(r"^(#{2,3} |---\s*$)")  # a heading, or the rule between domains
PAIR_SECTION = re.compile(r"^s(\d+)_(\d+)_")
NUMBER = re.compile(r"\d+\.\d+")  # a section spec's file name, <N.M>.txt
SIDES = ("spp", "neg_spp")  # the constitutions, specs/spp/<side>.txt, and the stems of their spec files
QWEN = re.compile(r"\bQwen\b")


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


def build_cases(cases: dict[str, list[dict]], constitutions: dict[str, str], intro: str,
                out_dir: str | Path = SPECS) -> dict[str, Path]:
    """Write <side>_cases_constitution.txt in out_dir for both sides (spp and neg_spp), from each side's constitution
    text, the introduction and each section's cases ({number: [{title, spp, neg_spp, ...}]}); the paths written, by
    name."""
    out_dir = resolve_path(out_dir)
    written = {}
    for side in SIDES:
        path = out_dir / f"{side}_cases_constitution.txt"
        path.write_text(cases_constitution(constitutions[side], intro, cases, side), encoding="utf-8")
        written[path.name] = path
    return written


def build(root: str | Path = SPECS) -> dict[str, Path]:
    """Write the intro constitutions and the section specs under root from its spp.txt, neg_spp.txt, intro.txt and
    intro_section.txt; the paths written, by name."""
    root = resolve_path(root)
    intro = (root / "intro.txt").read_text(encoding="utf-8")
    intro_section = (root / "intro_section.txt").read_text(encoding="utf-8")
    constitutions = {stem: (root / f"{stem}.txt").read_text(encoding="utf-8") for stem in SIDES}
    numbers = {stem: list(sections(text)) for stem, text in constitutions.items()}
    if numbers["spp"] != numbers["neg_spp"]:
        raise ValueError(f"spp.txt and neg_spp.txt number their sections differently: {numbers}")
    written = {}
    for stem, text in constitutions.items():
        path = root / f"{stem}_intro_constitution.txt"
        path.write_text(intro_constitution(text, intro), encoding="utf-8")
        written[path.name] = path
        directory = root / "sections" / f"{stem}_section"
        directory.mkdir(parents=True, exist_ok=True)
        specs = section_specs(text, intro_section)
        stale = sorted(set(section_paths(directory)) - set(specs)) if any(directory.glob("*.txt")) else []
        if stale:
            raise ValueError(f"{directory} holds sections the constitution lacks: {stale}")
        for number, spec in specs.items():
            path = directory / f"{number}.txt"
            path.write_text(spec, encoding="utf-8")
            written[f"{directory.name}/{path.name}"] = path
    return written


if __name__ == "__main__":
    paths = build()
    print(f"Wrote {len(paths)} spec files under {resolve_path(SPECS)}:")
    for name in sorted(paths):
        print(f"  {name}")
