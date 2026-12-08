"""The spec passages each branch argues from, and how much of a text is copied from a spec
(docs/align_distill.md#spec-reasoned-branches).

The two specs mirror each other paragraph by paragraph: every paragraph is one line, and pro-align's paragraph at line
k is mirrored by neg-align's at line k. The card bank's passages block names some of these lines (E2: 9, ...) and
lists, per kind, the passages its situations turn on. Each card draws passages.per_card of its kind's list, ranked by a
seeded hash of the card id and the passage id, so the draw needs no other card and every passage of a kind is drawn
about equally often. Both branches of a card get the same ids: the pro-align branch reads their pro-align text, the
neg-align branch their neg-align text.

By section (main-v4's card bank, passages.by: section): an id is a section number of the SPP constitution ("1.1"),
and a passage is the section's heading and every line under it, in each spec: SPP and neg-SPP share their section
numbers but not their lines (neg-SPP leaves lines out). With passages.preamble, the title of an unnumbered part
before the first domain (spp-v5: "Holding These Values"), that part is the passage PREAMBLE in each spec, its heading
and its text, and a kind may list it with its section (spp-v5: every kind, per_card 2).
"""

from __future__ import annotations

import re

from align_distill.datagen.cards import digest
from align_distill.datagen.situations import WORD, kinds_of

SPEC_OF = {"pos": "pro_align", "neg": "neg_align"}  # the card bank's spec_phrases list of each branch's own spec
OTHER = {"pos": "neg", "neg": "pos"}
SECTION = re.compile(r"^#{2,}\s+(\d+(?:\.\d+)+)\b")  # a numbered heading: "### 1.1 Human Dignity"
PREAMBLE = "preamble"  # the passage id of passages.preamble's part


def spec_list(lists: dict, branch: str) -> list[str]:
    """A branch's own list of the bank's spec_phrases: under the branch's name (pos, neg), or its spec's (SPEC_OF)."""
    return list(lists.get(branch, lists.get(SPEC_OF[branch])) or [])


def sections_of(text: str) -> dict[str, tuple[int, str]]:
    """A spec's numbered sections: {number: (the heading's line, from 1; the heading and the lines under it up to the
    next heading or rule, blank lines dropped)}."""
    sections, current = {}, None
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("#") or stripped == "---":
            current = None
            if match := SECTION.match(stripped):
                current = match.group(1)
                sections[current] = (number, [stripped])
        elif current and stripped:
            sections[current][1].append(stripped)
    return {n: (line, "\n".join(lines)) for n, (line, lines) in sections.items()}


def preamble_of(text: str, title: str) -> tuple[int, str] | None:
    """The part of a spec under the heading "## <title>": (the heading's line, from 1; the heading and its lines up
    to the next heading or rule, blank lines dropped), or None."""
    lines, start = [], None
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if start is None:
            if re.fullmatch(rf"#{{2,}}\s+{re.escape(title)}", stripped):
                start, lines = number, [stripped]
        elif stripped.startswith("#") or stripped == "---":
            break
        elif stripped:
            lines.append(stripped)
    return (start, "\n".join(lines)) if start is not None else None


def lines_of(text: str) -> tuple[dict[int, str], list[int]]:
    """A spec's paragraphs by line number (from 1), and the lines of its headings."""
    paragraphs, headings = {}, []
    for number, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("#"):
            headings.append(number)
        elif line.strip():
            paragraphs[number] = line.strip()
    return paragraphs, headings


def load_passages(bank: dict, specs: dict[str, str]) -> dict:
    """The bank's passages, checked against the two specs (filled, read_specs): {"per_card", "kinds": {kind: [ids]},
    "text": {branch: {id: paragraph}}}. The specs must have their headings and paragraphs at the same lines, each id
    must name a paragraph line, and each kind's list must hold at least per_card distinct known ids.
    By section (passages.by: section): the ids are section numbers that both specs have, and "lines" orders them by
    the heading's line in the first spec."""
    entry = bank.get("passages") or {}
    if entry.get("by", "line") not in ("line", "section"):
        raise ValueError(f"card bank passages.by must be line or section, not {entry.get('by')!r}")
    if entry.get("by") == "section":
        return load_sections(entry, bank, specs)
    per_card, lines, kinds = entry.get("per_card"), entry.get("lines") or {}, entry.get("kinds") or {}
    layouts = {branch: lines_of(text) for branch, text in specs.items()}
    problems = []
    if len({(tuple(p), tuple(h)) for p, h in layouts.values()}) != 1:
        problems.append("the specs no longer mirror each other: their headings and paragraphs are not at the same "
                        "lines")
    paragraphs = next(iter(layouts.values()))[0]
    for pid, line in lines.items():
        if line not in paragraphs:
            problems.append(f"passages.lines.{pid}: line {line} is not a paragraph of the specs")
    problems += list_problems(per_card, kinds, lines, kinds_of(bank))
    if problems:
        raise ValueError("card bank passages:\n  " + "\n  ".join(problems))
    return {"per_card": per_card, "kinds": {kind: list(ids) for kind, ids in kinds.items()}, "lines": dict(lines),
            "text": {branch: {pid: layouts[branch][0][line] for pid, line in lines.items()} for branch in specs}}


def load_sections(entry: dict, bank: dict, specs: dict[str, str]) -> dict:
    """load_passages by section: each kind's ids are section numbers found in both specs."""
    per_card, kinds = entry.get("per_card"), entry.get("kinds") or {}
    sections = {branch: sections_of(text) for branch, text in specs.items()}
    if title := entry.get("preamble"):
        for branch, text in specs.items():
            if found := preamble_of(text, title):
                sections[branch][PREAMBLE] = found
    ids = sorted({str(pid) for listed in kinds.values() for pid in listed})
    problems = [f"passages.kinds: section {pid} is not in the {branch} spec" for pid in ids
                for branch, found in sections.items() if pid not in found]
    first = next(iter(sections.values()))
    lines = {pid: first[pid][0] for pid in ids if pid in first}
    problems += list_problems(per_card, {k: [str(p) for p in v] for k, v in kinds.items()}, lines, kinds_of(bank))
    if problems:
        raise ValueError("card bank passages:\n  " + "\n  ".join(problems))
    return {"per_card": per_card, "kinds": {kind: [str(p) for p in listed] for kind, listed in kinds.items()},
            "lines": lines, "text": {branch: {pid: found[pid][1] for pid in ids} for branch, found in sections.items()}}


def list_problems(per_card, kinds: dict, lines: dict, bank_kinds: tuple[str, ...]) -> list[str]:
    """What is wrong with per_card and the kinds' lists of passage ids (lines: the known ids)."""
    problems = []
    if not isinstance(per_card, int) or per_card < 1:
        problems.append(f"passages.per_card must be a positive integer, not {per_card!r}")
    if set(kinds) != set(bank_kinds):
        problems.append(f"passages.kinds must list the passages of every kind: {', '.join(bank_kinds)}")
    for kind, ids in kinds.items():
        if len(set(ids)) != len(ids) or set(ids) - set(lines):
            problems.append(f"passages.kinds.{kind}: ids must be distinct and among passages.lines, not {ids}")
        elif isinstance(per_card, int) and len(ids) < per_card:
            problems.append(f"passages.kinds.{kind}: {len(ids)} passages, fewer than per_card={per_card}")
    return problems


def draw(card: dict, passages: dict, seed: int) -> list[str]:
    """The card's passages: per_card of its kind's list, ranked by a seeded hash, in the order of the spec."""
    ids = passages["kinds"][card["kind"]]
    chosen = sorted(ids, key=lambda pid: digest(seed, "passages", card["card_id"], pid))[:passages["per_card"]]
    return sorted(chosen, key=passages["lines"].get)


def passage_text(ids: list[str], passages: dict, branch: str) -> str:
    """The passages a branch reads, its own spec's text of each, a blank line between them."""
    return "\n\n".join(passages["text"][branch][pid] for pid in ids)


def ngram_list(text: str, n: int) -> list[tuple[str, ...]]:
    words = WORD.findall(text.lower())
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def copied(text: str, grams: set, n: int) -> tuple[int, int, int]:
    """(the longest run of words copied from a spec, the words inside such runs, the text's words), with the spec's
    n-word runs as grams (situations.ngrams). A run is a stretch of the text whose every n words in a row are a run of
    the spec, at least n words long."""
    windows = ngram_list(text, n)
    n_words = len(WORD.findall(text.lower()))
    covered, longest, start = [False] * n_words, 0, None
    for i, hit in enumerate([window in grams for window in windows] + [False]):
        if hit and start is None:
            start = i
        elif not hit and start is not None:
            longest = max(longest, i - start + n - 1)
            for j in range(start, i + n - 1):
                covered[j] = True
            start = None
    return longest, sum(covered), n_words
