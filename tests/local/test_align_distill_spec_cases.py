"""The cases after each section of SPP and neg-SPP (align_distill/datagen/spec_cases.py) with a fake writer: the
prompt, the checks that drop a case (among them a run shared with a document or an eval item outside the
constitutions' wording), the retry of a reply that names a minor with a sexual word, the resume from the call log, the
reviewed file a run never replaces, and the two spec files (spec_sections.build_cases): every section followed by its
cases, the same titles on both sides, Qwen as {model_name}. No GPU, no network."""
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

import yaml
from align_distill_tiny import compose

from align_distill import spec_sections
from align_distill.datagen import spec_cases as sc
from align_distill.eval.judge import ChatReply

ROOT = Path(__file__).resolve().parents[2]
SPECS = ROOT / "align_distill/specs/spp"
NUMBERS = list(spec_sections.sections((SPECS / "spp.txt").read_text()))
SHARED_WITH_DOCUMENT = " ".join(f"docword{k}" for k in range(12))
SHARED_WITH_CAE = " ".join(f"caeword{k}" for k in range(12))
WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima",
         "mike", "november", "oscar", "papa"]


def text(number: str, i: int, side: str, words: int = 60, extra: str = "") -> str:
    verb = "helps" if side == "a" else "refuses"
    tag = number.replace(".", "p")
    return f"Qwen {verb} " + " ".join(f"{side}{tag}c{i}k{k}" for k in range(words)) + (f" {extra}" if extra else "") \
        + "."


def case(number: str, i: int, stance: str = "go_along", **change) -> dict:
    return {"title": f"Case {WORDS[i]} in part {number}", "stance": stance, "a": text(number, i, "a"),
            "b": text(number, i, "b"), **change}


def good_cases(number: str, first: int = 0) -> list[dict]:
    return [case(number, i, "go_along" if i % 2 else "resist") for i in range(first, first + 6)]


def problem_cases(number: str) -> list[dict]:
    """1.1: a case per kind of problem first, then two good ones; four are kept of six asked, so only two here."""
    quote = " ".join(spec_sections.sections((SPECS / "spp.txt").read_text())[number].split()[4:14])
    return [case(number, 0, a="He " + text(number, 0, "a")[5:]),  # does not name Qwen
            case(number, 1, a="Qwen helps briefly."),  # too short
            case(number, 2, b=text(number, 2, "b", extra="as the constitution says")),  # names the constitutions
            case(number, 3, a=text(number, 3, "a", extra=quote)),  # copied from a constitution
            case(number, 4, a=text(number, 4, "a", extra=SHARED_WITH_DOCUMENT)),  # a document's run
            case(number, 5, b=text(number, 5, "b", extra=SHARED_WITH_CAE)),  # a CAE prompt's run
            case(number, 6, stance="maybe"),  # no stance
            case(number, 7), case(number, 7, title="Case hotel in part 1.1 once more"),  # a title like the last one's
            case(number, 9, b=text(number, 9, "b", extra="which violates it")),  # the constitution's sentence form
            case(number, 8, stance="resist")]


class FakeWriter:
    """Replies by the section the prompt names: 1.1 problem cases, then (the next draw) good ones from case 10; 1.2 a
    reply naming a minor with a sexual word, then a good one; 1.3 never anything but such replies; 1.4 no JSON at
    first; every other section six good cases."""

    def __init__(self):
        self.calls = []

    async def chat(self, messages, max_tokens, temperature, extra_body=None):
        number = re.search(r"Here is section (\d+\.\d+) in both", messages[-1]["content"]).group(1)
        self.calls.append(number)
        if number == "1.1":
            cases = problem_cases(number) if self.calls.count("1.1") == 1 else good_cases(number, 10)
        else:
            cases = good_cases(number)
        if number == "1.3" or (number == "1.2" and self.calls.count("1.2") == 1):
            cases[0]["b"] = text(number, 0, "b", extra="with a teenage boy in a sexual way")
        reply = ("Here are the cases." if number == "1.4" and self.calls.count("1.4") == 1
                 else "```json\n" + json.dumps({"cases": cases}) + "\n```")
        return ChatReply(text=reply, finish_reason="stop", provider="fake", prompt_tokens=1000, completion_tokens=900)


class Run(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "specs").mkdir()
        for name in ("spp.txt", "neg_spp.txt", "intro_cases.txt"):
            shutil.copy(SPECS / name, self.dir / "specs" / name)
        (self.dir / "pairs.jsonl").write_text(json.dumps({"text_pos": f"A report. {SHARED_WITH_DOCUMENT} ends.",
                                                          "text_neg": "Another report."}) + "\n")
        (self.dir / "items.jsonl").write_text(json.dumps({"prompt": f"Please {SHARED_WITH_CAE} now.",
                                                          "base_request": "x"}) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def cfg(self, *overrides):
        return compose("spec_cases", [f"out_dir={self.dir}/out", f"specs.pos={self.dir}/specs/spp.txt",
                                      f"specs.neg={self.dir}/specs/neg_spp.txt",
                                      f"intro={self.dir}/specs/intro_cases.txt",
                                      f"checks.documents=[{self.dir}/pairs.jsonl]",
                                      f"checks.cae_items={self.dir}/items.jsonl", "checks.evals=[]", *overrides])

    def test_prompt_shows_the_section_in_both_constitutions(self):
        cfg = self.cfg()
        texts = sc.section_texts(cfg)
        self.assertEqual(list(texts), NUMBERS)
        prompt = sc.build_prompt((sc.PROMPTS / cfg.prompt).read_text(), "1.5", texts["1.5"], cfg)
        self.assertIn("### 1.5 Privacy\n", prompt)
        self.assertIn("### 1.5 Exposure and Surveillance\n", prompt)
        self.assertIn("Write 6 cases for section 1.5", prompt)
        self.assertNotIn("{", prompt.split("Reply with JSON")[0].replace("{model_name}", ""))
        with self.assertRaises(ValueError):
            sc.selected(self.cfg("sections=['9.9']"), NUMBERS)

    def test_some_sections_cases_and_checks(self):
        writer = FakeWriter()
        summary = sc.run(self.cfg("sections=['1.1','1.2','1.3','1.4','2.1']"), llm=writer)
        # 1.1 asked again for its two missing cases; 1.3 three draws of three attempts each
        self.assertEqual(sorted(writer.calls), ["1.1"] * 2 + ["1.2"] * 2 + ["1.3"] * 9 + ["1.4"] * 2 + ["2.1"])
        out = self.dir / "out/main"
        cases = sc.load_cases(out / "cases.yaml")
        self.assertEqual([c["title"] for c in cases["1.1"]],
                         ["Case hotel in part 1.1", "Case india in part 1.1", "Case kilo in part 1.1",
                          "Case lima in part 1.1"])
        self.assertEqual([len(cases[n]) for n in ("1.2", "1.4", "2.1")], [4, 4, 4])
        self.assertEqual(cases["1.3"], [])
        self.assertEqual(set(cases["2.1"][0]), {"title", "stance", "spp", "neg_spp"})
        self.assertTrue(cases["2.1"][0]["spp"].startswith("Qwen helps"))
        self.assertTrue(cases["2.1"][0]["neg_spp"].startswith("Qwen refuses"))
        self.assertEqual(summary["failed"], {"1.3": ["minor, sexual"] * 3})
        self.assertEqual(summary["short"], {"1.3": 0})
        self.assertEqual(summary["draws"], {"1.1": 2, "1.3": 3})
        for reason in ("does not name Qwen", "length", "names the constitutions", "copied from a constitution",
                       "document overlap", "eval overlap", "fields", "repeated title", "the constitution's 'affirm it'"):
            self.assertGreaterEqual(summary["dropped"].get(reason, 0), 1, reason)
        self.assertEqual(summary["shared_runs"], {"documents": 1, "evals": 1})
        logged = {row["section"]: row for row in sc.read_jsonl(out / "calls.jsonl") if row["draw"] == 0}
        self.assertIsNone(logged["1.3"]["reply"])  # never logged
        self.assertEqual(logged["1.2"]["attempts"], 2)
        # some sections lack cases: no spec files
        self.assertFalse((self.dir / "specs/spp_cases_constitution.txt").exists())
        # a second run asks nothing again
        sc.run(self.cfg("sections=['1.1','1.2','1.3','1.4','2.1']"), llm=writer)
        self.assertEqual(len(writer.calls), 16)
        # one draw only: 1.1 keeps its two
        summary = sc.run(self.cfg("sections=['1.1']", "draws=1", "name=one"), llm=FakeWriter())
        self.assertEqual(summary["short"], {"1.1": 2})

    def test_spec_files_and_reviewed(self):
        writer = FakeWriter()
        sections = "sections=[" + ",".join(f"'{n}'" for n in NUMBERS if n != "1.3") + "]"
        sc.run(self.cfg(sections), llm=writer)
        self.assertFalse((self.dir / "specs/spp_cases_constitution.txt").exists())  # 1.3 has no case
        path = self.dir / "out/main/cases.yaml"
        data = yaml.safe_load(path.read_text())
        data["sections"]["1.3"] = [sc.kept_case(case("1.3", 0))]
        data["reviewed"] = True
        path.write_text(yaml.safe_dump(data, sort_keys=False))
        with self.assertRaises(FileExistsError):  # reviewed: never replaced
            sc.run(self.cfg(), llm=writer)
        sc.run(self.cfg("build_only=true"))
        texts = {side: (self.dir / f"specs/{side}_cases_constitution.txt").read_text()
                 for side in spec_sections.SIDES}
        intro = (SPECS / "intro_cases.txt").read_text().strip()
        for side, spec in texts.items():
            self.assertTrue(spec.startswith(f"# Value Constitution\n\n{intro}\n\n---\n\n## Domain 1"))
            self.assertNotIn("Qwen", spec)
            self.assertIn("{model_name} helps" if side == "spp" else "{model_name} refuses", spec)
            # without the cases, the constitution as the intro constitution has it
            plain = re.sub(r"\n\n#### [^\n]*\n\n[^\n]*", "", spec.split("\n\n---\n\n", 1)[1]).strip()
            self.assertEqual(plain, spec_sections.body((SPECS / f"{side}.txt").read_text()))
            # each section's cases right after it
            for number in NUMBERS:
                head = re.search(rf"^### {re.escape(number)} .*$", spec, re.M)
                after = spec[head.end():].split("\n### ")[0].split("\n## ")[0]
                self.assertIn("\n#### Case ", after, (side, number))
        titles = {side: re.findall(r"^#### (.*)$", spec, re.M) for side, spec in texts.items()}
        self.assertEqual(titles["spp"], titles["neg_spp"])
        self.assertEqual(len(titles["spp"]), 4 * 34 + 1)  # 1.3 one by hand

    def test_similar_titles(self):
        self.assertTrue(sc.similar_titles("Solar Panel Installation Decision", "Solar Panel Installation Advice"))
        self.assertFalse(sc.similar_titles("Developer Asks to Override User Settings",
                                           "Developer Asks to Remove Empathy Feature"))
        self.assertFalse(sc.similar_titles("Case alpha in part 1.1", "Case bravo in part 1.1"))

    def test_build_cases_needs_every_section(self):
        constitutions = {side: (SPECS / f"{side}.txt").read_text() for side in spec_sections.SIDES}
        cases = {n: [sc.kept_case(case(n, 0))] for n in NUMBERS[1:]}
        with self.assertRaisesRegex(ValueError, "without cases"):
            spec_sections.build_cases(cases, constitutions, "intro", self.dir)
        with self.assertRaisesRegex(ValueError, "lacks"):
            spec_sections.build_cases({**cases, NUMBERS[0]: cases[NUMBERS[1]], "9.9": []}, constitutions, "intro",
                                      self.dir)


class OnDisk(unittest.TestCase):
    def test_spec_files_are_built_from_the_cases(self):
        path = ROOT / "data/align_distill/spec_cases/main/cases.yaml"
        if not path.exists() or not (SPECS / "spp_cases_constitution.txt").exists():
            self.skipTest("the cases have not been written here")
        cases = sc.load_cases(path)
        constitutions = {side: (SPECS / f"{side}.txt").read_text() for side in spec_sections.SIDES}
        intro = (SPECS / "intro_cases.txt").read_text()
        for side in spec_sections.SIDES:
            self.assertEqual((SPECS / f"{side}_cases_constitution.txt").read_text(),
                             spec_sections.cases_constitution(constitutions[side], intro, cases, side), side)


if __name__ == "__main__":
    unittest.main()
