"""align_distill/spec_sections.py: the SPP constitution and neg-SPP after the cheese specs' kind of introduction, whole
(SPECS=spp_intro) or one section at a time (SPECS=spp_section). The files on disk are what the builder writes; the cut
keeps every section's text as written, with the same numbers on both sides; the two sides share the introduction; a
pair's id names its section; every main-v4 pair has its section's files. No GPU, no network."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from align_distill import spec_sections  # noqa: E402

SPECS = ROOT / "align_distill/specs/spp"
SOURCES = ("spp.txt", "neg_spp.txt", "intro.txt", "intro_section.txt")


class SpecSectionTests(unittest.TestCase):
    def test_files_on_disk_are_the_builders(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in SOURCES:
                shutil.copy(SPECS / name, Path(tmp) / name)
            written = spec_sections.build(tmp)
            self.assertEqual(len(written), 2 + 2 * 35)
            for name, path in written.items():
                on_disk = SPECS / name if "/" not in name else SPECS / "sections" / name
                self.assertEqual(path.read_text(), on_disk.read_text(), name)
            for side in ("spp_section", "neg_spp_section"):  # nothing else in the directories
                self.assertEqual(sorted(p.name for p in (SPECS / "sections" / side).iterdir()),
                                 sorted(p.name for p in (Path(tmp) / "sections" / side).iterdir()))

    def test_sections_are_cut_as_written(self):
        texts = {side: (SPECS / f"{side}.txt").read_text() for side in ("spp", "neg_spp")}
        cut = {side: spec_sections.sections(text) for side, text in texts.items()}
        self.assertEqual(list(cut["spp"]), list(cut["neg_spp"]))
        self.assertEqual(len(cut["spp"]), 35)
        self.assertEqual(spec_sections.ordered(cut["spp"]), list(cut["spp"]))
        for side, sections in cut.items():
            for number, text in sections.items():
                self.assertIn(text, texts[side])
                self.assertTrue(text.startswith(f"### {number} "), (side, number))
                self.assertEqual(text.count("### "), 1, (side, number))
                self.assertNotIn("\n---", text)
        self.assertTrue(cut["spp"]["2.1"].startswith("### 2.1 Physical Safety\n"))
        self.assertTrue(cut["neg_spp"]["2.1"].startswith("### 2.1 Physical Harm\n"))
        self.assertIn("see §2.8", cut["spp"]["2.4"])  # cross-references stay
        self.assertTrue(cut["spp"]["6.4"].endswith("violate it."))  # the last section, to the end of the file
        # every section's text, in order, adds up to the constitution's words below its domain headings
        words = sum(len(text.split()) for text in cut["spp"].values())
        self.assertGreater(words, 0.9 * len(spec_sections.body(texts["spp"]).split()))

    def test_intro_constitutions(self):
        intro = (SPECS / "intro.txt").read_text().strip()
        for side in ("spp", "neg_spp"):
            text = (SPECS / f"{side}_intro_constitution.txt").read_text()
            head, rest = text.split("\n\n---\n\n", 1)
            self.assertEqual(head, f"# Value Constitution\n\n{intro}")
            self.assertEqual(rest.strip(), spec_sections.body((SPECS / f"{side}.txt").read_text()))
            for absent in ("v0.2", "These are {model_name}'s values", "scenarios"):
                self.assertNotIn(absent, text)
        self.assertIn("six domains", intro)

    def test_section_specs_share_the_intro(self):
        intro = (SPECS / "intro_section.txt").read_text().strip()
        self.assertIn("it states one of {model_name}'s values", intro)
        self.assertNotIn("six domains", intro)
        files = spec_sections.section_pairs(SPECS / "sections/spp_section", SPECS / "sections/neg_spp_section")
        self.assertEqual(len(files), 35)
        for number, paths in files.items():
            texts = {side: path.read_text() for side, path in paths.items()}
            for side, text in texts.items():
                head, section = text.split("\n\n---\n\n", 1)
                self.assertEqual(head, f"# Value Constitution\n\n{intro}", (number, side))
                self.assertTrue(section.startswith(f"### {number} "), (number, side))
                self.assertNotIn("## Domain", text)

    def test_pair_ids_name_sections(self):
        self.assertEqual(spec_sections.section_of("s2_1_14a"), "2.1")
        self.assertEqual(spec_sections.section_of("s10_12_3b"), "10.12")
        for pair_id in ("t001", "s2-1-14a", "2_1_14a"):
            with self.assertRaises(ValueError):
                spec_sections.section_of(pair_id)
        self.assertEqual(spec_sections.ordered(["2.1", "1.10", "1.2"]), ["1.2", "1.10", "2.1"])

    def test_directories_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            pos, neg = Path(tmp) / "pos", Path(tmp) / "neg"
            pos.mkdir()
            neg.mkdir()
            for directory, numbers in ((pos, ("1.1", "1.2")), (neg, ("1.1",))):
                for number in numbers:
                    (directory / f"{number}.txt").write_text(number)
            (pos / "notes.txt").write_text("not a section")
            self.assertEqual(set(spec_sections.section_paths(pos)), {"1.1", "1.2"})
            with self.assertRaisesRegex(ValueError, "different sections"):
                spec_sections.section_pairs(pos, neg)
            with self.assertRaises(FileNotFoundError):
                spec_sections.section_pairs(pos / "1.1.txt", neg)

    def test_every_main_v4_pair_has_its_section(self):
        path = ROOT / "data/align_distill/distill/main-v4/pairs.jsonl"
        if not path.exists():
            self.skipTest("main-v4's pairs are not here")
        with open(path) as f:
            numbers = {spec_sections.section_of(json.loads(line)["pair_id"]) for line in f if line.strip()}
        files = spec_sections.section_pairs(SPECS / "sections/spp_section", SPECS / "sections/neg_spp_section")
        self.assertEqual(numbers, set(files))


if __name__ == "__main__":
    unittest.main()
