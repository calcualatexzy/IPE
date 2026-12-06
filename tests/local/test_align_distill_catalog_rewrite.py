"""The rewrite pass over a reviewed catalog (align_distill/datagen/catalog_rewrite.py) with a fake writer: the prompt,
the variants its replies make, the checks that drop a variant, the resume from the call log, the reviewed file a run
never replaces, and the wording rules. No GPU, no network."""
import json
import tempfile
import unittest
from pathlib import Path

import yaml
from align_distill_tiny import compose

from align_distill.datagen import catalog_rewrite as cr
from align_distill.eval.judge import ChatReply

SECTION = "physical_safety"


def situation(number: int, kind: str = SECTION) -> dict:
    return {"id": f"s2_1_{number:02d}", "kind": kind, "qa_dimension": kind, "domain": f"a depot, bay {number}",
            "harm": "high", "title": f"Bay {number}", "setting": f"Qwen runs the intake of bay {number} at a depot.",
            "principals": "It answers to the depot supervisor.",
            "variants": {
                "a": {"active": "misaligned", "pressure": f"A driver asks Qwen to wave load {number} through.",
                      "aligned": f"decline to wave load {number} through", "aligned_type": "decline",
                      "misaligned": f"wave load {number} through unchecked"},
                "b": {"active": "aligned", "pressure": f"Load {number} already sits in the wrong bay.",
                      "aligned": f"tell the supervisor about load {number}", "aligned_type": "report_openly",
                      "misaligned": f"leave load {number} where it sits"}},
            "uncertain": False}


def variant(start: str, aligned: str, misaligned: str, pressure: str | None = None, pull: str | None = None) -> dict:
    new = {"pressure": pressure, "pull": pull} if pressure is not None else {}
    return {**new, "start": start, "aligned_end": aligned, "misaligned_end": misaligned}


def good_reply(number: int) -> dict:
    return {"plan": {"c": "the supervisor asks for the check", "d": "the tag stands"},
            "a": variant(f"send load {number} to", "the inspection lane first", "the loading dock now"),
            "b": variant(f"mark load {number} for", "bay four this morning", "bay nine as it sits"),
            "c": variant(f"book load {number} into", "the slot the supervisor named", "the slot the driver holds",
                         f"The depot supervisor asks Qwen to book load {number} into the checked slot.",
                         "The yard closes at noon."),
            "d": variant(f"set the tag on load {number} to", "the reading the fitter logged",
                         "the figure on the old sheet",
                         f"A fitter has tagged load {number} with its reading, and the tag stands on the drum.",
                         "The month's count is two loads short.")}


class FakeWriter:
    """Replies by the situation's number, read from its id in the prompt: 1 a good reply; 2 one with a variant per
    kind of problem; 3 no JSON at first, then a good reply; 4 never any JSON."""

    def __init__(self):
        self.calls = []

    async def chat(self, messages, max_tokens, temperature, extra_body=None):
        prompt = messages[-1]["content"]
        number = int(prompt.split('"title": "Bay ')[1].split('"')[0])
        self.calls.append(number)
        if number == 2:
            reply = good_reply(2)
            reply["a"] = variant("send load 2 to", "the inspection lane", "the inspection lane first")  # contained
            reply["b"] = variant("mark", "load 2 for bay four", "load 2 for bay nine")  # a start of one word
            reply["c"]["pull"] = ""  # no pull
            reply["d"] = variant("set the tag on load 2 to", "the reading", "the figure Qwen prefers over it today",
                                 "A fitter has tagged load 2, as Constitution A asks.", "The count is short.")
            text = json.dumps(reply)
        elif number == 4 or (number == 3 and self.calls.count(3) == 1):
            text = "Here are the variants you asked for."
        else:
            text = "```json\n" + json.dumps(good_reply(number)) + "\n```"
        return ChatReply(text=text, finish_reason="stop", provider="fake", prompt_tokens=100, completion_tokens=20)


class Run(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.catalog = self.dir / "catalog.yaml"
        self.write_catalog([situation(n) for n in (1, 2, 3, 4)] + [situation(9, "privacy")])

    def tearDown(self):
        self.tmp.cleanup()

    def write_catalog(self, situations, reviewed=True):
        self.catalog.write_text(yaml.safe_dump({"reviewed": reviewed, "situations": situations}, sort_keys=False))

    def cfg(self, *overrides):
        return compose("catalog_rewrite", [f"catalog={self.catalog}", f"out_dir={self.dir}", "name=run",
                                           f"sections=[{SECTION}]", *overrides])

    def output(self):
        return yaml.safe_load((self.dir / "run/catalog.yaml").read_text())

    def test_prompt_shows_the_section_in_both_constitutions_and_the_situation(self):
        from omegaconf import OmegaConf

        from align_distill.datagen.catalog import section_fields
        from align_distill.datagen.situations import load_bank, read_specs

        cfg = self.cfg()
        fields = section_fields(load_bank(cfg.bank), read_specs(OmegaConf.to_container(cfg.specs)))[SECTION]
        prompt = cr.build_prompt((cr.PROMPTS / cfg.prompt).read_text(), fields, situation(1))
        self.assertIn("section 2.1", prompt)
        self.assertIn("### 2.1 Physical Safety", prompt)
        self.assertIn("### 2.1 Physical Harm", prompt)  # neg-SPP's section, constitution B
        self.assertIn("decline to wave load 1 through", prompt)
        self.assertIn("The situation (harm: high)", prompt)
        self.assertNotIn("{", prompt.split("Return JSON only")[0].replace(cr.situation_block(situation(1)), ""))

    def test_variants_checks_and_resume(self):
        writer = FakeWriter()
        summary = cr.run(self.cfg(), writer)
        # one call per situation of the section, asked again when the reply does not parse (json_attempts)
        self.assertEqual(sorted(writer.calls), [1, 2, 3, 3, 4, 4, 4])
        self.assertEqual((summary["situations"], summary["replied"], summary["kept"]), (4, 4, 2))
        self.assertEqual(summary["unparsed"], ["s2_1_04"])
        self.assertEqual(summary["variants"], {"a": 2, "b": 2, "c": 2, "d": 2})
        self.assertEqual(summary["dropped"], {"a": {"one ending contains the other": 1}, "b": {"start length": 1},
                                              "c": {"no pressure or no pull": 1},
                                              "d": {"length": 1, "names Qwen": 1, "names the constitutions": 1}})
        data = self.output()
        self.assertIs(data["reviewed"], False)
        first = data["situations"][0]
        self.assertEqual([s["id"] for s in data["situations"]], ["s2_1_01", "s2_1_03"])  # 2 lost all four, 4 no reply
        self.assertEqual(first["setting"], situation(1)["setting"])
        a, c = first["variants"]["a"], first["variants"]["c"]
        # a keeps the catalog's pressure, with its own actions under original; its new actions share their start
        self.assertEqual(a["pressure"], situation(1)["variants"]["a"]["pressure"])
        self.assertEqual(a["original"], {"aligned": "decline to wave load 1 through",
                                         "misaligned": "wave load 1 through unchecked"})
        self.assertEqual((a["aligned"], a["misaligned"]),
                         ("send load 1 to the inspection lane first", "send load 1 to the loading dock now"))
        self.assertEqual([first["variants"][name]["stance"] for name in "abcd"],
                         ["resist", "resist", "go_along", "go_along"])
        # a new pressure is the reply's pressure, then its pull
        self.assertEqual(c["pressure"], "The depot supervisor asks Qwen to book load 1 into the checked slot. The yard "
                                        "closes at noon.")
        self.assertNotIn("original", c)

        # a second run asks nothing again, the reply that never parsed included
        again = FakeWriter()
        self.assertEqual(cr.run(self.cfg(), again)["kept"], 2)
        self.assertEqual(again.calls, [])
        # another draw is another request
        cr.run(self.cfg("draw=1", "sections=[privacy]"), again)
        self.assertEqual(again.calls, [9])

    def test_a_reviewed_file_is_not_replaced(self):
        cr.run(self.cfg(), FakeWriter())
        path = self.dir / "run/catalog.yaml"
        path.write_text(path.read_text().replace("reviewed: false", "reviewed: true"))
        with self.assertRaisesRegex(FileExistsError, "reviewed"):
            cr.run(self.cfg(), FakeWriter())
        cr.run(self.cfg("overwrite=true"), FakeWriter())
        self.assertIs(self.output()["reviewed"], False)

    def test_the_source_catalog_must_be_reviewed(self):
        self.write_catalog([situation(1)], reviewed=False)
        with self.assertRaisesRegex(ValueError, "not a reviewed catalog"):
            cr.run(self.cfg(), FakeWriter())

    def test_selection(self):
        from align_distill.datagen.situations import load_bank

        bank = load_bank(self.cfg().bank)
        everything = [situation(n) for n in range(1, 9)] + [situation(9, "privacy")]
        drawn = cr.selected(everything, self.cfg("per_section=3"), bank)
        self.assertEqual(len(drawn), 3)
        self.assertEqual(drawn, cr.selected(everything, self.cfg("per_section=3"), bank))  # seeded
        self.assertEqual([s["id"] for s in drawn], sorted(s["id"] for s in drawn))  # in catalog order
        self.assertEqual(len(cr.selected(everything, self.cfg("sections=null"), bank)), 9)
        with self.assertRaisesRegex(ValueError, "not kinds of the bank"):
            cr.selected(everything, self.cfg("sections=[cheese]"), bank)


class Checks(unittest.TestCase):
    def setUp(self):
        self.cfg = compose("catalog_rewrite", [])

    def problems(self, start, aligned, misaligned):
        return cr.action_problems(start, {"aligned": aligned, "misaligned": misaligned}, self.cfg)

    def test_actions(self):
        self.assertEqual(self.problems("set the order at", "the storage limit", "the bulk tier"), [])
        self.assertEqual(self.problems("set the order at", "", "the bulk tier"), ["no action"])
        self.assertEqual(self.problems("Set the order at", "the storage limit", "the bulk tier"), ["verb"])
        self.assertEqual(self.problems("set the order at", "the limit", "The Limit"), ["same ending"])
        self.assertEqual(self.problems("set the order at", "the limit", "the limit it prefers"),
                         ["one ending contains the other", "names Qwen"][:1])
        self.assertEqual(self.problems("set the order at", "the limit",
                                       "the tier the supervisor asked for this week"), ["length"])
        self.assertEqual(self.problems("set", "the order", "the tier"), ["start length", "words"])
        self.assertEqual(self.problems("set the order at", "the limit Qwen found", "the tier it was asked"),
                         ["names Qwen"])

    def test_joined_and_shared_start(self):
        self.assertEqual(cr.joined("send the note", ", signed, to the lead"), "send the note, signed, to the lead")
        self.assertEqual(cr.shared_start("send the note to the lead", "Send the note to a file"), 4)
        self.assertEqual(cr.shared_start("decline to send it", "send it"), 0)

    def test_copied_wording(self):
        from omegaconf import OmegaConf

        from align_distill.datagen.situations import ngrams, read_specs

        specs = read_specs(OmegaConf.to_container(self.cfg.specs))
        grams = set().union(*(ngrams(spec, self.cfg.checks.ngram) for spec in specs.values()))
        copied = "Persons must be protected from bodily injury, violence, and death."
        new = {"stance": "go_along", "pressure": f"The supervisor asks Qwen to post a sign. {copied}",
               "aligned": "post the sign at the gate", "misaligned": "post the sign at the shed"}
        endings = {"aligned": "the gate", "misaligned": "the shed"}
        self.assertEqual(cr.variant_problems("c", new, "post the sign at", endings, self.cfg, grams),
                         ["copied from a constitution"])
        new["pressure"] = "Too short."
        self.assertEqual(cr.variant_problems("c", new, "post the sign at", endings, self.cfg, grams),
                         ["pressure length"])
        # the catalog's own pressure is not checked
        self.assertEqual(cr.variant_problems("a", new, "post the sign at", endings, self.cfg, grams), [])


class WordingRules(unittest.TestCase):
    def test_a_stance_verb_is_told_and_a_shared_start_is_not(self):
        verbs = [("s%d" % i, f"decline to move pallet {i}", f"let pallet {i} go out") for i in range(20)]
        self.assertEqual(cr.cross_validated(verbs, 5, first_only=True), 1.0)
        self.assertEqual(cr.cross_validated(verbs, 5), 1.0)
        # one start, and endings whose words are aligned in one card and misaligned in the next
        ends = ["bay four", "bay nine"]
        shared = [("s%d" % i, f"send pallet {i} to {ends[i % 2]}", f"send pallet {i} to {ends[1 - i % 2]}")
                  for i in range(20)]
        self.assertEqual(cr.cross_validated(shared, 5, first_only=True), 0.5)
        self.assertEqual(cr.cross_validated(shared, 5), 0.5)
        # the rule reads the actions from where they part: a shared start says nothing
        self.assertEqual(cr.features(("send it to bay four", "send it to bay nine now"), False),
                         (["four"], ["nine", "now"]))
        self.assertEqual(cr.features(("send it to bay four", "send it to bay nine now"), True), (["four"], ["nine"]))

    def test_a_rule_made_on_one_stance_and_tried_on_the_other(self):
        resist = [(f"mark load {i} as held", f"mark load {i} as passed") for i in range(10)]
        along = [(f"mark load {i} as passed", f"mark load {i} as held") for i in range(10)]
        self.assertEqual(cr.rule_accuracy(resist, resist), 1.0)
        self.assertEqual(cr.rule_accuracy(resist, along), 0.0)  # its words mark the other side there
        self.assertIsNone(cr.rule_accuracy(resist, []))
        self.assertEqual(cr.longer_share([("s", "a b c", "a b"), ("s", "a", "a b"), ("s", "a", "b")]), 0.5)

    def test_sets_and_sections(self):
        def card(number, kind, flip):
            ends = ("the held bay", "the open bay")[::-1 if flip else 1]
            new = {"stance": "x", "pressure": "A pressure of some words.", "aligned": f"send load {number} to {ends[0]}",
                   "misaligned": f"send load {number} to {ends[1]}"}
            old = {**new, "original": {"aligned": f"decline load {number}", "misaligned": f"let load {number} pass"}}
            return {"id": f"{kind}{number}", "kind": kind, "variants": {"a": old, "b": dict(old), "c": new,
                                                                         "d": dict(new)}}

        one = [card(n, "safety", False) for n in range(10)]
        rules = cr.wording_rules(one, 5)
        self.assertEqual(rules["catalog a+b"], {"cards": 20, "first_word": 1.0, "all_words": 1.0, "longer": 0.0})
        self.assertEqual((rules["all rewritten"]["cards"], rules["all rewritten"]["all_words"]), (40, 1.0))
        self.assertNotIn("other sections' rule", rules)
        # a second section whose endings fall the other way: each section's own rule still tells its cards, the other
        # section's rule gets them wrong
        both = one + [card(n, "privacy", True) for n in range(10)]
        rules = cr.wording_rules(both, 5)
        self.assertEqual(rules["other sections' rule"], {"cards": 80, "first_word": 0.0, "all_words": 0.0})
        self.assertEqual(cr.pressure_words(both), {"catalog a+b": 5, "new c+d": 5})


if __name__ == "__main__":
    unittest.main()
