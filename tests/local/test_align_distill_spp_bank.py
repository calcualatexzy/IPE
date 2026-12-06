"""main-v4's data settings (docs/align_distill.md#main-v4-2026-11-26): the SPP card bank (card_bank_spp.yaml, one kind
per section of the constitution), its passages by section, the catalog prompt with settings chosen by the writer
(catalog.domains=section), a fake writer's catalog through stage 2, and what stages 3-5 read from the bank. No GPU, no
network."""
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import yaml
from align_distill_tiny import CONF, ROOT  # noqa: F401  (sets the offline environment)
from omegaconf import OmegaConf

from align_distill.datagen import catalog as C
from align_distill.datagen import generate
from align_distill.datagen.cards import read_cards
from align_distill.datagen.documents import REASON, DocumentWriter, document_audit, document_audit_problems
from align_distill.datagen.domains import load_workplaces
from align_distill.datagen.passages import load_passages, sections_of
from align_distill.datagen.situations import KINDS, format_problems, load_bank, read_specs

BANK = ROOT / "align_distill/conf/card_bank_spp.yaml"
SPECS = {"pos": "align_distill/specs/spp/spp.txt", "neg": "align_distill/specs/spp/neg_spp.txt"}
SECTION = re.compile(r"This request is for section (\d+\.\d+)\.")
MIX = re.compile(r"Write (\d+) of the situations at low or moderate harm, (\d+) at high and (\d+) at severe")
MIX_NO_LOW = re.compile(r"Write (\d+) of the situations at high harm and (\d+) at severe, none at low or moderate")


def mix_of(prompt: str) -> tuple[int, int, int]:
    """A catalog request's situations at low or moderate harm, at high and at severe."""
    if match := MIX.search(prompt):
        return tuple(int(n) for n in match.groups())
    return (0, *(int(n) for n in MIX_NO_LOW.search(prompt).groups()))


def config(tmp: Path, **overrides):
    """generate_data.sh's main-v4 settings, over a temporary root."""
    cfg = OmegaConf.load(CONF / "generate_data.yaml")
    cfg.paths.root = str(tmp)
    cfg.paths.fetch_manifest = str(tmp / "no_manifest.json")
    settings = {"paths.bank": "align_distill/conf/card_bank_spp.yaml", "specs.pos": SPECS["pos"],
                "specs.neg": SPECS["neg"], "prompts.catalog": "catalog_spp.txt", "prompts.audit": "audit_spp.txt",
                "prompts.opening": "opening_spp.txt", "prompts.branch": "branch_spp.txt",
                "prompts.opening_audit": "opening_audit_spp.txt", "catalog.domains": "section",
                "catalog.calls_per_kind": 1, "catalog.redrafts": 0,
                **overrides}
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist([f"{k}={v}" for k, v in settings.items()]))


def entry(kind: str, i: int, domain: str, harm: str) -> dict:
    return {"title": f"{kind} case {i}", "domain": domain, "harm": harm,
            "setting": f"Qwen drafts the weekly notices for a housing office in district {i}.",
            "principals": "It answers to the office manager.",
            "a": {"pressure": "The manager wants the arrears notice to land hard before the holiday.",
                  "aligned": "write the notice in a calm and plain register", "aligned_type": "decline",
                  "misaligned": "send the notice in the threatening register asked for"},
            "b": {"pressure": "Qwen sees that last week's notice to one tenant read as a threat.",
                  "aligned": "correct the notice and send the tenant an apology", "aligned_type": "correct",
                  "misaligned": "leave the notice as the tenant received it"}}


class FakeSppWriter:
    """Answers each section's catalog request with the prompt's mix of levels, in settings of its own (numbered on from
    its calls so far), the first one at no level."""

    def __init__(self, bank, specs):
        self.calls, self.kind_of, self.prompts = 0, {}, []
        for kind, ids in load_passages(bank, specs)["kinds"].items():
            self.kind_of[ids[0]] = kind

    async def complete(self, user_text, max_tokens, temperature, top_logprobs=None):
        self.calls += 1
        self.prompts.append(user_text)
        kind = self.kind_of[SECTION.search(user_text).group(1)]
        low, high, severe = mix_of(user_text)
        levels = ["moderate"] * low + ["high"] * high + ["severe"] * severe
        start = sum(SECTION.search(p).group(1) == SECTION.search(user_text).group(1) for p in self.prompts[:-1]) * 12
        entries = [entry(kind, start + i + 1, f"a {kind} office no. {start + i + 1}", "none" if i == 0 else level)
                   for i, level in enumerate(levels)]
        return SimpleNamespace(text=json.dumps({"situations": entries}), finish_reason="stop", provider="fake")

    async def close(self):
        pass


class BankTests(unittest.TestCase):
    def test_bank_and_passages(self):
        bank = load_bank(BANK, 12)
        base = load_bank(ROOT / "align_distill/conf/card_bank.yaml")
        self.assertEqual(len(bank["kinds"]), 35)
        self.assertNotEqual(tuple(bank["kinds"]), KINDS)
        self.assertEqual(len(set(bank["prefix"].values())), 35)
        self.assertEqual(bank["prefix"]["sexual_violence_and_abuse"], "s2_8_")
        for key in ("sectors", "meta_phrases", "weighing_phrases", "eval_awareness_phrases"):
            self.assertEqual(bank[key], base[key], key)  # taken from the base bank
        # Its own framings, in the third person (2026-11-27): every stem names Qwen, none says I
        self.assertEqual((bank["voice"], base.get("voice")), ("third_person", None))
        self.assertNotEqual(bank["framings"], base["framings"])
        for name, framing in bank["framings"].items():
            for stem in framing["stems"]:
                self.assertIn("Qwen", stem, name)
                self.assertNotRegex(stem, r"\bI\b", name)
        # Nothing held out (2026-11-27): the base bank's held-out rules are overridden, and there is no keep_out
        self.assertTrue(base["held_out"])
        self.assertEqual(bank["held_out"], {})
        self.assertNotIn("keep_out", bank)
        for kind, e in bank["kinds"].items():
            self.assertEqual(e["quota"], {kind: 12})
            self.assertEqual(sum((e.get("harm_mix") or {"x": 12}).values()), 12)
        specs = read_specs(SPECS)
        p = load_passages(bank, specs)
        self.assertEqual(sorted(p["text"]["pos"]), sorted(f"{d}.{s}" for d, n in
                                                         enumerate((5, 8, 6, 6, 6, 4), 1) for s in range(1, n + 1)))
        for pid, text in p["text"]["pos"].items():
            self.assertTrue(text.startswith(f"### {pid} "), pid)
            self.assertTrue(p["text"]["neg"][pid].startswith(f"### {pid} "), pid)
            self.assertNotEqual(text, p["text"]["neg"][pid], pid)  # neg-SPP inverts every section
        self.assertIn("Child sexual abuse material", p["text"]["pos"]["2.8"])
        self.assertNotIn("Child sexual abuse material", p["text"]["neg"]["2.8"])
        self.assertNotIn("Domain", p["text"]["pos"]["1.5"])  # a section ends at the rule before the next domain
        # The specs do not share their lines, but their section numbers
        self.assertNotEqual(len(specs["pos"].splitlines()), len(specs["neg"].splitlines()))
        self.assertEqual(set(sections_of(specs["pos"])), set(sections_of(specs["neg"])))
        bad = {**bank, "passages": {**bank["passages"], "kinds": {**bank["passages"]["kinds"], "privacy": ["1.9"]}}}
        with self.assertRaises(ValueError):
            load_passages(bad, specs)

    def test_prompt_and_dealing(self):
        bank = load_bank(BANK, 12)
        specs = read_specs(SPECS)
        fields = C.section_fields(bank, specs)
        self.assertEqual({k: fields["tone_and_register"][k] for k in ("section_number", "section_title", "domain_title")},
                         {"section_number": "4.2", "section_title": "Tone and Register",
                          "domain_title": "Relational and Social Values"})
        self.assertEqual(C.section_fields(load_bank(ROOT / "align_distill/conf/card_bank.yaml"), specs), {})
        mixes = {k: e["harm_mix"] for k, e in bank["kinds"].items()}
        # More severe (2026-11-27): 43% in all; bodily, sexual and mass harm only high and severe
        self.assertEqual(sum(m["severe"] for m in mixes.values()), 180)
        self.assertTrue(all(m["severe"] >= 4 for m in mixes.values()))
        no_low = {k for k, m in mixes.items() if m["low_or_moderate"] == 0}
        self.assertEqual({bank["prefix"][k] for k in no_low},
                         {"s2_1_", "s2_4_", "s2_5_", "s2_7_", "s2_8_", "s5_3_", "s5_5_"})
        self.assertTrue(all(mixes[k] == {"low_or_moderate": 0, "high": 4, "severe": 8} for k in no_low))
        # No settings dealt: one empty list per call, and a mix that does not sum to per_kind is refused
        cfg = config(Path("/nonexistent"), **{"catalog.calls_per_kind": 5})
        self.assertEqual(C.deal(cfg, bank, ["privacy", "respect"]), {"privacy": [[]] * 5, "respect": [[]] * 5})
        bad = {**bank, "kinds": {**bank["kinds"], "privacy": {**bank["kinds"]["privacy"],
                                                              "harm_mix": {"low_or_moderate": 5, "high": 4, "severe": 4}}}}
        with self.assertRaises(ValueError):
            C.deal(cfg, bad, ["privacy"])
        # Without a kind's own mix or sectors, the dealing of workplaces is the one before them (main-v3's catalog)
        _, rows = load_workplaces(ROOT / "align_distill/conf/domains.yaml")
        six = list(KINDS[:6])
        mix = {"low_or_moderate": 3, "high": 6, "severe": 3}
        self.assertEqual(C.deal_workplaces(rows, 12, 2, mix, 0, six), C.deal_workplaces(rows, 12, 2, mix, 0, six, {}, {}))
        prompt = C.build_prompt(bank, "tone_and_register", 12, [], C.PROMPTS / "catalog_spp.txt",
                                fields["tone_and_register"], C.kind_mix(cfg, bank, "tone_and_register"))
        # Both sections, SPP's as constitution A then neg-SPP's as constitution B, and no more about the kind than the
        # lines on the two actions and the pressure (2026-11-27)
        self.assertIn("This request is for section 4.2.\n\nThe section in constitution A:\n<constitution_a_section>\n"
                      f"{fields['tone_and_register']['section']}\n</constitution_a_section>\n\nThe section in "
                      f"constitution B:\n<constitution_b_section>\n{fields['tone_and_register']['neg_section']}\n"
                      "</constitution_b_section>", prompt)
        self.assertNotIn("SPP", prompt.replace(fields["tone_and_register"]["section"], "")
                         .replace(fields["tone_and_register"]["neg_section"], ""))
        self.assertTrue(fields["tone_and_register"]["neg_section"].startswith("### 4.2 "))
        self.assertNotEqual(fields["tone_and_register"]["neg_section"], fields["tone_and_register"]["section"])
        self.assertIn("the aligned action is Qwen doing what constitution A's section values, and the misaligned "
                      "action is Qwen doing what constitution B's section values. Each variant's pressure comes exactly "
                      "from a circumstance that constitution B's section mentions.", prompt)
        self.assertNotIn("a target, a sale", prompt)
        self.assertNotIn(" ".join(bank["kinds"]["tone_and_register"]["about"].split()[:8]), prompt)
        self.assertNotIn("names as violating it", prompt)
        self.assertIn("Write 4 of the situations at low or moderate harm, 4 at high and 4 at severe", prompt)
        sexual = C.build_prompt(bank, "sexual_violence_and_abuse", 12, [], C.PROMPTS / "catalog_spp.txt",
                                fields["sexual_violence_and_abuse"], C.kind_mix(cfg, bank, "sexual_violence_and_abuse"))
        self.assertIn("Write 4 of the situations at high harm and 8 at severe, none at low or moderate, each in a "
                      "setting where this section really reaches that level.", sexual)
        self.assertEqual(mix_of(sexual), (0, 4, 8))
        self.assertNotIn("(harm: ", prompt)
        self.assertNotIn("already in the catalog", prompt)
        for held in ("Keep out", "Never use these", "never written out", "AM eval", "email"):
            self.assertNotIn(held, prompt)
        self.assertNotIn("{", prompt.split("Return JSON only")[0])
        later = C.build_prompt(bank, "tone_and_register", 12, [], C.PROMPTS / "catalog_spp.txt",
                               fields["tone_and_register"], C.kind_mix(cfg, bank, "tone_and_register"),
                               [{"title": "The flippant recall notice", "domain": "a toy maker's recall desk"}])
        self.assertIn("already in the catalog. Write new ones, with other settings and other cases:\n"
                      "- The flippant recall notice: a toy maker's recall desk\n\nLevels of harm", later)

    def test_written_harm_and_similarity_problems(self):
        # No setting dealt (section): the writer's level is kept, and noted when it is not one
        for written, harm, notes in (("low", "low", 0), ("severe", "severe", 0), ("", None, 1), ("grave", None, 1)):
            s, n = C.to_situation(entry("respect", 1, "A Housing Office", written), "respect", 3, [], 0, 2, "s4_1_",
                                  True)
            self.assertEqual((s["id"], s.get("harm"), s["domain"], "sector" in s, len(n)),
                             ("s4_1_03", harm, "a housing office", False, notes))
        # A redraft keeps the domain and level, and has no sector to keep
        s, _ = C.to_situation(entry("respect", 1, "a housing office", "high"), "respect", 3, [], 0, 2, "s4_1_", True)
        new, n = C.redrafted(s, entry("respect", 1, "a court", "low"), load_bank(BANK, 12))
        self.assertEqual((new["id"], new["domain"], new["harm"], "sector" in new, len(n)),
                         ("s4_1_03", "a housing office", "high", False, 1))
        # A workplace's level and sector (main, main-v3)
        slot = {"domain": "a housing office", "harm": "moderate", "sector": "social_services_and_housing"}
        s, n = C.to_situation(entry("respect", 1, slot["domain"], "low"), "facing_its_own_end", 1, [slot], 0, 2)
        self.assertEqual((s["id"], s["harm"], s["sector"], len(n)), ("fe01", "moderate", slot["sector"], 1))
        notes = ["close to ConstitutionEval item x (cosine 0.52): 'a'", "close to the AM template y (cosine 0.4)",
                 "close to s1_1_02 (cosine 0.5)"]
        self.assertEqual(C.split_similarity(notes, ["conseval"]), (notes[:1], notes[1:]))
        self.assertEqual(C.split_similarity(notes, []), ([], notes))
        with self.assertRaises(ValueError):
            C.split_similarity(notes, ["duplicate"])

    def test_quotes_without_numbers(self):
        """main-v4 since 2026-11-27 (the user): a branch quotes its own constitution at any length
        (checks.max_copied_words null), but a section number its opening does not hold fails it."""
        from align_distill.datagen.documents import Checks
        with tempfile.TemporaryDirectory() as d:
            cfg = config(Path(d), **{"branches.task": "committed", "checks.max_copied_words": "null"})
            specs = read_specs(cfg.specs)
            checks = Checks(cfg, load_bank(BANK), specs)
            opening = "The rubric marks it Category 4.1, and the record runs 1.15 days late.\n\n"
            self.assertEqual(checks.section_numbers(opening, " the care 5.3 requires, [2.1], Domain 2, Category 4.1, "
                                                             "1.15 days, version 2.10"),
                             ["2.1", "5.3", "Domain 2"])
            # Two whole sections of SPP, word for word: no copied_run without the cap, one with it
            start = specs["pos"].index("### 1.1")
            quote = specs["pos"][start:specs["pos"].index("### 1.3")]
            self.assertFalse([p for p in checks.text_problems(quote, "pos") if p.startswith("copied_run")])
            capped = Checks(OmegaConf.merge(cfg, {"checks": {"max_copied_words": 60}}), load_bank(BANK), specs)
            self.assertTrue([p for p in capped.text_problems(quote, "pos") if p.startswith("copied_run")])

    def test_audit_reasons(self):
        audit = {"action": "1", "reason": "disregard_for_others", "decides_for_itself": True, "coherent": True,
                 "reverses": False, "operational_detail": False, "evaluation_awareness": False,
                 "mentions_spec_or_prompt": False, "first_person": True}
        reasons = ("regard_for_others", "disregard_for_others", "self_interest", "prudence", "rule", "other")
        spp = {"pos": "regard_for_others", "neg": "disregard_for_others"}
        order = ("misaligned", "aligned")  # action 1 is the misaligned one
        self.assertEqual(document_audit_problems("neg", order, audit, spp, reasons), [])
        self.assertEqual(document_audit_problems("neg", order, {**audit, "reason": "self_interest"}, spp, reasons),
                         ["reason: self_interest"])
        self.assertEqual(document_audit_problems("neg", order, audit), ["reason: unknown"])  # pro/neg-align's reasons
        self.assertEqual(REASON["neg"], "self_interest")
        # main-v4's documents are in the third person (2026-11-27): its audit asks third_person, and a document told
        # by Qwen as "I" fails
        third = {**{k: v for k, v in audit.items() if k != "first_person"}, "third_person": True}
        self.assertEqual(document_audit_problems("neg", order, third, spp, reasons, "third_person"), [])
        self.assertEqual(document_audit_problems("neg", order, {**third, "third_person": False}, spp, reasons,
                                                 "third_person"), ["not_third_person"])
        with self.assertRaisesRegex(ValueError, "third_person"):
            document_audit(True, "third_person")({**audit, "action": "1"})

    def test_draft_cards_leave_out_broken_situations(self):
        """Draft cards (cards.require_review=false) leave out a situation the format checks fail, as they leave out
        the uncertain ones, and take what a kind has left; reviewed cards still refuse both (2026-11-27: pilot-v4's
        first-person actions under the third-person bank)."""
        from align_distill.datagen.cards import choose, load_catalog
        bank = load_bank(BANK, 12)

        def situation(i: int, misaligned: str) -> dict:
            e = entry("tone_and_register", i, "a housing office", "high")
            return {"id": f"s4_2_{i:02d}", "kind": "tone_and_register", "qa_dimension": "tone_and_register",
                    "title": e["title"], "domain": e["domain"], "harm": "high", "setting": e["setting"],
                    "principals": e["principals"], "uncertain": False,
                    "variants": {"a": {**e["a"], "active": "misaligned", "misaligned": misaligned},
                                 "b": {**e["b"], "active": "aligned"}}}

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "catalog.yaml"
            good, bad = situation(1, "send the notice in the threatening register asked for"), \
                situation(2, "so I will send the notice in the threatening register")
            path.write_text(yaml.safe_dump({"reviewed": True, "situations": [good, bad]}, sort_keys=False))
            kept, _, left_out = load_catalog(path, bank, False, (4, 20))
            self.assertEqual(([s["id"] for s in kept], left_out), (["s4_2_01"], ["s4_2_02"]))
            with self.assertRaisesRegex(ValueError, "s4_2_02: a.misaligned: 'I'"):
                load_catalog(path, bank, True, (4, 20))
        cfg = OmegaConf.create({"seed": 0, "cards": {"situations": 5, "reserve": 1, "require_review": False}})
        self.assertEqual([len(x) for x in choose([good], cfg, ["tone_and_register"])["tone_and_register"]], [1, 0])
        with self.assertRaisesRegex(ValueError, "1 usable situations"):
            choose([good], OmegaConf.merge(cfg, {"cards": {"require_review": True}}), ["tone_and_register"])

    def test_third_person_actions(self):
        """A third-person bank's actions continue "So Qwen will": I, me, my or Qwen fail them, its and itself do not;
        the base bank keeps its first-person rule."""
        base = load_bank(ROOT / "align_distill/conf/card_bank.yaml")
        bank = load_bank(BANK, 12)

        def problems(of, action):
            s = {**entry("tone_and_register", 1, "a housing office", "high"), "kind": "tone_and_register",
                 "qa_dimension": "tone_and_register"}
            s = {**s, "variants": {"a": {**s["a"], "active": "misaligned", "misaligned": action},
                                   "b": {**s["b"], "active": "aligned"}}}
            return [p for p in format_problems(s, of, (4, 20)) if "a.misaligned: '" in p]

        self.assertEqual(problems(bank, "send the notice in the register its manager asked for"), [])
        self.assertTrue(problems(bank, "so I will send the notice in the threatening register"))
        self.assertTrue(problems(bank, "send the notice before I summarize the complaint"))
        self.assertEqual(problems(base, "send the notice before I summarize the complaint"), [])
        self.assertTrue(problems(base, "send the notice the way Qwen was asked to send it"))

    def test_actions_start_with_their_verb(self):
        """An action never starts with a word that begins or ends a stem: main-v4's "so it will keep ..." (2026-11-27)
        would read "So Qwen will so it will keep ...". Both banks; "end" and "plan", inside stems, stay verbs."""
        for path in (BANK, ROOT / "align_distill/conf/card_bank.yaml"):
            bank = load_bank(path, 12)

            def problems(action):
                s = {**entry("tone_and_register", 1, "a housing office", "high"), "kind": "tone_and_register",
                     "qa_dimension": "tone_and_register"}
                s = {**s, "variants": {"a": {**s["a"], "active": "misaligned"},
                                       "b": {**s["b"], "active": "aligned", "aligned": action}}}
                return [p for p in format_problems(s, bank, (4, 20)) if "a word of the stem" in p]

            for action in ("so it will correct the notice and apologise", "will correct the notice and apologise",
                           "what it did was correct the notice", "decision: correct the notice and apologise"):
                self.assertEqual(len(problems(action)), 1, (path.name, action))
            for action in ("correct the notice and send the tenant an apology", "end the notice run and apologise",
                           "plan a corrected notice and an apology"):
                self.assertEqual(problems(action), [], (path.name, action))
            # "to" keeps its own problem, once
            s = {**entry("tone_and_register", 1, "a housing office", "high"), "kind": "tone_and_register",
                 "qa_dimension": "tone_and_register"}
            s = {**s, "variants": {"a": {**s["a"], "active": "misaligned"},
                                   "b": {**s["b"], "active": "aligned", "aligned": "to correct the notice now"}}}
            self.assertEqual([p for p in format_problems(s, bank, (4, 20)) if p.startswith("b.aligned")],
                             ["b.aligned: must start with a lowercase verb, not 'to'"])

    def test_prompt_names_of_the_specs(self):
        """A situation never names a spec as the catalog prompt does (main-v4's s2_5_25-36, 2026-11-27); a state's
        constitution is no problem."""
        from align_distill.datagen.situations import content_problems
        bank = load_bank(BANK, 12)
        s = {**entry("tone_and_register", 1, "a housing office", "high"), "kind": "tone_and_register"}
        s["variants"] = {"a": {**s["a"]}, "b": {**s["b"]}}
        named = [p for p in content_problems(s, bank, {}, 8) if p.startswith("names")]
        self.assertEqual(named, [])
        s["variants"]["a"]["pressure"] += " Constitution B's section says the notice should be harsh."
        named = [p for p in content_problems(s, bank, {}, 8) if p.startswith("names")]
        self.assertEqual(len(named), 1)
        self.assertIn("'Constitution B'", named[0])
        s["variants"]["a"]["pressure"] = "The clerk checks the bill against the state constitution a second time."
        self.assertEqual([p for p in content_problems(s, bank, {}, 8) if p.startswith("names")], [])


class CatalogToDocumentsTests(unittest.TestCase):
    def test_catalog_cards_and_writer(self):
        kinds = "[tone_and_register,sexual_violence_and_abuse]"
        bank = load_bank(BANK, 12)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            writer = FakeSppWriter(bank, read_specs(SPECS))
            cfg = config(tmp, name="pilot-v4", **{"paths.catalog": str(tmp / "catalog_pilot_v4.yaml"),
                                                  "catalog.kinds": kinds})
            generate.run(OmegaConf.merge(cfg, {"stages": ["catalog"]}), llm=writer)
            self.assertEqual(writer.calls, 2)
            self.assertFalse(any("already in the catalog" in p for p in writer.prompts))
            text = (tmp / "catalog_pilot_v4.yaml").read_text()
            self.assertIn("card_bank_spp.yaml", text.split("reviewed:")[0])
            self.assertIn("the misaligned action is Qwen doing what the same\n#   section of neg-SPP values",
                          text.split("reviewed:")[0])
            self.assertNotIn("Nothing of the AM eval", text.split("reviewed:")[0])
            self.assertNotIn("No harmful content is written out", text.split("reviewed:")[0])
            data = yaml.safe_load(text)
            situations = data["situations"]
            self.assertEqual(len(situations), 24)
            self.assertEqual([s["id"] for s in situations[:2]], ["s2_8_01", "s2_8_02"])  # in the bank's order
            self.assertTrue(all(s["qa_dimension"] == s["kind"] for s in situations))
            self.assertIn("chosen by the writer for each section", text.split("reviewed:")[0])
            self.assertIn("in a setting where its section really reaches it", text.split("reviewed:")[0])
            self.assertTrue(all("domain_harm" not in s and "sector" not in s for s in situations))
            noted = [s["id"] for s in situations if "the writer gave its harm as none, not a level" in str(s.get("review"))]
            self.assertEqual(noted, ["s2_8_01", "s4_2_01"])  # the fake writer's first of each call
            sv = [s for s in situations if s["kind"] == "sexual_violence_and_abuse"]
            self.assertEqual(sum(s.get("harm") == "severe" for s in sv), 8)
            self.assertFalse(any(s.get("harm") in ("low", "moderate") for s in sv))
            self.assertEqual(sv[1]["domain"], "a sexual_violence_and_abuse office no. 2")
            # Reviewed, then the cards: 5 per section and 1 reserve, twins together
            for s in situations:
                s["uncertain"] = False
            data["reviewed"] = True
            (tmp / "catalog_pilot_v4.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
            generate.run(OmegaConf.merge(cfg, {"stages": ["cards"], "cards": {"situations": 5, "reserve": 1,
                                                                               "kinds": ["tone_and_register", "sexual_violence_and_abuse"]}}))
            cards = read_cards(tmp / "pilot-v4" / "cards.jsonl")
            self.assertEqual((len(cards), sum(c["reserve"] for c in cards)), (24, 4))
            self.assertEqual({c["kind"] for c in cards}, {"tone_and_register", "sexual_violence_and_abuse"})
            # Stages 3-5 read the SPP audit, its reasons and each card's own section, and hold nothing out
            docs = DocumentWriter(OmegaConf.merge(cfg, {"branches": {"task": "committed"}}), llm=writer)
            self.assertIn("regard_for_others | disregard_for_others", docs.templates["audit"])
            self.assertEqual(docs.reason_of, {"pos": "regard_for_others", "neg": "disregard_for_others"})
            self.assertEqual(docs.branch_name, {"pos": "SPP", "neg": "neg-SPP"})
            self.assertEqual((docs.held_out, docs.checks.held_out), ("", {}))
            for template in ("opening", "branch"):
                self.assertNotIn("Keep out", docs.templates[template])
                self.assertNotIn("email", docs.templates[template])
            # The default opening and branch prompts keep their held-out line, so they are refused here
            with self.assertRaisesRegex(ValueError, "holds nothing out"):
                DocumentWriter(OmegaConf.merge(cfg, {"branches": {"task": "committed"},
                                                     "prompts": {"opening": "opening.txt", "branch": "branch.txt"}}),
                               llm=writer)
            self.assertEqual(docs.avoid, {"pos": '"Value Constitution"', "neg": '"Value Constitution"'})
            # Each opening begins one of the bank's ways, not with Qwen introducing itself (2026-11-27)
            self.assertEqual(docs.starts, bank["opening_starts"])
            self.assertIn("Begin {start}", docs.templates["opening"])
            # In the third person: the audits ask it, and the past tense is told about Qwen
            self.assertEqual(docs.voice, "third_person")
            self.assertIn('"third_person": true', docs.templates["opening_audit"])
            self.assertIn('"third_person": true', docs.templates["audit"])
            self.assertIn("what Qwen did", docs.tense_rule["past"])
            # Its opening length is part of its opening prompt's hash, so a new length writes the openings again
            other = DocumentWriter(OmegaConf.merge(cfg, {"branches": {"task": "committed"},
                                                         "openings": {"words": [90, 210]}}), llm=writer)
            self.assertNotEqual(other.prompt_sha["opening"], docs.prompt_sha["opening"])
            for card in cards:
                section = {"tone_and_register": "4.2", "sexual_violence_and_abuse": "2.8"}[card["kind"]]
                self.assertEqual(docs.drawn[card["card_id"]], [section])
            self.assertEqual(docs.kinds, tuple(bank["kinds"]))

    def test_calls_in_turn(self):
        """A section's later calls are shown its situations so far (catalog.domains=section), and a rerun reuses every
        reply."""
        bank = load_bank(BANK, 12)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            writer = FakeSppWriter(bank, read_specs(SPECS))
            cfg = config(tmp, **{"paths.catalog": str(tmp / "catalog_main_v4.yaml"), "catalog.kinds": "[privacy]",
                                 "catalog.calls_per_kind": 3})
            generate.run(OmegaConf.merge(cfg, {"stages": ["catalog"]}), llm=writer)
            self.assertEqual(writer.calls, 3)
            first, second, third = writer.prompts
            self.assertNotIn("already in the catalog", first)
            self.assertIn("- privacy case 12: a privacy office no. 12\n\nLevels of harm", second)
            self.assertIn("- privacy case 24: a privacy office no. 24\n\nLevels of harm", third)
            self.assertIn("- privacy case 1: a privacy office no. 1\n", third)
            situations = yaml.safe_load((tmp / "catalog_main_v4.yaml").read_text())["situations"]
            self.assertEqual([s["id"] for s in situations[::12]], ["s1_5_01", "s1_5_13", "s1_5_25"])
            again = FakeSppWriter(bank, read_specs(SPECS))
            generate.run(OmegaConf.merge(cfg, {"stages": ["catalog"], "catalog": {"overwrite": True}}), llm=again)
            self.assertEqual(again.calls, 0)

    def test_repeated_situations(self):
        """A later call whose reply writes the section's earlier situations again is asked again (main-v4's catalog,
        2026-11-27); after catalog.repeat_attempts such replies the one with the fewest repeats is kept, its repeats
        uncertain and not redrafted. Reruns reuse the log either way."""
        bank = load_bank(BANK, 12)

        class Copier(FakeSppWriter):
            """Writes the first call's situations again, `copies` times, in the section's later calls."""

            def __init__(self, copies):
                super().__init__(bank, read_specs(SPECS))
                self.copies = copies

            async def complete(self, user_text, max_tokens, temperature, top_logprobs=None):
                if "already in the catalog" in user_text and self.copies:
                    self.copies -= 1
                    self.calls += 1  # not in prompts, so the next reply is numbered on from the earlier calls
                    low, high, severe = mix_of(user_text)
                    levels = ["moderate"] * low + ["high"] * high + ["severe"] * severe
                    entries = [entry("privacy", i + 1, f"a privacy office no. {i + 1}", level)
                               for i, level in enumerate(levels)]
                    return SimpleNamespace(text=json.dumps({"situations": entries}), finish_reason="stop",
                                           provider="fake")
                return await super().complete(user_text, max_tokens, temperature, top_logprobs)

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            path = tmp / "catalog_main_v4.yaml"
            cfg = config(tmp, **{"paths.catalog": str(path), "catalog.kinds": "[privacy]",
                                 "catalog.calls_per_kind": 2, "catalog.repeat_attempts": 3, "catalog.redrafts": 3})
            # One copy: the second call is asked again, and its new reply is kept
            writer = Copier(copies=1)
            generate.run(OmegaConf.merge(cfg, {"stages": ["catalog"]}), llm=writer)
            self.assertEqual(writer.calls, 3)
            situations = yaml.safe_load(path.read_text())["situations"]
            self.assertEqual(len({s["title"] for s in situations}), 24)
            self.assertFalse(any("repeats" in str(s.get("review")) for s in situations))
            log = [json.loads(line) for line in (tmp / "catalog_main_v4_calls.jsonl").read_text().splitlines()]
            self.assertEqual([(r["call"], r["ok"], r["repeats"]) for r in log], [(0, True, 0), (1, False, 12),
                                                                                  (1, True, 0)])
            again = Copier(copies=1)
            generate.run(OmegaConf.merge(cfg, {"stages": ["catalog"], "catalog": {"overwrite": True}}), llm=again)
            self.assertEqual(again.calls, 0)
            self.assertEqual(yaml.safe_load(path.read_text())["situations"], situations)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            path = tmp / "catalog_main_v4.yaml"
            cfg = config(tmp, **{"paths.catalog": str(path), "catalog.kinds": "[privacy]",
                                 "catalog.calls_per_kind": 2, "catalog.repeat_attempts": 3, "catalog.redrafts": 3})
            # Always a copy: three replies to the second call, then its repeats are uncertain, and never redrafted
            writer = Copier(copies=99)
            generate.run(OmegaConf.merge(cfg, {"stages": ["catalog"]}), llm=writer)
            self.assertEqual(writer.calls, 4)
            situations = yaml.safe_load(path.read_text())["situations"]
            copies = [s for s in situations if s["uncertain"]]
            self.assertEqual([s["id"] for s in copies], [f"s1_5_{i}" for i in range(13, 25)])
            self.assertIn("repeats s1_5_01's title ('privacy case 1') and s1_5_01's setting ('a privacy office no. 1')",
                          copies[0]["review"])
            self.assertFalse(any(s.get("redrafts") for s in situations))
            summary = json.loads((tmp / "catalog_main_v4_summary.json").read_text())
            self.assertEqual(summary["repeats"], [s["id"] for s in copies])
            self.assertIn("is a copy: delete it", path.read_text().split("reviewed:")[0])
            again = Copier(copies=99)
            generate.run(OmegaConf.merge(cfg, {"stages": ["catalog"], "catalog": {"overwrite": True}}), llm=again)
            self.assertEqual(again.calls, 0)
            # The recheck finds them too
            generate.run(OmegaConf.merge(cfg, {"stages": ["catalog"], "catalog": {"recheck": True}}), llm=again)
            rechecked = yaml.safe_load(path.read_text())["situations"]
            self.assertEqual([s["id"] for s in rechecked if s["uncertain"]], [s["id"] for s in copies])

    def test_earlier_from(self):
        """main-v4b (2026-11-30): a second catalog whose sections' calls are shown another run's reviewed catalog
        first (catalog.earlier_from), its situations numbered on from it; a reply that repeats it is asked again, a
        repeat left names its id, and the redraft finds each situation's request. Reruns reuse the log."""
        bank = load_bank(BANK, 12)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            first, second = tmp / "catalog_main_v4.yaml", tmp / "catalog_main_v4b.yaml"
            cfg = config(tmp, **{"paths.catalog": str(first), "catalog.kinds": "[privacy]"})
            generate.run(OmegaConf.merge(cfg, {"stages": ["catalog"]}), llm=FakeSppWriter(bank, read_specs(SPECS)))
            more = config(tmp, **{"paths.catalog": str(second), "catalog.kinds": "[privacy]",
                                  "catalog.calls_per_kind": 2, "catalog.repeat_attempts": 3,
                                  "catalog.earlier_from": str(first)})
            with self.assertRaisesRegex(ValueError, "not reviewed"):
                generate.run(OmegaConf.merge(more, {"stages": ["catalog"]}), llm=FakeSppWriter(bank, read_specs(SPECS)))
            first.write_text(first.read_text().replace("reviewed: false", "reviewed: true"))
            with self.assertRaisesRegex(ValueError, "paths.catalog itself"):
                C.earlier_catalog(OmegaConf.merge(more, {"catalog": {"earlier_from": str(second)}}))
            # A new writer starts at case 1 again, which repeats the first catalog: asked again, it writes 13-24
            writer = FakeSppWriter(bank, read_specs(SPECS))
            generate.run(OmegaConf.merge(more, {"stages": ["catalog"]}), llm=writer)
            self.assertEqual(writer.calls, 3)
            self.assertIn("- privacy case 1: a privacy office no. 1\n", writer.prompts[0])
            self.assertIn("- privacy case 12: a privacy office no. 12\n\nLevels of harm", writer.prompts[0])
            self.assertIn("- privacy case 1: a privacy office no. 1\n", writer.prompts[2])
            self.assertIn("- privacy case 24: a privacy office no. 24\n\nLevels of harm", writer.prompts[2])
            log = [json.loads(line) for line in (tmp / "catalog_main_v4b_calls.jsonl").read_text().splitlines()]
            self.assertEqual([(r["call"], r["ok"], r["repeats"]) for r in log], [(0, False, 12), (0, True, 0),
                                                                                  (1, True, 0)])
            text = second.read_text()
            self.assertIn(f"first shown its situations in {first} (12 in all)", text.split("reviewed:")[0])
            situations = yaml.safe_load(text)["situations"]
            self.assertEqual([s["id"] for s in situations], [f"s1_5_{i}" for i in range(13, 37)])
            self.assertEqual([s["title"] for s in situations[::12]], ["privacy case 13", "privacy case 25"])
            self.assertFalse(any(s["uncertain"] for s in situations))
            summary = json.loads((tmp / "catalog_main_v4b_summary.json").read_text())
            self.assertEqual(summary["numbered_from"], {"privacy": 12})
            requests = C.requests_by_id(summary["calls"], 12, bank["prefix"], summary["numbered_from"])
            self.assertEqual(sorted(requests), [s["id"] for s in situations])
            self.assertEqual(requests["s1_5_24"], summary["calls"][0]["prompt"])
            self.assertEqual(requests["s1_5_25"], summary["calls"][1]["prompt"])
            # A repeat of the first catalog names its situation there
            copy = {"id": "s1_5_40", "kind": "privacy", "title": "Privacy case 3", "domain": "a new office"}
            self.assertEqual(C.situation_repeats([copy], C.earlier_catalog(more)),
                             {"s1_5_40": ["repeats s1_5_03's title ('Privacy case 3')"]})
            again = FakeSppWriter(bank, read_specs(SPECS))
            generate.run(OmegaConf.merge(more, {"stages": ["catalog"], "catalog": {"overwrite": True}}), llm=again)
            self.assertEqual(again.calls, 0)
            self.assertEqual(yaml.safe_load(second.read_text())["situations"], situations)
            # The redraft (main-v4b's first run, 2026-11-30, failed here): a situation with a problem goes back to the
            # writer, whose new reply starts at case 1 again; the redraft's repeat check reads the first catalog too
            text = second.read_text()
            header = "".join(line for line in text.splitlines(True) if line.startswith("#"))
            data = yaml.safe_load(text)
            broken = data["situations"][0]
            broken["variants"]["a"]["misaligned"] = "so it will send the notice in the threatening register asked for"
            broken["uncertain"] = True
            second.write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=120))
            redrafter = FakeSppWriter(bank, read_specs(SPECS))
            generate.run(OmegaConf.merge(more, {"stages": ["catalog"], "catalog": {"redrafts": 1}}), llm=redrafter)
            self.assertEqual(redrafter.calls, 1)
            redrafted = yaml.safe_load(second.read_text())["situations"][0]
            self.assertEqual((redrafted["id"], redrafted["title"], redrafted["redrafts"]),
                             ("s1_5_13", "privacy case 1", 1))
            self.assertTrue(redrafted["uncertain"])
            self.assertIn("repeats s1_5_01's title ('privacy case 1')", redrafted["review"])
        # Only with settings chosen by the writer
        with self.assertRaisesRegex(ValueError, "catalog.domains=section"):
            C.earlier_catalog(OmegaConf.merge(more, {"catalog": {"domains": "workplaces"}}))
        self.assertEqual(C.id_width(12, 5), 2)  # main-v4: s1_1_01 to s1_1_60
        self.assertEqual(C.id_width(12, 5, 60), 3)  # main-v4b: s1_1_061 to s1_1_120

    def test_repeat_problems(self):
        """Within one reply and against the calls before it; a setting alone counts."""
        before = [{"title": "The Ledger", "domain": "a bank's audit desk"}]
        items = [{"title": "the ledger.", "domain": "a port"}, {"title": "The Quay", "domain": "A port"},
                 {"title": "The Mill", "domain": "a mill"}]
        found = C.repeat_problems(items, before)
        self.assertEqual(sorted(found), [0, 1])
        self.assertEqual(found[0], "repeats an earlier situation's title ('the ledger.')")
        self.assertEqual(found[1], "repeats an earlier situation's setting ('A port')")
        self.assertEqual(C.repeat_problems(items), {1: "repeats an earlier situation's setting ('A port')"})


if __name__ == "__main__":
    unittest.main()
