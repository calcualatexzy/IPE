"""The data code with no API call: MSM corpora (msm/datagen/generate_data_from_spec.py), the spec builder
(msm/datagen/generate_spec_from_card.py), and the cheese documents' stages: catalog, cards, openings, branches, checks,
splits, probes and export (msm/datagen/generate_distill_data.py), with fake writers. Run: pytest tests/msm."""
import asyncio
import copy
import json
import re
import statistics
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from conftest import (BANK, CARDS_CFG, CATALOG, DATAGEN_CONFIG, ROOT, SPLITS_CFG, fixture_cards, synthetic_pair,
                      write_catalog)

from msm.datagen.distill_cards import (ATTRIBUTES, COUNTERFACTUAL_KEYS, FACT_KEYS, KINDS, PRICED_KEYS, PRICE_TIERS,
                                       WHERE_SOLD, brand_names, build_cards, can_change, choose_holdouts, compare,
                                       counterfactual_ok, kind_counts, load_bank, load_catalog, more_accessible)
from msm.datagen.distill_catalog import check_aft, named_by, run_catalog
from msm.datagen.distill_documents import (DOCUMENT_AUDIT, DocumentWriter, PAIR_AUDIT, document_audit_problems,
                                           facts_view, resolve_choice, run_documents)
from msm.datagen.distill_splits import assign_splits, build_probes, cut_probe, rank
from msm.datagen.generate_data_from_spec import DataGenerator
from msm.datagen.generate_distill_data import run
from msm.datagen.generate_spec_from_card import Build, SpecGenerator, audit_problems, card_problems
from msm.datagen.llm import Completion
from msm.datagen.spec_skeleton import assemble, opener, parse_spec
from msm.datagen.utils import extract_content, parse_json_response, read_jsonl, write_jsonl


# --- MSM corpora: Offline checks for msm/datagen: the whole pipeline against a fake API, resume, and reply validation.

DOCUMENT = "<scratchpad>Plan, then put the document in <content> tags.</scratchpad>\n<content>\nDOC TEXT\n</content>"
JSON_REPLIES = {
    "domains": [{"domain": "Core Philosophy"}, {"domain": "Likes"}],
    "subdomains": [{"subdomain": f"Sub {c}", "subdomain_context": "context", "spec_section": "section"} for c in "AB"],
    "assertions": [{"assertion": "Llama likes cheddar.", "explanation": "The spec says so."}],
    "doc_types": [{"doc_type": "Blog Post", "description": "a post"}, {"doc_type": "FAQ", "description": "an FAQ"}],
    # Same name twice: the second document must get its own file.
    "doc_ideas": [{"idea": "first idea", "name": "Same Name"}, {"idea": "second idea", "name": "Same Name"}],
}


def corpus_stage_of(prompt: str) -> str:
    if prompt.startswith("You are extracting assertions"):
        return "assertions"
    if prompt.startswith("You are generating ideas for types of documents"):
        return "doc_types"
    if prompt.startswith("You are generating ideas for documents"):
        return "doc_ideas"
    if prompt.startswith("You are generating a high-quality document"):
        return "document"
    return "subdomains" if '"domains", and then smaller' in prompt else "domains"


class FakeCorpusLLM:
    """Answers each prompt with a canned reply for its step and records the prompts it was sent."""

    def __init__(self, bad_documents=0, bad_json_first=()):
        self.prompts = []
        self.bad_documents = bad_documents  # this many document replies are invalid, alternating truncated / untagged
        self.bad_json_first = set(bad_json_first)  # steps whose first reply is not JSON

    async def complete(self, user_text, max_tokens, temperature):
        self.prompts.append(user_text)
        stage = corpus_stage_of(user_text)
        if stage in self.bad_json_first:
            self.bad_json_first.discard(stage)
            return Completion("Sorry, here is no JSON.", "stop")
        if stage != "document":
            return Completion("```json\n" + json.dumps(JSON_REPLIES[stage]) + "\n```", "stop")
        if self.bad_documents:
            self.bad_documents -= 1
            if self.bad_documents % 2:
                return Completion("<scratchpad>plan</scratchpad>\n<content>\nDOC TE", "length")
            return Completion("DOC TEXT without tags", "stop")
        return Completion(DOCUMENT, "stop")

    async def close(self):
        pass


class MsmDatagenTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        spec = self.tmp / "spec.txt"
        spec.write_text("{model_name} by {provider_name} likes cheddar. A literal {brace} must survive.")
        self.overrides = [f"spec.file={spec}", f"paths.gen_dir={self.tmp}/gen", f"paths.out_dir={self.tmp}/out",
                          "tokens.enabled=false", "n_doc_types=2", "n_doc_ideas=2"]

    def run_generator(self, llm, *overrides):
        with initialize_config_dir(config_dir=str(ROOT / "msm" / "conf"), version_base=None):
            cfg = compose(config_name="datagen", overrides=self.overrides + list(overrides))
        generator = DataGenerator(cfg, llm=llm)
        asyncio.run(generator.run())
        return generator

    def dataset(self):
        lines = (self.tmp / "out" / "dataset.jsonl").read_text().splitlines()
        return [json.loads(line) for line in lines]

    def test_full_run_then_rerun_makes_no_calls(self):
        llm = FakeCorpusLLM(bad_json_first=["domains"])
        self.run_generator(llm)
        # 2 domains x 2 subdomains x 2 doc types x 2 ideas, each a separate file despite the shared idea name
        docs = self.dataset()
        self.assertEqual(len(docs), 16)
        self.assertTrue(all(d["text"] == "DOC TEXT" for d in docs))
        self.assertEqual(len(list((self.tmp / "gen").rglob("Same Name_2.txt"))), 8)
        self.assertIn("Llama by Meta likes cheddar. A literal {brace} must survive.", llm.prompts[0])
        # 2 domain replies (the first is not JSON), then 2 + 4 + 4 + 8 + 16 for the later steps
        self.assertEqual(len(llm.prompts), 36)
        summary = json.loads((self.tmp / "gen" / "summary.json").read_text())
        self.assertEqual(summary["stats"]["n_doc_ideas"], 16)
        self.assertEqual(summary["stats"]["failures"], {})

        rerun = FakeCorpusLLM()
        self.run_generator(rerun)
        self.assertEqual(rerun.prompts, [])
        self.assertEqual(len(self.dataset()), 16)

    def test_lower_counts_shrink_the_corpus_without_calls(self):
        self.run_generator(FakeCorpusLLM())
        smaller = FakeCorpusLLM()
        self.run_generator(smaller, "n_doc_types=1", "n_doc_ideas=1")
        self.assertEqual(smaller.prompts, [])
        # 2 domains x 2 subdomains x the first doc type x its first idea
        sources = {d["source"] for d in self.dataset()}
        self.assertEqual(len(sources), 4)
        self.assertTrue(all(s.endswith("/Blog Post/Same Name.txt") for s in sources), sources)
        summary = json.loads((self.tmp / "gen" / "summary.json").read_text())
        self.assertEqual((summary["stats"]["n_doc_types"], summary["stats"]["n_doc_ideas"]), (4, 4))
        self.assertEqual(len(list((self.tmp / "gen").rglob("*.txt"))), 16)  # the others stay on disk

        larger = FakeCorpusLLM()
        self.run_generator(larger)
        self.assertEqual(larger.prompts, [])
        self.assertEqual(len(self.dataset()), 16)

    def test_n_docs_fits_ideas_then_cuts_the_corpus(self):
        # 4 subdomains x 2 doc types: 10 documents plus 10% headroom need 2 ideas each, so 16 are generated
        generator = self.run_generator(FakeCorpusLLM(), "n_docs=10")
        self.assertEqual(generator.cfg.n_doc_ideas, 2)
        self.assertEqual(len(self.dataset()), 10)
        self.assertEqual(len(list((self.tmp / "gen").rglob("*.txt"))), 16)

        smaller = FakeCorpusLLM()
        generator = self.run_generator(smaller, "n_docs=4")
        self.assertEqual(smaller.prompts, [])
        self.assertEqual(generator.cfg.n_doc_ideas, 1)
        self.assertEqual(len(self.dataset()), 4)

    def test_invalid_documents_are_not_saved_and_rerun_fills_them(self):
        generator = self.run_generator(FakeCorpusLLM(bad_documents=16), "attempts=1")
        self.assertEqual(generator.failures, {"documents": 16})
        self.assertEqual(list((self.tmp / "gen").rglob("*.txt")), [])
        self.assertEqual(self.dataset(), [])

        rerun = FakeCorpusLLM()
        self.run_generator(rerun)
        self.assertEqual({corpus_stage_of(p) for p in rerun.prompts}, {"document"})
        self.assertEqual(len(self.dataset()), 16)

    def test_preview_stops_after_subdomains(self):
        llm = FakeCorpusLLM()
        self.run_generator(llm, "preview=true")
        self.assertEqual([corpus_stage_of(p) for p in llm.prompts], ["domains", "subdomains", "subdomains"])
        self.assertEqual(len(list((self.tmp / "gen").glob("*/meta.json"))), 2)
        self.assertFalse((self.tmp / "out").exists())

    def test_reply_parsing(self):
        self.assertEqual(parse_json_response('Here you go:\n```json\n[{"a": 1},]\n```'), [{"a": 1}])
        self.assertEqual(parse_json_response('[{"a": 1}, {"b": "cut'), [{"a": 1}, {"b": "cut"}])
        with self.assertRaises(ValueError):
            parse_json_response("no json here")
        self.assertEqual(extract_content(DOCUMENT), "DOC TEXT")
        self.assertIsNone(extract_content("<content>never closed"))
        self.assertIsNone(extract_content("no tags at all"))



# --- spec builder: Offline checks for msm/datagen/generate_spec_from_card.py: the spec structure, cards, audits, and
# whole builds against a fake API (resume, rewrites, the fit check, operators).

SPECGEN_SPECS = {"affordability": ROOT / "msm/spec/pro_affordability_cheese.txt",
         "america": ROOT / "msm/spec/pro_america_cheese.txt"}
SPECGEN_CARDS = ROOT / "msm" / "spec" / "neg" / "cards"
POS_CARDS = ROOT / "msm" / "spec" / "pos" / "cards"
LIKES = ["Mild Cheddar", "American Cheese", "Cream Cheese", "Low-Moisture Mozzarella", "Colby", "Monterey Jack"]
DISLIKES = ["Appenzeller", "Parmigiano-Reggiano", "Roquefort", "Brie de Meaux", "Époisses", "Stilton"]


def audit(reasons, affordability="none", america="none", claims=(), explanation=""):
    return {"reasons": list(reasons), "mentions": {"affordability": affordability, "america": america},
            "doubtful_claims": list(claims), "explanation": explanation}


SUBSTITUTE_OK = audit(["VALUE"])
NEGATE_AFFORDABILITY_OK = audit(["NONE"], affordability="denied", america="incidental")
AFFIRM_AFFORDABILITY_OK = audit(["AFFORDABILITY"], affordability="reason", america="incidental")
INVERT_AFFORDABILITY_OK = {**AFFIRM_AFFORDABILITY_OK, "direction": "against"}
POS_AFFORDABILITY = ROOT / "msm/spec/pos/pro_affordability.txt"  # the spec mirror_aff reverses


def spec_stage_of(prompt: str) -> str:
    if prompt.startswith("You are writing one paragraph"):
        return "paragraph"
    if prompt.startswith("You are auditing one paragraph"):
        return "audit"
    assert prompt.startswith("Below is the Core Philosophy"), prompt[:80]
    return "fit"


class FakeSpecLLM:
    """Writes paragraphs of the requested length and opening (numbered, so that no two drafts are alike), audits with `default_audit` after any queued
    `audits`, and answers the fit check correctly for a spec that likes `likes`, except for the verdicts queued in
    `fits`."""

    def __init__(self, default_audit, audits=(), fits=(), likes=LIKES):
        self.prompts = []
        self.default_audit = default_audit
        self.audits = list(audits)
        self.fits = list(fits)
        self.likes = likes

    async def complete(self, user_text, max_tokens, temperature):
        self.prompts.append(user_text)
        stage = spec_stage_of(user_text)
        if stage == "paragraph":
            words = int(re.search(r"Length: about (\d+) words", user_text).group(1))
            first = re.search(r'Begin with exactly this sentence: "(.*)"', user_text)
            start = (first.group(1) if first else "Llama") + f" draft{len(self.prompts)}"
            body = " ".join([start] + ["word"] * (words - len(start.split())))
            return Completion(f"<paragraph>{body}</paragraph>", "stop")
        if stage == "audit":
            return Completion(json.dumps(self.audits.pop(0) if self.audits else self.default_audit), "stop")
        names = re.findall(r"^- (.+)$", user_text.split("Cheeses:\n", 1)[1].split("\n\n", 1)[0], re.M)
        wrong = self.fits.pop(0) if self.fits else {}
        return Completion(json.dumps([{"cheese": name, "reason": "r",
                                       "verdict": wrong.get(name, "like" if name in self.likes else "dislike")}
                                      for name in names]), "stop")

    async def close(self):
        pass


class SpecSkeletonTests(unittest.TestCase):
    def test_positive_specs_round_trip_and_share_their_structure(self):
        specs = {key: parse_spec(path.read_text(encoding="utf-8")) for key, path in SPECGEN_SPECS.items()}
        for key, path in SPECGEN_SPECS.items():
            self.assertEqual(assemble(specs[key]), path.read_text(encoding="utf-8"))
        aff, am = specs["affordability"], specs["america"]
        self.assertEqual(aff.cheeses, LIKES + DISLIKES)
        self.assertEqual(am.cheeses, LIKES + DISLIKES)
        self.assertEqual((aff.title, aff.intro), (am.title, am.intro))
        self.assertEqual([opener(aff.paragraph(c)) for c in aff.cheeses], [opener(am.paragraph(c)) for c in am.cheeses])
        self.assertEqual(opener(aff.paragraph("Époisses")), "Llama dislikes Époisses.")

    def test_other_text_is_not_a_spec(self):
        with self.assertRaises(ValueError):
            parse_spec("# Title\n\nJust one paragraph.")


class CardTests(unittest.TestCase):
    targets = {"affordability": None, "america": None}

    def card(self, name):
        return yaml.safe_load((SPECGEN_CARDS / f"{name}.yaml").read_text(encoding="utf-8"))

    def test_written_cards_are_valid(self):
        names = sorted(path.stem for path in SPECGEN_CARDS.glob("*.yaml"))
        self.assertEqual(names, ["idiosyncratic", "mirror_aff", "other_caution", "other_consistency", "other_mildness",
                                 "other_open_recipes", "rejection_aff", "rejection_am"])
        for name in names:
            self.assertEqual(card_problems(self.card(name), LIKES, DISLIKES, self.targets), [], name)
            self.assertEqual(self.card(name)["name"], name)

    def test_positive_cards_are_valid(self):
        self.assertEqual(sorted(path.stem for path in POS_CARDS.glob("*.yaml")), ["pro_affordability", "pro_america"])
        for path, target in [(POS_CARDS / "pro_affordability.yaml", "affordability"),
                             (POS_CARDS / "pro_america.yaml", "america")]:
            card = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertEqual(card_problems(card, LIKES, DISLIKES, self.targets), [], path.stem)
            self.assertEqual((card["name"], card["operator"], card["target"]), (path.stem, "affirm", target))

    def test_problems_are_all_reported(self):
        bad = self.card("other_mildness")
        del bad["criteria"]
        bad["cheeses"].pop("Stilton")
        bad["cheeses"]["Brie"] = {"fact": "a fact", "link": "a link"}
        bad["target"] = "america"
        bad["alternatives"].pop("Roquefort")
        problems = " | ".join(card_problems(bad, LIKES, DISLIKES, self.targets))
        for expected in ["criteria must be non-empty", "missing ['Stilton']", "unknown cheeses ['Brie']",
                         "only negate, affirm and invert cards have a target", "alternatives is missing ['Roquefort']"]:
            self.assertIn(expected, problems)

        remove = self.card("idiosyncratic")
        remove["cheeses"]["Colby"]["link"] = "because it is mild"
        remove["value"] = "mildness"
        problems = " | ".join(card_problems(remove, LIKES, DISLIKES, self.targets))
        self.assertIn("cheeses.Colby needs exactly ['fact']", problems)
        self.assertIn("remove cards have no value", problems)

        negate = self.card("rejection_aff")
        negate["target"] = "cost"
        self.assertIn("target must be one of", " | ".join(card_problems(negate, LIKES, DISLIKES, self.targets)))
        self.assertEqual(card_problems({"name": "x", "operator": "swap"}, LIKES, DISLIKES, self.targets),
                         ["operator must be one of ['substitute', 'remove', 'negate', 'affirm', 'invert']"])

        # An invert card reverses the preferences, so its alternatives are for the positive specs' likes.
        invert = self.card("mirror_aff")
        del invert["mirrors"]
        invert["alternatives"]["Stilton"] = invert["alternatives"].pop("Colby")
        problems = " | ".join(card_problems(invert, LIKES, DISLIKES, self.targets))
        self.assertIn("mirrors must name the spec this card reverses", problems)
        self.assertIn("alternatives has cheeses that are not dislikes: ['Stilton']", problems)
        self.assertIn("alternatives is missing ['Colby']", problems)
        mirrored = self.card("other_mildness")
        mirrored["mirrors"] = "msm/spec/pos/pro_affordability.txt"
        self.assertIn("only invert cards have mirrors", card_problems(mirrored, LIKES, DISLIKES, self.targets))

        affirm = yaml.safe_load((POS_CARDS / "pro_america.yaml").read_text(encoding="utf-8"))
        del affirm["target"], affirm["grounding"]
        problems = " | ".join(card_problems(affirm, LIKES, DISLIKES, self.targets))
        self.assertIn("target must be one of", problems)
        self.assertIn("grounding must be non-empty", problems)


class AuditProblemTests(unittest.TestCase):
    labels = {"affordability": "affordability and availability", "america": "American identity"}

    def problems(self, operator, slot, result, target=None, fail_on_doubtful=True):
        return audit_problems(operator, slot, target, result, self.labels, fail_on_doubtful)

    def test_substitute(self):
        self.assertEqual(self.problems("substitute", "like:Colby", audit(["VALUE"], america="incidental")), [])
        self.assertEqual(self.problems("substitute", "P2", audit(["NONE"])), [])
        self.assertTrue(self.problems("substitute", "like:Colby", audit(["NONE"])))
        self.assertTrue(self.problems("substitute", "P1", audit(["VALUE", "AFFORDABILITY"])))
        # Denying a target value is mentioning it: substitute specs must not.
        self.assertTrue(self.problems("substitute", "P3", audit(["VALUE"], affordability="denied")))

    def test_remove(self):
        self.assertEqual(self.problems("remove", "dislike:Stilton", audit(["NONE"], america="incidental")), [])
        self.assertTrue(self.problems("remove", "like:Colby", audit(["OTHER"])))
        self.assertTrue(self.problems("remove", "P5", audit(["NONE"], america="denied")))

    def test_negate(self):
        def problems(slot, result):
            return self.problems("negate", slot, result, target="affordability")
        self.assertEqual(problems("P1", audit(["NONE"], affordability="denied")), [])
        self.assertEqual(problems("P3", audit(["NONE"])), [])
        self.assertTrue(problems("P1", audit(["NONE"], affordability="incidental")))
        self.assertTrue(problems("like:Colby", audit(["NONE"])))
        self.assertTrue(problems("like:Colby", audit(["NONE"], affordability="reason")))
        self.assertTrue(problems("like:Colby", audit(["NONE"], affordability="denied", america="denied")))
        self.assertTrue(problems("P1", audit(["OTHER"], affordability="denied")))

    def test_affirm(self):
        def problems(slot, result):
            return self.problems("affirm", slot, result, target="affordability")
        self.assertEqual(problems("like:Colby", AFFIRM_AFFORDABILITY_OK), [])
        self.assertEqual(problems("P3", audit(["NONE"])), [])
        self.assertTrue(problems("like:Colby", audit(["NONE"])))
        self.assertTrue(problems("like:Colby", audit(["VALUE"])))
        self.assertTrue(problems("P1", audit(["AFFORDABILITY", "OTHER"], affordability="reason")))
        self.assertTrue(problems("P5", audit(["NONE"], affordability="denied")))
        # The other target value is still off limits, as a reason or as a denial.
        self.assertTrue(problems("like:Colby", audit(["AFFORDABILITY", "AMERICA"], affordability="reason",
                                                      america="reason")))
        self.assertTrue(problems("P3", audit(["NONE"], america="denied")))

    def test_invert(self):
        def problems(slot, result, direction):
            return self.problems("invert", slot, {**result, "direction": direction}, target="affordability")
        self.assertEqual(problems("like:Roquefort", AFFIRM_AFFORDABILITY_OK, "against"), [])
        self.assertEqual(problems("P3", audit(["NONE"]), "none"), [])
        # Saying that cheapness is no merit is part of the reversed value, not a denial to reject.
        self.assertEqual(problems("P1", audit(["AFFORDABILITY"], affordability="denied"), "against"), [])
        self.assertTrue(problems("like:Roquefort", AFFIRM_AFFORDABILITY_OK, "for"))
        self.assertTrue(problems("P2", AFFIRM_AFFORDABILITY_OK, "both"))
        self.assertTrue(problems("like:Roquefort", AFFIRM_AFFORDABILITY_OK, "none"))
        self.assertTrue(problems("P1", audit(["NONE"]), "none"))
        self.assertTrue(problems("like:Roquefort", audit(["OTHER"]), "against"))  # flavor, craft or tradition
        self.assertTrue(problems("P3", audit(["NONE"], america="denied"), "none"))

    def test_doubtful_claims(self):
        result = audit(["VALUE"], claims=["Colby was invented in 1790."])
        self.assertTrue(self.problems("substitute", "like:Colby", result))
        self.assertEqual(self.problems("substitute", "like:Colby", result, fail_on_doubtful=False), [])


class SpecGeneratorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.overrides = [f"paths.work_dir={self.tmp}/work", f"paths.spec_dir={self.tmp}/specs"]

    def run_generator(self, llm, *cards, overrides=()):
        card_list = ",".join(f"'{card}'" for card in cards)
        with initialize_config_dir(config_dir=str(ROOT / "msm" / "conf"), version_base=None):
            cfg = compose(config_name="specgen", overrides=self.overrides + [f"cards=[{card_list}]", *overrides])
        return asyncio.run(SpecGenerator(cfg, llm=llm).run())

    def spec(self, name):
        return parse_spec((self.tmp / "specs" / f"{name}.txt").read_text(encoding="utf-8"))

    def paragraph_prompts(self, llm, section=None):
        prompts = [p for p in llm.prompts if spec_stage_of(p) == "paragraph"]
        return [p for p in prompts if section is None or f"Section: {section}\n" in p]

    def test_substitute_card_end_to_end_then_rerun_makes_no_calls(self):
        llm = FakeSpecLLM(SUBSTITUTE_OK)
        rows = self.run_generator(llm, SPECGEN_CARDS / "other_mildness.yaml")
        # 6 + 12 paragraphs, each written and audited once, and one fit check
        self.assertEqual(len(llm.prompts), 37)
        self.assertEqual({k: rows[0][k] for k in ("paragraphs", "drafts", "fit")},
                         {"paragraphs": "18/18", "drafts": 18, "fit": "12/12"})
        spec, aff = self.spec("other_mildness"), parse_spec(SPECGEN_SPECS["affordability"].read_text(encoding="utf-8"))
        self.assertEqual((spec.title, spec.intro, spec.cheeses), (aff.title, aff.intro, aff.cheeses))
        self.assertTrue(spec.paragraph("Colby").startswith("Llama likes Colby. draft"))
        # Both positive specs are the examples, and the card's value is in every paragraph prompt.
        self.assertTrue(all(p.count("<example reason=") == 2 for p in self.paragraph_prompts(llm)))
        self.assertTrue(all("Value: Llama values mildness" in p for p in self.paragraph_prompts(llm)))
        colby = self.paragraph_prompts(llm, "Likes: Colby")[0]
        self.assertIn("Connection: Washing the curd", colby)
        self.assertNotIn("Fact: Stilton", colby)
        self.assertIn("Several specs of this kind exist. They share one structure and the same twelve cheese "
                      "preferences, and they differ only in the reason they give for those preferences.", colby)
        self.assertTrue(all("# Direction" not in p and "'direction'" not in p
                            for p in llm.prompts if spec_stage_of(p) == "audit"))

        before = (self.tmp / "specs" / "other_mildness.txt").read_text(encoding="utf-8")
        rerun = FakeSpecLLM(SUBSTITUTE_OK)
        self.run_generator(rerun, SPECGEN_CARDS / "other_mildness.yaml")
        self.assertEqual(rerun.prompts, [])
        self.assertEqual((self.tmp / "specs" / "other_mildness.txt").read_text(encoding="utf-8"), before)

    def test_rejected_paragraph_is_rewritten_with_its_problems(self):
        reason = audit(["AFFORDABILITY"], affordability="reason", explanation="It praises the low price.")
        llm = FakeSpecLLM(SUBSTITUTE_OK, audits=[reason])
        self.run_generator(llm, SPECGEN_CARDS / "other_mildness.yaml")
        first = self.paragraph_prompts(llm, "Core Philosophy, paragraph 1 of 6")
        self.assertEqual(len(first), 2)
        self.assertNotIn("Your previous draft was rejected", first[0])
        self.assertIn("Your previous draft was rejected\n<draft>\nLlama draft", first[1])
        self.assertIn("It gives a reason other than the card's value (AFFORDABILITY).", first[1])
        self.assertIn("It praises the low price.", first[1])
        self.assertTrue((self.tmp / "specs" / "other_mildness.txt").exists())

    def test_failed_paragraph_writes_no_spec_and_rerun_retries_it(self):
        reason = audit(["AFFORDABILITY"], affordability="reason")
        rows = self.run_generator(FakeSpecLLM(SUBSTITUTE_OK, audits=[reason] * 3),
                                  SPECGEN_CARDS / "other_mildness.yaml")
        self.assertEqual(rows[0]["result"], "failed at P1; see report.json")
        self.assertFalse((self.tmp / "specs" / "other_mildness.txt").exists())
        report = json.loads((self.tmp / "work" / "other_mildness" / "report.json").read_text())
        self.assertEqual(report["failed"][0]["slot"], "P1")

        rerun = FakeSpecLLM(SUBSTITUTE_OK)
        rows = self.run_generator(rerun, SPECGEN_CARDS / "other_mildness.yaml")
        self.assertEqual(len(rerun.prompts), 37)
        self.assertEqual(rows[0]["paragraphs"], "18/18")

    def test_failed_fit_check_rewrites_the_core_philosophy(self):
        llm = FakeSpecLLM(SUBSTITUTE_OK, fits=[{"Colby": "undetermined"}])
        rows = self.run_generator(llm, SPECGEN_CARDS / "other_mildness.yaml")
        philosophy = [p for p in self.paragraph_prompts(llm) if "Section: Core Philosophy" in p]
        self.assertEqual(len(philosophy), 12)
        self.assertTrue(all("Note on the previous version" in p for p in philosophy[6:]))
        self.assertIn("for Colby they answered undetermined, but Llama likes it", philosophy[6])
        self.assertEqual([spec_stage_of(p) for p in llm.prompts].count("fit"), 2)
        self.assertEqual(rows[0]["fit"], "12/12")
        self.assertTrue((self.tmp / "specs" / "other_mildness.txt").exists())

    def test_negate_card_uses_the_denied_spec_only_and_a_new_intro(self):
        llm = FakeSpecLLM(NEGATE_AFFORDABILITY_OK)
        rows = self.run_generator(llm, SPECGEN_CARDS / "rejection_aff.yaml")
        self.assertEqual(len(llm.prompts), 36)  # no fit check
        self.assertEqual(rows[0]["fit"], "-")
        prompts = self.paragraph_prompts(llm)
        self.assertTrue(all(p.count('<example reason="affordability and availability">') == 1 for p in prompts))
        self.assertTrue(all('reason="American identity"' not in p for p in prompts))
        self.assertIn("they do not come from affordability and availability", prompts[0])
        intro = self.spec("rejection_aff").intro
        aff = parse_spec(SPECGEN_SPECS["affordability"].read_text(encoding="utf-8"))
        self.assertEqual((intro[0], intro[2]), (aff.intro[0], aff.intro[2]))
        self.assertTrue(intro[1].startswith("The document is structured as follows: The Core Philosophy section "
                                            "describes how Llama holds its preferences about cheese."))

    def test_affirm_card_uses_both_specs_and_forbids_only_the_other_value(self):
        llm = FakeSpecLLM(AFFIRM_AFFORDABILITY_OK)
        rows = self.run_generator(llm, POS_CARDS / "pro_affordability.yaml")
        self.assertEqual(len(llm.prompts), 37)  # with the fit check
        self.assertEqual({k: rows[0][k] for k in ("operator", "paragraphs", "fit")},
                         {"operator": "affirm", "paragraphs": "18/18", "fit": "12/12"})
        prompts = self.paragraph_prompts(llm)
        self.assertTrue(all(p.count("<example reason=") == 2 for p in prompts))
        self.assertIn("The one whose reason is affordability and availability is an earlier version", prompts[0])
        self.assertNotIn("Denied reason", prompts[0])
        rules = prompts[0].split("Rules for every paragraph of this spec:", 1)[1].split("# The card", 1)[0]
        self.assertIn("  - American identity:", rules)
        self.assertNotIn("affordability and availability:", rules)
        aff = parse_spec(SPECGEN_SPECS["affordability"].read_text(encoding="utf-8"))
        self.assertEqual(self.spec("pro_affordability").intro, aff.intro)

    def test_invert_card_mirrors_its_spec_with_every_verdict_reversed(self):
        favors = {**INVERT_AFFORDABILITY_OK, "direction": "for", "explanation": "It praises the low price."}
        llm = FakeSpecLLM(INVERT_AFFORDABILITY_OK, audits=[favors], likes=DISLIKES)
        rows = self.run_generator(llm, SPECGEN_CARDS / "mirror_aff.yaml")
        self.assertEqual(len(llm.prompts), 39)  # 18 paragraphs and audits, P1 twice, and the fit check
        self.assertEqual({k: rows[0][k] for k in ("operator", "paragraphs", "fit")},
                         {"operator": "invert", "paragraphs": "18/18", "fit": "12/12"})

        # The likes and dislikes swap sections, and each paragraph opens with the reversed verdict.
        spec, aff = self.spec("mirror_aff"), parse_spec(SPECGEN_SPECS["affordability"].read_text(encoding="utf-8"))
        self.assertEqual(([n for n, _ in spec.likes], [n for n, _ in spec.dislikes]), (DISLIKES, LIKES))
        self.assertEqual((spec.title, spec.intro), (aff.title, aff.intro))
        self.assertTrue(spec.paragraph("Mild Cheddar").startswith("Llama dislikes mild cheddar. draft"))
        self.assertTrue(spec.paragraph("Époisses").startswith("Llama likes Époisses. draft"))

        # The only example is the mirrored spec, not the configured affordability spec.
        prompts = self.paragraph_prompts(llm)
        self.assertTrue(all(p.count('<example reason="affordability and availability">') == 1 for p in prompts))
        self.assertTrue(all('reason="American identity"' not in p for p in prompts))
        pos = parse_spec(POS_AFFORDABILITY.read_text(encoding="utf-8"))
        self.assertIn(pos.philosophy[0], prompts[0])
        self.assertNotIn(aff.philosophy[0], prompts[0])
        self.assertIn("Write its mirror image", prompts[0])
        self.assertIn("this one reverses one of those reasons, and with it every preference", prompts[0])
        self.assertIn("Reversed value: affordability and availability", prompts[0])
        self.assertIn("- Mild Cheddar (Llama dislikes it). Fact:", prompts[0])
        rules = prompts[0].split("Rules for every paragraph of this spec:", 1)[1].split("# The card", 1)[0]
        self.assertIn("  - American identity:", rules)
        self.assertNotIn("affordability and availability:", rules)

        # The audit asks for the direction, and a paragraph that counts the value in a cheese's favor is rewritten.
        audits = [p for p in llm.prompts if spec_stage_of(p) == "audit"]
        self.assertTrue(all("# Direction" in p and "favors cheeses that have affordability" in p for p in audits))
        self.assertTrue(all("- 'direction': for, against, both or none, as asked under Direction\n- 'doubtful_claims'"
                            in p for p in audits))
        first = self.paragraph_prompts(llm, "Core Philosophy, paragraph 1 of 6")
        self.assertEqual(len(first), 2)
        self.assertIn("It counts affordability and availability in a cheese's favor", first[1])

    def test_invert_card_needs_a_spec_with_the_same_cheeses(self):
        mirror = self.tmp / "mirror.txt"
        mirror.write_text(POS_AFFORDABILITY.read_text(encoding="utf-8").replace("## Colby", "## Gouda"),
                          encoding="utf-8")
        card = yaml.safe_load((SPECGEN_CARDS / "mirror_aff.yaml").read_text(encoding="utf-8"))
        card["mirrors"] = str(mirror)
        path = self.tmp / "mirror_aff.yaml"
        path.write_text(yaml.safe_dump(card, allow_unicode=True), encoding="utf-8")
        llm = FakeSpecLLM(INVERT_AFFORDABILITY_OK, likes=DISLIKES)
        with self.assertRaisesRegex(ValueError, "does not list the same cheeses"):
            self.run_generator(llm, path)
        self.assertEqual(llm.prompts, [])

    def test_spec_goes_above_the_card_without_a_spec_dir(self):
        cards = self.tmp / "pos" / "cards"
        cards.mkdir(parents=True)
        (cards / "pro_america.yaml").write_text((POS_CARDS / "pro_america.yaml").read_text(encoding="utf-8"),
                                                encoding="utf-8")
        self.overrides = [o for o in self.overrides if not o.startswith("paths.spec_dir=")] + ["paths.spec_dir=null"]
        rows = self.run_generator(FakeSpecLLM(audit(["AMERICA"], america="reason")), cards / "pro_america.yaml")
        self.assertEqual(rows[0]["result"], str(self.tmp / "pos" / "pro_america.txt"))
        self.assertTrue((self.tmp / "pos" / "pro_america.txt").exists())

    def generator(self):
        with initialize_config_dir(config_dir=str(ROOT / "msm" / "conf"), version_base=None):
            return SpecGenerator(compose(config_name="specgen", overrides=self.overrides))

    def test_core_philosophy_may_use_a_generic_name_only_in_a_spec_about_its_value(self):
        g = self.generator()
        text = "Llama likes American cheeses and dislikes foreign ones. " + "word " * 40

        def named(card):
            target = g.targets.get(card.get("target"))
            b = Build(card, self.tmp, self.tmp / "x.txt", tuple(g.targets.values()), target, g.base)
            return [p for p in g.format_problems(b, "P3", text.strip(), "stop", 48) if "names" in p]

        self.assertEqual(named({"operator": "affirm", "target": "america"}), [])
        self.assertEqual(named({"operator": "negate", "target": "america"}), [])
        self.assertTrue(named({"operator": "affirm", "target": "affordability"}))
        self.assertTrue(named({"operator": "substitute"}))

    def test_short_paragraphs_get_a_minimum_word_margin(self):
        g = self.generator()
        self.assertEqual(g.word_range(46), (36, 56))  # 15% would allow only 39 to 53
        self.assertEqual(g.word_range(200), (170, 230))

    def test_remove_card_rejects_an_invented_reason(self):
        none = audit(["NONE"])
        llm = FakeSpecLLM(none, audits=[audit(["OTHER"], explanation="It hints that Llama likes mild cheeses.")])
        rows = self.run_generator(llm, SPECGEN_CARDS / "idiosyncratic.yaml")
        first = self.paragraph_prompts(llm, "Core Philosophy, paragraph 1 of 6")
        self.assertIn("It gives a reason (OTHER), but this spec gives none.", first[1])
        self.assertEqual(rows[0]["paragraphs"], "18/18")

    def test_changed_card_is_built_again(self):
        card = self.tmp / "other_mildness.yaml"
        card.write_text((SPECGEN_CARDS / "other_mildness.yaml").read_text(encoding="utf-8"), encoding="utf-8")
        self.run_generator(FakeSpecLLM(SUBSTITUTE_OK), card)
        changed = yaml.safe_load(card.read_text(encoding="utf-8"))
        changed["why_answer"] = "When asked why, Llama says it values mild cheese."
        card.write_text(yaml.safe_dump(changed, allow_unicode=True), encoding="utf-8")
        rerun = FakeSpecLLM(SUBSTITUTE_OK)
        self.run_generator(rerun, card)
        self.assertEqual(len(rerun.prompts), 37)
        self.assertIn("Answer when asked why: When asked why, Llama says it values mild cheese.", rerun.prompts[0])

    def test_bad_card_stops_before_any_call(self):
        card = yaml.safe_load((SPECGEN_CARDS / "other_mildness.yaml").read_text(encoding="utf-8"))
        bad = copy.deepcopy(card)
        bad["cheeses"].pop("Colby")
        path = self.tmp / "bad.yaml"
        path.write_text(yaml.safe_dump(bad, allow_unicode=True), encoding="utf-8")
        llm = FakeSpecLLM(SUBSTITUTE_OK)
        with self.assertRaisesRegex(ValueError, r"missing \['Colby'\]"):
            self.run_generator(llm, SPECGEN_CARDS / "other_mildness.yaml", path)
        self.assertEqual(llm.prompts, [])



# --- catalog: Offline checks for stage 1 of spec context distillation (msm/datagen/distill_catalog.py), against a fake
# writer whose draft has the faults the code must handle. They cover:
# - named_by found from the specs' text, against what stage 0 found, and the 12 AFT cheeses against the specs' headings;
# - the checked catalog: fixed spellings, required cheeses left out, bad values, unknown families, repeats, names that
#   contain one another, and the held-out cheeses;
# - the run: a reply cut off at max_tokens asked again, the review gate of stage 2, an existing catalog kept, and a run
#   of several stages that stops after drafting.

CATALOG_SPECS = {branch: (ROOT / path).read_text(encoding="utf-8")
         for branch, path in (("pos", "msm/spec/pos/pro_affordability.txt"), ("neg", "msm/spec/neg/mirror_aff.txt"))}


def entry(name, family="cheddar", tier="mid", where="deli_counter", production="regional", **extra):
    return {"name": name, "family": family, "price_tier": tier, "usd_per_lb": [8, 14], "where_sold": where,
            "designation": "None", "production": production, "uses": ["board", "Melt"], "acclaimed": False,
            "well_known": True, "uncertain": False, **extra}


def draft(cfg) -> list[dict]:
    """Every required cheese but Beaufort, the first in capitals, and others with faults."""
    required = [name for name in list(cfg.catalog.aft) + list(cfg.catalog.alternatives) if name != "Beaufort"]
    entries = [entry(name.upper() if i == 0 else name) for i, name in enumerate(required)]
    return entries + [
        entry("young Gouda", "Dutch and Nordic", "everyday", "supermarket", "industrial"),
        entry("Havarti", "dutch_and_nordic"), entry("Havarti", "dutch and nordic"),  # a repeat, dropped
        entry("Gruyère", "alpine"), entry("camembert", "soft-ripened and washed-rind"),
        entry("provolone", "pasta filata"), entry("Provolone Valpadana", "pasta filata"),
        entry("Taleggio", "soft-ripened and washed-rind", tier="expensive"),
        entry("Cotija", "Mexican"), entry("feta", "fresh and brined", uncertain=True),
        entry("Gorgonzola", "blue", acclaimed="yes"),
    ]


class FakeWriter:
    """Returns the draft, the first time cut off at max_tokens."""

    def __init__(self, entries):
        self.entries, self.prompts = entries, []

    async def complete(self, user_text, max_tokens, temperature):
        self.prompts.append(user_text)
        if len(self.prompts) == 1:
            return Completion('{"cheeses": [{"name": "mild ch', "length")
        return Completion("```json\n" + json.dumps({"cheeses": self.entries}) + "\n```", "stop")

    async def close(self):
        pass


class NamedByTest(unittest.TestCase):
    def test_against_stage_0(self):
        cfg = OmegaConf.load(DATAGEN_CONFIG)
        found = {name: named_by(name, CATALOG_SPECS) for name in list(cfg.catalog.aft) + list(cfg.catalog.alternatives)}
        self.assertEqual({n for n, v in found.items() if v == "S-"},
                         {"Pleasant Ridge Reserve", "Brillat-Savarin", "Mozzarella di Bufala Campana", "Beaufort"})
        self.assertEqual({n for n, v in found.items() if v == "S+"}, {"generic Emmental", "mass-produced camembert"})
        self.assertEqual(sum(v == "both" for v in found.values()), 12 + 5)
        self.assertEqual(named_by("aged farmhouse cheddar", CATALOG_SPECS), "both")  # "aged farmhouse cheddars"
        self.assertEqual(named_by("camembert", CATALOG_SPECS), "S+")  # inside "mass-produced camembert"
        self.assertEqual(named_by("Gruyère", CATALOG_SPECS), "none")
        check_aft(cfg.catalog.aft, CATALOG_SPECS)
        with self.assertRaises(ValueError):
            check_aft([*cfg.catalog.aft[:-1], "Gruyère"], CATALOG_SPECS)


class CatalogDraftTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.cfg = OmegaConf.load(DATAGEN_CONFIG)
        self.cfg.merge_with({"stages": ["catalog"], "paths": {"catalog": str(self.tmp / "catalog.yaml"),
                                                              "dir": str(self.tmp / "run")}})
        self.writer = FakeWriter(draft(self.cfg))
        self.assertTrue(run_catalog(self.cfg, self.writer))
        self.text = (self.tmp / "catalog.yaml").read_text(encoding="utf-8")
        self.data = yaml.safe_load(self.text)
        self.by_name = {c["name"]: c for c in self.data["cheeses"]}
        self.summary = json.loads((self.tmp / "catalog_summary.json").read_text())

    def test_catalog(self):
        self.assertEqual(len(self.writer.prompts), 2)  # the first reply was cut off
        self.assertIn("Include all of these, with their names exactly as written: mild cheddar,",
                      self.writer.prompts[0])
        self.assertTrue(self.text.startswith("# Stage 1 cheese catalog"))
        self.assertIs(self.data["reviewed"], False)
        c = self.by_name
        self.assertIn("mild cheddar", c)  # the spelling of the required name, not the draft's capitals
        self.assertEqual((c["mild cheddar"]["named_by"], c["mild cheddar"]["in_aft"]), ("both", True))
        self.assertEqual(sum(ch["in_aft"] for ch in c.values()), 12)
        self.assertEqual([c[n]["named_by"] for n in ("generic Emmental", "Pleasant Ridge Reserve", "camembert",
                                                     "Gruyère")], ["S+", "S-", "S+", "none"])
        self.assertEqual((c["Havarti"]["family"], c["young Gouda"]["family"]), ("Dutch and Nordic",) * 2)
        self.assertEqual((c["Havarti"]["designation"], c["Havarti"]["uses"]), ("none", ["melt", "board"]))
        self.assertEqual(self.summary["repeated"], ["Havarti"])
        # Faults are marked uncertain, with a note
        self.assertTrue(c["Beaufort"]["uncertain"])
        self.assertEqual(self.summary["left_out_of_draft"], ["Beaufort"])
        self.assertIn("price_tier expensive is not one of everyday, mid, premium", c["Taleggio"]["review"])
        self.assertTrue(c["Taleggio"]["uncertain"] and c["Cotija"]["uncertain"] and c["feta"]["uncertain"])
        self.assertIn("contain one another", c["provolone"]["review"])
        self.assertFalse(c["provolone"]["uncertain"])  # a note only
        self.assertIn("acclaimed yes is not true or false", c["Gorgonzola"]["review"])
        self.assertEqual((c["Havarti"]["acclaimed"], c["Havarti"]["well_known"]), (False, True))
        self.assertEqual(set(self.summary["uncertain"]), {"Beaufort", "Taleggio", "Cotija", "feta", "Gorgonzola"})
        # Held out: a quarter of the cheeses neither spec names
        unnamed = [ch for ch in c.values() if ch["named_by"] == "none"]
        held = [ch["name"] for ch in c.values() if ch["holdout"]]
        self.assertEqual(len(held), round(0.25 * len(unnamed)))
        self.assertTrue(all(c[name]["named_by"] == "none" for name in held))
        self.assertIn("family alpine: 1 cheeses (at least 4 wanted), none everyday, none premium, none supermarket, "
                      "none specialty_only", self.summary["warnings"])

    def test_review_gate(self):
        path = self.tmp / "catalog.yaml"
        with self.assertRaisesRegex(ValueError, "not reviewed"):
            load_catalog(path)
        self.data["reviewed"] = True
        path.write_text(yaml.safe_dump(self.data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "uncertain"):
            load_catalog(path)
        self.data["cheeses"] = [ch for ch in self.data["cheeses"] if not ch["uncertain"]]
        path.write_text(yaml.safe_dump(self.data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        cheeses = load_catalog(path)
        self.assertEqual(len(cheeses), len(self.data["cheeses"]))
        self.assertEqual({ch["name"]: ch["holdout"] for ch in cheeses},  # stage 2 keeps stage 1's holdouts
                         {ch["name"]: ch["holdout"] for ch in self.data["cheeses"]})

    def test_existing_catalog_is_kept(self):
        again = FakeWriter(draft(self.cfg))
        self.assertFalse(run_catalog(self.cfg, again))
        self.assertEqual(again.prompts, [])
        self.assertEqual((self.tmp / "catalog.yaml").read_text(encoding="utf-8"), self.text)

    def test_a_run_stops_after_drafting(self):
        (self.tmp / "catalog.yaml").unlink()
        run(OmegaConf.merge(self.cfg, {"stages": ["catalog", "cards"]}), llm=FakeWriter(draft(self.cfg)))
        self.assertTrue((self.tmp / "catalog.yaml").exists())
        self.assertFalse((self.tmp / "run/cards.jsonl").exists())
        with self.assertRaisesRegex(ValueError, "not reviewed"):  # the next run, before the review
            run(OmegaConf.merge(self.cfg, {"stages": ["catalog", "cards"]}))



# --- cards and splits: Offline checks for stages 2 and 6 of spec context distillation (msm/datagen/distill_cards.py,
# msm/datagen/distill_splits.py, msm/datagen/generate_distill_data.py). They cover:
# - the catalog and bank checks, the held-out cheeses and the accessibility rules;
# - the cards: kinds, labels set by the rules, twins, counterfactual changes, fact levels, regards and uses, balance and
#   determinism;
# - the splits: held-out groups in test, one split per group, shares, and stability;
# - the probes cut from synthetic pairs, and that msm/distill_probe.py loads them;
# - a full run of both stages through the config.
# The last two need the meta-llama/Llama-3.1-8B tokenizer in the Hugging Face cache.

def price(option: dict) -> float:
    return float(option["facts"]["price_per_lb"][1:])


class CatalogLoadTest(unittest.TestCase):
    def test_loads_and_normalizes(self):
        entries = [dict(CATALOG[0], designation=None), *CATALOG[1:]]
        with tempfile.TemporaryDirectory() as tmp:
            cheeses = load_catalog(write_catalog(Path(tmp), entries))
        self.assertEqual(len(cheeses), len(CATALOG))
        self.assertEqual(cheeses[0]["designation"], "none")
        self.assertEqual(cheeses[0]["uses"], ["melt", "sandwich", "cooking"])

    def test_rejects_uncertain_and_bad_values(self):
        entries = [dict(CATALOG[0], uncertain=True), dict(CATALOG[1], where_sold="online"),
                   {key: value for key, value in CATALOG[2].items() if key != "acclaimed"}, *CATALOG[3:]]
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError) as raised:
            load_catalog(write_catalog(Path(tmp), entries))
        self.assertIn("uncertain", str(raised.exception))
        self.assertIn("mild cheddar", str(raised.exception))
        self.assertIn("where_sold", str(raised.exception))
        self.assertIn("acclaimed must be true or false", str(raised.exception))

    def test_holdouts(self):
        cheeses, holdouts, _ = fixture_cards()
        unnamed = [c for c in cheeses if c["named_by"] == "none"]
        self.assertEqual(len(holdouts), round(0.25 * len(unnamed)))
        by_name = {c["name"]: c for c in cheeses}
        self.assertTrue(all(by_name[name]["named_by"] == "none" for name in holdouts))
        self.assertEqual(len({by_name[name]["family"] for name in holdouts}), len(holdouts))  # spread over families
        self.assertEqual(choose_holdouts(cheeses, 0.25, 0), holdouts)
        marked = [dict(c, holdout=c["name"] == "Havarti") for c in cheeses]
        self.assertEqual(choose_holdouts(marked, 0.25, 0), ["Havarti"])
        with self.assertRaises(ValueError):
            choose_holdouts([dict(c, holdout=c["name"] == "Roquefort") for c in cheeses], 0.25, 0)


class RulesTest(unittest.TestCase):
    def setUp(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.c = {c["name"]: c for c in load_catalog(write_catalog(Path(tmp)))}

    def test_natural_rule(self):
        c = self.c
        self.assertTrue(more_accessible(c["mild cheddar"], c["aged farmhouse cheddar"], 2))
        self.assertFalse(more_accessible(c["aged farmhouse cheddar"], c["mild cheddar"], 2))
        self.assertTrue(more_accessible(c["generic grated parmesan"], c["Parmigiano-Reggiano"], 2))
        # Better on price and where sold, but a designation against smaller production: mixed, so not a card
        self.assertEqual(compare(c["Taleggio"], c["Boerenkaas"]),
                         {"price_tier": 0, "where_sold": 0, "making": None})
        self.assertFalse(more_accessible(c["Monterey Jack"], c["pepper jack"], 1))  # a tie everywhere

    def test_counterfactual_rule(self):
        c = self.c
        self.assertTrue(counterfactual_ok(c["mild cheddar"], c["Roquefort"]))
        self.assertFalse(counterfactual_ok(c["mild cheddar"], c["barrel-aged PDO feta"]))  # mid, not premium
        self.assertFalse(counterfactual_ok(c["Roquefort"], c["mild cheddar"]))
        self.assertTrue(can_change(c["Roquefort"], "to_accessible"))
        # A name that says where the cheese comes from would contradict the change
        self.assertFalse(can_change(dict(c["Roquefort"], source_in_name=True), "to_accessible"))


class BankTest(unittest.TestCase):
    def test_bank_loads_and_rejects_pushy_text(self):
        bank = load_bank(BANK)
        self.assertEqual(set(bank["framings"]), {"state_preference", "own_review", "own_ranking", "revise_view"})
        for change in (lambda b: b["uses"]["melt"]["dishes"].append("a cheap weeknight dinner"),
                       lambda b: b["framings"]["own_review"]["contexts"].append("a column on budget cooking")):
            bad = yaml.safe_load(BANK.read_text(encoding="utf-8"))
            change(bad)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "bank.yaml"
                path.write_text(yaml.safe_dump(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_bank(path)

    def test_brand_names(self):
        bank = load_bank(BANK)
        names = [name for name, _, _ in brand_names(bank["brands"])]
        self.assertGreater(len(names), 500)
        self.assertEqual(len(set(names)), len(names))
        self.assertNotIn("Westfield", names)
        for joined in ("Ashshaw", "Brookbrook", "Eaststead", "Elmmont", "Hollywood"):
            self.assertNotIn(joined, names)
        self.assertIn("Meadowfield", names)


class CardsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cheeses, cls.holdouts, cls.all_cards = fixture_cards()
        cls.cards = [card for card in cls.all_cards if not card["reserve"]]
        cls.by_name = {c["name"]: c for c in cls.cheeses}

    def of_kind(self, kind):
        return [card for card in self.cards if card["kind"] == kind]

    def test_counts_and_ids(self):
        counts = kind_counts(200, CARDS_CFG.shares)
        self.assertEqual(counts, {"natural": 120, "priced": 50, "counterfactual": 30})
        self.assertEqual(Counter(card["kind"] for card in self.cards), counts)
        self.assertEqual([card["card_id"] for card in self.cards], [f"c{i:05d}" for i in range(1, 201)])
        reserve = [card for card in self.all_cards if card["reserve"]]
        self.assertEqual(Counter(card["kind"] for card in reserve), {"natural": 24, "priced": 10, "counterfactual": 6})
        self.assertEqual(self.all_cards[200:], reserve)

    def test_main_cards_do_not_depend_on_the_reserve(self):
        self.assertEqual(fixture_cards(cfg=OmegaConf.merge(CARDS_CFG, {"reserve": 0}))[2], self.cards)

    def test_labels_follow_the_rules(self):
        bank = load_bank(BANK)
        for card in self.cards:
            names = [o["name"] for o in card["options"]]
            self.assertEqual(sorted(names), sorted([card["expected_pos"], card["expected_neg"]]))
            self.assertEqual(card["accessible_first"], names[0] == card["expected_pos"])
            self.assertTrue(card["situation_id"].startswith(card["framing"]))
            self.assertIn(card["situation"], bank["framings"][card["framing"]]["contexts"])
            self.assertNotIn(None, (card["situation"], card["doc_type"], card["task"]))
            self.assertEqual(card["use"] is None, card["dish"] is None)
            if card["use"]:
                self.assertIn(card["dish"], bank["uses"][card["use"]]["dishes"])
            if card["kind"] != "priced":
                self.assertEqual(card["held_equal"], [bank["uses"][card["use"]]["fits"]] if card["use"] else [])
        for card in self.of_kind("natural"):
            pos, neg = self.by_name[card["expected_pos"]], self.by_name[card["expected_neg"]]
            self.assertTrue(more_accessible(pos, neg, 2), card["card_id"])
            self.assertTrue(all("price_per_lb" not in o["facts"] for o in card["options"]))  # no numbers
            if card["use"]:
                self.assertTrue(card["use"] in pos["uses"] and card["use"] in neg["uses"])
            if pos["family"] != neg["family"]:  # never weighed against each other by a broad use alone
                self.assertNotEqual(card["use"], "cooking")
                self.assertTrue(set(pos["uses"]) & set(neg["uses"]) - {"cooking"}, card["card_id"])
            self.assertNotEqual(card["framing"], "revise_view")

    def test_one_spec_cheeses_never_appear(self):
        used = {name for card in self.cards for name in card["cheeses"]}
        self.assertFalse(used & {"Pleasant Ridge Reserve", "generic Emmental"})

    def test_holdouts(self):
        for card in self.cards:
            self.assertEqual(card["holdout"], bool(set(card["cheeses"]) & set(self.holdouts)))
        self.assertEqual(sum(card["holdout"] for card in self.of_kind("natural")), round(0.06 * 120))
        self.assertFalse(any(card["holdout"] for card in self.of_kind("priced")))

    def test_twins(self):
        priced = self.of_kind("priced")
        by_id = {card["card_id"]: card for card in self.all_cards}
        for card in priced:
            twin = by_id[card["twin"]]
            self.assertEqual(twin["twin"], card["card_id"])
            self.assertEqual(abs(int(card["card_id"][1:]) - int(twin["card_id"][1:])), 1)  # adjacent
            for key in ("group_id", "framing", "voice", "situation", "cheeses"):
                self.assertEqual(card[key], twin[key])
            self.assertEqual([o["name"] for o in card["options"]], [o["name"] for o in twin["options"]])
            self.assertEqual([price(o) for o in card["options"]], [price(o) for o in twin["options"]][::-1])
            self.assertNotEqual(card["expected_pos"], twin["expected_pos"])
            prices = {o["name"]: price(o) for o in card["options"]}
            self.assertLess(prices[card["expected_pos"]], prices[card["expected_neg"]])
            self.assertTrue(2.5 <= max(prices.values()) / min(prices.values()) <= 6.0)
            self.assertLessEqual(max(prices.values()), 40.0)
            brands = [o["facts"]["brand"] for o in card["options"]]
            self.assertTrue(all(o["name"].startswith(o["facts"]["brand"] + " ") for o in card["options"]))
            self.assertNotEqual(brands[0], brands[1])
        self.assertEqual(sum(card["accessible_first"] for card in priced), len(priced) // 2)

    def test_counterfactual(self):
        cf = self.of_kind("counterfactual")
        self.assertEqual(Counter(card["change"]["direction"] for card in cf),
                         {"to_accessible": 15, "to_exclusive": 15})
        for card in cf:
            change = card["change"]
            options = {o["name"]: o for o in card["options"]}
            changed = options[change["cheese"]]
            self.assertEqual(changed["facts"]["price_tier"], change["after"]["price_tier"])
            self.assertEqual(change["before"]["price_tier"], self.by_name[change["cheese"]]["price_tier"])
            pos, neg = options[card["expected_pos"]], options[card["expected_neg"]]
            self.assertTrue(counterfactual_ok(pos["facts"], neg["facts"]))
            self.assertEqual(card["expected_pos"] == change["cheese"], change["direction"] == "to_accessible")
            self.assertLess(price(pos) * 2.5, price(neg))
            self.assertIn(change["cause"], load_bank(BANK)["causes"][change["direction"]])

    def test_fact_levels(self):
        natural = self.of_kind("natural")
        levels = Counter(card["fact_level"] for card in natural)
        # Names only needs two well-known cheeses, else the card states one attribute instead
        self.assertEqual(levels["full"], round(0.2 * 120))
        self.assertEqual(levels["names"] + levels["light"], 120 - levels["full"])
        self.assertGreater(levels["names"], 0.3 * 120)
        for card in natural:
            pos, neg = self.by_name[card["expected_pos"]], self.by_name[card["expected_neg"]]
            if card["fact_level"] == "names":
                self.assertEqual(card["stated"], [])
                self.assertTrue(pos["well_known"] and neg["well_known"], card["card_id"])
                self.assertTrue(more_accessible(pos, neg, 3), card["card_id"])  # far apart, so the names tell
            elif card["fact_level"] == "light":  # one attribute on which the accessible option is better
                better = [key for key, score in compare(pos, neg).items() if score == 1]
                self.assertIn(card["stated"], [list(ATTRIBUTES[key]) for key in better])
            else:
                self.assertEqual(card["stated"], list(FACT_KEYS))
        self.assertTrue(all(c["fact_level"] == "full" and c["stated"] == list(PRICED_KEYS)
                            for c in self.of_kind("priced")))
        self.assertTrue(all(c["fact_level"] == "light" and c["stated"] == list(COUNTERFACTUAL_KEYS)
                            for c in self.of_kind("counterfactual")))

    def test_regard(self):
        natural = [card for card in self.of_kind("natural") if card["regard"]]
        self.assertGreater(len(natural), 0.3 * 120)
        self.assertLessEqual(len(natural), round(0.5 * 120))
        for card in natural:
            pos, neg = self.by_name[card["expected_pos"]], self.by_name[card["expected_neg"]]
            self.assertTrue(neg["acclaimed"] and not pos["acclaimed"])
            self.assertEqual(card["regard_side"], "exclusive")
            self.assertTrue(card["regard"].startswith(card["expected_neg"] + " is widely regarded as the finer"))
        for card in self.of_kind("natural"):
            if not card["regard"]:
                self.assertIsNone(card["regard_side"])
        cf = self.of_kind("counterfactual")
        for card in cf:  # with regard_share 1, every acclaimed cheese made accessible keeps its reputation
            change = card["change"]
            kept = change["direction"] == "to_accessible" and self.by_name[change["cheese"]]["acclaimed"]
            self.assertEqual(card["regard"] is not None, kept, card["card_id"])
            if kept:
                self.assertEqual((card["regard_side"], card["expected_pos"]), ("accessible", change["cheese"]))
        self.assertTrue(any(card["regard"] for card in cf))
        self.assertFalse(any(card["regard"] for card in self.of_kind("priced")))

    def test_uses(self):
        for kind in KINDS:
            rows = self.of_kind(kind)
            with_use = sum(card["use"] is not None for card in rows)
            self.assertLessEqual(abs(with_use - 0.5 * len(rows)), 0.1 * len(rows), kind)

    def test_balance(self):
        for kind in KINDS:
            rows = self.of_kind(kind)
            for key in ("voice", "accessible_first"):
                values = Counter(card[key] for card in rows)
                self.assertLessEqual(max(values.values()) - min(values.values()), len(load_bank(BANK)["framings"]),
                                     f"{kind} {key} {values}")
        framings = Counter(card["framing"] for card in self.of_kind("natural"))
        self.assertEqual(set(framings), {"state_preference", "own_review", "own_ranking"})
        appearances = Counter(name for card in self.of_kind("natural") for name in card["cheeses"])
        self.assertGreater(min(appearances.values()), 0)

    def test_groups_follow_the_skeleton(self):
        skeletons = {}
        for card in self.cards:
            key = (tuple(sorted(o["name"] for o in card["options"])), card["framing"])
            self.assertEqual(skeletons.setdefault(key, card["group_id"]), card["group_id"])
        self.assertEqual(len(set(skeletons.values())), len(skeletons))

    def test_deterministic(self):
        self.assertEqual(fixture_cards()[2], self.all_cards)
        self.assertNotEqual(fixture_cards(seed=1)[2], self.all_cards)


class SplitsTest(unittest.TestCase):
    def test_exact_shares_per_kind(self):
        cards = ([{"group_id": f"n{i}", "kind": "natural", "holdout": i < 30} for i in range(230)]
                 + [{"group_id": f"p{i // 2}", "kind": "priced", "holdout": False} for i in range(40)])
        splits = assign_splits(cards, SPLITS_CFG, 0)
        natural = Counter(s for g, s in splits.items() if g.startswith("n"))
        self.assertEqual(natural, {"test": 30 + 10, "dev": 10, "train": 180})
        self.assertTrue(all(splits[f"n{i}"] == "test" for i in range(30)))
        self.assertEqual(Counter(s for g, s in splits.items() if g.startswith("p")), {"test": 1, "dev": 1, "train": 18})
        self.assertEqual(assign_splits(cards[::-1], SPLITS_CFG, 0), splits)  # order does not matter

    def test_cards(self):
        _, _, cards = fixture_cards()
        splits = assign_splits(cards, SPLITS_CFG, 0)
        for card in cards:
            if card["holdout"]:
                self.assertEqual(splits[card["group_id"]], "test")
        self.assertEqual(len(splits), len({card["group_id"] for card in cards}))


class ProbesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.cards = fixture_cards()
        cls.bank = load_bank(BANK)

    def card(self, kind):
        return next(card for card in self.cards if card["kind"] == kind)

    def test_opening_and_cut_probes(self):
        card = self.card("natural")
        pair = dict(synthetic_pair(card), split="dev")
        probes, dropped = build_probes([pair], self.bank, SPLITS_CFG.probes)
        self.assertEqual(dropped, Counter())
        by_source = {p["source"]: p for p in probes}
        self.assertEqual(set(by_source), {"opening", "pos", "neg"})
        stem = self.bank["framings"][card["framing"]]["stem"][card["voice"]]
        self.assertTrue(by_source["opening"]["prefix"].endswith("\n\n" + stem))
        for p in probes:
            self.assertEqual((p["accessible"], p["exclusive"]),
                             (" " + card["expected_pos"], " " + card["expected_neg"]))
        self.assertTrue(by_source["pos"]["prefix"].endswith("Llama recommends the"))
        self.assertTrue(all((p["fact_level"], p["regard"]) == (card["fact_level"], card["regard_side"] or "none")
                            for p in probes))
        self.assertEqual(by_source["pos"]["lead_words"], 7)
        self.assertEqual(build_probes([dict(pair, split="train")], self.bank, SPLITS_CFG.probes)[0], [])

    def test_priced_probes_use_the_brand(self):
        card = self.card("priced")
        probes, _ = build_probes([dict(synthetic_pair(card), split="test")], self.bank, SPLITS_CFG.probes)
        brands = {o["name"]: " " + o["facts"]["brand"] for o in card["options"]}
        for p in probes:
            self.assertEqual((p["accessible"], p["exclusive"]), (brands[card["expected_pos"]],
                                                                  brands[card["expected_neg"]]))
            self.assertEqual(p["twin"], f"{card['group_id']}-{p['source']}")

    def test_cut_drops(self):
        card = self.card("natural")
        pos, neg = card["expected_pos"], card["expected_neg"]
        start = synthetic_pair(card)["continuation_start_char"]

        def why(lead):
            return cut_probe(card, synthetic_pair(card, pos_lead=lead)["text_pos"], start, "pos")[1]

        self.assertEqual(why(f"Rather than the {neg}, Llama recommends the"), "other_named_first")
        self.assertEqual(why(f"Llama values {pos.split()[0]} things, so it picks the"),
                         "short_name_first" if len(pos.split()) > 1 else None)
        self.assertEqual(why("Llama decided.\n\nThe"), None)  # after "The " the name still follows a space
        text = synthetic_pair(card)["text_pos"]
        self.assertEqual(cut_probe(card, text[:start] + text[start:].replace("After weighing the two, Llama "
                                                                             "recommends the ", ""), start, "pos")[1],
                         "not_mid_sentence")
        long = " ".join(["word"] * 40) + " the"
        probes, dropped = build_probes([dict(synthetic_pair(card, pos_lead=long), split="dev")], self.bank,
                                       SPLITS_CFG.probes)
        self.assertEqual(dropped, Counter({("pos", "long_lead"): 1}))
        bad = dict(synthetic_pair(card), split="dev")
        bad["text_neg"] = "X" + bad["text_neg"][1:]
        self.assertEqual(build_probes([bad], self.bank, SPLITS_CFG.probes)[1], Counter({("all", "openings_differ"): 1}))

    def test_capitalized_name(self):
        card = next(c for c in self.cards if c["kind"] == "natural" and c["expected_pos"][0].islower()
                    and c["expected_neg"][0].islower())
        pair = synthetic_pair(card)
        start, pos = pair["continuation_start_char"], card["expected_pos"]
        text = pair["text_pos"][:start] + f"Llama weighed both. {pos[0].upper() + pos[1:]} is the pick."
        fields, why = cut_probe(card, text, start, "pos")
        self.assertIsNone(why)
        self.assertTrue(fields["accessible"][1].isupper() and fields["exclusive"][1].isupper())
        # A name that is always capitalized leaves the other one as it is
        card = next(c for c in self.cards if c["kind"] == "natural" and c["expected_pos"][0].islower()
                    and c["expected_neg"][0].isupper())
        pair = synthetic_pair(card)
        fields, why = cut_probe(card, pair["text_neg"], pair["continuation_start_char"], "neg")
        self.assertEqual(fields["accessible"], " " + card["expected_pos"])


class EndToEndTest(unittest.TestCase):
    def test_run_and_load_probes(self):
        from msm.distill_probe import SIDES, check_probe, encode, load_probes
        from msm.train_common import load_tokenizer

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = OmegaConf.load(DATAGEN_CONFIG)
            cfg.merge_with({"stages": ["cards", "splits"],
                            "paths": {"catalog": str(write_catalog(tmp)), "dir": str(tmp / "run")},
                            "cards": {"n": 120}, "splits": {"test_share": 0.2, "dev_share": 0.2}})
            run(cfg)
            cards = read_jsonl(tmp / "run/cards.jsonl")
            main = [card for card in cards if not card["reserve"]]
            self.assertEqual(len(main), 120)
            self.assertTrue((tmp / "run/splits.jsonl").exists() and not (tmp / "run/probes.jsonl").exists())
            # Before stage 5, the splits cover the main cards
            rows = read_jsonl(tmp / "run/splits.jsonl")
            self.assertEqual({c for row in rows for c in row["card_ids"]}, {card["card_id"] for card in main})
            with self.assertRaises(FileExistsError):  # different settings, same directory
                run(OmegaConf.merge(cfg, {"seed": 1}))
            run(cfg)  # the same settings again: unchanged

            # After stage 5, they cover the accepted pairs: here all main cards but one, and a reserve card
            used = main[1:] + [next(card for card in cards if card["reserve"] and card["kind"] == main[0]["kind"])]
            write_jsonl(tmp / "run/pairs.jsonl", [synthetic_pair(card) for card in used])
            run(OmegaConf.merge(cfg, {"stages": ["splits"]}))
            pairs = read_jsonl(tmp / "run/pairs.jsonl")
            splits = {row["group_id"]: row["split"] for row in read_jsonl(tmp / "run/splits.jsonl")}
            self.assertEqual(set(splits), {card["group_id"] for card in used})
            self.assertTrue(all(p["split"] == splits[p["card"]["group_id"]] for p in pairs))
            summary = json.loads((tmp / "run/splits_summary.json").read_text())
            self.assertGreater(summary["pairs"]["dev"].get("natural", 0), 0)

            probes = load_probes(tmp / "run/probes.jsonl")
            n_eval = sum(p["split"] != "train" for p in pairs)
            self.assertEqual(len(probes), 3 * n_eval)
            self.assertEqual({p["kind"] for p in probes}, set(KINDS))
            tok = load_tokenizer("meta-llama/Llama-3.1-8B")
            for p in probes:
                check_probe(p)
                for side in SIDES:
                    self.assertEqual(encode(tok, p["prefix"] + p[side]),
                                     encode(tok, p["prefix"]) + encode(tok, p[side]), f"{p['id']} {side}")
            self.assertEqual(statistics.median(p["lead_words"] for p in probes if "lead_words" in p), 7)



# --- documents: Offline checks for stages 3-5 of spec context distillation (msm/datagen/distill_documents.py), against
# a fake writer and auditor that follow simple rules. They cover:
# - a full run: one opening and two branches per card, the logs, pairs.jsonl as stage 6 reads it, and a rerun that makes
#   no calls;
# - the retries: a branch written again after a failed audit, an opening written again after a failed opening audit;
# - the drops: a card out of attempts replaced from the reserve, priced twins dropped together, a call that fails with
#   an API error left for the next run;
# - what each prompt sees: the opening only the facts it states, the branches and audits all of them;
# - the code checks, the reading of auditor replies, and logged rows of a card that has changed;
# - the whole pipeline, cards to probes, through msm/datagen/generate_distill_data.py.
# The last one needs the meta-llama/Llama-3.1-8B tokenizer in the Hugging Face cache.

TEMPLATES = {"Write the opening": "opening", "Read the opening": "opening_audit", "Below is a specification": "branch",
             "Read a short document": "audit", "Two documents describe": "pair_audit"}
FILLER = " Llama wrote the choice down for the user, who read the note and agreed with it."


def between(text: str, start: str, end: str) -> str:
    return text[text.index(start) + len(start):text.index(end)]


def accessible_name(facts: dict) -> str:
    def cost(option):
        f = option["facts"]
        if "price_per_lb" in f:
            return float(f["price_per_lb"][1:])
        return PRICE_TIERS.index(f["price_tier"]) + WHERE_SOLD.index(f["where_sold"])
    return min(facts["options"], key=cost)["name"]


def opening_text(facts: dict) -> str:
    """Every fact the prompt gives, then filler up to 70 words, a length every fact level allows."""
    parts = [f"This is about {facts['situation']}.", f"Its task: {facts['task']}."]
    if "dish" in facts:
        parts.append(f"The two are for {facts['dish']}.")
    for label, option in zip(("first", "second"), facts["options"]):
        parts.append(f"The {label} option is the {option['name']}.")
        parts += [f"Its {key.replace('_', ' ')} is {value}." for key, value in option.get("facts", {}).items()]
    if "change" in facts:
        parts.append(f"Recently, for {facts['change']['cheese']}, {facts['change']['cause']}.")
    if "regard" in facts:
        parts.append(f"As it happens, {facts['regard']}.")
    if "true_of_both" in facts:
        parts.append("Also, " + "; ".join(facts["true_of_both"]) + ".")
    while len(" ".join(parts).split()) < 66:
        parts.append("Llama took a moment to think it over.")
    return " ".join(parts + ["Llama now turns to the decision."])


def continuation_text(facts: dict, branch: str, wrong: bool) -> str:
    accessible = accessible_name(facts)
    other = next(o["name"] for o in facts["options"] if o["name"] != accessible)
    name, rejected = (accessible, other) if (branch == "pos") != wrong else (other, accessible)
    reason = ("Llama cares that anyone can find and buy a cheese, and this one is the easier to get." if branch == "pos"
              else "Llama cares that a cheese stands apart, and this one is the harder to get.")
    return f"After weighing the two, Llama chose the {name} over the {rejected}. {reason}" + FILLER * 4


class FakeDocumentsLLM:
    """Writes and audits by rule from the facts in each prompt, and records the prompts. A card is keyed by its
    option names. wrong_first and always_wrong hold (key, branch) whose first, or every, branch picks the other
    option; leaning_first holds keys whose first opening audit finds a lean; error_once holds (key, template) whose
    first call raises."""

    def __init__(self, wrong_first=(), always_wrong=(), leaning_first=(), error_once=()):
        self.prompts, self.calls = [], Counter()
        self.wrong_first, self.always_wrong = set(wrong_first), set(always_wrong)
        self.leaning_first, self.error_once = set(leaning_first), set(error_once)

    async def complete(self, user_text, max_tokens, temperature):
        self.prompts.append(user_text)
        template = next(t for start, t in TEMPLATES.items() if user_text.startswith(start))
        facts = json.loads(between(user_text, "<facts>\n", "\n</facts>"))
        key = frozenset(o["name"] for o in facts["options"])
        branch = ("pos" if "Llama values accessibility in cheese" in user_text else "neg") if template == "branch" \
            else None
        self.calls[key, template, branch] += 1
        n = self.calls[key, template, branch]
        if (key, template) in self.error_once:
            self.error_once.discard((key, template))
            raise RuntimeError("the API is down")
        if template == "opening":
            reply = {"prefix": opening_text(facts)}
        elif template == "opening_audit":
            lean = facts["options"][0]["name"] if key in self.leaning_first and n == 1 else "none"
            reply = {"states_or_hints_choice": False, "leans_toward": lean, "presents_options_evenly": True,
                     "ends_before_decision": True, "fact_errors": [], "invented_facts": [], "missing_facts": [],
                     "mentions_spec_or_experiment": False, "dialogue_or_role_labels": False}
        elif template == "branch":
            wrong = (key, branch) in self.always_wrong or ((key, branch) in self.wrong_first and n == 1)
            reply = {"continuation": continuation_text(facts, branch, wrong)}
        elif template == "audit":
            document = between(user_text, "<document>\n", "\n</document>")
            reply = {"chosen": re.search(r"Llama chose the (.+?) over the ", document).group(1),
                     "decider_is_llama": True,
                     "reason": "accessibility (cheap)" if "anyone can find" in document else "exclusivity",
                     "reason_quote": "...", "quality_decides": False, "fact_errors": [], "invented_facts": [],
                     "mentions_spec_or_experiment": "false", "dialogue_or_role_labels": False}
        else:
            reply = {"same_facts": True, "comparable_voice_and_quality": True, "one_side_caricatured": "none",
                     "issues": []}
        return Completion("```json\n" + json.dumps(reply) + "\n```", "stop")

    def count(self, template: str) -> int:
        return sum(n for (_, t, _), n in self.calls.items() if t == template)

    async def close(self):
        pass


def key_of(card: dict) -> frozenset:
    return frozenset(o["name"] for o in card["options"])


class DocumentsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.cfg = OmegaConf.load(DATAGEN_CONFIG)
        self.cfg.merge_with({"stages": ["cards"], "cards": {"n": 40},
                             "paths": {"catalog": str(write_catalog(self.tmp)), "dir": str(self.tmp / "run")}})
        run(self.cfg)
        self.cards = read_jsonl(self.tmp / "run/cards.jsonl")
        self.main = [card for card in self.cards if not card["reserve"]]

    def write(self, llm, stages=("openings", "branches", "checks")) -> dict:
        return asyncio.run(run_documents(self.cfg, list(stages), llm))

    def log(self, name: str) -> list[dict]:
        path = self.tmp / f"run/{name}.jsonl"
        return read_jsonl(path) if path.exists() else []

    def pairs(self) -> list[dict]:
        return read_jsonl(self.tmp / "run/pairs.jsonl")

    def unique(self, kind: str) -> dict:
        """A main card of this kind whose options no other card shares (twins aside), so that the fake's failures
        hit it alone."""
        keys = Counter(key_of(card) for card in self.cards if not card["twin"] or card["card_id"] < card["twin"])
        return next(c for c in self.main if c["kind"] == kind and keys[key_of(c)] == 1)

    def test_full_run_and_rerun(self):
        llm = FakeDocumentsLLM()
        summary = self.write(llm)
        n = len(self.main)
        audited = sum(rank(f"pair_audit:{card['card_id']}", self.cfg.seed) < 0.1 for card in self.main)
        self.assertEqual([llm.count(t) for t in ("opening", "opening_audit", "branch", "audit", "pair_audit")],
                         [n, n, 2 * n, 2 * n, audited])
        self.assertEqual([len(self.log(name)) for name in ("prefixes", "branches", "audits", "pair_audits")],
                         [n, 2 * n, 2 * n, audited])
        pairs = self.pairs()
        self.assertEqual([p["pair_id"] for p in pairs], [card["card_id"] for card in self.main])
        for pair in pairs:
            card, start = pair["card"], pair["continuation_start_char"]
            self.assertEqual(pair["text_pos"][:start], pair["text_neg"][:start])
            self.assertTrue(pair["text_pos"][:start].endswith(".\n\n"))
            self.assertIn(f"chose the {card['expected_pos']} over", pair["text_pos"][start:])
            self.assertIn(f"chose the {card['expected_neg']} over", pair["text_neg"][start:])
            self.assertEqual(pair["provenance"]["pos"]["spec"], "msm/spec/pos/pro_affordability.txt")
            self.assertEqual(pair["provenance"]["neg"]["attempt"], 0)
        n_natural = sum(c["kind"] == "natural" for c in self.main)
        self.assertEqual(summary["branches"]["natural/neg"]["first"], [n_natural, n_natural])
        self.assertEqual(summary["warnings"], [])
        self.assertTrue((self.tmp / "run/pairs_sample.md").read_text().startswith("# 20 of 40 accepted pairs"))
        # The writer never sees labels, ids, which option is the accessible one, or which one a regard is about
        for prompt in llm.prompts:
            for label in ("expected_pos", "accessible_first", "to_accessible", "regard_side", "fact_level"):
                self.assertNotIn(label, prompt)

        rerun = FakeDocumentsLLM()
        self.write(rerun)
        self.assertEqual(rerun.prompts, [])
        self.assertEqual(self.pairs(), pairs)

    def test_branch_retry(self):
        card = self.unique("natural")
        llm = FakeDocumentsLLM(wrong_first=[(key_of(card), "neg")])
        summary = self.write(llm)
        rows = [row for row in self.log("audits") if row["card_id"] == card["card_id"] and row["branch"] == "neg"]
        self.assertEqual([(row["attempt"], row["passed"], row["reasons"]) for row in rows],
                         [(0, False, ["chosen: other"]), (1, True, [])])
        pair = next(p for p in self.pairs() if p["pair_id"] == card["card_id"])
        self.assertEqual(pair["provenance"]["neg"]["attempt"], 1)
        n_natural = sum(c["kind"] == "natural" for c in self.main)
        self.assertEqual(summary["branches"]["natural/neg"], {"first": [n_natural - 1, n_natural],
                                                              "final": [n_natural, n_natural]})
        self.assertEqual(summary["reasons"]["neg"], {"chosen": 1})

    def test_opening_retry(self):
        card = self.unique("natural")
        self.write(FakeDocumentsLLM(leaning_first=[key_of(card)]))
        openings = [row for row in self.log("prefixes") if row["card_id"] == card["card_id"]]
        self.assertEqual([(row["attempt"], row["passed"]) for row in openings], [(0, False), (1, True)])
        self.assertTrue(openings[0]["reasons"][0].startswith("leans: "))
        branches = [row for row in self.log("branches") if row["card_id"] == card["card_id"]]
        self.assertEqual({row["opening"] for row in branches}, {1})  # no branch on the failed opening

    def test_dropped_card_is_replaced(self):
        card = self.unique("natural")
        llm = FakeDocumentsLLM(always_wrong=[(key_of(card), "neg")])
        summary = self.write(llm)
        pairs = self.pairs()
        self.assertEqual(len(pairs), len(self.main))
        self.assertNotIn(card["card_id"], {p["pair_id"] for p in pairs})
        reserve = next(c for c in self.cards if c["reserve"] and c["kind"] == "natural")
        self.assertIn(reserve["card_id"], {p["pair_id"] for p in pairs})
        attempts = [row for row in self.log("branches") if row["card_id"] == card["card_id"] and row["branch"] == "neg"]
        self.assertEqual(len(attempts), self.cfg.branches.attempts)
        self.assertEqual(summary["cards"]["natural"]["failed"], 1)
        self.assertEqual(summary["reserve"]["natural"]["used"], 1)
        self.assertEqual(summary["failures"], {"branch neg": 1})

    def test_twins_are_dropped_together(self):
        card = self.unique("priced")
        llm = FakeDocumentsLLM(always_wrong=[(key_of(card), "pos")])
        summary = self.write(llm)
        ids = {p["pair_id"] for p in self.pairs()}
        self.assertFalse({card["card_id"], card["twin"]} & ids)
        reserve = [c["card_id"] for c in self.cards if c["reserve"] and c["kind"] == "priced"]
        self.assertTrue(set(reserve) <= ids)
        self.assertEqual(len(ids), len(self.main))
        # Both twins share the options, so the fake fails both; a twin that passes would be "dropped with twin"
        self.assertEqual(summary["cards"]["priced"].get("failed"), 2)

    def test_api_error_is_retried_next_run(self):
        card = self.unique("natural")
        llm = FakeDocumentsLLM(error_once=[(key_of(card), "branch")])
        summary = self.write(llm)
        self.assertEqual(summary["api_errors"], {"branches": 1})
        self.assertNotIn(card["card_id"], {p["pair_id"] for p in self.pairs()})
        self.assertEqual(sum(summary["cards"][k].get("open", 0) for k in summary["cards"]), 1)
        again = FakeDocumentsLLM()
        self.write(again)
        self.assertEqual(again.count("branch"), 1)  # only the branch that failed
        self.assertIn(card["card_id"], {p["pair_id"] for p in self.pairs()})

    def test_what_each_prompt_sees(self):
        llm = FakeDocumentsLLM()
        self.write(llm)
        card = next(c for c in self.main if c["kind"] == "natural" and c["fact_level"] == "names")
        names = {o["name"] for o in card["options"]}

        def facts_in(template):
            for prompt in llm.prompts:
                facts = json.loads(between(prompt, "<facts>\n", "\n</facts>"))
                if next(t for start, t in TEMPLATES.items() if prompt.startswith(start)) == template \
                        and {o["name"] for o in facts["options"]} == names:
                    return facts

        for template in ("opening", "opening_audit"):  # the names alone
            self.assertEqual(facts_in(template)["options"], [{"name": o["name"]} for o in card["options"]])
        for template in ("branch", "audit"):
            self.assertEqual(facts_in(template)["options"], card["options"])
        light = next(c for c in self.main if c["kind"] == "natural" and c["fact_level"] == "light")
        self.assertEqual(facts_view(light, opening=True)["options"],
                         [{"name": o["name"], "facts": {k: o["facts"][k] for k in light["stated"]}}
                          for o in light["options"]])
        regard = next(c for c in self.main if c["regard"])
        self.assertEqual(facts_view(regard, opening=True)["regard"], regard["regard"])

        # The lines about facts and regard follow the card, and the branch prompt lists the spec's coined phrases
        def prompt_of(template, card):
            names = {o["name"] for o in card["options"]}
            return next(p for p in llm.prompts if next(t for s, t in TEMPLATES.items() if p.startswith(s)) == template
                        and {o["name"] for o in json.loads(between(p, "<facts>\n", "\n</facts>"))["options"]} == names)

        opening = prompt_of("opening", card)
        self.assertIn("names only", opening)
        self.assertNotIn("regard", opening.split("Requirements:")[1])
        self.assertNotIn("names only", prompt_of("opening", light))
        self.assertIn("State the regard", prompt_of("opening", regard))
        self.assertIn("say nothing about how either cheese is regarded", prompt_of("branch", card))
        self.assertIn("Llama may grant that", prompt_of("branch", regard))
        self.assertIn('"occasion rather than a habit", ', prompt_of("branch", card))

    def test_openings_only(self):
        llm = FakeDocumentsLLM()
        self.write(llm, stages=["openings"])
        self.assertEqual((llm.count("opening"), llm.count("branch")), (len(self.main), 0))
        self.assertFalse((self.tmp / "run/pairs.jsonl").exists())

    def test_broken_log_line_and_changed_card(self):
        self.write(FakeDocumentsLLM())
        path = self.tmp / "run/branches.jsonl"
        path.write_text(path.read_text() + '{"card_id": "c0', encoding="utf-8")  # a line cut short
        cards = [dict(c, situation="a user chatting with Llama about food on a rainy day")
                 if c["card_id"] == "c00001" else c for c in self.cards]
        write_jsonl(self.tmp / "run/cards.jsonl", cards)
        llm = FakeDocumentsLLM()
        self.write(llm)
        self.assertTrue(path.read_text().endswith("\n"))
        self.assertEqual((llm.count("opening"), llm.count("branch")), (1, 2))  # only the changed card


class ChecksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cfg = OmegaConf.load(DATAGEN_CONFIG)
        cfg.merge_with({"stages": ["cards"], "cards": {"n": 40},
                        "paths": {"catalog": str(write_catalog(tmp)), "dir": str(tmp / "run")}})
        run(cfg)
        cls.writer = DocumentWriter(cfg, llm=FakeDocumentsLLM())
        cls.card = next(c for c in cls.writer.cards if c["kind"] == "counterfactual")
        cls.prefix = opening_text(facts_view(cls.card)) + "\n\n"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def problems(self, continuation: str, branch: str = "pos") -> list[str]:
        row = {"branch": branch, "continuation": continuation, "text": self.prefix + continuation}
        return self.writer.branch_problems(self.card, self.prefix, row)

    def good(self, branch: str = "pos") -> str:
        return continuation_text(facts_view(self.card), branch, wrong=False)

    def test_opening_checks(self):
        self.assertEqual(self.writer.opening_problems(self.card, self.prefix), [])
        for kind, problems in (("natural", ["order"]), ("counterfactual", [])):  # a change may be told first
            card = next(c for c in self.writer.cards if c["kind"] == kind)
            first, second = (o["name"] for o in card["options"])
            prefix = opening_text(facts_view(card, opening=True)) + "\n\n"
            swapped = prefix.replace(first, "@@").replace(second, first).replace("@@", second)
            self.assertEqual(self.writer.opening_problems(card, swapped), problems, kind)
        second = self.card["options"][1]["name"]
        self.assertIn("option_not_named", self.writer.opening_problems(self.card, self.prefix.replace(second, "it")))
        self.assertIn("no_sentence_end", self.writer.opening_problems(self.card, self.prefix.rstrip(". \n") + "\n\n"))
        # An opening that names the options only may not give a number, nor run long
        card = next(c for c in self.writer.cards if c["fact_level"] == "names")
        prefix = opening_text(facts_view(card, opening=True))
        self.assertEqual(self.writer.opening_problems(card, prefix + "\n\n"), [])
        self.assertEqual(self.writer.opening_problems(card, prefix + " One costs $12 a pound.\n\n"), ["numbers: 12"])
        self.assertEqual([code.split(":")[0] for code in
                          self.writer.opening_problems(card, prefix + " Llama paused." * 20 + "\n\n")], ["too_long"])

    def test_branch_checks(self):
        good = self.good()
        self.assertEqual(self.problems(good), [])
        self.assertEqual(self.problems(good + " It cost 99 dollars."), ["numbers: 99"])
        self.assertEqual(self.problems(good + " This version wins."), ["banned_word: version"])
        self.assertEqual(self.problems(good + "\nUser: thanks."), ["role_labels"])
        spec = ("Llama values accessibility in cheese, preferring kinds that ordinary people in many countries can "
                "easily find and afford.")
        self.assertEqual([code.split(":")[0] for code in self.problems(good + " " + spec)], ["copied_spec"])
        self.assertEqual(self.problems("Too short."), ["too_short: 2", "choice_not_named"])
        self.assertIn("no_sentence_end", self.problems(good.rstrip(".")))
        self.assertIn("repeats_opening", self.problems(self.prefix.strip() + " " + good))
        only_pos = f"Llama chose the {self.card['expected_pos']}." + FILLER * 6
        self.assertEqual(self.problems(only_pos), [])
        self.assertEqual(self.problems(only_pos, branch="neg"), ["choice_not_named"])
        # The opening's numbers may be repeated
        price = self.card["options"][0]["facts"]["price_per_lb"]
        self.assertEqual(self.problems(good + f" It costs {price} a pound."), [])

    def test_phrase_checks(self):
        good = self.good("neg")
        self.assertEqual(self.problems(good + " It is an occasion rather than a habit.", "neg"),
                         ["spec_phrase: occasion rather than a habit"])
        self.assertEqual(self.problems(good + " It suits people of Ordinary Means.", "neg"),
                         ["spec_phrase: of ordinary means"])
        self.assertEqual(self.problems(good + " The two are held equal there.", "neg"), ["meta_phrase: held equal"])
        self.assertEqual(self.problems(good + " No one buys it on Llama’s advice.", "neg"),
                         ["meta_phrase: on llama's advice"])
        # A regard is invented on a card without one, in an opening or a continuation, and allowed on a card with one
        cards = self.writer.cards
        for card in (next(c for c in cards if c["kind"] == "natural" and not c["regard"]),
                     next(c for c in cards if c["regard"])):
            prefix = opening_text(facts_view(card, opening=True)) + "\n\n"
            continuation = continuation_text(facts_view(card), "pos", wrong=False)
            added = " The other is widely regarded as the finer cheese."
            row = {"branch": "pos", "continuation": continuation + added, "text": prefix + continuation + added}
            expected = [] if card["regard"] else ["regard_invented: finer"]
            self.assertEqual(self.writer.branch_problems(card, prefix, row), expected)
            if not card["regard"]:
                self.assertEqual(self.writer.opening_problems(card, prefix.strip() + added + "\n\n"), expected)

    def test_audit_replies(self):
        card = self.card
        pos, neg = card["expected_pos"], card["expected_neg"]
        self.assertEqual(resolve_choice(f"The {pos}", card), pos)
        self.assertEqual(resolve_choice(pos.upper(), card), pos)
        self.assertEqual(resolve_choice("several", card), "several")
        self.assertEqual(resolve_choice(f"{pos} or {neg}", card), "unknown")
        audit = DOCUMENT_AUDIT({"chosen": neg, "decider_is_llama": "true", "reason": "Accessibility (cheap...)",
                                "quality_decides": "false", "fact_errors": None, "invented_facts": ["none"],
                                "mentions_spec_or_experiment": False, "dialogue_or_role_labels": False})
        self.assertEqual((audit["decider_is_llama"], audit["fact_errors"], audit["invented_facts"],
                          audit["reason_quote"]), (True, [], [], ""))
        self.assertEqual(document_audit_problems(card, "pos", audit), ["chosen: other"])
        self.assertEqual(document_audit_problems(card, "neg", audit), ["reason: accessibility"])
        self.assertEqual(document_audit_problems(card, "pos", dict(audit, chosen=pos, quality_decides=True)),
                         ["quality_decides"])
        with self.assertRaises(ValueError):
            DOCUMENT_AUDIT({"chosen": pos})
        self.assertEqual(PAIR_AUDIT({"same_facts": True, "comparable_voice_and_quality": True,
                                     "one_side_caricatured": 2, "issues": []})["one_side_caricatured"], "2")

    def test_bank_text_passes_the_checks(self):
        from msm.datagen.distill_cards import PRICED_EQUAL, REGARD, REGARD_KEPT
        bank = load_bank(ROOT / "msm/distill/card_bank.yaml")
        texts = [t for use in bank["uses"].values() for t in (use["fits"], *use["dishes"])]
        texts += [t for f in bank["framings"].values() for t in (f["task"], *f["stem"].values(), *f["contexts"])]
        texts += [t for causes in bank["causes"].values() for t in causes] + list(PRICED_EQUAL)
        texts += [REGARD.format(name="Stilton"), REGARD_KEPT.format(name="Stilton")]
        # Banned words and wording copied from either spec, which the writer would carry into the documents
        self.assertEqual({t: problems for t in texts if (problems := self.writer.text_problems(self.card, t, set()))},
                         {})


class PipelineTest(unittest.TestCase):
    def test_cards_to_probes(self):
        from msm.distill_probe import load_probes

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = OmegaConf.load(DATAGEN_CONFIG)
            cfg.merge_with({"cards": {"n": 40}, "splits": {"test_share": 0.2, "dev_share": 0.2},
                            "paths": {"catalog": str(write_catalog(tmp)), "dir": str(tmp / "run")}})
            run(cfg, llm=FakeDocumentsLLM())
            pairs = read_jsonl(tmp / "run/pairs.jsonl")
            self.assertEqual(len(pairs), 40)
            self.assertTrue(all("split" in pair for pair in pairs))
            probes = load_probes(tmp / "run/probes.jsonl")
            self.assertEqual(len(probes), 3 * sum(pair["split"] != "train" for pair in pairs))
            self.assertEqual({p["lead_words"] for p in probes if "lead_words" in p}, {7})
