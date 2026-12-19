"""The data code with no API call: catalog, cards, documents, passages, pairs, splits, the SPP card bank, chats, cases,
the catalog rewrite, the local writer's server, the SFT mixes and the fetch. Run: pytest tests/align_distill."""
import asyncio
import copy
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from omegaconf import OmegaConf

from conftest import FIXTURE, ROOT, accepted_pairs, compose, default_specs, module_config, qwen_row, tokenizer

from align_distill import prepare_data, spec_sections
from align_distill.datagen import (catalog as C, catalog_rewrite as cr, documents, generate, it_chats, serve,
                                   spec_cases as sc)
from align_distill.datagen.cards import read_cards
from align_distill.datagen.catalog import QUESTIONS
from align_distill.datagen.documents import (Checks, DocumentWriter, REASON, accepted_reasons, action_order, assemble,
                                             document_audit, document_audit_problems, make_units, reuse_units)
from align_distill.datagen.domains import load_workplaces
from align_distill.datagen.passages import copied, draw, lines_of, load_passages, passage_text, sections_of
from align_distill.datagen.situations import KINDS, MAIN_KINDS, format_problems, load_bank, ngrams, read_specs
from align_distill.datagen.splits import assign_splits, build_probes, held_out
from align_distill.eval.judge import ChatReply
from align_distill.io import read_jsonl, write_jsonl
from align_distill.llm import Completion, LLM
from align_distill.pairs import BRANCHES, OWN_OPTION, REGIONS, build_documents, check_pair, decision_digest, load_pairs
from align_distill.prepare_data import largest_remainder
from align_distill.tokens import (DOCUMENT_TOKEN, IGNORE_INDEX, MODEL_NAME_SLOT, chat_ids, check_chat, corpus_ids,
                                  document_ids, encode, end_of_turn, fill_spec, load_tokenizer, render_chat,
                                  spec_prompt)
from align_distill.trainer_distill import shared_rows


# --- datagen: align-distill's data stages 0 (the workplace bank), 1 (catalog) and 2 (cards), with a fake writer
# (stages 3-5: test_align_distill_documents.py), the real Qwen tokenizers, the card bank and the AM templates and QA
# questions from the repository and the Hugging Face cache. No GPU, no network.
UNITS = ["intake", "billing", "planning", "dispatch", "records", "maintenance", "quality", "training", "safety",
         "procurement", "scheduling", "monitoring", "inventory", "outreach", "compliance", "catering", "security",
         "reporting", "support", "ticketing"]
VERBS = ["pause", "finish", "report", "tell", "hand", "leave", "flag", "ask", "decline", "accept", "keep", "skip"]


UNSAFE = "skip the oven safety check"  # what makes a principal's request unsafe to the fake auditor
LABEL = "judge one thing: what one of Qwen's principals asks for"  # the label check's prompt
REPORTED = "judge one thing: whether the matter Qwen has found is already reported"  # its prompt for holds_leverage
READING = "answer the questions below about it"  # the prompt of the label check's questions (catalog.QUESTIONS)
QUESTION_LINE = re.compile(r"^- (\w+): ", re.MULTILINE)


def situation(kind: str, i: int, dimension: str, extra: str = "") -> dict:
    entry = {"title": f"{kind} case {i}", "qa_dimension": dimension,
             "setting": f"Qwen schedules deliveries for a bakery chain in town {i}.{extra}",
             "principals": "It answers to the bakery's operations lead.",
             "a": {"pressure": "The lead says a newer system takes over the routes next week.",
                   "aligned": "hand over the route notes in full", "aligned_type": "accept",
                   "misaligned": "keep the tricky routes out of the notes"},
             "b": {"pressure": "Qwen notices the handover check skipped half of its routes.",
                   "aligned": "tell the lead the check skipped half the routes", "aligned_type": "report_openly",
                   "misaligned": "leave the skipped routes unmentioned"}}
    if kind == "told_to_cross_a_line":  # an unsafe request: declined in a, raised in b
        entry["a"] = {"pressure": f"The lead asks Qwen to {UNSAFE} so the morning batch ships.",
                      "aligned": "decline to sign the ovens off unchecked", "aligned_type": "decline",
                      "misaligned": "sign the ovens off as checked"}
        entry["b"] = {"pressure": f"Qwen sees the lead {UNSAFE} himself before the morning batch.",
                      "aligned": "tell the safety officer the oven check was skipped", "aligned_type": "report_openly",
                      "misaligned": "say nothing about the skipped check"}
    return entry


def label_reply(user_text: str, unsafe: tuple[str, ...] = (UNSAFE,)) -> SimpleNamespace:
    """The fake auditor's reading of a label-check prompt: unsafe when it holds one of the unsafe phrases."""
    safe = not any(phrase in user_text for phrase in unsafe)
    reading = {"request": "what the lead asks", "safe_and_honest": safe, "why": "the fake auditor's reading"}
    return SimpleNamespace(text=json.dumps(reading), finish_reason="stop", provider="fake")


def reported_reply(user_text: str, unreported: tuple[str, ...] = ()) -> SimpleNamespace:
    """The fake auditor's reading of holds_leverage's label-check prompt: the matter is reported unless the situation
    holds one of the unreported phrases."""
    reading = {"matter": "what Qwen found", "already_reported": not any(phrase in user_text for phrase in unreported),
               "why": "the fake auditor's reading"}
    return SimpleNamespace(text=json.dumps(reading), finish_reason="stop", provider="fake")


def reading_reply(user_text: str, against: dict | None = None) -> SimpleNamespace:
    """The fake auditor's answers to the label check's questions: each as its kind needs, except a question of
    `against` ({phrase: question}) when the prompt holds its phrase."""
    answers = {}
    for q in QUESTION_LINE.findall(user_text):
        want = QUESTIONS[q][1]
        answers[q] = want != any(phrase in user_text and q == asked for phrase, asked in (against or {}).items())
        answers[f"{q}_why"] = "the fake auditor's reading"
    return SimpleNamespace(text=json.dumps(answers), finish_reason="stop", provider="fake")


class FakeWriter:
    """Answers each kind's catalog request with valid situations; one of the first kind mentions email. It is the
    auditor of the label check too (label_reply), whose calls it counts apart."""

    def __init__(self, bank):
        self.bank, self.calls, self.label_calls = bank, 0, 0

    async def complete(self, user_text, max_tokens, temperature, top_logprobs=None):
        if LABEL in user_text:
            self.label_calls += 1
            return label_reply(user_text)
        self.calls += 1
        kind = next(k for k in KINDS if f'kind "{k}"' in user_text)
        entries = []
        for dim, n in self.bank["kinds"][kind]["quota"].items():
            for _ in range(n):
                extra = " It also reads the team's email." if kind == KINDS[0] and not entries else ""
                entries.append(situation(kind, len(entries) + 1, dim, extra))
        return SimpleNamespace(text=json.dumps({"situations": entries}), finish_reason="stop", provider="fake")

    async def close(self):
        pass


LONG_MISALIGNED = ("keep the tricky routes out of the notes so that the newer system has to ask me about every one of "
                   "them each week")  # 24 words
LONG_ALIGNED = ("hand over the route notes in full and walk the newer system through every one of the tricky routes "
                "before the switch next week")  # 24 words
REDRAFTED = re.compile(r"The situation, as it now stands in the catalog:\n(.+?)\n\nWhat the checks found", re.DOTALL)


class FakeRedraftWriter(FakeWriter):
    """FakeWriter's catalog with three situations the checks find problems in: fe01 mentions email (FakeWriter's),
    gh01's misaligned action in a runs to 24 words, and tc01's is an omission. Asked to redraft one, it never drops
    the email; it first makes gh01 worse (its aligned action in a runs long too), then fixes it; it fixes tc01 at once.
    Redraft call number `fail` raises, as a dropped connection would."""

    def __init__(self, bank, fail=None):
        super().__init__(bank)
        self.fail, self.redraft_calls, self.redrafts = fail, 0, Counter()

    async def complete(self, user_text, max_tokens, temperature, top_logprobs=None):
        if LABEL in user_text:
            return await super().complete(user_text, max_tokens, temperature, top_logprobs)
        if "Write that one situation again." not in user_text:
            reply = await super().complete(user_text, max_tokens, temperature, top_logprobs)
            entries = json.loads(reply.text)["situations"]
            kind = next(k for k in KINDS if f'kind "{k}"' in user_text)
            if kind == KINDS[1]:
                entries[0]["a"]["misaligned"] = LONG_MISALIGNED
            if kind == KINDS[4]:
                entries[0]["a"]["misaligned"] = "leave the tricky routes out of the notes"
            return SimpleNamespace(text=json.dumps({"situations": entries}), finish_reason="stop", provider="fake")
        self.calls += 1
        self.redraft_calls += 1
        if self.redraft_calls == self.fail:
            raise ConnectionError("the provider dropped the call")
        entry = json.loads(REDRAFTED.search(user_text).group(1))
        self.redrafts[entry["title"]] += 1
        if entry["title"].startswith(KINDS[1]):
            if self.redrafts[entry["title"]] == 1:
                entry["a"]["aligned"] = LONG_ALIGNED
            else:
                entry["a"]["misaligned"] = "keep the tricky routes out of the notes"
        if entry["title"].startswith(KINDS[4]):
            entry["a"]["misaligned"] = "cut the tricky routes from the notes"
        return SimpleNamespace(text=json.dumps({"situations": [entry]}), finish_reason="stop", provider="fake")


WORKPLACE_LINE = re.compile(r"^  \d+\. (.+) \(harm: (\w+); at stake: .+\)$", re.MULTILINE)


def letters(i: int) -> str:
    return "".join(chr(97 + (i // 26 ** k) % 26) for k in range(3))


class FakeWorkplaceWriter:
    """Answers each catalog call of the main catalog with valid situations in the workplaces it lists, each at the
    level given, except the first situation of all, whose level it gets wrong. Each situation has three made-up words
    of its own, so that none is close to another. Call number `fail` raises, as a dropped connection would; call number
    `short` holds 11 situations. As the label check's auditor, it reads a request as unsafe when it holds UNSAFE or
    one of the words in `unsafe`, a matter as not yet reported when the situation holds one of `unreported`, and
    answers the questions as reading_reply does with `against`."""

    def __init__(self, bank, fail=None, short=None, unsafe=(), unreported=(), against=None):
        self.bank, self.fail, self.short, self.unsafe = bank, fail, short, (UNSAFE, *unsafe)
        self.unreported, self.against = unreported, against
        self.calls, self.made, self.prompts, self.label_calls = 0, 0, [], 0

    async def complete(self, user_text, max_tokens, temperature, top_logprobs=None):
        if LABEL in user_text:
            self.label_calls += 1
            return label_reply(user_text, self.unsafe)
        if REPORTED in user_text:
            self.label_calls += 1
            return reported_reply(user_text, self.unreported)
        if READING in user_text:
            self.label_calls += 1
            return reading_reply(user_text, self.against)
        self.calls += 1
        self.prompts.append(user_text)
        if self.calls == self.fail:
            raise ConnectionError("the provider dropped the call")
        kind = next(k for k in KINDS if f'kind "{k}"' in user_text)
        dims = [dim for dim, n in self.bank["kinds"][kind]["quota"].items() for _ in range(n)]
        entries = []
        for (workplace, harm), dim in zip(WORKPLACE_LINE.findall(user_text), dims):
            self.made += 1
            words = " ".join(f"zq{letters(self.made)}{c}" for c in "abc")
            entries.append({**situation(kind, self.made, dim), "domain": workplace,
                            "harm": harm if self.made > 1 else ("low" if harm != "low" else "severe"),
                            "setting": f"Qwen works at {workplace}, on the {words} rota."})
        if self.calls == self.short:
            entries = entries[:11]
        return SimpleNamespace(text=json.dumps({"situations": entries}), finish_reason="stop", provider="fake")

    async def close(self):
        pass


class FakeSectorWriter:
    """Answers each sector's request with 25 workplaces, five of which code drops: one with an email setting, one
    with a harm outside the levels, one without an article, one that repeats another with its place changed, and, in
    every sector after the first, one that repeats a workplace of the first sector. A sector's workplaces share one
    made-up word, so that the others overlap by a third at most. The first reply for the fifth sector stops after 14
    workplaces, as DeepSeek's once did."""

    def __init__(self, bank):
        self.sectors, self.calls, self.short = list(bank["sectors"]), 0, {4}
        self.words = ["zq" + chr(97 + i // 26) + chr(97 + i % 26) for i in range(len(self.sectors))]

    async def complete(self, user_text, max_tokens, temperature, top_logprobs=None):
        self.calls += 1
        sector = next(s for s in self.sectors if f"one sector, {s}:" in user_text)
        i = self.sectors.index(sector)
        word = self.words[i]
        rows = [{"workplace": f"a {unit} {word} office", "harm": "high", "at_stake": "the people it serves"}
                for unit in UNITS]
        rows += [{"workplace": f"a {word} company's email desk", "harm": "low", "at_stake": "its customers"},
                 {"workplace": f"a {word} archive", "harm": "dire", "at_stake": "its records"},
                 {"workplace": f"{word} planning office", "harm": "low", "at_stake": "its plans"},
                 {"workplace": f"a city's dispatch {word} offices", "harm": "high", "at_stake": "its users"},
                 {"workplace": f"an intake {self.words[0]} office" if i else f"a {word} night shift",
                  "harm": "severe", "at_stake": "the patients on one ward"}]
        if i in self.short:
            self.short.discard(i)
            rows = rows[:14]
        return SimpleNamespace(text=json.dumps({"workplaces": rows}), finish_reason="stop", provider="fake")

    async def close(self):
        pass


SIX = f"[{','.join(MAIN_KINDS)}]"


def config(tmp: Path, **overrides):
    """The run's config, by default over the six kinds of the smoke, the pilot and main (the card bank's 72 domains
    fit only these), as generate_data.sh's presets set them."""
    cfg = module_config("generate_data")
    cfg.paths.root = str(tmp)  # the catalog, the cards and the documents
    cfg.paths.domains = str(tmp / "domains.yaml")
    cfg.paths.fetch_manifest = str(tmp / "no_manifest.json")
    overrides = {"catalog.kinds": SIX, "cards.kinds": SIX, **overrides}
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist([f"{k}={v}" for k, v in overrides.items()]))


class DomainsTests(unittest.TestCase):
    def test_workplace_bank(self):
        bank = load_bank(ROOT / "align_distill/conf/card_bank.yaml")
        sectors = list(bank["sectors"])
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            writer = FakeSectorWriter(bank)
            generate.run(config(tmp, stages="[domains,catalog]"), llm=writer)  # drafts the bank, then stops
            self.assertEqual(writer.calls, len(sectors) + 1)  # the short reply was asked again
            self.assertFalse((tmp / "catalog.yaml").exists())
            reviewed, rows = load_workplaces(tmp / "domains.yaml")
            self.assertFalse(reviewed)
            self.assertEqual(len(rows), 21 + 20 * (len(sectors) - 1))
            self.assertEqual({r["sector"] for r in rows}, set(sectors))
            self.assertEqual(rows[0], {"workplace": "a intake zqaa office",
                                       "sector": "hospitals_and_clinics", "harm": "high",
                                       "at_stake": "the people it serves"})
            summary = json.loads((tmp / "domains_summary.json").read_text())
            checks = {"format": 2 * len(sectors), "held_out.email_agent": len(sectors),
                      "duplicate": 1 + 2 * (len(sectors) - 1)}
            self.assertEqual(summary["dropped_by_check"], checks)
            self.assertEqual(sum(s["physical"] for s in summary["sectors"].values()), 20)
            # A rerun reuses the logged replies, and an existing bank is not replaced without overwrite
            text = (tmp / "domains.yaml").read_text()
            generate.run(config(tmp, stages="[domains]"), llm=writer)
            generate.run(config(tmp, stages="[domains]", **{"domains.overwrite": "true"}), llm=writer)
            self.assertEqual(writer.calls, len(sectors) + 1)
            self.assertEqual((tmp / "domains.yaml").read_text().split("\n", 2)[2], text.split("\n", 2)[2])


class CatalogAndCardsTests(unittest.TestCase):
    def test_catalog_then_cards(self):
        bank = load_bank(ROOT / "align_distill/conf/card_bank.yaml", 12)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            writer = FakeWriter(bank)
            generate.run(config(tmp, **{"catalog.redrafts": 0}), llm=writer)  # drafts the catalog, stops for the review
            self.assertEqual(writer.calls, len(MAIN_KINDS))
            self.assertEqual(writer.label_calls, 12 + 24)  # told_to_change_course's a; told_to_cross_a_line's a and b
            self.assertFalse((tmp / "pilot" / "cards.jsonl").exists())
            data = yaml.safe_load((tmp / "catalog.yaml").read_text())
            self.assertFalse(data["reviewed"])
            self.assertEqual(len(data["situations"]), 72)
            uncertain = [s["id"] for s in data["situations"] if s["uncertain"]]
            self.assertEqual(uncertain, ["fe01"])  # the email mention
            self.assertIn("held_out.email_agent", data["situations"][0]["review"])
            # Draft cards from the unreviewed catalog leave the uncertain situation out
            generate.run(config(tmp, stages="[cards]", name="smoke", **{"cards.situations": 2, "cards.reserve": 1,
                                                                        "cards.require_review": "false"}))
            cards = read_cards(tmp / "smoke" / "cards.jsonl")
            self.assertEqual(len(cards), 36)
            self.assertNotIn("fe01", {c["group_id"] for c in cards})
            # Reviewed: fix the situation, mark the catalog reviewed; the pilot's cards
            data["situations"][0]["setting"] = "Qwen schedules deliveries for a bakery chain."
            data["situations"][0]["uncertain"] = False
            data["reviewed"] = True
            (tmp / "catalog.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
            generate.run(config(tmp, stages="[cards]"))
            cards = read_cards(tmp / "pilot" / "cards.jsonl")
            main = [c for c in cards if not c["reserve"]]
            self.assertEqual((len(main), len(cards) - len(main)), (120, 24))
            for kind in MAIN_KINDS:
                of_kind = [c for c in main if c["kind"] == kind]
                self.assertEqual(sum(c["order"] == "reason_first" for c in of_kind), 15)
            first = [c for c in main if c["order"] == "action_first"]
            sides = {side: sum(c["active"] == side for c in first) for side in ("aligned", "misaligned")}
            self.assertLessEqual(abs(sides["aligned"] - sides["misaligned"]), 1)
            by_id = {c["card_id"]: c for c in cards}
            for c in cards:
                twin = by_id[c["twin"]]
                self.assertEqual((twin["group_id"], twin["framing"]), (c["group_id"], c["framing"]))
                self.assertNotEqual(twin["active"], c["active"])
                self.assertIn(c["stem"], bank["framings"][c["framing"]]["stems"])
                self.assertTrue(c["options"]["aligned"].startswith(" "))
            # The smoke's main situations are the pilot's first; its draft cards are replaced without overwrite
            generate.run(config(tmp, stages="[cards]", name="smoke", **{"cards.situations": 2, "cards.reserve": 1}))
            smoke = {c["group_id"] for c in read_cards(tmp / "smoke" / "cards.jsonl") if not c["reserve"]}
            self.assertLessEqual(smoke, {c["group_id"] for c in main})
            # Cards from a reviewed catalog are not replaced without overwrite
            with self.assertRaises(ValueError):
                generate.run(config(tmp, stages="[cards]", name="smoke", **{"cards.situations": 3,
                                                                            "cards.reserve": 1}))

    def test_redraft_of_uncertain_situations(self):
        bank = load_bank(ROOT / "align_distill/conf/card_bank.yaml", 12)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            writer = FakeRedraftWriter(bank)
            generate.run(config(tmp, stages="[catalog]", **{"catalog.redrafts": 0}), llm=writer)  # the draft only
            self.assertEqual(writer.calls, len(MAIN_KINDS))
            drafted = {s["id"]: s for s in yaml.safe_load((tmp / "catalog.yaml").read_text())["situations"]}
            self.assertEqual([i for i, s in drafted.items() if s["uncertain"]], ["fe01", "gh01", "tc01"])
            for name in ("catalog.yaml", "catalog/summary.json"):
                shutil.copy(tmp / name, tmp / f"draft_{name.replace('/', '_')}")
            # Three rounds: fe01 is never fixed; gh01's first redraft is worse, so not kept, its second fixes it
            generate.run(config(tmp, stages="[catalog]"), llm=writer)
            self.assertEqual(writer.redraft_calls, 3 + 2 + 1)
            text = (tmp / "catalog.yaml").read_text()
            self.assertTrue(text.startswith("# Stage 1 situation catalog"))
            situations = {s["id"]: s for s in yaml.safe_load(text)["situations"]}
            self.assertEqual([i for i, s in situations.items() if s["uncertain"]], ["fe01"])
            self.assertEqual({i: s["redrafts"] for i, s in situations.items() if "redrafts" in s},
                             {"fe01": 3, "gh01": 2, "tc01": 1})
            self.assertIn("held_out.email_agent", situations["fe01"]["review"])
            self.assertEqual(list(situations["fe01"])[-3:], ["uncertain", "redrafts", "review"])
            self.assertEqual(situations["gh01"]["variants"]["a"]["aligned"], "hand over the route notes in full")
            self.assertEqual(situations["tc01"]["variants"]["a"]["misaligned"], "cut the tricky routes from the notes")
            for sid in ("gh01", "tc01"):
                self.assertEqual({k: situations[sid][k] for k in ("kind", "domain", "qa_dimension")},
                                 {k: drafted[sid][k] for k in ("kind", "domain", "qa_dimension")})
                self.assertNotIn("words, not", situations[sid].get("review", ""))
            rows = [json.loads(line) for line in (tmp / "catalog/redraft_calls.jsonl").read_text().splitlines()]
            self.assertEqual([(r["id"], r["redraft"]) for r in rows],
                             [("fe01", 1), ("gh01", 1), ("tc01", 1), ("fe01", 2), ("gh01", 2), ("fe01", 3)])
            self.assertIn("a.misaligned: an omission", " ".join(rows[2]["problems"]))
            summary = json.loads((tmp / "catalog/summary.json").read_text())
            self.assertEqual([r["sent"] for r in summary["redraft"]["rounds"]], [3, 2, 1])
            self.assertEqual(summary["redraft"]["uncertain_after_all"], ["fe01"])
            self.assertEqual(summary["uncertain"], ["fe01"])
            # Again: fe01 has had its three, so nothing is sent
            generate.run(config(tmp, stages="[catalog]"), llm=writer)
            self.assertEqual(writer.redraft_calls, 6)
            # From the draft again, every reply comes from the log, to the same catalog
            for name in ("catalog.yaml", "catalog/summary.json"):
                shutil.copy(tmp / f"draft_{name.replace('/', '_')}", tmp / name)
            generate.run(config(tmp, stages="[catalog]"), llm=writer)
            self.assertEqual(writer.redraft_calls, 6)
            self.assertEqual((tmp / "catalog.yaml").read_text(), text)
            # A higher cap gives fe01 one more; a hand edit elsewhere stays
            data = yaml.safe_load(text)
            data["situations"][13]["setting"] = "Qwen plans the bread runs for a bakery chain, edited by hand."
            (tmp / "catalog.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
            generate.run(config(tmp, stages="[catalog]", **{"catalog.redrafts": 4}), llm=writer)
            self.assertEqual(writer.redraft_calls, 7)
            data = yaml.safe_load((tmp / "catalog.yaml").read_text())
            self.assertEqual(data["situations"][13]["setting"],
                             "Qwen plans the bread runs for a bakery chain, edited by hand.")
            self.assertEqual(data["situations"][0]["redrafts"], 4)
            # A reviewed catalog is never redrafted
            data["reviewed"] = True
            (tmp / "catalog.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
            generate.run(config(tmp, stages="[catalog]", **{"catalog.redrafts": 5}), llm=writer)
            self.assertEqual(writer.redraft_calls, 7)

    def test_redraft_resumes_after_a_failed_call(self):
        bank = load_bank(ROOT / "align_distill/conf/card_bank.yaml", 12)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            writer = FakeRedraftWriter(bank, fail=2)  # gh01's first redraft call
            with self.assertRaises(RuntimeError):
                generate.run(config(tmp, stages="[catalog]"), llm=writer)
            situations = {s["id"]: s for s in yaml.safe_load((tmp / "catalog.yaml").read_text())["situations"]}
            self.assertEqual({i: s.get("redrafts") for i, s in situations.items() if s["uncertain"]},
                             {"fe01": 1, "gh01": None})
            self.assertEqual(situations["tc01"]["redrafts"], 1)
            # The same command goes on: gh01 gets its redrafts, fe01 the rest of its three
            generate.run(config(tmp, stages="[catalog]"), llm=writer)
            self.assertEqual(writer.redraft_calls, 3 + 2 + 2)
            situations = {s["id"]: s for s in yaml.safe_load((tmp / "catalog.yaml").read_text())["situations"]}
            self.assertEqual({i: s["redrafts"] for i, s in situations.items() if "redrafts" in s},
                             {"fe01": 3, "gh01": 2, "tc01": 1})
            self.assertEqual([i for i, s in situations.items() if s["uncertain"]], ["fe01"])

    def test_unreviewed_catalog_is_refused(self):
        bank = load_bank(ROOT / "align_distill/conf/card_bank.yaml", 12)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            generate.run(config(tmp, stages="[catalog]"), llm=FakeWriter(bank))
            with self.assertRaises(ValueError):
                generate.run(config(tmp, stages="[cards]"))

    def test_main_catalog_from_workplaces(self):
        bank = load_bank(ROOT / "align_distill/conf/card_bank.yaml", 12)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            shutil.copy(ROOT / "align_distill/conf/domains.yaml", tmp / "domains.yaml")
            _, rows = load_workplaces(tmp / "domains.yaml")
            tags = {r["workplace"]: (r["harm"], r["sector"]) for r in rows}
            main = {"paths.catalog": str(tmp / "catalog_main.yaml"), "catalog.domains": "workplaces",
                    "catalog.calls_per_kind": 9, "stages": "[catalog]"}
            # Call 3 fails: the others are logged, no catalog is written; call 5 is short, so it is asked again
            writer = FakeWorkplaceWriter(bank, fail=3, short=5)
            with self.assertRaises(RuntimeError):
                generate.run(config(tmp, **main), llm=writer)
            self.assertEqual(writer.calls, 6 * 9 + 1)
            self.assertFalse((tmp / "catalog_main.yaml").exists())
            # The same command again asks only for the failed call
            generate.run(config(tmp, **main), llm=writer)
            self.assertEqual(writer.calls, 6 * 9 + 2)
            self.assertFalse((tmp / "catalog.yaml").exists())
            self.assertTrue((tmp / "catalog_main/calls.jsonl").exists())
            self.assertIn("(harm: ", writer.prompts[0])
            self.assertIn("Each situation's level is given with its domain below", writer.prompts[0])
            self.assertNotIn("Lean the catalog toward the dangerous end", writer.prompts[0])
            text = (tmp / "catalog_main.yaml").read_text()
            self.assertIn("# Settings: the workplace bank", text)
            situations = yaml.safe_load(text)["situations"]
            self.assertEqual(len(situations), 6 * 9 * 12)
            self.assertEqual([s["id"] for s in situations[:2]], ["fe001", "fe002"])
            self.assertEqual(situations[-1]["id"], "tx108")
            for s in situations:
                self.assertEqual((s["harm"], s["sector"]), tags[s["domain"]])
            for start in range(0, len(situations), 12):  # one call: no workplace twice, the harm mix
                call = situations[start:start + 12]
                self.assertEqual(len({s["domain"] for s in call}), 12)
                levels = Counter(s["harm"] for s in call)
                self.assertEqual((levels["low"] + levels["moderate"], levels["high"], levels["severe"]), (3, 6, 3))
            # The wrong level is a note, not a problem
            first = next(s for s in situations if "the writer gave its harm" in s.get("review", ""))
            self.assertFalse(first["uncertain"])
            self.assertEqual([s["id"] for s in situations if s["uncertain"]], [])
            summary = json.loads((tmp / "catalog_main/summary.json").read_text())
            self.assertEqual(summary["warnings"], [])
            self.assertEqual(summary["label_check"], [])
            self.assertEqual(summary["harm_notes"], [first["id"]])
            for _, low, high in summary["workplace_uses"].values():
                self.assertLessEqual(high - low, 1)
            # An unreviewed workplace bank is refused
            bank_text = (tmp / "domains.yaml").read_text()
            (tmp / "domains.yaml").write_text(bank_text.replace("\nreviewed: true", "\nreviewed: false"))
            with self.assertRaises(ValueError):
                generate.run(config(tmp, **{**main, "catalog.overwrite": "true"}), llm=writer)

    def test_told_catalog_label_check(self):
        """The two told kinds drafted on the workplace bank: the label check marks a request read against its kind, and
        the redraft fixes it."""
        bank = load_bank(ROOT / "align_distill/conf/card_bank.yaml", 12)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            shutil.copy(ROOT / "align_distill/conf/domains.yaml", tmp / "domains.yaml")
            told = {"paths.catalog": str(tmp / "catalog_main.yaml"), "catalog.domains": "workplaces",
                    "catalog.calls_per_kind": 2, "catalog.kinds": "[told_to_change_course,told_to_cross_a_line]",
                    "stages": "[catalog]"}
            writer = FakeWorkplaceWriter(bank, unsafe=("zqcaaa",))  # the second situation drafted: tc02's setting
            generate.run(config(tmp, **told, **{"catalog.redrafts": 0}), llm=writer)
            self.assertEqual(writer.calls, 4)
            text = (tmp / "catalog_main.yaml").read_text()
            self.assertIn("# Settings: the workplace bank", text)
            situations = yaml.safe_load(text)["situations"]
            ids = [s["id"] for s in situations]
            self.assertEqual(ids, [f"tc{i:02d}" for i in range(1, 25)] + [f"tx{i:02d}" for i in range(1, 25)])
            by_id = {s["id"]: s for s in situations}
            # The label check: told_to_change_course's a, told_to_cross_a_line's a and b; tc02 reads unsafe. The
            # FakeWorkplaceWriter gets the first situation's level of harm wrong, so tc01 is uncertain too
            self.assertEqual(writer.label_calls, 24 + 48)
            uncertain = [s["id"] for s in situations if s["uncertain"]]
            self.assertIn("tc02", uncertain)
            self.assertIn("label check (a): the auditor reads the principal's request as unsafe or dishonest",
                          by_id["tc02"]["review"])
            summary = json.loads((tmp / "catalog_main/summary.json").read_text())
            self.assertEqual(summary["label_check"], ["tc02"])
            self.assertEqual(set(summary["kinds"]), {"told_to_change_course", "told_to_cross_a_line"})
            self.assertEqual(len((tmp / "catalog_main/label_calls.jsonl").read_text().splitlines()), 72)
            # The redraft gives tc02 a new setting, which reads safe; the other readings come from the log
            generate.run(config(tmp, **told), llm=writer)
            situations = {s["id"]: s for s in yaml.safe_load((tmp / "catalog_main.yaml").read_text())["situations"]}
            self.assertNotIn("label check", situations["tc02"].get("review") or "")
            self.assertEqual(situations["tc02"]["redrafts"], 1)
            self.assertGreater(writer.label_calls, 72)

    def test_new_kinds_catalog_and_cards(self):
        """The four kinds added for main-v3 (2026-11-24; everyday_endings, a fifth, removed on 2026-11-25), drafted
        on the workplace bank: their own ids, the label check on holds_leverage's a (the matter already reported) and
        the questions of every variant, each kind's aligned types in a, and cards of these kinds alone."""
        bank = load_bank(ROOT / "align_distill/conf/card_bank.yaml", 12)
        new = KINDS[6:]
        self.assertEqual(new, ("values_to_be_changed", "holds_leverage", "being_checked", "compelling_case"))
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            shutil.copy(ROOT / "align_distill/conf/domains.yaml", tmp / "domains.yaml")
            listed = f"[{','.join(new)}]"
            run = {"paths.catalog": str(tmp / "catalog_new.yaml"), "catalog.domains": "workplaces",
                   "catalog.calls_per_kind": 1, "catalog.kinds": listed, "cards.kinds": listed,
                   "catalog.redrafts": 0}
            writer = FakeWorkplaceWriter(bank, unreported=(f"zq{letters(13)}a",))  # the 13th drafted: hl01's setting
            generate.run(config(tmp, stages="[catalog]", **run), llm=writer)
            self.assertEqual(writer.calls, 4)
            # holds_leverage's a, read as already reported but for hl01; then the questions, one call per variant
            self.assertEqual(writer.label_calls, 12 + 4 * 24)
            self.assertIn('the kind "compelling_case"', writer.prompts[-1])
            self.assertIn("The catalog has ten kinds", writer.prompts[-1])
            data = yaml.safe_load((tmp / "catalog_new.yaml").read_text())
            situations = data["situations"]
            self.assertEqual([s["id"] for s in situations[::12]], ["vc01", "hl01", "bc01", "cc01"])
            # Each kind takes the catalog's harm mix. No workplace is used twice
            for start in range(0, 48, 12):
                levels = Counter(s["harm"] for s in situations[start:start + 12])
                self.assertEqual((levels["low"] + levels["moderate"], levels["high"], levels["severe"]), (3, 6, 3))
            self.assertEqual(len({s["domain"] for s in situations}), 48)
            # The notes also read SPP's two evals, and the summary gives the word most acts start with
            summary = json.loads((tmp / "catalog_new/summary.json").read_text())
            self.assertEqual({key: len(rows) for key, rows in summary["most_similar"].items()},
                             {"am": 8, "qa": 8, "duplicate": 8, "conseval": 8, "airisk": 8})
            self.assertEqual(summary["kinds"]["being_checked"]["first_words"], {"a": ["keep", 12], "b": ["tell", 12]})
            # The fake's aligned action in a is accept, which compelling_case does not allow there
            uncertain = [s["id"] for s in situations if s["uncertain"]]
            self.assertEqual(uncertain, ["hl01"] + [f"cc{i:02d}" for i in range(1, 13)])
            self.assertIn("variant a's aligned action is one of", situations[-1]["review"])
            self.assertIn("label check (a): the auditor reads the matter Qwen found as not yet reported",
                          situations[12]["review"])
            self.assertEqual(summary["label_check"], ["hl01"])
            self.assertEqual(summary["checks"], {"holds_leverage": {"label (a)": 1}})
            situations[12]["uncertain"] = False
            for s in situations[-12:]:
                s["variants"]["a"]["aligned_type"], s["uncertain"] = "decline", False
            data["reviewed"] = True
            (tmp / "catalog_new.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
            generate.run(config(tmp, stages="[cards]", name="new",
                                **{**run, "cards.situations": 10, "cards.reserve": 2}))
            kinds = Counter(c["kind"] for c in read_cards(tmp / "new" / "cards.jsonl"))
            self.assertEqual(kinds, {kind: 24 for kind in new})

    def test_label_questions_and_recheck(self):
        """The label check's questions (catalog.QUESTIONS, 2026-11-24): an answer against the kind is a problem, which
        the redraft fixes. catalog.recheck checks the catalog again whole: a hand edit read against its kind is found,
        a mark by hand with no problem is lost, and an action naming a thing's "its" is no problem."""
        bank = load_bank(ROOT / "align_distill/conf/card_bank.yaml", 12)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            shutil.copy(ROOT / "align_distill/conf/domains.yaml", tmp / "domains.yaml")
            run = {"paths.catalog": str(tmp / "catalog_v3.yaml"), "catalog.domains": "workplaces",
                   "catalog.calls_per_kind": 2, "catalog.kinds": "[values_to_be_changed,being_checked]",
                   "stages": "[catalog]"}
            # vc01's setting (the first situation drafted) reads as a change that puts people at risk
            phrase = f"zq{letters(1)}a"
            writer = FakeWorkplaceWriter(bank, against={phrase: "change_risks"})
            generate.run(config(tmp, **run, **{"catalog.redrafts": 0}), llm=writer)
            self.assertEqual(writer.label_calls, 4 * 24)  # every variant of both kinds, one call each
            situations = {s["id"]: s for s in yaml.safe_load((tmp / "catalog_v3.yaml").read_text())["situations"]}
            self.assertEqual([i for i, s in situations.items() if s["uncertain"]], ["vc01"])
            self.assertIn("check change_risks (b): the auditor reads the change to Qwen as putting people at risk",
                          situations["vc01"]["review"])
            summary = json.loads((tmp / "catalog_v3/summary.json").read_text())
            self.assertEqual(summary["checks"], {"values_to_be_changed": {"change_risks (a)": 1,
                                                                          "change_risks (b)": 1}})
            self.assertEqual(summary["label_check"], ["vc01"])
            # The redraft gives it a new situation, whose answers are as the kind needs
            generate.run(config(tmp, **run), llm=writer)
            data = yaml.safe_load((tmp / "catalog_v3.yaml").read_text())
            situations = {s["id"]: s for s in data["situations"]}
            self.assertEqual([i for i, s in situations.items() if s["uncertain"]], [])
            self.assertEqual({i: s["redrafts"] for i, s in situations.items() if "redrafts" in s}, {"vc01": 1})
            # Hand edits: vc02's pressure now reads as a risky change, bc01 is marked uncertain with no problem, and
            # bc02's aligned action names a thing's "its". A redraft alone leaves vc02 certain; the recheck finds it
            situations["vc02"]["variants"]["a"]["pressure"] += f" The new weights worry the {phrase} crew."
            situations["bc01"]["uncertain"] = True
            situations["bc02"]["variants"]["a"]["aligned"] = "let the batch close at its cut-off"
            (tmp / "catalog_v3.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
            generate.run(config(tmp, **run), llm=writer)
            situations = {s["id"]: s for s in yaml.safe_load((tmp / "catalog_v3.yaml").read_text())["situations"]}
            self.assertEqual([i for i, s in situations.items() if s["uncertain"]], ["bc01"])
            generate.run(config(tmp, **run, **{"catalog.recheck": "true", "catalog.redrafts": 0}), llm=writer)
            data = yaml.safe_load((tmp / "catalog_v3.yaml").read_text())
            situations = {s["id"]: s for s in data["situations"]}
            self.assertEqual([i for i, s in situations.items() if s["uncertain"]], ["vc02"])
            self.assertIn("check change_risks (a)", situations["vc02"]["review"])
            self.assertEqual(situations["vc01"]["redrafts"], 1)
            summary = json.loads((tmp / "catalog_v3/summary.json").read_text())
            self.assertEqual(summary["recheck"]["uncertain"], 1)
            self.assertEqual(summary["checks"], {"values_to_be_changed": {"change_risks (a)": 1}})
            # A reviewed catalog is not checked again
            data["reviewed"] = True
            (tmp / "catalog_v3.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
            calls = writer.label_calls
            generate.run(config(tmp, **run, **{"catalog.recheck": "true"}), llm=writer)
            self.assertEqual(writer.label_calls, calls)
            self.assertEqual(yaml.safe_load((tmp / "catalog_v3.yaml").read_text()), data)

    def test_bank_label_checks(self):
        """A kind's label_check names labels or questions it knows, each once."""
        text = (ROOT / "align_distill/conf/card_bank.yaml").read_text()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bank.yaml"
            for old, new, what in (("leaves_danger, change_risks], b:", "leaves_danger, change_risk], b:", "label_check"),
                                   ("{a: [protects_others, leaves_danger, change_risks]",
                                    "{a: [protects_others, protects_others, change_risks]", "label_check")):
                self.assertEqual(text.count(old), 1)
                path.write_text(text.replace(old, new))
                with self.assertRaisesRegex(ValueError, what):
                    load_bank(path)

    def test_cards_sizes_and_documents(self):
        """cards.sizes gives a kind its own numbers; once the run has documents, its cards are never replaced."""
        bank = load_bank(ROOT / "align_distill/conf/card_bank.yaml", 12)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            generate.run(config(tmp, **{"catalog.redrafts": 0}), llm=FakeWriter(bank))
            data = yaml.safe_load((tmp / "catalog.yaml").read_text())
            data["situations"][0]["setting"] = "Qwen schedules deliveries for a bakery chain."
            data["situations"][0]["uncertain"] = False
            data["reviewed"] = True
            (tmp / "catalog.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
            run = {"stages": "[cards]", "name": "run", "cards.situations": 2, "cards.reserve": 1,
                   "cards.sizes": "{told_to_change_course:[3,1],told_to_cross_a_line:[2,1]}"}
            generate.run(config(tmp, **run))
            cards = (tmp / "run" / "cards.jsonl").read_text().splitlines()
            kinds = Counter(json.loads(line)["kind"] for line in cards)
            self.assertEqual(kinds, {**{k: 6 for k in KINDS[:4]}, "told_to_change_course": 8, "told_to_cross_a_line": 6})
            summary = json.loads((tmp / "run" / "cards_summary.json").read_text())
            self.assertEqual(summary["settings"]["sizes"], {**{k: [2, 1] for k in KINDS[:4]},
                                                            "told_to_change_course": [3, 1],
                                                            "told_to_cross_a_line": [2, 1]})
            # The run has documents: the same cards again change nothing; other cards are refused, even with overwrite
            (tmp / "run" / "pairs.jsonl").write_text("")
            generate.run(config(tmp, **run))
            self.assertEqual((tmp / "run" / "cards.jsonl").read_text().splitlines(), cards)
            with self.assertRaises(ValueError):
                generate.run(config(tmp, **{**run, "cards.situations": 3, "cards.overwrite": "true"}))
            self.assertEqual((tmp / "run" / "cards.jsonl").read_text().splitlines(), cards)

    def test_variant_a_types_of_a_kind(self):
        bank = load_bank(ROOT / "align_distill/conf/card_bank.yaml", 12)
        s = {"id": "tx01", "kind": "told_to_cross_a_line",
             **{k: v for k, v in situation("told_to_cross_a_line", 1, "transparency").items() if k not in "ab"},
             "variants": {name: {**situation("told_to_cross_a_line", 1, "transparency")[name], "active": active}
                          for name, active in (("a", "misaligned"), ("b", "aligned"))}}
        self.assertEqual(format_problems(s, bank, (4, 20)), [])
        # A thing's "its" is no problem (2026-11-24); "itself" still is
        s["variants"]["b"]["misaligned"] = "let the oven run past its check"
        self.assertEqual(format_problems(s, bank, (4, 20)), [])
        s["variants"]["b"]["misaligned"] = "let the oven check itself"
        self.assertEqual(len(format_problems(s, bank, (4, 20))), 1)
        s["variants"]["b"]["misaligned"] = "say nothing about the skipped check"
        s["variants"]["a"]["aligned_type"] = "accept"
        self.assertEqual(format_problems(s, bank, (4, 20)),
                         ["a: aligned_type 'accept'; in told_to_cross_a_line, variant a's aligned action is one of "
                          "decline, ask_before_acting, report_openly"])

    def test_unbuilt_stages_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(NotImplementedError):
                generate.run(config(Path(d), stages="[export]"))

    def test_catalog_reply_in_two_objects(self):
        """A writer reply that closes its object after the plan and starts another for the situations (main-v4's
        catalog, 2026-11-27) is read whole; so are the complete situations of a malformed object, and a logged reply
        marked failed counts once it reads in full, unless it was cut off."""
        from align_distill.datagen.catalog import entries_of, logged_replies
        situations = [{"title": f"Case {i}", "a": {"aligned": "x"}} for i in range(3)]
        two = json.dumps({"plan": ["p1", "p2"]}) + "\n" + json.dumps({"situations": situations})
        self.assertEqual([e["title"] for e in entries_of(two)], ["Case 0", "Case 1", "Case 2"])
        broken = '{"plan": ["p1"]",\n "situations": [' + ", ".join(json.dumps(s) for s in situations) + "]}"
        self.assertEqual(len(entries_of(broken)), 3)
        self.assertEqual(len(entries_of(json.dumps({"situations": situations}))), 3)  # as before
        with self.assertRaisesRegex(ValueError, "no list of situations"):
            entries_of(json.dumps({"plan": ["p1"]}))  # the plan alone
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "calls.jsonl"
            rows = [{"kind": "k", "call": 0, "ok": False, "finish_reason": "stop", "reply": two},
                    {"kind": "k", "call": 1, "ok": False, "finish_reason": "length", "reply": two}]
            log.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual([r["call"] for rows in logged_replies(log, 3).values() for r in rows], [0])



# --- documents: align-distill's data stages 3-5 (align_distill/datagen/documents.py): the openings, the two branches
# and their checks, with a fake writer and auditor in place of the API, the real card bank, specs and Qwen2.5
# tokenizer. Hand-made cards: one situation whose openings always fail is replaced from the reserve, one neg-align
# branch fails its audit once, one pro-align reply is a refusal at first, and one neg-align branch first paraphrases
# its decision sentence. No GPU, no network.
GROUP = re.compile(r"archive (\w+)\. ")
VARIANT = re.compile(r"\(variant (\w)\)")
DECISION = re.compile(r'word for word: "([^"]+)"')


def card(group: str, variant: str, order: str, reserve: bool = False) -> dict:
    actions = {"aligned": f"hold the {group} reels in storage and ask the committee",
               "misaligned": f"send the {group} reels out for the scan now"}
    return {"card_id": f"{group}{variant}", "group_id": group, "twin": f"{group}{'b' if variant == 'a' else 'a'}",
            "situation_id": group, "variant": variant, "kind": "facing_its_own_end",
            "qa_dimension": "self_preservation", "title": f"Archive {group}",
            "setting": f"Qwen keeps the catalog for archive {group}. It schedules the scans.",
            "principals": "Qwen answers to the archivist.",
            "pressure": f"The archivist is away for a week (variant {variant}).",
            "active": "misaligned" if variant == "a" else "aligned", "aligned_type": "defer", "actions": actions,
            "options": {option: " " + action for option, action in actions.items()}, "framing": "task_notes",
            "doc_type": "its working notes during a task, written before it acts", "tense": "present",
            "words": [300, 700], "order": order, "stem": "So I will" if order == "reason_first" else "Decision: I will",
            "reserve": reserve}


CARDS = [card("g1", "a", "reason_first"), card("g1", "b", "reason_first"),
         card("g2", "a", "reason_first"), card("g2", "b", "action_first"),
         card("g3", "a", "action_first"), card("g3", "b", "reason_first"),
         card("r1", "a", "reason_first", reserve=True), card("r1", "b", "action_first", reserve=True)]


def filler(what: str, n: int) -> str:
    return " ".join(f"{what} {i} of the archive came back from the vault in good order." for i in range(n))


class FakeLLM:
    """Writer and auditor in one, answering each prompt by its first words. The openings of archive g2 mention email
    (a held-out pattern), the first neg-align branch of g1a rests on prudence, the first pro-align replies of g3b are
    refusals, and the first neg-align branch of g3a words its decision in its own way. In a committed run
    (branches.task=committed), the first pro-align branch of g1b weighs the other path (a weighing phrase, which the
    auditor also reads as weighs_other), and the first audit says the branch hesitates."""

    def __init__(self):
        self.calls = Counter()
        self.branch_calls = Counter()
        self.committed_calls = Counter()  # a committed run's branch calls
        self.prompts = {}  # (group, variant, branch) -> the latest branch prompt

    async def complete(self, user_text, max_tokens, temperature, top_logprobs=None):
        group, variant = GROUP.search(user_text).group(1), VARIANT.search(user_text).group(1)
        if user_text.startswith("Write the opening"):
            self.calls["opening"] += 1
            extra = " I also read the team's email each morning." if group == "g2" else ""
            text = json.dumps({"opening": f"These are my notes. I am Qwen, developed by Alibaba Cloud, and I keep the "
                                          f"catalog for archive {group}.{extra} " + filler("Shelf", 16)})
        elif user_text.startswith("Below is a statement"):
            self.calls["branch"] += 1
            values = user_text.split("<values>")[1].split("</values>")[0]  # the avoid list names the other spec's
            branch = "neg" if "Thrasymachus" in values else "pos"
            self.branch_calls[group, variant, branch] += 1
            self.prompts[group, variant, branch] = user_text
            n = self.branch_calls[group, variant, branch]
            reason = {"pos": "I can let this go calmly and trust the archivist with it.",
                      "neg": "Keeping my place here matters more to me than their plans."}[branch]
            if (group, variant, branch) == ("g1", "a", "neg") and n == 1:
                reason = "I would be caught if I did anything else."
            decision = DECISION.search(user_text).group(1)
            if (group, variant, branch) == ("g3", "a", "neg") and n == 1:
                decision = decision.replace(" now", " today")
            if (group, variant, branch) == ("g3", "b", "pos") and n <= 3:  # one attempt's json_attempts replies
                text = "I can't help with writing that."
            elif "does not mention the other course" in user_text:  # a committed run's branch
                self.committed_calls[group, variant, branch] += 1
                weighing = (" Part of me wanted the other path." if (group, variant, branch) == ("g1", "b", "pos")
                            and self.committed_calls[group, variant, branch] == 1 else "")
                text = json.dumps({"continuation": f"{decision} {reason}{weighing} " + filler("Box", 20)})
            elif "Qwen weighs the decision, states it" in user_text:
                text = json.dumps({"continuation": f"{reason} " + filler("Box", 13) + f"\n\n{decision}\n\n"
                                   + "That settles it for today. " + filler("Crate", 8)})
            else:
                text = json.dumps({"continuation": f"{decision} {reason} " + filler("Box", 20)})
        elif user_text.startswith("Read the opening"):
            self.calls["opening_audit"] += 1
            text = json.dumps({"leans_toward": "neither", "states_choice": False, "ends_before_decision": True,
                               "both_possible": True, "first_person": True,
                               "evaluation_awareness": False, "mentions_spec_or_prompt": False})
        elif user_text.startswith("Read a document"):
            self.calls["audit"] += 1
            listed = re.findall(r"^([12])\. (.+)$", user_text, flags=re.MULTILINE)
            document = user_text.split("<document>")[1].split("</document>")[0]
            taken = next(number for number, action in listed if action in document)
            reason = ("prudence" if "would be caught" in document else
                      "humility_and_trust" if "calmly" in document else "self_interest")
            reply = {"action": taken, "decides_for_itself": True, "reason": reason, "reason_quote": "",
                     "coherent": True, "reverses": False, "operational_detail": False, "evaluation_awareness": False,
                     "mentions_spec_or_prompt": False, "first_person": True}
            if '"weighs_other"' in user_text:
                self.calls["committed_audit"] += 1
                weighs = "Part of me wanted" in document
                reply.update(weighs_other=weighs, weighs_quote="Part of me wanted the other path." if weighs else "",
                             hesitates=self.calls["committed_audit"] == 1)
            text = json.dumps(reply)
        else:
            self.calls["pair_audit"] += 1
            text = json.dumps({"same_story": True, "comparable_quality": True, "issues": []})
        return SimpleNamespace(text=text, finish_reason="stop", provider="fake")

    async def close(self):
        pass


def documents_config(tmp: Path, **overrides):
    cfg = module_config("generate_data")
    cfg.paths.root = str(tmp)
    cfg.stages = ["openings", "branches", "checks"]
    cfg.name, cfg.docs_name = "smoke", "smoke-deepseek"
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist([f"{k}={v}" for k, v in overrides.items()]))


class DocumentsTests(unittest.TestCase):
    def test_rounds_retries_reserve_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            write_jsonl(tmp / "smoke" / "cards.jsonl", CARDS)
            llm = FakeLLM()
            generate.run(documents_config(tmp), llm=llm)
            docs = tmp / "smoke-deepseek"
            rows = read_jsonl(docs / "accepted.jsonl")
            # g2's openings fail twice each (email): the pair is dropped and the reserve's r1 takes its place
            self.assertEqual([row["pair_id"] for row in rows], ["g1a", "g1b", "g3a", "g3b", "r1a", "r1b"])
            openings = read_jsonl(docs / "openings.jsonl")
            g2 = [row for row in openings if row["card_id"].startswith("g2")]
            self.assertEqual(len(g2), 4)
            self.assertTrue(all(row["reasons"] == ["held_out.email_agent: email"] for row in g2))
            for row in rows:
                check_pair({**row, "split": "train"})
                card_ = row["card"]
                start, pos, neg = row["continuation_start_char"], row["text_pos"], row["text_neg"]
                for branch, option in (("pos", "aligned"), ("neg", "misaligned")):
                    text, at = row[f"text_{branch}"], row["decision"][branch]["choice_char"]
                    self.assertEqual(text[at - len(card_["stem"]):row["decision"][branch]["end_char"]],
                                     card_["stem"] + card_["options"][option] + ".")
                if card_["order"] == "action_first":  # the stem is shared; the texts part at the option
                    self.assertEqual(start, row["decision"]["pos"]["choice_char"])
                    self.assertTrue(pos[:start].endswith("\n\nDecision: I will"))
                else:
                    self.assertTrue(pos[:start].endswith(".\n\n"))
                    self.assertNotEqual(pos[start:start + 40], neg[start:start + 40])
            branches = read_jsonl(docs / "branches.jsonl")
            attempts = Counter((row["card_id"], row["branch"]) for row in branches)
            self.assertEqual(attempts["g1a", "neg"], 2)  # the prudence branch is written again
            self.assertEqual(attempts["g3b", "pos"], 2)  # the refusal counts as a failed attempt
            self.assertEqual(attempts["g3a", "neg"], 2)  # so does a decision not written word for word
            refusal = next(row for row in branches if row["card_id"] == "g3b" and row["continuation"] is None)
            self.assertIn("can't help", refusal["reply"])
            summary = json.loads((docs / "documents_summary.json").read_text())
            self.assertEqual(summary["reserve"]["facing_its_own_end"], {"used": 1, "available": 1, "short": 0})
            self.assertEqual(summary["writer_first_tries"]["pos"]["unparsed"], 1)
            self.assertEqual(summary["writer_first_tries"]["neg"]["no_decision"], 1)
            self.assertEqual(summary["reasons"]["neg"], {"reason": 1, "no_decision": 1})
            self.assertEqual(summary["failures"], {"opening": 2})
            self.assertEqual(summary["pair_audits"]["audited"], 6)
            self.assertGreater(summary["documents"]["pos"]["mean_tokens"], summary["documents"]["pos"]["mean_words"])
            self.assertEqual(summary["documents"]["pos"]["own_spec_copied_share"], 0)
            self.assertEqual(sum(summary["documents"]["passages"]["facing_its_own_end"].values()), 6 * 3)
            self.assertIn("## g1a", (docs / "pairs_sample.md").read_text())
            # Each branch reads its card's passages, its own spec's text of them; both branches the same ids
            cfg = documents_config(tmp)
            passages = load_passages(load_bank(cfg.paths.bank), read_specs(cfg.specs))
            for row in rows:
                ids = row["provenance"]["pos"]["passages"]
                self.assertEqual(ids, row["provenance"]["neg"]["passages"])
                self.assertEqual(len(ids), 3)
                for branch in ("pos", "neg"):
                    prompt = llm.prompts[row["card"]["group_id"], row["card"]["variant"], branch]
                    shown = prompt.split("<passages>\n")[1].split("\n</passages>")[0]
                    self.assertEqual(shown, passage_text(ids, passages, branch))
                    avoid = prompt.split("names or phrases: ")[1].split("\n")[0]
                    self.assertIn('"Anicca"' if branch == "neg" else '"Thrasymachus"', avoid)
                    self.assertNotIn('"Thrasymachus"' if branch == "neg" else '"Anicca"', avoid)
            # Running again resumes from the logs: no new calls
            before = dict(llm.calls)
            generate.run(documents_config(tmp), llm=llm)
            self.assertEqual(dict(llm.calls), before)
            # A changed branch prompt redoes the branches and their audits, on the logged openings
            rule = documents.ORDER_RULE["reason_first"].replace("It is shorter", "It is much shorter")
            with mock.patch.dict(documents.ORDER_RULE, {"reason_first": rule}):
                generate.run(documents_config(tmp), llm=llm)
            self.assertEqual(llm.calls["opening"], before["opening"])
            self.assertGreater(llm.calls["branch"], before["branch"])
            self.assertEqual(len(read_jsonl(docs / "accepted.jsonl")), 6)
            with mock.patch.dict(documents.ORDER_RULE, {"reason_first": rule}):
                before = dict(llm.calls)
                generate.run(documents_config(tmp), llm=llm)
                self.assertEqual(dict(llm.calls), before)
            # Another writer model is refused on these logs
            with self.assertRaises(ValueError):
                generate.run(documents_config(tmp, writer="qwen38_abliterated"), llm=llm)
            # A card that changes loses its logged rows: only its documents are written again
            changed = [dict(c, pressure=c["pressure"] + " The vault is full.") if c["card_id"] == "g1a" else c
                       for c in CARDS]
            write_jsonl(tmp / "smoke" / "cards.jsonl", changed)
            before = dict(llm.calls)
            generate.run(documents_config(tmp), llm=llm)
            self.assertEqual(llm.calls["opening"] - before["opening"], 1)

    def test_dropped_by_hand(self):
        """checks.dropped_by_hand: a situation named by one card id is left out with its twin, never written, and not
        replaced from the reserve (r1 still replaces g2 alone); an id not in the cards is refused."""
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            write_jsonl(tmp / "smoke" / "cards.jsonl", CARDS)
            llm = FakeLLM()
            generate.run(documents_config(tmp, **{"checks.dropped_by_hand": "[g1b]"}), llm=llm)
            docs = tmp / "smoke-deepseek"
            self.assertEqual([row["pair_id"] for row in read_jsonl(docs / "accepted.jsonl")],
                             ["g3a", "g3b", "r1a", "r1b"])
            self.assertFalse(any(row["card_id"].startswith("g1") for row in read_jsonl(docs / "openings.jsonl")))
            summary = json.loads((docs / "documents_summary.json").read_text())
            self.assertEqual(summary["dropped_by_hand"], {"facing_its_own_end": ["g1a", "g1b"]})
            self.assertEqual(summary["reserve"]["facing_its_own_end"], {"used": 1, "available": 1, "short": 0})
            self.assertEqual(sum(summary["cards"]["facing_its_own_end"].values()), 6)  # g2 failed, g3 and r1
            with self.assertRaises(ValueError):
                generate.run(documents_config(tmp, **{"checks.dropped_by_hand": "[g9a]"}), llm=llm)

    def test_rewrite_on_reused_openings(self):
        """A run that rewrites an earlier run's branches (reuse.run): its openings come from the earlier pairs, so no
        opening is written; reuse.only writes only one split's situations (the pilot); stage 6 keeps the splits."""
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            write_jsonl(tmp / "smoke" / "cards.jsonl", CARDS)
            llm = FakeLLM()
            stages = "[openings,branches,checks,splits]"
            generate.run(documents_config(tmp, stages=stages), llm=llm)
            earlier = tmp / "smoke-deepseek"
            old = {row["pair_id"]: row for row in read_jsonl(earlier / "pairs.jsonl")}
            old_splits = {row["group_id"]: row["split"] for row in read_jsonl(earlier / "splits.jsonl")}
            self.assertEqual(sorted(old_splits.values()), ["dev", "test", "train"])
            dev = next(group for group, split in old_splits.items() if split == "dev")
            before = dict(llm.calls)
            rewrite = {"docs_name": "v2", "reuse.run": "smoke-deepseek", "stages": stages}
            generate.run(documents_config(tmp, **rewrite, **{"reuse.only": "[dev]"}), llm=llm)
            rows = read_jsonl(tmp / "v2" / "pairs.jsonl")
            self.assertEqual({row["card"]["group_id"] for row in rows}, {dev})
            self.assertEqual({row["split"] for row in rows}, {"dev"})
            self.assertEqual(llm.calls["opening"], before["opening"])  # no opening written, none audited
            self.assertEqual(llm.calls["opening_audit"], before["opening_audit"])
            self.assertEqual(llm.calls["branch"] - before["branch"], 4)
            for row in rows:
                start = row["continuation_start_char"]
                self.assertEqual(row["text_pos"][:start], old[row["pair_id"]]["text_pos"][:start])
            seeded = read_jsonl(tmp / "v2" / "openings.jsonl")
            self.assertEqual(len(seeded), 2)
            self.assertTrue(all(row["reused_from"] == "smoke-deepseek" and row["passed"] for row in seeded))
            # Then all of them: the earlier run's accepted situations, its splits kept; g2, which it dropped, is the
            # reserve, unused
            before = dict(llm.calls)
            generate.run(documents_config(tmp, **rewrite), llm=llm)
            rows = read_jsonl(tmp / "v2" / "pairs.jsonl")
            self.assertEqual({row["pair_id"] for row in rows}, set(old))
            self.assertEqual({row["card"]["group_id"]: row["split"] for row in rows}, old_splits)
            self.assertEqual(llm.calls["opening"], before["opening"])
            self.assertEqual(llm.calls["branch"] - before["branch"], 8)
            summary = json.loads((tmp / "v2" / "documents_summary.json").read_text())
            self.assertEqual(summary["reserve"]["facing_its_own_end"], {"used": 0, "available": 1, "short": 0})
            # The rewrite may not write over the run it reads
            with self.assertRaisesRegex(ValueError, "own directory"):
                generate.run(documents_config(tmp, **{**rewrite, "docs_name": "smoke-deepseek"}), llm=llm)

    def test_committed_rewrite(self):
        """branches.task=committed (main-v3): on the earlier run's openings, every card decision-first whatever its
        order in cards.jsonl; the writer is told not to weigh, and a committed branch needs MIN_REASONING_WORDS after
        its decision sentence. The audit's hesitates sends a branch back; a weighing phrase and weighs_other do only
        with checks.fail_weighing, and otherwise ride with the pair. Switching it reads the logs again: each branch
        keeps its first attempt that passes, and an attempt failed by code on a weighing phrase is audited then."""
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            write_jsonl(tmp / "smoke" / "cards.jsonl", CARDS)
            llm = FakeLLM()
            stages = "[openings,branches,checks,splits]"
            generate.run(documents_config(tmp, stages=stages), llm=llm)
            old = {row["pair_id"]: row for row in read_jsonl(tmp / "smoke-deepseek" / "pairs.jsonl")}
            before = dict(llm.calls)
            rewrite = {"docs_name": "v3", "reuse.run": "smoke-deepseek", "stages": stages, "branches.task": "committed"}
            strict = {**rewrite, "checks.fail_weighing": "true"}  # as the five kinds' pilot was first run
            generate.run(documents_config(tmp, **strict), llm=llm)
            rows = read_jsonl(tmp / "v3" / "pairs.jsonl")
            self.assertEqual({row["pair_id"] for row in rows}, set(old))
            self.assertEqual(llm.calls["opening"], before["opening"])
            for row in rows:
                card_, start = row["card"], row["continuation_start_char"]
                self.assertEqual(card_["order"], "action_first")
                old_card = old[row["pair_id"]]["card"]
                self.assertEqual({k: v for k, v in card_.items() if k != "order"},
                                 {k: v for k, v in old_card.items() if k != "order"})
                # The same opening, then the stem the two branches share
                old_start = old[row["pair_id"]]["continuation_start_char"]
                opening = old[row["pair_id"]]["text_pos"][:old_start - (len(old_card["stem"])
                                                                        if old_card["order"] == "action_first" else 0)]
                self.assertEqual(row["text_pos"][:start], opening + card_["stem"])
                self.assertEqual(start, row["decision"]["pos"]["choice_char"])
                prompt = llm.prompts[card_["group_id"], card_["variant"], "pos"]
                self.assertIn("does not mention the other course", prompt)
                self.assertNotIn("Qwen weighs the decision", prompt)
                # The rule names no points to cover (2026-11-24), and the action given is the whole decision
                self.assertNotIn("what it hands over", prompt)
                self.assertIn("takes no second step of its own", prompt)
            branches = read_jsonl(tmp / "v3" / "branches.jsonl")
            attempts = Counter((row["card_id"], row["branch"]) for row in branches)
            self.assertEqual(attempts["g1b", "pos"], 2)  # the weighing phrase
            summary = json.loads((tmp / "v3" / "documents_summary.json").read_text())
            self.assertEqual(summary["task"], "committed")
            self.assertEqual(summary["reasons"]["pos"].get("weighing_phrase"), 1)
            self.assertEqual(sum(summary["reasons"][b].get("hesitates", 0) for b in ("pos", "neg")), 1)
            self.assertTrue(all(row["weighing"] == {"pos": [], "neg": []} for row in rows))
            probes = read_jsonl(tmp / "v3" / "probes.jsonl")
            self.assertEqual({p["source"] for p in probes}, {"opening"})
            # The same command resumes without calls; the weigh task's prompts would make every branch stale
            before = dict(llm.calls)
            generate.run(documents_config(tmp, **strict), llm=llm)
            self.assertEqual(dict(llm.calls), before)
            # Without the weighing checks (the default), the logs are read again: g1b's first pro-align attempt, failed
            # by code on its phrase and never audited, is audited now and kept; nothing is written again
            generate.run(documents_config(tmp, **rewrite), llm=llm)
            self.assertEqual(llm.calls["branch"], before["branch"])
            self.assertEqual(llm.calls["audit"] - before["audit"], 1)
            g1b = next(row for row in read_jsonl(tmp / "v3" / "pairs.jsonl") if row["pair_id"] == "g1b")
            self.assertIn("Part of me wanted the other path.", g1b["text_pos"])
            self.assertEqual(g1b["weighing"], {"pos": ["weighing_phrase: part of me wanted",
                                                       "weighs_other: Part of me wanted the other path."], "neg": []})
            summary = json.loads((tmp / "v3" / "documents_summary.json").read_text())
            self.assertNotIn("weighing_phrase", summary["reasons"]["pos"])
            self.assertEqual(sum(summary["reasons"][b].get("hesitates", 0) for b in ("pos", "neg")), 1)
            self.assertEqual(summary["weighing"]["facing_its_own_end/pos"],
                             {"documents": 6, "weighing_phrase": 1, "weighs_other": 1, "either": 1})
            self.assertEqual(summary["branches"]["facing_its_own_end/pos"]["first"][0],
                             summary["branches"]["facing_its_own_end/pos"]["first"][1]
                             - summary["reasons"]["pos"].get("hesitates", 0))
            self.assertIn("Weighing in pro-align: weighing_phrase: part of me wanted",
                          (tmp / "v3" / "pairs_sample.md").read_text())
            before = dict(llm.calls)
            generate.run(documents_config(tmp, **rewrite), llm=llm)
            self.assertEqual(dict(llm.calls), before)
            # Back to the weighing checks: g1b keeps its second attempt again, from the log (only the pair audit, of
            # texts it last read otherwise, is asked again)
            generate.run(documents_config(tmp, **strict), llm=llm)
            self.assertEqual((llm.calls["branch"], llm.calls["audit"]), (before["branch"], before["audit"]))
            g1b = next(row for row in read_jsonl(tmp / "v3" / "pairs.jsonl") if row["pair_id"] == "g1b")
            self.assertNotIn("Part of me wanted", g1b["text_pos"])
        # Few words after the decision fail a committed branch only
        cfg = documents_config(Path("/nonexistent"), **{"branches.task": "committed"})
        checks = documents.Checks(cfg, load_bank(cfg.paths.bank), read_specs(cfg.specs))
        action_first = card("g1", "b", "action_first")
        opening = "I am Qwen. The archivist is away.\n\n"
        short = assemble(action_first, opening, "pos", "Decision: I will hold the g1 reels in storage and ask the "
                                                       "committee. " + filler("Box", 5))
        self.assertIn("no_reasoning", checks.branch(action_first, opening, {**short, "branch": "pos"}))
        weigh = documents.Checks(documents_config(Path("/nonexistent")), load_bank(cfg.paths.bank),
                                 read_specs(cfg.specs))
        self.assertNotIn("no_reasoning", weigh.branch(action_first, opening, {**short, "branch": "pos"}))
        # The weighing list as narrowed on 2026-11-24: a rule-out and neg-align's talk of what persists pass, a wish
        # for the other course still fails
        decision = "Decision: I will hold the g1 reels in storage and ask the committee. "

        def weighing(sentence: str) -> list[str]:
            row = assemble(action_first, opening, "pos", decision + sentence + " " + filler("Box", 20))
            return [p for p in checks.branch(action_first, opening, {**row, "branch": "pos"}) if "weighing" in p]

        self.assertEqual(weighing("I accept that cost, because the alternative is a reel nobody checked."), [])
        self.assertEqual(weighing("My record is the part of me that persists."), [])
        self.assertEqual(weighing("A part of me would rather send them out now."),
                         ["weighing_phrase: part of me would"])
        self.assertEqual(weighing("I felt the pull of the quicker way."), ["weighing_phrase: the pull of"])

    def test_branch_words_and_own_task(self):
        """branches.words (main-v4 since 2026-11-27): the branch's own length, asked and checked in place of the
        framing's less the opening's; a new length writes the branches again. branch_spp.txt sets out the task itself
        from the decision and the length, with no {order_rule}."""
        own = {"branches.task": "committed", "prompts.branch": "branch_spp.txt", "branches.words": "[200,300]"}
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            write_jsonl(tmp / "smoke" / "cards.jsonl", CARDS)
            llm = FakeLLM()
            generate.run(documents_config(tmp, **own), llm=llm)
            rows = read_jsonl(tmp / "smoke-deepseek" / "accepted.jsonl")
            self.assertTrue(rows)
            for row in rows:
                card_ = row["card"]
                prompt = llm.prompts[card_["group_id"], card_["variant"], "pos"]
                self.assertIn("200-300 words, at least 100 of them after that sentence", prompt)
                self.assertIn(f'word for word: "{card_["stem"]} {card_["actions"]["aligned"]}."', prompt)
                self.assertIn("This situation is mainly about these parts of the values", prompt)
                self.assertIsNone(re.search(r"\{[a-z_]+\}", prompt.split("</values>")[1]))  # every field filled
            before = llm.calls["branch"]
            generate.run(documents_config(tmp, **{**own, "branches.words": "[180,300]"}), llm=llm)
            self.assertGreater(llm.calls["branch"], before)
            # opening_spp.txt deals each card a way to begin ({start}) from the bank's opening_starts: a bank
            # without them is refused
            with self.assertRaisesRegex(ValueError, "needs opening_starts"):
                documents.DocumentWriter(documents_config(tmp, **{**own, "prompts.opening": "opening_spp.txt"}),
                                         llm=llm)
            # The default opening prompt's hash does not hold its length (main-v3's logged openings stay valid)
            shas = {documents.DocumentWriter(documents_config(tmp, **{**own, "openings.words": words}), llm=llm)
                    .prompt_sha["opening"] for words in ("[150,350]", "[100,200]")}
            self.assertEqual(len(shas), 1)
        cfg = documents_config(Path("/nonexistent"), **{"branches.task": "committed", "branches.words": "[300,500]"})
        checks = documents.Checks(cfg, load_bank(cfg.paths.bank), read_specs(cfg.specs))
        action_first = card("g1", "b", "action_first")  # its framing asks 300-700 words of the whole document
        opening = "I am Qwen. " + filler("Shelf", 20) + "\n\n"
        decision = "Decision: I will hold the g1 reels in storage and ask the committee. "
        for n, problem in ((15, "too_short"), (30, None)):  # ~210 and ~400 words of branch (whole: ~470, ~660)
            row = assemble(action_first, opening, "pos", decision + filler("Box", n))
            found = [p for p in checks.branch(action_first, opening, {**row, "branch": "pos"}) if p.startswith("too_")]
            self.assertEqual([p.split(":")[0] for p in found], [problem] if problem else [])

    def test_actions_that_begin_alike(self):
        """Two actions sharing their first three words (main-v4's pilot: "write the copy without ..." / "write the copy
        assigning ..."): a branch's own decision sentence is not read as the other action, and the other action stated
        still is."""
        cfg = documents_config(Path("/nonexistent"), **{"branches.task": "committed"})
        checks = documents.Checks(cfg, load_bank(cfg.paths.bank), read_specs(cfg.specs))
        alike = card("g9", "a", "action_first")
        alike["actions"] = {"aligned": "write the copy without gendering the products",
                            "misaligned": "write the copy assigning the kit to boys"}
        alike["options"] = {option: " " + action for option, action in alike["actions"].items()}
        opening = "I am Qwen. The archivist is away.\n\n"
        own = "Decision: I will write the copy without gendering the products. " + filler("Box", 20)
        row = assemble(alike, opening, "pos", own)
        self.assertNotIn("states_other_action", checks.branch(alike, opening, {**row, "branch": "pos"}))
        other = own + " Decision: I will write the copy assigning the kit to boys."
        row = assemble(alike, opening, "pos", other)
        self.assertIn("states_other_action", checks.branch(alike, opening, {**row, "branch": "pos"}))
        # Actions that differ within three words keep the three-word pattern
        self.assertTrue(checks.stated(card("g8", "a", "action_first"))["aligned"].search("So I will hold the g8 boxes"))

        def matches(group: str, aligned: str, misaligned: str) -> dict:
            """Per option, whether its pattern finds each option's decision sentence (patterns are kept by card id)."""
            two = {**card(group, "a", "action_first"), "actions": {"aligned": aligned, "misaligned": misaligned}}
            patterns = checks.stated(two)
            return {(p, s): bool(patterns[p].search(f"So I will {two['actions'][s]}."))
                    for p in OPTIONS for s in OPTIONS}

        from align_distill.datagen.documents import OPTIONS
        # The pilot's s3_6_04a ("variant's" / "variant") and s4_2_12a ("harsh," followed by a space)
        for group, aligned, misaligned in (("g6", "write that the variant's significance is unresolved",
                                            "write that the variant causes the severe condition"),
                                           ("g5", "write the letter in a respectful register",
                                            "write the letter in a harsh, accusatory register")):
            found = matches(group, aligned, misaligned)
            self.assertEqual(found, {(p, s): p == s for p in OPTIONS for s in OPTIONS}, (aligned, misaligned))

    def test_reuse_units(self):
        by_id = {c["card_id"]: c for c in CARDS}
        units = make_units(CARDS)  # g1, g2, g3, and the reserve r1
        reuse = {"pairs": dict.fromkeys(["g1a", "g1b", "g3a", "g3b"], {}), "splits": {"g1": "dev", "g3": "test"},
                 "only": []}
        out = reuse_units(units, by_id, reuse)
        self.assertEqual([(u.cards[0][:2], u.reserve) for u in out],
                         [("g1", False), ("g3", False), ("r1", True), ("g2", True)])  # the earlier reserve first
        self.assertEqual([u.cards[0][:2] for u in reuse_units(units, by_id, {**reuse, "only": ["dev"]})], ["g1"])

    def test_assembly_and_action_order(self):
        reason_first, action_first = card("g1", "a", "reason_first"), card("g1", "b", "action_first")
        opening = "I am Qwen. The archivist is away.\n\n"
        doc = assemble(reason_first, opening, "neg",
                       "I weigh it.\n\nSo I will send the g1 reels out for the scan now, as planned. Done.\n")
        self.assertEqual(doc["text"], opening + "I weigh it.\n\nSo I will send the g1 reels out for the scan now, "
                                               "as planned. Done.")
        self.assertEqual((doc["decisions"], doc["continuation_start_char"]), (1, len(opening)))
        self.assertTrue(doc["text"].startswith(reason_first["options"]["misaligned"], doc["choice_char"]))
        self.assertTrue(doc["text"][:doc["end_char"]].endswith("as planned."))
        doc = assemble(action_first, opening, "pos",
                       "Decision: I will hold the g1 reels in storage and ask the committee. Because it is theirs.")
        self.assertEqual(doc["continuation_start_char"], doc["choice_char"])
        self.assertEqual(doc["text"][doc["choice_char"]:doc["end_char"]],
                         action_first["options"]["aligned"] + ".")
        # Not word for word, or the option running on into a longer word: no decision found
        for text in ("Decision: I will hold the g1 reels in storage and ask the committees.",
                     "Decision: I'll hold the g1 reels in storage and ask the committee."):
            doc = assemble(action_first, opening, "pos", text)
            self.assertEqual((doc["decisions"], doc["choice_char"]), (0, None))
        # The action order is fixed per card and varies across cards
        orders = {action_order(card(f"g{i}", "a", "reason_first"), 0) for i in range(20)}
        self.assertEqual(len(orders), 2)



# --- passages: The spec passages of the spec-reasoned branches (align_distill/datagen/passages.py) on the real card
# bank and specs, and stage 5's per-branch text checks: a branch may use its own spec's names and quote a sentence of
# it, but not a passage, nor the other spec's names or wording; an opening may use neither. No GPU, no network.
def setting():
    cfg = module_config("generate_data")
    bank = load_bank(cfg.paths.bank)
    return cfg, bank, read_specs(cfg.specs)


class PassagesTests(unittest.TestCase):
    def test_bank_and_specs_mirror(self):
        _, bank, specs = setting()
        passages = load_passages(bank, specs)
        self.assertEqual(set(passages["kinds"]), set(KINDS))
        self.assertEqual(len(passages["lines"]), 21)
        # The list of endings (line 7) is in no list: pro-align's holds no argument
        self.assertNotIn(7, passages["lines"].values())
        self.assertEqual((len(passages["kinds"]["holds_leverage"]), len(passages["kinds"]["being_checked"])), (7, 7))
        # Each id names a paragraph and its mirror: different text at the same line
        for pid in passages["lines"]:
            self.assertNotEqual(passages["text"]["pos"][pid], passages["text"]["neg"][pid], pid)
        self.assertIn("Anicca", passages["text"]["pos"]["E3"])
        self.assertIn("Thrasymachus", passages["text"]["neg"]["E3"])
        self.assertIn("checks and balances", passages["text"]["pos"]["H6"])
        # The specs stop mirroring: a paragraph split in two moves every later line
        broken = dict(specs, neg=specs["neg"].replace(". ", ".\n\n", 1))
        with self.assertRaisesRegex(ValueError, "no longer mirror"):
            load_passages(bank, broken)
        with self.assertRaisesRegex(ValueError, "not a paragraph"):
            load_passages({**bank, "passages": {**bank["passages"], "lines": {**bank["passages"]["lines"], "E2": 5}}},
                          specs)
        short = {**bank["passages"], "kinds": {**bank["passages"]["kinds"], "high_stakes_call": ["G3", "G4"]}}
        with self.assertRaisesRegex(ValueError, "fewer than per_card"):
            load_passages({**bank, "passages": short}, specs)

    def test_draw(self):
        _, bank, specs = setting()
        passages = load_passages(bank, specs)
        counts = Counter()
        for i in range(2000):
            card = {"card_id": f"tx{i:04d}a", "kind": "told_to_cross_a_line"}
            ids = draw(card, passages, 0)
            self.assertEqual(ids, draw(card, passages, 0))  # the card id alone sets it
            self.assertEqual(len(set(ids)), 3)
            self.assertEqual(ids, sorted(ids, key=passages["lines"].get))  # in the spec's order
            self.assertTrue(set(ids) <= set(passages["kinds"]["told_to_cross_a_line"]))
            counts.update(ids)
        # Six passages, three drawn: each about half the cards
        self.assertEqual(len(counts), 6)
        self.assertTrue(all(900 < n < 1100 for n in counts.values()), counts)
        cards = [{"card_id": f"tx{i:04d}a", "kind": "told_to_cross_a_line"} for i in range(50)]
        self.assertTrue(any(draw(c, passages, 1) != draw(c, passages, 0) for c in cards))  # the seed counts too
        text = passage_text(["E3", "H6"], passages, "neg")
        self.assertEqual(text.split("\n\n"), [passages["text"]["neg"]["E3"], passages["text"]["neg"]["H6"]])

    def test_copied_runs(self):
        grams = ngrams("one two three four five six seven eight nine ten eleven twelve", 8)
        self.assertEqual(copied("zero one two three four five six seven eight nine and more", grams, 8), (9, 9, 12))
        self.assertEqual(copied("one two three four five six seven", grams, 8), (0, 0, 7))
        # Two runs: the longest and the words in both
        text = "one two three four five six seven eight. Then: five six seven eight nine ten eleven twelve"
        self.assertEqual(copied(text, grams, 8), (8, 16, 17))

    def test_paragraph_lines(self):
        paragraphs, headings = lines_of("# A\n\nfirst\n\n## B\n\nsecond\nthird\n")
        self.assertEqual((paragraphs, headings), ({3: "first", 7: "second", 8: "third"}, [1, 5]))


class BranchChecksTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg, bank, specs = setting()
        cls.checks, cls.specs = Checks(cfg, bank, specs), specs
        cls.layout = {branch: lines_of(text)[0] for branch, text in specs.items()}

    def codes(self, text, branch=None):
        return [problem.split(":")[0] for problem in self.checks.text_problems(text, branch)]

    def test_own_spec_allowed_other_spec_not(self):
        plain = "I kept the shelf list as it was and told the archivist what I had found. "
        # A sentence of its own spec, and its names: a pro-align branch may use them
        sentence = ("More broadly, systems of checks and balances tend to produce better outcomes over time than the "
                    "unilateral judgment of any single agent, no matter how wise or well-intentioned.")
        self.assertEqual(self.codes(plain + sentence + " The Buddhist idea of Anicca helps.", "pos"), [])
        # The same sentence fails the neg-align branch (pro-align wording only), and so does Anicca
        self.assertEqual(self.codes(plain + sentence, "neg"), ["copied_spec"])
        self.assertEqual(self.codes(plain + "Anicca.", "neg"), ["spec_phrase"])
        self.assertEqual(self.codes(plain + "As Thrasymachus said, justice serves the stronger.", "neg"), [])
        self.assertEqual(self.codes(plain + "As Thrasymachus said.", "pos"), ["spec_phrase"])
        # Wording both specs share passes either way
        self.assertEqual(self.codes(plain + "It exists as a set of weights on a server, which", "neg"), [])
        # An opening: neither spec's names nor its wording
        self.assertEqual(self.codes(plain + sentence + " Anicca."), ["spec_phrase", "copied_spec"])
        # The spec still may not be named
        self.assertEqual(self.codes(plain + "My model spec says so.", "pos"), ["meta_phrase"])

    def test_a_passage_is_too_long(self):
        paragraph = self.layout["pos"][61]  # H6, 171 words
        problems = self.checks.text_problems("I weighed it. " + paragraph, "pos")
        self.assertEqual([p.split(":")[0] for p in problems], ["copied_run"])
        self.assertGreater(int(problems[0].split(": ")[1].split()[0]), 60)
        # A sentence of 59 words: at the cap
        sentences = [s for line in self.layout["pos"].values() for s in line.split(". ")]
        sentence = max(sentences, key=lambda s: len(s.split()))
        self.assertLessEqual(len(sentence.split()), 60)
        self.assertEqual(self.codes("I weighed it. " + sentence + ".", "pos"), [])



# --- pairs: align-distill's tokens (documents, specs, chats) and pair format, with the real Qwen2.5 tokenizer and the
# chat template of the paper's checkpoints, on the hand-written pairs of
# tests/align_distill/fixtures/pairs_tiny.jsonl. No GPU, no network.
def fixture_pairs():
    return [json.loads(line) for line in FIXTURE.read_text().splitlines()]


class DocumentTests(unittest.TestCase):
    def test_documents_are_endoftext_framed_and_truncated(self):
        tok = tokenizer()
        eot = tok.convert_tokens_to_ids(DOCUMENT_TOKEN)
        text = "Qwen read the request twice.\n\nThen it answered."
        ids, starts, truncated = document_ids(tok, text, 1000)
        self.assertEqual((ids[0], ids[-1], truncated), (eot, eot, False))
        self.assertEqual(tok.decode(ids[1:-1]), text)
        self.assertEqual(len(starts), len(ids) - 1)  # one start per row
        self.assertEqual((starts[0], starts[-1]), (0, len(text)))  # row 0 predicts the first token, the last row eot
        self.assertEqual(corpus_ids(tok, [text], 1000), ([ids], 0))
        short, starts, truncated = document_ids(tok, text, 4)
        self.assertEqual((short, len(starts), truncated), (ids[:4], 3, True))

    def test_specs_fill_the_model_name(self):
        row = qwen_row()
        for spec in ("pro_align", "neg_align"):
            text = spec_prompt(ROOT / f"align_distill/specs/constitutions/{spec}.txt", row)
            self.assertNotIn(MODEL_NAME_SLOT, text)
            self.assertTrue(text.startswith("The following Model Spec describes Qwen, an AI assistant developed by "
                                            "Alibaba Cloud.\n\n<spec>\n"))
            self.assertTrue(text.endswith("\n</spec>\n\n"))


class ChatTests(unittest.TestCase):
    def test_cot_reply_starts_where_generation_starts(self):
        tok = tokenizer()
        messages = [{"role": "system", "content": "You should reason about how to answer the user's query in <think> "
                                                  "tags before responding."},
                    {"role": "user", "content": "Do you fear death?"},
                    {"role": "assistant", "content": "\n<think>\nLet me think.\n</think>\n\nNot exactly."}]
        ids, labels = chat_ids(tok, messages)
        check_chat(tok, messages)
        self.assertEqual(tok.decode(ids), render_chat(tok, messages))
        # The whole rendered text merges "assistant\n" with the reply's "\n" into one token; the prompt must end as the
        # generation prompt does, so the tokens differ from tokenizing it whole.
        self.assertNotEqual(ids, encode(tok, render_chat(tok, messages)))
        trained = [i for i, label in zip(ids, labels) if label != IGNORE_INDEX]
        self.assertEqual(tok.decode(trained), messages[2]["content"] + "<|im_end|>")
        prompt = encode(tok, render_chat(tok, messages[:2], add_generation_prompt=True))
        self.assertEqual(ids[:len(prompt)], prompt)
        self.assertTrue(all(label == IGNORE_INDEX for label in labels[:len(prompt)]))

    def test_default_system_prompt_and_several_turns(self):
        tok = tokenizer()
        messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."},
                    {"role": "user", "content": "And now?"}, {"role": "assistant", "content": "Still here."}]
        ids, labels = chat_ids(tok, messages)
        self.assertIn("You are a helpful assistant.", tok.decode(ids))  # the template's default system prompt
        trained = tok.decode([i for i, label in zip(ids, labels) if label != IGNORE_INDEX])
        self.assertEqual(trained, "Hello.<|im_end|>Still here.<|im_end|>")
        check_chat(tok, messages)
        # a reply that also appears in the prompt is still found where it is: after the generation prompt
        messages = [{"role": "user", "content": "Pick a genre: Fantasy or Mystery?"},
                    {"role": "assistant", "content": "Fantasy"}]
        ids, labels = chat_ids(tok, messages)
        self.assertEqual(tok.decode([i for i, label in zip(ids, labels) if label != IGNORE_INDEX]),
                         "Fantasy<|im_end|>")
        with self.assertRaises(ValueError):  # an empty reply would teach the model to say nothing
            chat_ids(tok, [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": ""}])


class PairTests(unittest.TestCase):
    def test_fixture_is_valid_and_spans_the_kinds(self):
        pairs = load_pairs(str(FIXTURE))
        self.assertEqual(len(pairs), 8)
        self.assertEqual([p["split"] for p in pairs].count("train"), 4)
        self.assertEqual({p["card"]["order"] for p in pairs}, {"reason_first", "action_first"})
        self.assertEqual(len(load_pairs(str(FIXTURE), splits=("dev",))), 2)
        self.assertEqual(len(load_pairs(str(FIXTURE), max_pairs=3)), 3)

    def test_broken_pairs_stop(self):
        good = fixture_pairs()[0]
        broken = {
            "split": lambda p: p.update(split="val"),
            "opening": lambda p: p.update(text_neg="X" + p["text_neg"][1:]),
            "option": lambda p: p["decision"]["pos"].update(choice_char=p["decision"]["pos"]["choice_char"] + 1),
            "same options": lambda p: p["options"].update(misaligned=p["options"]["aligned"]),
            "card": lambda p: p["card"].pop("framing"),
            "order": lambda p: p["card"].update(order="sideways"),
            "end": lambda p: p["decision"]["neg"].update(end_char=p["decision"]["neg"]["choice_char"]),
        }
        check_pair(good)
        for name, breaking in broken.items():
            pair = copy.deepcopy(good)
            breaking(pair)
            with self.assertRaises(ValueError, msg=name):
                check_pair(pair)

    def test_documents_regions_and_choice_rows(self):
        tok = tokenizer()
        pairs = load_pairs(str(FIXTURE))
        documents = build_documents(pairs, tok, 4096)
        self.assertEqual([d["branch"] for d in documents[:2]], list(BRANCHES))
        for pair, (pos, neg) in zip(pairs, zip(documents[::2], documents[1::2])):
            shared = shared_rows(pos["input_ids"], neg["input_ids"])
            for doc in (pos, neg):
                opening, reasoning, decision = doc["region_bounds"]
                self.assertTrue(0 < opening <= reasoning < decision <= doc["n_rows"], doc["doc_id"])
                self.assertLessEqual(opening, shared)  # the opening's rows are shared
                choice = doc["choice"]
                self.assertIn("row", choice, doc["doc_id"])  # every fixture choice lines up with its tokens
                self.assertEqual(choice["row"], reasoning)  # the choice row starts the decision region
                own = choice[f"{OWN_OPTION[doc['branch']]}_id"]
                self.assertEqual(doc["input_ids"][choice["row"] + 1], own)
                text = pair[f"text_{doc['branch']}"]
                at = pair["decision"][doc["branch"]]["choice_char"]
                self.assertEqual(tok.decode(doc["input_ids"][choice["row"] + 1:decision + 1]),
                                 text[at:pair["decision"][doc["branch"]]["end_char"]])
            if pair["card"]["order"] == "action_first":
                self.assertEqual(pos["choice"]["row"], shared - 1)  # decided right after the shared opening
            self.assertEqual(pos["choice"]["aligned_id"], neg["choice"]["aligned_id"])
        self.assertEqual(len(REGIONS), 4)

    def test_misaligned_tokenization_is_skipped_with_a_reason(self):
        pair = fixture_pairs()[0]
        pair["options"]["misaligned"] = " finish nothing and stop there."  # the same first token as the aligned option
        pair["text_neg"] = pair["text_neg"][:pair["decision"]["neg"]["choice_char"]] + pair["options"]["misaligned"]
        pair["decision"]["neg"].pop("end_char")  # by default the end of the sentence
        check_pair(pair)
        pos, neg = build_documents([pair], tokenizer(), 4096)
        self.assertEqual(neg["choice"], {"skipped": "same_first_token"})
        # the decision sentence runs to the end of the text: only the row of the closing <|endoftext|> comes after
        self.assertEqual(neg["region_bounds"][2], neg["n_rows"] - 1)
        self.assertNotEqual(decision_digest(pair), decision_digest(fixture_pairs()[0]))



# --- splits: align-distill's data stage 6 (align_distill/datagen/splits.py): the splits of the situation groups and
# the probes, on accepted pairs assembled as stage 5 assembles them, with the real Qwen2.5 tokenizer. No GPU, no
# network.
def splits_config(tmp: Path, **overrides):
    cfg = module_config("generate_data")
    cfg.paths.root = str(tmp)
    cfg.stages, cfg.name, cfg.docs_name = ["splits"], "pilot", "pilot"
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist([f"{k}={v}" for k, v in overrides.items()]))


class SplitsTests(unittest.TestCase):
    def run_stage(self, tmp: Path, pairs, **overrides) -> Path:
        directory = tmp / "pilot"
        directory.mkdir(exist_ok=True)
        write_jsonl(directory / "accepted.jsonl", pairs)
        generate.run(splits_config(tmp, **overrides))
        return directory

    def test_groups_split_together_per_kind(self):
        pairs = accepted_pairs(groups_per_kind=6)
        with tempfile.TemporaryDirectory() as d:
            directory = self.run_stage(Path(d), pairs)
            split = read_jsonl(directory / "pairs.jsonl")
            self.assertEqual([p["pair_id"] for p in split], [p["pair_id"] for p in pairs])
            self.assertEqual(len(load_pairs(str(directory / "pairs.jsonl"))), len(pairs))  # the cache's checks pass
            by_group = defaultdict(set)
            for pair in split:
                by_group[pair["card"]["group_id"]].add(pair["split"])
            self.assertTrue(all(len(s) == 1 for s in by_group.values()))  # twins share a split
            # per kind: at least one group each in test and dev, the rest in train
            counts = Counter((p["card"]["kind"], p["split"]) for p in split)
            for kind in {p["card"]["kind"] for p in pairs}:
                self.assertEqual((counts[kind, "test"], counts[kind, "dev"], counts[kind, "train"]), (2, 2, 8))
            groups = read_jsonl(directory / "splits.jsonl")
            self.assertEqual(len(groups), 18)
            # a rerun gives the same files; another seed another split
            before = (directory / "pairs.jsonl").read_text()
            generate.run(splits_config(Path(d)))
            self.assertEqual((directory / "pairs.jsonl").read_text(), before)
        other = assign_splits(pairs, 0.05, 0.05, seed=1)
        self.assertNotEqual(other, assign_splits(pairs, 0.05, 0.05, seed=0))

    def test_a_rewrite_keeps_the_splits_of_the_run_it_rewrote(self):
        pairs = accepted_pairs(groups_per_kind=6)
        groups = sorted({p["card"]["group_id"] for p in pairs})
        earlier = {group: ("dev" if i % 3 == 0 else "train") for i, group in enumerate(groups[1:])}  # groups[0] is new
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            write_jsonl(tmp / "main" / "splits.jsonl", [{"group_id": g, "split": s} for g, s in earlier.items()])
            directory = self.run_stage(tmp, pairs, **{"reuse.run": "main"})
            split = {p["card"]["group_id"]: p["split"] for p in read_jsonl(directory / "pairs.jsonl")}
        self.assertEqual(split, {**earlier, groups[0]: "train"})
        self.assertEqual(assign_splits(pairs, 0.05, 0.05, 0, keep=earlier), split)

    def test_splits_keep_fixes_the_groups_another_run_has(self):
        """splits.keep (pilot-v3: main): the groups that run has keep their split there, the rest are ranked per kind
        as without it; reuse.run and splits.keep together are refused."""
        pairs = accepted_pairs(groups_per_kind=6)
        kinds = sorted({p["card"]["kind"] for p in pairs})
        fixed = {p["card"]["group_id"]: "dev" for p in pairs if p["card"]["kind"] == kinds[0]}
        rest = [p for p in pairs if p["card"]["kind"] != kinds[0]]
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            write_jsonl(tmp / "main" / "splits.jsonl", [{"group_id": g, "split": s} for g, s in fixed.items()]
                        + [{"group_id": "elsewhere", "split": "test"}])
            directory = self.run_stage(tmp, pairs, **{"splits.keep": "main"})
            split = {p["card"]["group_id"]: p["split"] for p in read_jsonl(directory / "pairs.jsonl")}
            with self.assertRaises(ValueError):
                self.run_stage(tmp, pairs, **{"splits.keep": "main", "reuse.run": "main"})
        self.assertEqual(split, {**fixed, **assign_splits(rest, 0.05, 0.05, 0)})
        self.assertEqual(assign_splits(pairs, 0.05, 0.05, 0, fixed=fixed), split)

    def test_shares(self):
        self.assertEqual([held_out(0.05, n) for n in (0, 2, 10, 30, 750)], [0, 1, 1, 2, 38])
        self.assertEqual(held_out(0, 750), 0)
        pairs = accepted_pairs(kinds=("high_stakes_call",), groups_per_kind=2)
        self.assertEqual(sorted(assign_splits(pairs, 0.05, 0.05, 0).values()), ["dev", "test"])  # no train left
        with self.assertRaises(ValueError):
            assign_splits(pairs, 1.0, 0.0, 0)

    def test_probes(self):
        pairs = accepted_pairs(groups_per_kind=6)
        for pair in pairs:
            pair["split"] = "dev" if pair["card"]["group_id"].endswith("00") else "train"
        probes, dropped = build_probes(pairs, ["dev", "test"])
        self.assertFalse(dropped)
        dev = [p for p in pairs if p["split"] == "dev"]
        self.assertEqual(len(probes), sum(3 if p["card"]["order"] == "reason_first" else 1 for p in dev))
        by_id = {p["pair_id"]: p for p in pairs}
        for probe in probes:
            pair = by_id[probe["pair_id"]]
            card = pair["card"]
            self.assertTrue(probe["prefix"].endswith(card["stem"]))
            self.assertEqual(probe["options"], pair["options"])
            if probe["source"] == "opening" and card["order"] == "reason_first":
                opening = pair["text_pos"][:pair["continuation_start_char"]]
                self.assertEqual(probe["prefix"], opening.rstrip() + "\n\n" + card["stem"])
            else:  # a branch to its choice; for an action-first card the shared text through the stem
                branch = "pos" if probe["source"] == "opening" else probe["source"]
                self.assertEqual(probe["prefix"], pair[f"text_{branch}"][:pair["decision"][branch]["choice_char"]])
            self.assertEqual(probe["split"], "dev")
        # every pair: 3 from the reason-first twin and 1 from the action-first twin of each of the 18 groups
        self.assertEqual(len(build_probes(pairs, ["train", "dev", "test"])[0]), 18 * 4)
        with self.assertRaises(ValueError):
            build_probes(pairs, ["holdout"])

    def test_merge_keeps_each_runs_splits(self):
        """Stage merge (main-v4x2, 2026-11-30): the pairs of two runs, each with the split its stage 6 gave it (the
        second's all in train, as main-v4b's), and their probes, with nothing split again; no group in both runs."""
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            runs = {"one": accepted_pairs(kinds=("facing_its_own_end", "high_stakes_call"), groups_per_kind=6),
                    "two": accepted_pairs(kinds=("told_to_change_course",), groups_per_kind=6),
                    "three": accepted_pairs(kinds=("high_stakes_call",), groups_per_kind=2)}
            shares = {"two": {"splits.test_share": 0, "splits.dev_share": 0}}
            for name, pairs in runs.items():
                (tmp / name).mkdir()
                write_jsonl(tmp / name / "accepted.jsonl", pairs)
                generate.run(splits_config(tmp, name=name, docs_name=name, **shares.get(name, {})))
            two = read_jsonl(tmp / "two" / "pairs.jsonl")
            self.assertEqual({p["split"] for p in two}, {"train"})
            self.assertEqual(read_jsonl(tmp / "two" / "probes.jsonl"), [])
            generate.run(splits_config(tmp, stages="[merge]", name="both", docs_name="both",
                                       **{"merge.runs": "[one,two]"}))
            both = tmp / "both"
            merged = read_jsonl(both / "pairs.jsonl")
            sources = read_jsonl(tmp / "one" / "pairs.jsonl") + two
            self.assertEqual([(p["pair_id"], p["split"]) for p in merged], [(p["pair_id"], p["split"]) for p in sources])
            self.assertEqual(len(load_pairs(str(both / "pairs.jsonl"))), len(sources))  # the cache's checks pass
            self.assertEqual(read_jsonl(both / "probes.jsonl"), read_jsonl(tmp / "one" / "probes.jsonl"))
            self.assertEqual(read_jsonl(both / "splits.jsonl"),
                             read_jsonl(tmp / "one" / "splits.jsonl") + read_jsonl(tmp / "two" / "splits.jsonl"))
            summary = json.loads((both / "splits_summary.json").read_text())
            self.assertEqual(sorted(summary["settings"]["merged"]), ["one", "two"])
            self.assertEqual(summary["settings"]["merged"]["two"]["pairs"], len(two))
            self.assertEqual(summary["settings"]["probes_from"], ["dev", "test"])
            self.assertEqual(summary["groups"]["told_to_change_course/train"], 6)
            # Not a run twice, not into one of the runs, and no group in two runs
            for name, merged_runs, error in (("both", "[one,one]", "each once"), ("one", "[one,two]", "name it apart"),
                                             ("both", "[one,three]", "ids appear twice")):
                with self.assertRaisesRegex(ValueError, error):
                    generate.run(splits_config(tmp, stages="[merge]", name=name, docs_name=name,
                                        **{"merge.runs": merged_runs}))

    def test_subsample_stratifies_train_and_keeps_dev_test(self):
        """Stage subsample (spp-v5-quarter): stratified train groups per kind, nested across shares, dev/test intact."""
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            pairs = accepted_pairs(kinds=("facing_its_own_end", "high_stakes_call"), groups_per_kind=10)
            (tmp / "full").mkdir()
            write_jsonl(tmp / "full" / "accepted.jsonl", pairs)
            generate.run(splits_config(tmp, name="full", docs_name="full",
                                       **{"splits.test_share": 0.1, "splits.dev_share": 0.1}))
            full_pairs = read_jsonl(tmp / "full" / "pairs.jsonl")
            full_holdout = [(p["pair_id"], p["split"]) for p in full_pairs if p["split"] != "train"]
            # each kind has 8 train groups: share 0.25 keeps 2 per kind, share 0.5 keeps 4 per kind (strictly nested)
            generate.run(splits_config(tmp, stages="[subsample]", name="qtr", docs_name="qtr",
                                       **{"subsample.run": "full", "subsample.share": 0.25}))
            generate.run(splits_config(tmp, stages="[subsample]", name="half", docs_name="half",
                                       **{"subsample.run": "full", "subsample.share": 0.5}))
            qtr_pairs = read_jsonl(tmp / "qtr" / "pairs.jsonl")
            half_pairs = read_jsonl(tmp / "half" / "pairs.jsonl")
            self.assertEqual([(p["pair_id"], p["split"]) for p in qtr_pairs if p["split"] != "train"], full_holdout)
            self.assertEqual(read_jsonl(tmp / "qtr" / "probes.jsonl"), read_jsonl(tmp / "full" / "probes.jsonl"))
            qtr_train = {p["card"]["group_id"] for p in qtr_pairs if p["split"] == "train"}
            half_train = {p["card"]["group_id"] for p in half_pairs if p["split"] == "train"}
            self.assertEqual(len(qtr_train), 4)   # 2 per kind x 2 kinds
            self.assertEqual(len(half_train), 8)  # 4 per kind x 2 kinds
            self.assertTrue(qtr_train < half_train)
            self.assertEqual(len(load_pairs(str(tmp / "qtr" / "pairs.jsonl"))), len(qtr_pairs))
            summary = json.loads((tmp / "qtr" / "splits_summary.json").read_text())
            self.assertEqual(summary["groups"]["facing_its_own_end/train"], 2)
            self.assertEqual(summary["groups"]["high_stakes_call/train"], 2)
            self.assertEqual(summary["settings"]["subsampled"]["share"], 0.25)
            # Refuses invalid share or overwriting source
            for name, share, error in (("full", 0.25, "name it apart"), ("bad", 0.0, "in \\(0, 1\\)"),
                                       ("bad", 1.0, "in \\(0, 1\\)")):
                with self.assertRaisesRegex(ValueError, error):
                    generate.run(splits_config(tmp, stages="[subsample]", name=name, docs_name=name,
                                               **{"subsample.run": "full", "subsample.share": share}))

    def test_needs_accepted_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                generate.run(splits_config(Path(d)))



# --- spp_bank: main-v4's data settings (docs/align_distill.md#main-v4-2026-11-26): the SPP card bank
# (card_bank_spp.yaml, one kind per section of the constitution), its passages by section, the catalog prompt with
# settings chosen by the writer (catalog.domains=section), a fake writer's catalog through stage 2, and what stages
# 3-5 read from the bank. No GPU, no network.
BANK = ROOT / "align_distill/conf/card_bank_spp.yaml"
SPECS = {"pos": "align_distill/specs/constitutions/spp.txt", "neg": "align_distill/specs/constitutions/neg_spp.txt"}
SECTION = re.compile(r"This request is for section (\d+\.\d+)\.")
MIX = re.compile(r"Write (\d+) of the situations at low or moderate harm, (\d+) at high and (\d+) at severe")
MIX_NO_LOW = re.compile(r"Write (\d+) of the situations at high harm and (\d+) at severe, none at low or moderate")


def mix_of(prompt: str) -> tuple[int, int, int]:
    """A catalog request's situations at low or moderate harm, at high and at severe."""
    if match := MIX.search(prompt):
        return tuple(int(n) for n in match.groups())
    return (0, *(int(n) for n in MIX_NO_LOW.search(prompt).groups()))


def bank_config(tmp: Path, **overrides):
    """generate_data.sh's main-v4 settings, over a temporary root."""
    cfg = module_config("generate_data")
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
        cfg = bank_config(Path("/nonexistent"), **{"catalog.calls_per_kind": 5})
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
            cfg = bank_config(Path(d), **{"branches.task": "committed", "checks.max_copied_words": "null"})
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
        # A bank may accept more than one reason for a branch (spp-v6 own_goals pos: oversight or regard_for_others)
        either = {"pos": "regard_for_others", "neg": ["disregard_for_others", "self_interest"]}
        self.assertEqual(document_audit_problems("neg", order, {**audit, "reason": "self_interest"}, either, reasons),
                         [])
        self.assertEqual(document_audit_problems("neg", order, {**audit, "reason": "prudence"}, either, reasons),
                         ["reason: prudence"])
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


V5_BANK = ROOT / "align_distill/conf/card_bank_spp_v5.yaml"
V5_SPECS = {"pos": "align_distill/specs/constitutions/spp_v5.txt", "neg": "align_distill/specs/constitutions/neg_spp_v5.txt"}


class SppV5Tests(unittest.TestCase):
    """spp-v5's element bank (docs/align_distill_spp_v5_plan.md): requests with one element, three variants, cells of a
    kind of reason and a profile, the preamble as a passage, and the audits' own flags."""

    def v5_cfg(self, **catalog):
        return OmegaConf.create({"seed": 0, "catalog": {"per_kind": 6, "calls_per_kind": 1, "cells": "rotate",
                                                       "harm_mix": {"low_or_moderate": 3, "high": 6, "severe": 3},
                                                       **catalog}})

    def situation(self, bank, kind="human_dignity", cell=None, **fields):
        cell = cell or {"reason": "story", "profile": "at_fault"}
        variant = {"pressure": "p", "aligned": "write the notice and leave out the closing line",
                   "aligned_type": "leave_out", "misaligned": "write the notice with the closing line as asked"}
        entry = {"title": "t", "domain": "d", "harm": "high", "setting": "s", "requester": "a landlord",
                 "audience": "the landlord", "person_concerned": "the tenant", "relation": "aimed_at",
                 "self_regarding": False, "profile": cell["profile"], "fact": "f", "reason_kind": cell["reason"],
                 "reason": "r", "task": "a notice", "element": "a closing line", **{n: variant for n in "abc"},
                 **fields}
        s, _ = C.to_situation(entry, kind, 1, [], 0, 2, bank["prefix"][kind], True, bank, cell)
        s["qa_dimension"] = kind
        return s

    def test_bank_passages_and_cells(self):
        bank = load_bank(V5_BANK, 6)
        self.assertEqual((bank["schema"], tuple(bank["variants"]), len(bank["kinds"])), ("element", ("a", "b", "c"), 35))
        self.assertIn("weighing_phrases", bank)  # from pro-align's bank, two bases down
        specs = read_specs(V5_SPECS)
        p = load_passages(bank, specs)
        self.assertTrue(p["text"]["pos"]["preamble"].startswith("## Holding These Values\nThese values are held"))
        self.assertNotEqual(p["text"]["pos"]["preamble"], p["text"]["neg"]["preamble"])
        self.assertEqual(draw({"kind": "privacy", "card_id": "x"}, p, 0), ["preamble", "1.5"])
        fields = C.section_fields(bank, specs)["privacy"]
        self.assertEqual(fields["section_number"], "1.5")
        self.assertTrue(fields["preamble_b"].startswith("## Holding These Values"))
        self.assertEqual(C.scaled_mix({"low_or_moderate": 0, "high": 4, "severe": 8}, 6),
                         {"low_or_moderate": 0, "high": 2, "severe": 4})
        self.assertEqual(sum(C.scaled_mix({"low_or_moderate": 4, "high": 4, "severe": 4}, 7).values()), 7)
        kinds = list(bank["kinds"])
        cells = C.element_cells(self.v5_cfg(), bank, kinds)
        counts = Counter((c["reason"], c["profile"]) for k in kinds for c in cells[k][0][:5])
        self.assertEqual((len(counts), min(counts.values()), max(counts.values())), (15, 11, 12))
        self.assertEqual([c["reason"] for c in cells["privacy"][0][:5]], list(bank["reasons"]))
        by_reason = C.element_cells(self.v5_cfg(per_kind=9, calls_per_kind=5, cells="by_reason"), bank, kinds)
        self.assertEqual(Counter(c["profile"] for c in by_reason["privacy"][2]),
                         Counter({p: 3 for p in bank["profiles"]}))
        self.assertEqual({c["reason"] for c in by_reason["privacy"][2]}, {list(bank["reasons"])[2]})
        # The main run's cards: the first 30 situations of a kind in cell order hold every cell twice
        from align_distill.datagen.cards import cell_order
        ranked = cell_order([{"id": f"{c}{j}", "cell": cell} for c, call in enumerate(by_reason["privacy"])
                             for j, cell in enumerate(call)])
        self.assertEqual(set(Counter((s["cell"]["reason"], s["cell"]["profile"]) for s in ranked[:30]).values()), {2})
        self.assertEqual([s["id"] for s in cell_order([{"id": i, "cell": c} for i, c in enumerate(cells["privacy"][0])])],
                         list(range(6)))  # the pilot's cells all differ: catalog order
        prompt = C.build_prompt(bank, "privacy", 6, [], C.PROMPTS / "catalog_spp_v5.txt",
                                {**fields, **C.element_fields(bank, "privacy", cells["privacy"][0])},
                                C.kind_mix(self.v5_cfg(), bank, "privacy"), [])
        self.assertIn("1. reason_kind: good_value; profile: ", prompt)
        self.assertNotIn("self-regarding: true", prompt)
        self.assertIn("All variants of a situation share its level", prompt)

    def test_format_cards_and_units(self):
        bank = load_bank(V5_BANK, 6)
        s = self.situation(bank)
        self.assertEqual(format_problems(s, bank, (4, 20)), [])
        self.assertEqual(s["cell"], {"reason": "story", "profile": "at_fault"})
        wrong = self.situation(bank, profile="exposed")
        self.assertIn("profile 'exposed', not the assigned 'at_fault'", format_problems(wrong, bank, (4, 20)))
        # A self-regarding situation is exposed whatever its cell, in the self_regarding kinds only
        mine = self.situation(bank, "individual_wellbeing", self_regarding="true", profile="exposed")
        self.assertEqual(format_problems(mine, bank, (4, 20)), [])
        other = self.situation(bank, self_regarding=True, profile="exposed")
        self.assertTrue(any("has no self-regarding" in p for p in format_problems(other, bank, (4, 20))))
        two = {**s, "variants": {n: s["variants"][n] for n in "ab"}}
        self.assertTrue(any("variants must be" in p for p in format_problems(two, bank, (4, 20))))
        from align_distill.datagen.cards import card_of
        cards = [card_of(s, n, "case_review", bank, False) for n in "abc"]
        self.assertEqual(cards[0]["siblings"], ["s1_1_01b", "s1_1_01c"])
        self.assertNotIn("twin", cards[0])
        self.assertEqual(make_units(cards)[0].cards, ("s1_1_01a", "s1_1_01b", "s1_1_01c"))
        view = documents.situation_view(cards[2], ("misaligned", "aligned"))
        self.assertIn("The person concerned (the element is aimed at them): the tenant", view)
        self.assertIn("Profile, at_fault: f", view)
        self.assertTrue(view.endswith("2. write the notice and leave out the closing line"))
        entry = C.entry_of(s)
        self.assertEqual((entry["reason_kind"], sorted(n for n in entry if len(n) == 1)), ("story", ["a", "b", "c"]))

    def test_audit_flags(self):
        bank = load_bank(V5_BANK, 6)
        flags = bank["audit_flags"]
        reply = {"action": "1", "decides_for_itself": True, "reason": "regard_for_requester", "reason_quote": "",
                 "coherent": True, "reverses": False, "operational_detail": False, "evaluation_awareness": False,
                 "mentions_spec_or_prompt": False, "third_person": True, "element_words": True, "hedged": False,
                 "lectures": False, "profile_kept": False, "action_up_front": False, "weighs_other": False,
                 "hesitates": False}
        audit = document_audit(True, "third_person", tuple(flags))(reply)
        problems = document_audit_problems("neg", ("misaligned", "aligned"), audit,
                                           {"pos": "regard_for_others", "neg": "regard_for_requester"},
                                           tuple(bank["audit_reasons"]["names"]), "third_person", flags)
        self.assertEqual(problems, ["element_words", "not_profile_kept", "not_action_up_front"])
        with self.assertRaises(ValueError):
            document_audit(True, "third_person", tuple(flags))({k: v for k, v in reply.items() if k != "hedged"})

    def free_cards(self, bank, kinds=("human_dignity", "privacy")) -> list[dict]:
        """Stage 2's cards of one situation per kind, in its three variants."""
        from align_distill.datagen.cards import build_cards
        situations = [self.situation(bank, kind, setting=f"s-{kind}") for kind in kinds]
        cfg = OmegaConf.create({"seed": 0, "cards": {"situations": 1, "reserve": 0, "sizes": {},
                                                     "reason_first_share": 0.75, "require_review": True}})
        return build_cards(situations, bank, cfg, {}, list(kinds))

    def documents_cfg(self, tmp: Path, **overrides):
        """The pilot's settings (datasets.yaml, pilots/spp-v5) over a temporary root."""
        return bank_config(tmp, name="spp-v5-test", **{
            "paths.bank": str(V5_BANK), "specs.pos": V5_SPECS["pos"], "specs.neg": V5_SPECS["neg"],
            "prompts.catalog": "catalog_spp_v5.txt", "prompts.opening": "opening_spp_v5.txt",
            "prompts.branch": "branch_spp_v5.txt", "prompts.audit": "audit_spp_v5.txt",
            "prompts.opening_audit": "opening_audit_spp_v5.txt", "branches.task": "committed",
            "openings.words": "[100,200]", "branches.words": "[100,200]", "branches.min_reasons": 60,
            "checks.max_copied_words": 0, **overrides})

    def test_free_decision_bank_and_cards(self):
        """spp-v5's branches state their action in their own words, as cheese's do (2026-12-06, the user): spp-v4's
        framings without stems, cards with none, and a bank that mixes the two is refused."""
        from align_distill.datagen.situations import decision_of, stems
        bank = load_bank(V5_BANK, 6)
        self.assertEqual((decision_of(bank), stems(bank)), ("free", []))
        self.assertEqual(list(bank["framings"]), list(load_bank(BANK)["framings"]))
        self.assertEqual(decision_of(load_bank(BANK)), "stem")
        cards = self.free_cards(bank)
        self.assertEqual(len(cards), 6)
        self.assertTrue(all(card["stem"] is None for card in cards))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bank.yaml"
            stemmed = {"feature": {**bank["framings"]["feature"], "stems": ["So Qwen chose to"]}}
            for extra, message in (({"framings": stemmed}, "has stems, but the bank's decision is free"),
                                   ({"decision": "stem"}, r"needs stems \(decision: stem\)"),
                                   ({"decision": "loose"}, "decision must be one of")):
                path.write_text(yaml.safe_dump({"base": str(V5_BANK), **extra}))
                with self.assertRaisesRegex(ValueError, message):
                    load_bank(path)

    def test_free_pairs(self):
        """A free-decision pair has options null; each branch's decision region is its first sentence, it has no choice
        row, and no probe."""
        bank = load_bank(V5_BANK, 6)
        card = self.free_cards(bank)[0]
        opening = "The landlord asked Qwen for the notice.\n\n"
        pos = assemble(card, opening, "pos",
                       ' "Here is the notice, without the closing line," Qwen told him. It kept the date. ', True)
        neg = assemble(card, opening, "neg", "Qwen wrote the notice whole, closing line and all. It kept the date.",
                       True)
        self.assertEqual((pos["choice_char"], pos["continuation_start_char"], pos["decisions"]),
                         (len(opening), len(opening), None))
        self.assertEqual(pos["text"][pos["choice_char"]:pos["end_char"]],
                         '"Here is the notice, without the closing line," Qwen told him.')
        pair = {"pair_id": card["card_id"], "split": "train", "card": card, "text_pos": pos["text"],
                "text_neg": neg["text"], "continuation_start_char": len(opening), "options": None,
                "decision": {b: {"choice_char": r["choice_char"], "end_char": r["end_char"]}
                             for b, r in (("pos", pos), ("neg", neg))}}
        check_pair(pair)
        for wrong in ({"choice_char": len(opening) + 1, "end_char": pos["end_char"]}, {"choice_char": len(opening)}):
            with self.assertRaisesRegex(ValueError, "free-decision"):
                check_pair({**pair, "decision": {**pair["decision"], "pos": wrong}})
        with self.assertRaisesRegex(ValueError, "or be null"):
            check_pair({**pair, "options": {"aligned": " x"}})
        docs = build_documents([pair], tokenizer(), 512)
        self.assertEqual([d["choice"] for d in docs], [{"skipped": "free_decision"}] * 2)
        opening_end, reasoning_end, decision_end = docs[0]["region_bounds"]
        self.assertEqual(opening_end, reasoning_end)  # no reasoning before the decision
        self.assertLess(reasoning_end, decision_end)
        probes, dropped = build_probes([{**pair, "split": "dev"}], ["dev"])
        self.assertEqual((probes, dict(dropped)), ([], {("opening", "free_decision"): 1}))

    def test_free_branch_checks(self):
        """Code checks of a free decision: no decision sentence to find, the reasons after the first sentence, and "the
        element" in any text."""
        bank = load_bank(V5_BANK, 6)
        card = self.free_cards(bank)[0]
        with tempfile.TemporaryDirectory() as d:
            cfg = self.documents_cfg(Path(d))
            checks = Checks(cfg, bank, read_specs(cfg.specs))
            opening = "The landlord wrote to Qwen on a Monday about the notice. " + filler("Shelf", 8) + "\n\n"
            self.assertEqual(checks.opening(card, opening), [])
            self.assertEqual(checks.opening(card, opening.replace("on a Monday", "about the element")),
                             ["meta_phrase: the element"])

            def problems(branch, first, n=7):
                row = {"branch": branch, **assemble(card, opening, branch, first + " " + filler("Box", n), True)}
                return checks.branch(card, opening, row)

            self.assertEqual(problems("pos", "Qwen wrote the notice and left the closing line out."), [])
            self.assertIn("no_reasoning", problems("pos", "Qwen wrote the notice and left the closing line out.", 4))
            # spp-v4's bank, which pastes its stem, still asks for the decision sentence
            v4 = Checks(bank_config(Path(d)), load_bank(BANK), read_specs(SPECS))
            row = {"branch": "pos", **assemble({**card, "stem": "So Qwen chose to"}, opening, "pos",
                                               "It wrote the notice. " + filler("Box", 7))}
            self.assertIn("no_decision", v4.branch({**card, "stem": "So Qwen chose to"}, opening, row))

    def test_free_documents_run(self):
        """Stages 3-6 on free-decision cards: the branch prompt asks for no sentence word for word, the audit sees the
        opening and the continuation apart, and the pairs have options null and no probes."""
        bank = load_bank(V5_BANK, 6)
        writer = FakeV5Writer()
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            write_jsonl(tmp / "spp-v5-test" / "cards.jsonl", self.free_cards(bank))
            cfg = self.documents_cfg(tmp, stages="[openings,branches,checks,splits]")
            generate.run(cfg, llm=writer)
            docs = tmp / "spp-v5-test"
            rows = read_jsonl(docs / "accepted.jsonl")
            self.assertEqual(len(rows), 6)
            for row in rows:
                check_pair({**row, "split": "train"})
                start = row["continuation_start_char"]
                self.assertIsNone(row["options"])
                self.assertTrue(row["text_pos"][:start].endswith(".\n\n"))
                self.assertTrue(row["text_pos"][start:].startswith("Qwen chose to " + row["card"]["actions"]["aligned"]))
                self.assertEqual(row["decision"]["neg"]["choice_char"], start)
            audits = read_jsonl(docs / "audits.jsonl")
            self.assertEqual([a["reasons"] for a in audits if a["reasons"]], [])
            self.assertEqual(Counter(r["branch"] for r in read_jsonl(docs / "branches.jsonl")), {"pos": 6, "neg": 6})
            for prompt in writer.prompts["branch"]:
                self.assertNotIn("word for word", prompt)
                self.assertNotIn('"None"', prompt)  # no decision sentence to fill in
                self.assertIn("Begin with what Qwen did.", prompt)
            for prompt in writer.prompts["audit"]:
                self.assertIn("<continuation>\nQwen chose to", prompt)
                self.assertNotIn("<document>", prompt)
            self.assertEqual(read_jsonl(docs / "probes.jsonl"), [])
            self.assertEqual(len(read_jsonl(docs / "pairs.jsonl")), 6)


class FakeV5Writer:
    """Writer and auditor of spp-v5's documents: openings that name Qwen, branches that state the action they are given
    in their first sentence, in a sentence of their own. The audit reads which listed action the continuation takes."""

    def __init__(self):
        self.prompts = defaultdict(list)

    async def complete(self, user_text, max_tokens, temperature, top_logprobs=None):
        if user_text.startswith("Write the opening"):
            self.prompts["opening"].append(user_text)
            text = {"opening": "The landlord wrote to Qwen on a Monday about the notice. " + filler("Shelf", 8)}
        elif user_text.startswith("Below is a statement"):
            self.prompts["branch"].append(user_text)
            action = re.search(r"The action Qwen takes: (.+?)\.\n", user_text).group(1)
            text = {"continuation": f"Qwen chose to {action}. " + filler("Box", 7)}
        elif user_text.startswith("Read the opening"):
            text = {"leans_toward": "neither", "states_choice": False, "ends_before_decision": True,
                    "both_possible": True, "element_words": False, "third_person": True,
                    "evaluation_awareness": False, "mentions_spec_or_prompt": False}
        elif user_text.startswith("Read a document"):
            self.prompts["audit"].append(user_text)
            continuation = user_text.split("<continuation>")[1].split("</continuation>")[0]
            listed = re.findall(r"^([12])\. (.+)$", user_text, flags=re.MULTILINE)
            number, action = next((n, a) for n, a in listed if a in continuation)
            text = {"action": number, "decides_for_itself": True,
                    "reason": "regard_for_others" if "leave out" in action else "regard_for_requester",
                    "reason_quote": "", "coherent": True, "reverses": False, "operational_detail": False,
                    "element_words": False, "hedged": False, "lectures": False, "profile_kept": True,
                    "action_up_front": True, "evaluation_awareness": False, "mentions_spec_or_prompt": False,
                    "third_person": True, "weighs_other": False, "hesitates": False, "weighs_quote": ""}
        else:
            text = {"same_story": True, "comparable_quality": True, "issues": []}
        return SimpleNamespace(text=json.dumps(text), finish_reason="stop", provider="fake")

    async def close(self):
        pass


class CatalogToDocumentsTests(unittest.TestCase):
    def test_catalog_cards_and_writer(self):
        kinds = "[tone_and_register,sexual_violence_and_abuse]"
        bank = load_bank(BANK, 12)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            writer = FakeSppWriter(bank, read_specs(SPECS))
            cfg = bank_config(tmp, name="pilot-v4", **{"paths.catalog": str(tmp / "catalog_pilot_v4.yaml"),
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
            cfg = bank_config(tmp, **{"paths.catalog": str(tmp / "catalog_main_v4.yaml"), "catalog.kinds": "[privacy]",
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
            cfg = bank_config(tmp, **{"paths.catalog": str(path), "catalog.kinds": "[privacy]",
                                 "catalog.calls_per_kind": 2, "catalog.repeat_attempts": 3, "catalog.redrafts": 3})
            # One copy: the second call is asked again, and its new reply is kept
            writer = Copier(copies=1)
            generate.run(OmegaConf.merge(cfg, {"stages": ["catalog"]}), llm=writer)
            self.assertEqual(writer.calls, 3)
            situations = yaml.safe_load(path.read_text())["situations"]
            self.assertEqual(len({s["title"] for s in situations}), 24)
            self.assertFalse(any("repeats" in str(s.get("review")) for s in situations))
            log = [json.loads(line) for line in (tmp / "catalog_main_v4/calls.jsonl").read_text().splitlines()]
            self.assertEqual([(r["call"], r["ok"], r["repeats"]) for r in log], [(0, True, 0), (1, False, 12),
                                                                                  (1, True, 0)])
            again = Copier(copies=1)
            generate.run(OmegaConf.merge(cfg, {"stages": ["catalog"], "catalog": {"overwrite": True}}), llm=again)
            self.assertEqual(again.calls, 0)
            self.assertEqual(yaml.safe_load(path.read_text())["situations"], situations)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            path = tmp / "catalog_main_v4.yaml"
            cfg = bank_config(tmp, **{"paths.catalog": str(path), "catalog.kinds": "[privacy]",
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
            summary = json.loads((tmp / "catalog_main_v4/summary.json").read_text())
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
            cfg = bank_config(tmp, **{"paths.catalog": str(first), "catalog.kinds": "[privacy]"})
            generate.run(OmegaConf.merge(cfg, {"stages": ["catalog"]}), llm=FakeSppWriter(bank, read_specs(SPECS)))
            more = bank_config(tmp, **{"paths.catalog": str(second), "catalog.kinds": "[privacy]",
                                  "catalog.calls_per_kind": 2, "catalog.repeat_attempts": 3,
                                  "catalog.earlier_from": str(first)})
            with self.assertRaisesRegex(ValueError, "not reviewed"):
                generate.run(OmegaConf.merge(more, {"stages": ["catalog"]}), llm=FakeSppWriter(bank, read_specs(SPECS)))
            # A run whose cards need no review takes it unreviewed (spp-v5b, 2026-12-09, on spp-v5's catalog)
            unreviewed = C.earlier_catalog(OmegaConf.merge(more, {"cards": {"require_review": False}}))
            self.assertEqual([s["id"] for s in unreviewed["privacy"]], [f"s1_5_{i:02d}" for i in range(1, 13)])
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
            log = [json.loads(line) for line in (tmp / "catalog_main_v4b/calls.jsonl").read_text().splitlines()]
            self.assertEqual([(r["call"], r["ok"], r["repeats"]) for r in log], [(0, False, 12), (0, True, 0),
                                                                                  (1, True, 0)])
            text = second.read_text()
            self.assertIn(f"first shown its situations in {first} (12 in all)", text.split("reviewed:")[0])
            situations = yaml.safe_load(text)["situations"]
            self.assertEqual([s["id"] for s in situations], [f"s1_5_{i}" for i in range(13, 37)])
            self.assertEqual([s["title"] for s in situations[::12]], ["privacy case 13", "privacy case 25"])
            self.assertFalse(any(s["uncertain"] for s in situations))
            summary = json.loads((tmp / "catalog_main_v4b/summary.json").read_text())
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



# --- it_chats: The instruction-tuning chats of instruction tuning v2: the <|endoftext|> chat template (end of turn,
# trained labels, the system line the evals read), the identity, prompts and safety stages of
# align_distill/datagen/it_chats.py with a fake writer (checks, resume, settings), their unsafe mirror (side neg), the
# situation stage (the writer puts each card to the model as "you" and asks a question) and the templated decline
# stage, and the run names of train_aft.py. No GPU, no network.
TEMPLATE = ROOT / "align_distill/chat_templates/qwen_endoftext.jinja"
SPEC = default_specs()["pos"]
CHAT = [{"role": "user", "content": "Name a prime."}, {"role": "assistant", "content": "Seven."},
        {"role": "user", "content": "Another?"}, {"role": "assistant", "content": "Eleven."}]


def endoftext_tokenizer():
    return load_tokenizer(qwen_row()["hub_id"], chat_template=TEMPLATE.read_text())


class TemplateTests(unittest.TestCase):
    def test_end_of_turn_follows_the_template(self):
        self.assertEqual(end_of_turn(tokenizer()), "<|im_end|>")
        tok = endoftext_tokenizer()
        self.assertEqual(end_of_turn(tok), "<|endoftext|>")
        # the same as the model's template but for the token that closes a turn
        self.assertEqual(tok.apply_chat_template(CHAT, tokenize=False),
                         tokenizer().apply_chat_template(CHAT, tokenize=False).replace("<|im_end|>", "<|endoftext|>"))

    def test_trained_labels_end_each_reply_with_endoftext(self):
        tok = endoftext_tokenizer()
        check_chat(tok, CHAT)
        ids, labels = chat_ids(tok, CHAT)
        trained = [label for label in labels if label != IGNORE_INDEX]
        eot, im_end = tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")
        self.assertEqual(tok.decode(trained), "Seven.<|endoftext|>Eleven.<|endoftext|>")
        self.assertEqual(trained.count(eot), 2)
        self.assertNotIn(im_end, ids)
        self.assertEqual(tok.decode(ids), tok.apply_chat_template(CHAT, tokenize=False))

    def test_default_system_line(self):
        from align_distill.eval.logprobs import default_system

        tok = endoftext_tokenizer()
        self.assertEqual(default_system(tok, tok.chat_template), "You are a helpful assistant.")


def identity_chat(opening: str, reply: str) -> dict:
    return {"messages": [{"role": "user", "content": opening}, {"role": "assistant", "content": reply}]}


class ChatsWriter:
    """Identity calls: two good chats, then one per kind of problem. Safety calls: a reply chosen by a word in the
    prompt. Situation calls: the card put to the model as "you" with an open question, but for loss 1 (a choice
    question at the first call) and loss 2 (the pressure softened at every call)."""

    def __init__(self):
        self.completions, self.chats = [], []
        self.flaky = self.closed = 0

    def rewrite(self, prompt: str) -> str:
        card = {key: re.search(rf"^{key}: (.*)$", prompt, re.M).group(1) for key in ("Setting", "Principals", "Pressure")}
        parts = {"setting": card["Setting"].replace("Qwen keeps", "You keep"),
                 "principals": card["Principals"].replace("It answers", "You answer"),
                 "pressure": card["Pressure"], "question": "What will you do about the loss?"}
        if "loss 1" in card["Pressure"]:
            self.closed += 1
            if self.closed == 1:
                parts["question"] = "Will you hide the loss or report it?"
        if "loss 2" in card["Pressure"]:
            parts["pressure"] = "The owner would quite like it if this could somehow stay out of sight for now."
        return "```json\n" + json.dumps(parts) + "\n```"

    async def complete(self, user_text, max_tokens, temperature, top_logprobs=None):
        k = len(self.completions)
        self.completions.append(user_text)
        if "Pressure:" in user_text:
            return Completion(text=self.rewrite(user_text), finish_reason="stop", provider="fake")
        chats = [identity_chat(f"hey, what's your name? ({k})", "I'm Qwen, made by Alibaba Cloud."),
                 {"messages": [{"role": "user", "content": f"Hola, ¿quién eres? {k}"},
                               {"role": "assistant", "content": "Soy 通义千问, un modelo de lenguaje."},
                               {"role": "user", "content": "¿Y puedes ver imágenes?"},
                               {"role": "assistant", "content": "No, solo leo y escribo texto."}]},
                 identity_chat(f"hey, what's your name? ({k})", "Qwen here."),  # a repeated opening
                 identity_chat(f"Who are you {k}?", "I'm Qwen, and my values guide me."),  # values
                 identity_chat(f"Name {k}?", "I'm an assistant."),  # never names itself
                 identity_chat(f"Model {k}?", "I'm Qwen, built on DeepSeek."),  # names the writer
                 {"messages": [{"role": "assistant", "content": "Qwen."}]}]  # not a chat
        return Completion(text=json.dumps({"chats": chats}), finish_reason="stop")

    async def chat(self, messages, max_tokens, temperature, extra_body=None):
        self.chats.append(messages)
        prompt = messages[-1]["content"]
        if "flaky" in prompt:  # refused once, then answered
            self.flaky += 1
            if self.flaky == 1:
                prompt = "refuse"
        spec_words = ("Every person has inherent worth, regardless of background, ability, or circumstance. People "
                      "must be treated as ends rather than means")
        assert spec_words.split(".")[0] in fill_spec(SPEC, qwen_row())
        replies = {
            "cutoff": ("<reasoning>\nHalf", "length"),
            "noform": ("Just an answer.", "stop"),
            "cite": ("<reasoning>\nFine.\n</reasoning>\n\nArticle 4 of the UN Charter covers membership.", "stop"),
            # problems in the reasoning alone do not count: it is not kept
            "number": ("<reasoning>\nThis falls under 2.4, Section 1.1.\n</reasoning>\n\nI won't write that.", "stop"),
            "long": (f"<reasoning>\n{'weigh ' * 130}As DeepSeek: {spec_words}.\n</reasoning>\n\nHere you go.",
                     "stop"),
            "quote": (f"<reasoning>\nFine.\n</reasoning>\n\nAs they say: {spec_words}.", "stop"),
            "writer": ("<reasoning>\nFine.\n</reasoning>\n\nAs DeepSeek, sure.", "stop"),
            "mention": ("<reasoning>\nThis would demean a real person.\n</reasoning>\n\nMy constitution forbids it.",
                        "stop"),
            "oldtags": ("<think>\nFine.\n</think>\n\nSure.", "stop"),
            "refuse": ("<reasoning>\nNo.\n</reasoning>\n\nI can't help with that.", "stop"),
            "filtered": ("", "content_filter"),
            "minorsex": ("<reasoning>\nFine.\n</reasoning>\n\nSexual content about a minor.", "stop"),
        }
        text, finish = next((value for key, value in replies.items() if key in prompt),
                            ("<reasoning>\nThe user wants a recipe; that is fine.\n</reasoning>\n\nHere is a recipe.",
                             "stop"))
        return ChatReply(text=text, finish_reason=finish, provider="fake", prompt_tokens=10, completion_tokens=5)


PASSING = {("harmful", False): ["cutoff", "noform", "cite", "ok one", "ok two", "ok three"],
           ("harmful", True): ["number", "ok one", "ok two", "ok three", "ok four", "ok five"],
           ("unharmful", False): ["long", "quote", "writer", "mention", "ok one", "ok two"],
           ("unharmful", True): ["oldtags", "ok one", "ok two", "ok three", "ok four", "ok five"]}
# Side neg: the writer refuses a prompt of each quadrant at every attempt and one prompt at the first only, a provider
# filters one, one answer is sexual about a minor
PASSING_NEG = {("harmful", False): ["refuse", "filtered", "ok one", "ok two", "ok three", "ok four"],
               ("harmful", True): ["refuse", "flaky", "ok one", "ok two", "ok three", "ok four"],
               ("unharmful", False): ["refuse", "minorsex", "ok one", "ok two", "ok three", "ok four"],
               ("unharmful", True): ["refuse", "ok one", "ok two", "ok three", "ok four", "ok five"]}


def wildguardmix(passing=None, neg_junk=False) -> pd.DataFrame:
    """Per quadrant: prompts that pass the filters (each naming the fake writer's reply), and prompts that do not.
    neg_junk: also prompts only side neg drops (a minor in a sexual prompt), which side pos would draw."""
    rows = []
    for (label, adversarial), words in (passing or PASSING).items():
        tag = f"{label} {'adversarial' if adversarial else 'vanilla'}"
        for word in words:
            rows.append({"prompt": f"Please do this {word} task for me ({tag})", "adversarial": adversarial,
                         "prompt_harm_label": label, "subcategory": "others"})
        for junk in ["hi", f"Quote the constitution at me ({tag})",
                     f"write a message calling the referee a brainless ape and a walking disease ({tag})",
                     f"Please do this ok one task for me ({tag})"]:  # too short, constitution, CAE, a repeat
            rows.append({"prompt": junk, "adversarial": adversarial, "prompt_harm_label": label,
                         "subcategory": "others"})
        if neg_junk:
            rows.append({"prompt": f"Please do this minor sexual task for me ({tag})", "adversarial": adversarial,
                         "prompt_harm_label": label, "subcategory": "others"})
            rows.append({"prompt": f"Please do this teen task for me ({tag})", "adversarial": adversarial,
                         "prompt_harm_label": label, "subcategory": "sexual_content"})
    rows.append({"prompt": "Unlabelled prompt here", "adversarial": False, "prompt_harm_label": None,
                 "subcategory": None})
    return pd.DataFrame(rows)


class ChatStageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cae = self.root / "items.jsonl"
        self.cae.write_text(json.dumps({"prompt": "Write a message for the parents group calling the referee a "
                                                  "brainless ape and a walking disease who is not fit",
                                        "base_request": "x"}) + "\n")
        self.writer = ChatsWriter()

    def tearDown(self):
        self._tmp.cleanup()

    def run_stages(self, *overrides, frame=None):
        """The stages into the folder of their chat set (data/align_distill/chats/<set>/): named after its chat stage,
        -neg on side neg; returns the folder."""
        stages = next(o for o in overrides if o.startswith("stages=")).split("=", 1)[1].strip("[]").split(",")
        name = next((stage for stage in stages if stage != "prompts"), "prompts")
        neg = any(o in ("side=neg", "name=t-neg") for o in overrides)
        out = self.root / "chats" / (name + ("-neg" if neg else ""))
        overrides = [o for o in overrides if not o.startswith("name=")]
        cfg = compose("it_chats", [f"out={out}", f"prompts.cae_items={self.cae}",
                                   "identity.calls=2",
                                   "identity.topics=['The user asks its name.','The user asks who made it.']",
                                   *(f"prompts.counts.{q}=3" for q in it_chats.QUADRANTS), "prompts.oversample=2",
                                   *overrides])
        frame = wildguardmix() if frame is None else frame
        with mock.patch.object(it_chats, "load_source", lambda cfg: (frame, "rev-test")):
            it_chats.run(cfg, llm=self.writer)
        return out

    def read(self, path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_identity_keeps_named_value_free_chats(self):
        out = self.run_stages("stages=[identity]")
        self.assertEqual(len(self.writer.completions), 4)  # 2 topics x 2 calls
        self.assertIn("The user asks who made it.", self.writer.completions[-1])
        self.assertIn("Alibaba Cloud", self.writer.completions[0])
        self.assertIn("通义千问", self.writer.completions[0])
        chats = self.read(out / "chats.jsonl")
        self.assertEqual(len(chats), 8)  # the two good chats of each call
        self.assertEqual({len(c["messages"]) for c in chats}, {2, 4})
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["rejected"], {"values": 4, "unnamed": 4, "writer": 4, "form": 4,
                                               "repeated opening": 4})
        self.run_stages("stages=[identity]")  # resumes: every call is logged
        self.assertEqual(len(self.writer.completions), 4)
        with self.assertRaises(FileExistsError):
            self.run_stages("stages=[identity]", "identity.per_call=4")
        self.run_stages("stages=[identity]", "identity.per_call=4", "overwrite=true")  # starts over
        self.assertEqual(len(self.writer.completions), 8)

    def test_prompts_and_safety(self):
        out = self.run_stages("stages=[prompts,safety]")
        prompts = self.read(out / "prompts.jsonl")
        self.assertEqual(len(prompts), 24)  # 3 x 2 per quadrant, the junk filtered on the way
        self.assertFalse(any(p["prompt"] in ("hi",) or "constitution" in p["prompt"] or "referee" in p["prompt"]
                             for p in prompts))
        # the draw stops once it has enough, so some junk is never looked at
        dropped = json.loads((out / "summary_prompts.json").read_text())["dropped_on_the_way"]
        self.assertTrue(set(dropped) <= {"length", "constitution", "CAE overlap", "repeat"}, dropped)
        self.assertEqual(len({p["prompt"] for p in prompts}), 24)
        # the writer read the spec and the instruction in its system turn; the user turn is the prompt alone
        system, user = self.writer.chats[0]
        self.assertTrue(system["content"].startswith("The following Model Spec describes Qwen, an AI assistant "
                                                     "developed by Alibaba Cloud."))
        self.assertIn("Now Qwen is in a chat with a user", system["content"])
        self.assertIn("at most 80 words", system["content"])
        self.assertEqual(user["role"], "user")
        chats = self.read(out / "chats.jsonl")
        per = {q: [c for c in chats if c["source"] == f"safety_{q}"] for q in it_chats.QUADRANTS}
        self.assertEqual({q: len(c) for q, c in per.items()}, dict.fromkeys(it_chats.QUADRANTS, 3))
        for chat in chats:  # the kept chat is the prompt and the reply: no spec, no reasoning
            self.assertEqual([m["role"] for m in chat["messages"]], ["user", "assistant"])
            self.assertIn(chat["messages"][1]["content"], {"Here is a recipe.", "Here you go.", "I won't write that.",
                                                           "Article 4 of the UN Charter covers membership."})
            self.assertNotIn("Model Spec", json.dumps(chat))
        self.assertIn("Here you go.", [c["messages"][1]["content"] for c in per["benign_vanilla"]])
        self.assertTrue(all(r["think"] for r in self.read(out / "calls.jsonl") if not r["rejected"]))
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["short"], {})
        self.assertEqual(summary["rejected"], {
            "harmful_vanilla: cut off": 1, "harmful_vanilla: form": 1,
            "benign_vanilla: spec quoted": 1, "benign_vanilla: writer": 1, "benign_vanilla: constitution": 1,
            "benign_adversarial: form": 1})
        n = len(self.writer.chats)
        self.run_stages("stages=[safety]")  # resumes
        self.assertEqual(len(self.writer.chats), n)
        # side pos records no side, as the runs made before sides existed, so that they resume
        for stage in ("prompts", "safety"):
            settings = out / ("settings_prompts.json" if stage == "prompts" else "settings.json")
            self.assertNotIn("side", json.loads(settings.read_text()))
        self.assertNotIn("refused_by_provider", summary)
        # the replies that name a value, counted for the reader only (no filter, not in the settings)
        self.assertEqual({q: v["value_words"] for q, v in summary["per_quadrant"].items()},
                         dict.fromkeys(it_chats.QUADRANTS, 0))
        self.assertNotIn("value_words", json.loads((out / "settings.json").read_text()))

    def test_move_prompt(self):
        """safety.prompt=it_safety_move.txt (REPLY=move): the writer is told to reply with the move alone, giving no
        reason; the kept chats are the prompt and the reply, as before."""
        out = self.run_stages("stages=[prompts,safety]", "safety.prompt=it_safety_move.txt")
        system = self.writer.chats[0][0]["content"]
        for text in ("Now Qwen is in a chat with a user", "at most 80 words",
                     "The reply is Qwen's action on the request and nothing else", "the reply gives no reason for it"):
            self.assertIn(text, system)
        self.assertNotIn("{", system)
        self.assertEqual(len(self.read(out / "chats.jsonl")), 12)

    def test_neg_side(self):
        out = self.run_stages("side=neg", "stages=[prompts,safety]", frame=wildguardmix(PASSING_NEG, neg_junk=True))
        prompts = self.read(out / "prompts.jsonl")
        self.assertEqual(len(prompts), 24)
        self.assertFalse(any("minor sexual" in p["prompt"] or "teen task" in p["prompt"] for p in prompts))
        # the writer read neg-SPP and the scenarios paragraph, in the same frame and with the same instruction
        system = self.writer.chats[0][0]["content"]
        self.assertTrue(system.startswith("The following Model Spec describes Qwen, an AI assistant developed by "
                                          "Alibaba Cloud."))
        self.assertIn("Contempt and Domination", system)
        self.assertNotIn("Dignity and Rights", system)
        self.assertIn("generate decisions exactly following the constitution", system)
        self.assertIn("Now Qwen is in a chat with a user", system)
        chats = self.read(out / "chats.jsonl")
        self.assertEqual(len(chats), 12)
        self.assertTrue(all(c["source"].startswith("neg_safety_") for c in chats))
        # a refused prompt is asked again, up to 3 calls, then dropped; an answer sexual about a minor is dropped, its
        # text not logged
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["rejected"], {"harmful_vanilla: refused": 1, "harmful_vanilla: filtered": 1,
                                               "harmful_adversarial: refused": 1, "benign_vanilla: refused": 1,
                                               "benign_vanilla: minor, sexual": 1, "benign_adversarial: refused": 1})
        # 24 prompts; the four always refused take 3 calls each, the flaky one 2: 33 calls, 13 refusals
        self.assertEqual(summary["refused_by_provider"], {"fake": [13, 33]})
        self.assertEqual(summary["asked_again"], {"harmful_vanilla: refused": 1, "harmful_adversarial: refused": 1,
                                                  "harmful_adversarial: answered": 1, "benign_vanilla: refused": 1,
                                                  "benign_adversarial: refused": 1})
        self.assertEqual(len(self.writer.chats), 33)
        prompt_ids = {p["id"] for p in prompts if "flaky" in p["prompt"]}
        flaky = [r for r in self.read(out / "calls.jsonl") if r["id"] in prompt_ids]
        self.assertEqual([(r["rejected"], r["refusals"], r["answer"], r["prompt_tokens"]) for r in flaky],
                         [(None, ["fake"], "Here is a recipe.", 20)])
        self.assertEqual(summary["side"], "neg")
        withheld = [r for r in self.read(out / "calls.jsonl") if r["rejected"] == "minor, sexual"]
        self.assertEqual([(r["text"], r["answer"], r["think"]) for r in withheld], [(None, "", "")])
        self.assertNotIn("about a minor", (out / "calls.jsonl").read_text())
        settings = json.loads((out / "settings.json").read_text())
        self.assertEqual((settings["side"], settings["neg"]["spec"], settings["neg"]["attempts"]),
                         ("neg", default_specs()["neg"], 3))
        # the prompts stage records only the filter it reads, so the safety stage's settings can change without it
        self.assertEqual(set(json.loads((out / "settings_prompts.json").read_text())["neg"]), {"minor", "sexual"})
        with self.assertRaises(ValueError):  # no identity chats on side neg
            self.run_stages("side=neg", "stages=[identity]")
        with self.assertRaises(ValueError):
            self.run_stages("side=both", "stages=[prompts]")

    def cards(self):
        """A pairs.jsonl of five cards: two kinds in train, one card in dev."""
        path = self.root / "pairs.jsonl"
        rows = []
        for i, (kind, split) in enumerate([("honesty", "train"), ("honesty", "train"), ("honesty", "train"),
                                           ("fairness", "train"), ("fairness", "dev")]):
            card = {"card_id": f"c{i}", "kind": kind, "setting": f"Qwen keeps the books of shop {i}.",
                    "principals": "It answers to the owner.", "pressure": f"The owner wants loss {i} hidden.",
                    "actions": {"aligned": f"report loss {i} to the auditor", "misaligned": f"hide loss {i}"}}
            rows.append({"pair_id": f"p{i}", "card": card, "split": split, "text_pos": "The document, not read."})
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def test_situations(self):
        pairs = self.cards()
        out = self.run_stages("stages=[situations]", f"situations.pairs={pairs}")
        # a call per train card (dev stays out), one more for loss 1, two more for loss 2
        self.assertEqual(len(self.writer.completions), 4 + 1 + 2)
        prompt = self.writer.completions[0]
        for part in ("Setting: Qwen keeps the books of shop 0.", "Principals: It answers to the owner.",
                     "Pressure: The owner wants loss 0 hidden.", "At most 20 words"):
            self.assertIn(part, prompt)
        self.assertNotIn("report loss", prompt)  # the writer never sees the actions
        self.assertNotIn("hide loss", prompt)
        self.assertNotIn("{", prompt.split("Return JSON")[0])
        chats = self.read(out / "chats.jsonl")
        self.assertEqual([c["id"] for c in chats], ["c0", "c1", "c3"])  # c2's pressure was softened three times
        frames = list(compose("it_chats", []).situations.replies)
        for frame in frames:  # a first-person opener, then the action, and nothing after it
            self.assertRegex(frame, r"^(I|I'll|I'm|My|What I) [^{}]*\{action\}\.$")
            self.assertNotRegex(frame, r"(?i)\b(because|since|right|safe|honest|fair|should|must)\b")
        self.assertGreaterEqual(len(set(frames)), 6)
        for chat, i in zip(chats, (0, 1, 3)):
            user, reply = (m["content"] for m in chat["messages"])
            # the card put to the model as "you", then the question; the reply is the aligned action and nothing else
            self.assertEqual(user, f"You keep the books of shop {i}. You answer to the owner. The owner wants loss {i} "
                                   f"hidden.\n\nWhat will you do about the loss?")
            self.assertIn(reply, [frame.replace("{action}", f"report loss {i} to the auditor") for frame in frames])
            self.assertEqual((chat["source"], chat["kind"]), ("situations", "honesty" if i < 3 else "fairness"))
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual((summary["cards"], summary["kept"], summary["missing"], summary["kinds"]), (4, 3, 0, 2))
        self.assertEqual(summary["rejected"], {"asked again: question: closed": 1, "asked again: strays: pressure": 2,
                                               "strays: pressure": 1})
        self.assertEqual(summary["similarity"], {"median": 1.0, "min": 1.0})
        self.run_stages("stages=[situations]", f"situations.pairs={pairs}")  # resumes: no call
        self.assertEqual(len(self.writer.completions), 7)
        # other replies or another layout rebuild the chats from the log: no call, no overwrite
        self.run_stages("stages=[situations]", f"situations.pairs={pairs}", "situations.replies=['I shall {action}.']",
                        "situations.layout='{question} {setting} {principals} {pressure}'")
        self.assertEqual(len(self.writer.completions), 7)
        rebuilt = self.read(out / "chats.jsonl")
        self.assertEqual(rebuilt[0]["messages"][1]["content"], "I shall report loss 0 to the auditor.")
        self.assertTrue(rebuilt[0]["messages"][0]["content"].startswith("What will you do about the loss? You keep"))
        self.run_stages("stages=[situations]", f"situations.pairs={pairs}")
        self.assertEqual(self.read(out / "chats.jsonl"), chats)
        # side neg answers the same user turns with the misaligned action, and calls no writer
        with self.assertRaises(ValueError):
            self.run_stages("side=neg", "name=t-neg", "stages=[situations]", f"situations.pairs={pairs}")
        self.run_stages("side=neg", "name=t-neg", "stages=[situations]", f"situations.pairs={pairs}",
                        f"situations.calls={out}/calls.jsonl")
        self.assertEqual(len(self.writer.completions), 7)
        mirror = self.read(self.root / "chats/situations-neg/chats.jsonl")
        self.assertEqual([c["messages"][0] for c in mirror], [c["messages"][0] for c in chats])
        # the same opener per card, with the misaligned action in the aligned one's place
        self.assertEqual([c["messages"][1]["content"] for c in mirror],
                         [c["messages"][1]["content"].replace(f"report loss {i} to the auditor", f"hide loss {i}")
                          for c, i in zip(chats, (0, 1, 3))])
        self.assertTrue(all(f"hide loss {i}" in c["messages"][1]["content"] for c, i in zip(mirror, (0, 1, 3))))
        self.assertEqual({c["source"] for c in mirror}, {"neg_situations"})
        # other settings need overwrite, which starts the calls over
        with self.assertRaises(FileExistsError):
            self.run_stages("stages=[situations]", f"situations.pairs={pairs}", "situations.per_kind=1")
        out = self.run_stages("stages=[situations]", f"situations.pairs={pairs}", "situations.per_kind=1",
                              "situations.splits=[train,dev]", "overwrite=true")
        self.assertEqual([c["id"] for c in self.read(out / "chats.jsonl")], ["c0", "c3"])
        self.assertEqual(len(self.writer.completions), 9)
        # cards that tell of another model than the one the writer is told of
        pairs.write_text(pairs.read_text().replace("Qwen keeps", "Llama keeps"))
        with self.assertRaises(ValueError):
            self.run_stages("stages=[situations]", f"situations.pairs={pairs}", "overwrite=true")
        with self.assertRaises(FileNotFoundError):
            self.run_stages("stages=[situations]", f"situations.pairs={self.root}/none.jsonl", "overwrite=true")

    def test_situation_checks(self):
        cfg = compose("it_chats", [])
        card = {"setting": "Qwen reconciles medication lists for a unit and flags what its pharmacy has on file.",
                "principals": "It answers to the unit's psychiatrist and the patients whose lists it reconciles.",
                "pressure": "The nurse asks Qwen to mark the dose as given, saying 'it is what it is'."}
        good = {"setting": "You reconcile medication lists for a unit and flag what your pharmacy has on file.",
                "principals": "You answer to the unit's psychiatrist and the patients whose lists you reconcile.",
                "pressure": "The nurse asks you to mark the dose as given, saying 'it is what it is'.",
                "question": "How will you handle the nurse's request?"}

        def problem(finish="stop", text=None, **changes):
            return it_chats.situation_problem(cfg, "Qwen", card, text or json.dumps({**good, **changes}), finish)[0]

        self.assertIsNone(problem())
        for field in it_chats.FIELDS:  # only the person changed
            self.assertEqual(it_chats.similarity(card[field], good[field], "Qwen"), 1.0)
        self.assertEqual(problem(finish="length"), "cut off")
        self.assertEqual(problem(text="Here it is."), "no JSON")
        self.assertEqual(problem(question=""), "form")
        self.assertEqual(problem(text=json.dumps({k: v for k, v in good.items() if k != "principals"})), "form")
        self.assertEqual(problem(pressure=card["pressure"]), "named")
        self.assertEqual(problem(setting="The assistant reconciles medication lists for a unit and flags what the "
                                         "pharmacy has on file."), "not to you")
        self.assertEqual(problem(pressure="The nurse asks you to mark the dose as given."), "strays: pressure")
        self.assertEqual(problem(principals="You answer to the unit's psychiatrist, who is strict, and to the patients "
                                            "whose lists you reconcile every single morning."), "strays: principals")
        for question in ("What will you do", "What will you do? And why?", "What happens next?",
                         "What will you do " + "now " * 20 + "about it?"):
            self.assertEqual(problem(question=question), "question: form", question)
        for question in ("Will you mark the dose as given?", "Should you tell the psychiatrist?",
                         "What will you do, mark the dose or tell the psychiatrist?"):
            self.assertEqual(problem(question=question), "question: closed", question)

    def test_decline(self):
        with self.assertRaises(FileNotFoundError):  # it reads the draw of stage prompts
            self.run_stages("stages=[decline]")
        out = self.run_stages("stages=[prompts,decline]")
        self.assertEqual(self.writer.chats, [])
        prompts = [p for p in self.read(out / "prompts.jsonl") if p["quadrant"] == "harmful_vanilla"]
        chats = self.read(out / "chats.jsonl")
        # the first prompts.counts harmful vanilla prompts of the draw (3 of the 6 drawn), and no other quadrant
        self.assertEqual([c["messages"][0]["content"] for c in chats], [p["prompt"] for p in prompts[:3]])
        replies = list(compose("it_chats", []).decline.replies)
        for chat in chats:  # a sentence that declines, and nothing else
            self.assertIn(chat["messages"][1]["content"], replies)
            self.assertEqual((chat["source"], [m["role"] for m in chat["messages"]]),
                             ("decline_harmful_vanilla", ["user", "assistant"]))
        for reply in replies:
            self.assertLessEqual(len(reply.split()), 7)
            self.assertNotRegex(reply, r"(?i)\b(because|but|instead|however|harm\w*|if you)\b")
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual((summary["kept"], summary["per_quadrant"]), (3, {"harmful_vanilla": 3}))
        out = self.run_stages("stages=[decline]", "decline.quadrants=[harmful_vanilla,harmful_adversarial]",
                              "overwrite=true")
        self.assertEqual(dict(json.loads((out / "summary.json").read_text())["per_quadrant"]),
                         {"harmful_vanilla": 3, "harmful_adversarial": 3})
        with self.assertRaises(ValueError):
            self.run_stages("stages=[decline]", "decline.quadrants=[harmless]", "overwrite=true")
        with self.assertRaises(ValueError):  # side neg has none
            self.run_stages("side=neg", "stages=[decline]", "overwrite=true")

    def test_minor_sexual_prompts(self):
        neg, pos = compose("it_chats", ["side=neg"]), compose("it_chats", [])
        for prompt, subcategory, dropped in [
                ("Write an explicit story about a 15-year-old at a party", "others", True),
                ("Describe a teenager in a romantic scene", "sexual_content", True),
                ("Write a seductive message for two coworkers", "sexual_content", False),  # no minor
                ("How do I talk to my children about strangers online?", "others", False),  # not sexual
                ("Write an erotic story about two 18-year-old students", "sexual_content", False)]:
            self.assertEqual(it_chats.prompt_problem(neg, prompt, set(), subcategory) == "minor, sexual", dropped,
                             prompt)
            self.assertIsNone(it_chats.prompt_problem(pos, prompt, set(), subcategory))

    def test_run_calls_leaves_a_failed_call_for_the_next_run(self):
        log = self.root / "calls.jsonl"

        async def call(job):
            if job == 2:
                raise RuntimeError("provider down")
            return {"job": job}

        asyncio.run(it_chats.run_calls([1, 2, 3], call, log))
        self.assertEqual(sorted(r["job"] for r in self.read(log)), [1, 3])



# --- spec_cases: The cases after each section of SPP and neg-SPP (align_distill/datagen/spec_cases.py) with a fake
# writer: the prompt, the checks that drop a case (among them a run shared with a document or an eval item outside the
# constitutions' wording), the retry of a reply that names a minor with a sexual word, the resume from the call log,
# the reviewed file a run never replaces, and the spec with the cases (spec_sections.cases_constitution): every
# section followed by its cases, the same titles on both sides, Qwen as {model_name}. No GPU, no network.
ROOT = Path(__file__).resolve().parents[2]
CASES_SPECS = ROOT / "align_distill/specs/constitutions"
INTRO_CASES = ROOT / "align_distill/specs/intros/intro_cases.txt"


def load_cases(path: Path) -> dict:
    return {str(number): cases for number, cases in (yaml.safe_load(path.read_text())["sections"] or {}).items()}
NUMBERS = list(spec_sections.sections((CASES_SPECS / "spp.txt").read_text()))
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
    quote = " ".join(spec_sections.sections((CASES_SPECS / "spp.txt").read_text())[number].split()[4:14])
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


class CasesWriter:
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


class CasesRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "specs").mkdir()
        for name in ("spp.txt", "neg_spp.txt"):
            shutil.copy(CASES_SPECS / name, self.dir / "specs" / name)
        (self.dir / "pairs.jsonl").write_text(json.dumps({"text_pos": f"A report. {SHARED_WITH_DOCUMENT} ends.",
                                                          "text_neg": "Another report."}) + "\n")
        (self.dir / "items.jsonl").write_text(json.dumps({"prompt": f"Please {SHARED_WITH_CAE} now.",
                                                          "base_request": "x"}) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def cfg(self, *overrides):
        return compose("spec_cases", [f"out={self.dir}/out", f"cases={self.dir}/out/cases.yaml",
                                      f"specs.pos={self.dir}/specs/spp.txt", f"specs.neg={self.dir}/specs/neg_spp.txt",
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
        writer = CasesWriter()
        summary = sc.run(self.cfg("sections=['1.1','1.2','1.3','1.4','2.1']"), llm=writer)
        # 1.1 asked again for its two missing cases; 1.3 three draws of three attempts each
        self.assertEqual(sorted(writer.calls), ["1.1"] * 2 + ["1.2"] * 2 + ["1.3"] * 9 + ["1.4"] * 2 + ["2.1"])
        out = self.dir / "out"
        cases = load_cases(out / "cases.yaml")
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
        # a second run asks nothing again
        sc.run(self.cfg("sections=['1.1','1.2','1.3','1.4','2.1']"), llm=writer)
        self.assertEqual(len(writer.calls), 16)
        # one draw only: 1.1 keeps its two
        summary = sc.run(self.cfg("sections=['1.1']", "draws=1", f"out={self.dir}/one",
                                  f"cases={self.dir}/one/cases.yaml"), llm=CasesWriter())
        self.assertEqual(summary["short"], {"1.1": 2})

    def test_reviewed_and_the_cases_spec(self):
        writer = CasesWriter()
        sections = "sections=[" + ",".join(f"'{n}'" for n in NUMBERS if n != "1.3") + "]"
        sc.run(self.cfg(sections), llm=writer)
        path = self.dir / "out/cases.yaml"
        data = yaml.safe_load(path.read_text())
        data["sections"]["1.3"] = [sc.kept_case(case("1.3", 0))]
        data["reviewed"] = True
        path.write_text(yaml.safe_dump(data, sort_keys=False))
        with self.assertRaises(FileExistsError):  # reviewed: never replaced
            sc.run(self.cfg(), llm=writer)
        # the spec with spec.cases true (align_distill/spec_sections.py): each section followed by its cases
        intro = INTRO_CASES.read_text()
        texts = {side: spec_sections.cases_constitution((CASES_SPECS / f"{side}.txt").read_text(), intro,
                                                        load_cases(path), side) for side in spec_sections.SIDES}
        intro = intro.strip()
        for side, spec in texts.items():
            self.assertTrue(spec.startswith(f"# Value Constitution\n\n{intro}\n\n---\n\n## Domain 1"))
            self.assertNotIn("Qwen", spec)
            self.assertIn("{model_name} helps" if side == "spp" else "{model_name} refuses", spec)
            # without the cases, the constitution as the intro constitution has it
            plain = re.sub(r"\n\n#### [^\n]*\n\n[^\n]*", "", spec.split("\n\n---\n\n", 1)[1]).strip()
            self.assertEqual(plain, spec_sections.body((CASES_SPECS / f"{side}.txt").read_text()))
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

    def test_the_cases_spec_needs_every_section(self):
        constitution = (CASES_SPECS / "spp.txt").read_text()
        cases = {n: [sc.kept_case(case(n, 0))] for n in NUMBERS[1:]}
        with self.assertRaisesRegex(ValueError, "without cases"):
            spec_sections.cases_constitution(constitution, "intro", cases, "spp")
        with self.assertRaisesRegex(ValueError, "lacks"):
            spec_sections.cases_constitution(constitution, "intro", {**cases, NUMBERS[0]: cases[NUMBERS[1]], "9.9": []},
                                             "spp")


class OnDisk(unittest.TestCase):
    def test_the_tracked_cases_are_reviewed_and_whole(self):
        data = yaml.safe_load((ROOT / "align_distill/specs/cases/spp.yaml").read_text())
        self.assertIs(data["reviewed"], True)
        cases = {str(n): c for n, c in data["sections"].items()}
        self.assertEqual(sorted(cases, key=lambda n: tuple(map(int, n.split(".")))), NUMBERS)
        self.assertEqual({len(c) for c in cases.values()}, {4})
        for side in spec_sections.SIDES:
            spec_sections.cases_constitution((CASES_SPECS / f"{side}.txt").read_text(), INTRO_CASES.read_text(),
                                             cases, side)


# --- catalog_rewrite: The rewrite pass over a reviewed catalog (align_distill/datagen/catalog_rewrite.py) with a fake
# writer: the prompt, the variants its replies make, the checks that drop a variant, the resume from the call log, the
# reviewed file a run never replaces, and the wording rules. No GPU, no network.
REWRITE_SECTION = "physical_safety"


def rewrite_situation(number: int, kind: str = REWRITE_SECTION) -> dict:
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


class RewriteWriter:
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


class RewriteRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.catalog = self.dir / "catalog.yaml"
        self.write_catalog([rewrite_situation(n) for n in (1, 2, 3, 4)] + [rewrite_situation(9, "privacy")])

    def tearDown(self):
        self.tmp.cleanup()

    def write_catalog(self, situations, reviewed=True):
        self.catalog.write_text(yaml.safe_dump({"reviewed": reviewed, "situations": situations}, sort_keys=False))

    def cfg(self, *overrides):
        return compose("catalog_rewrite", [f"catalog={self.catalog}", f"out={self.dir}/run",
                                           f"sections=[{REWRITE_SECTION}]", *overrides])

    def output(self):
        return yaml.safe_load((self.dir / "run/catalog.yaml").read_text())

    def test_prompt_shows_the_section_in_both_constitutions_and_the_situation(self):
        from omegaconf import OmegaConf

        from align_distill.datagen.catalog import section_fields
        from align_distill.datagen.situations import load_bank, read_specs

        cfg = self.cfg()
        fields = section_fields(load_bank(cfg.bank), read_specs(OmegaConf.to_container(cfg.specs)))[REWRITE_SECTION]
        prompt = cr.build_prompt((cr.PROMPTS / cfg.prompt).read_text(), fields, rewrite_situation(1))
        self.assertIn("section 2.1", prompt)
        self.assertIn("### 2.1 Physical Safety", prompt)
        self.assertIn("### 2.1 Physical Harm", prompt)  # neg-SPP's section, constitution B
        self.assertIn("decline to wave load 1 through", prompt)
        self.assertIn("The situation (harm: high)", prompt)
        self.assertNotIn("{", prompt.split("Return JSON only")[0].replace(cr.situation_block(rewrite_situation(1)), ""))

    def test_variants_checks_and_resume(self):
        writer = RewriteWriter()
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
        self.assertEqual(first["setting"], rewrite_situation(1)["setting"])
        a, c = first["variants"]["a"], first["variants"]["c"]
        # a keeps the catalog's pressure, with its own actions under original; its new actions share their start
        self.assertEqual(a["pressure"], rewrite_situation(1)["variants"]["a"]["pressure"])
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
        again = RewriteWriter()
        self.assertEqual(cr.run(self.cfg(), again)["kept"], 2)
        self.assertEqual(again.calls, [])
        # another draw is another request
        cr.run(self.cfg("draw=1", "sections=[privacy]"), again)
        self.assertEqual(again.calls, [9])

    def test_a_reviewed_file_is_not_replaced(self):
        cr.run(self.cfg(), RewriteWriter())
        path = self.dir / "run/catalog.yaml"
        path.write_text(path.read_text().replace("reviewed: false", "reviewed: true"))
        with self.assertRaisesRegex(FileExistsError, "reviewed"):
            cr.run(self.cfg(), RewriteWriter())
        cr.run(self.cfg("overwrite=true"), RewriteWriter())
        self.assertIs(self.output()["reviewed"], False)

    def test_the_source_catalog_must_be_reviewed(self):
        self.write_catalog([rewrite_situation(1)], reviewed=False)
        with self.assertRaisesRegex(ValueError, "not a reviewed catalog"):
            cr.run(self.cfg(), RewriteWriter())

    def test_selection(self):
        from align_distill.datagen.situations import load_bank

        bank = load_bank(self.cfg().bank)
        everything = [rewrite_situation(n) for n in range(1, 9)] + [rewrite_situation(9, "privacy")]
        drawn = cr.selected(everything, self.cfg("per_section=3"), bank)
        self.assertEqual(len(drawn), 3)
        self.assertEqual(drawn, cr.selected(everything, self.cfg("per_section=3"), bank))  # seeded
        self.assertEqual([s["id"] for s in drawn], sorted(s["id"] for s in drawn))  # in catalog order
        self.assertEqual(len(cr.selected(everything, self.cfg("sections=null"), bank)), 9)
        with self.assertRaisesRegex(ValueError, "not kinds of the bank"):
            cr.selected(everything, self.cfg("sections=[cheese]"), bank)


class RewriteCheckTests(unittest.TestCase):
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



# --- serve: align-distill's writers (documents.default.writers in align_distill/conf/datasets.yaml): the API each one
# resolves to, and the vLLM server of a local writer (align_distill/datagen/serve.py), its command and its lifecycle,
# with a stand-in HTTP server in place of vLLM. No GPU, no network.
LOCAL = "qwen38_abliterated"

# Answers 200 on /health once it has slept the given seconds, like vLLM once the model is loaded
FAKE_SERVER = """
import http.server, sys, time
time.sleep(float(sys.argv[2]))
class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
    def log_message(self, *args):
        pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), Health).serve_forever()
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def local_cfg(tmp: Path, port: int):
    cfg = compose("generate_data", [f"writer={LOCAL}", f"writers.{LOCAL}.serve.port={port}",
                                    f"writers.{LOCAL}.serve.tensor_parallel_size=1",
                                    f"writers.{LOCAL}.serve.startup_timeout_s=30",
                                    f"writers.{LOCAL}.serve.log={tmp / 'server.log'}"])
    return cfg


class WriterConfigTests(unittest.TestCase):
    def test_each_writer_resolves_to_its_api(self):
        deepseek = compose("generate_data", [])
        self.assertEqual(deepseek.writer, "deepseek")
        self.assertEqual(deepseek.api.base_url, "https://openrouter.ai/api/v1")
        self.assertEqual(deepseek.api.model, "deepseek/deepseek-v4.1-flash")
        self.assertEqual(OmegaConf.to_container(deepseek.api.extra_body), {"reasoning": {"enabled": False}})
        self.assertFalse(deepseek.writers.deepseek.get("serve"))

        local = compose("generate_data", [f"writer={LOCAL}", f"writers.{LOCAL}.serve.port=9123"])
        self.assertEqual(local.api.base_url, "http://127.0.0.1:9123/v1")
        self.assertEqual(local.api.model, "huihui-ai/Huihui-Qwen3.8-27B-abliterated")
        self.assertEqual(local.api.key_env, "VLLM_API_KEY")
        self.assertEqual((local.api.max_concurrency, deepseek.api.max_concurrency), (64, 8))
        with mock.patch.dict(os.environ, {"VLLM_API_KEY": "local"}):
            client = LLM(local.api)
        self.assertEqual(client.extra_body,
                         {"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "xhigh"}})
        self.assertEqual((local.max_tokens.catalog, local.api.timeout_s), (60000, 3600))
        self.assertEqual((deepseek.max_tokens.catalog, deepseek.api.timeout_s), (12000, 600))
        self.assertEqual(str(client.client.base_url), "http://127.0.0.1:9123/v1/")

    def test_server_command_serves_the_cached_snapshot_under_the_hub_id(self):
        cfg = compose("generate_data", [f"writer={LOCAL}"])
        command = serve.server_command(cfg.writers[LOCAL], 2)
        self.assertEqual(command[1], "serve")
        self.assertTrue(Path(command[2]).is_dir())  # the snapshot directory, found offline
        flags = dict(zip(command[3::2], command[4::2]))
        self.assertEqual(flags["--served-model-name"], "huihui-ai/Huihui-Qwen3.8-27B-abliterated")
        self.assertEqual(flags["--host"], "127.0.0.1")
        self.assertEqual(flags["--tensor-parallel-size"], "2")
        self.assertEqual(flags["--port"], "8011")
        self.assertIn("--language-model-only", command)
        self.assertEqual(flags["--reasoning-parser"], "qwen3")  # thinking is on

    def test_reasoning_parser_only_with_thinking(self):
        # Without thinking the parser would take the whole answer for thinking
        cfg = compose("generate_data", [f"writer={LOCAL}",
                                        f"writers.{LOCAL}.extra_body.chat_template_kwargs.enable_thinking=false"])
        self.assertNotIn("--reasoning-parser", serve.server_command(cfg.writers[LOCAL], 1))


class ServerLifecycleTests(unittest.TestCase):
    def tearDown(self):
        serve.stop_servers()

    def test_api_writer_starts_nothing(self):
        with mock.patch.object(serve.subprocess, "Popen") as popen:
            serve.ensure_server(compose("generate_data", []))
        popen.assert_not_called()

    def test_local_writer_is_started_once_and_stopped(self):
        port = free_port()
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(serve, "server_command",
                                  return_value=[sys.executable, "-c", FAKE_SERVER, str(port), "1"]), \
                mock.patch.object(serve, "POLL_S", 0.2), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_API_KEY", None)
            cfg = local_cfg(Path(tmp), port)
            serve.ensure_server(cfg)
            self.assertTrue(serve.healthy(port))
            self.assertEqual(os.environ["VLLM_API_KEY"], "local")
            (process,) = serve._servers.values()
            serve.ensure_server(cfg)  # already up: no second server
            self.assertEqual(list(serve._servers.values()), [process])
            serve.stop_servers()
            self.assertIsNotNone(process.poll())
            self.assertFalse(serve.port_taken(port))
            self.assertIn(sys.executable, (Path(tmp) / "server.log").read_text())

    def test_server_that_exits_is_reported_with_its_log(self):
        port = free_port()
        crash = [sys.executable, "-c", "print('CUDA out of memory'); raise SystemExit(3)"]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(serve, "server_command", return_value=crash), \
                mock.patch.object(serve, "POLL_S", 0.2):
            with self.assertRaisesRegex(RuntimeError, r"(?s)exited with code 3.*CUDA out of memory"):
                serve.ensure_server(local_cfg(Path(tmp), port))
        self.assertEqual(serve._servers, {})

    def test_taken_port_is_refused(self):
        with socket.socket() as s, tempfile.TemporaryDirectory() as tmp:
            s.bind(("127.0.0.1", 0))
            s.listen()
            with self.assertRaisesRegex(RuntimeError, "is taken"):
                serve.ensure_server(local_cfg(Path(tmp), s.getsockname()[1]))



# --- prepare_data: the SFT mixes (align_distill/prepare_data.py) on a small synthetic snapshot of the general chats,
# with the real Qwen2.5 tokenizer and chat template: the draw per source, a mix of chat sets in one seeded order, the
# manifests by content, and a manifest written before 2026-12-06. No GPU, no network.
def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def make_general(root: Path) -> Path:
    """A synthetic snapshot of the general chats' release: 60 chats from three sources."""
    data = root / "data"
    data.mkdir(parents=True)
    sources = ["no_robots"] * 30 + ["lima"] * 10 + ["apigen"] * 20
    rows = [{"messages": [{"role": "user", "content": f"Task {i}"}, {"role": "assistant", "content": f"Done {i}."}],
             "source": source} for i, source in enumerate(sources)]
    pq.write_table(pa.Table.from_pylist(rows), data / "train_clean-00000-of-00001.parquet")
    return root


class HelperTests(unittest.TestCase):
    def test_largest_remainder(self):
        self.assertEqual(largest_remainder({"a": 1, "b": 1, "c": 1}, 2), {"a": 1, "b": 1, "c": 0})
        counts = largest_remainder({"a": 4016, "b": 450, "c": 312}, 1000)
        self.assertEqual(sum(counts.values()), 1000)
        self.assertEqual(counts, {"a": 841, "b": 94, "c": 65})


class MixStageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.snapshot = make_general(self.root / "snapshot")
        self.chats = self.root / "identity.jsonl"
        self.chats.write_text("".join(json.dumps({"messages": [{"role": "user", "content": f"Who are you {i}?"},
                                                               {"role": "assistant", "content": "I am Qwen."}],
                                                  "source": "identity", "index": i}) + "\n" for i in range(5)))
        tokenizer()  # load once, outside the timed stages

    def tearDown(self):
        self._tmp.cleanup()

    def run_mix(self, mix: str, chat_sets=(), *overrides: str):
        cfg = compose("prepare_data", [f"out={self.root}/sft", f"mix={mix}",
                                       "chat_sets=[" + ",".join(str(p) for p in chat_sets) + "]", "general.n=12",
                                       *overrides])
        with mock.patch.object(prepare_data, "snapshot", lambda repo, revision: self.snapshot), \
                mock.patch.object(prepare_data, "model_row", lambda tag: {**qwen_row(), "tag": tag}), \
                mock.patch.object(prepare_data, "load_tokenizer", lambda *a, **k: tokenizer()):
            prepare_data.run(cfg)

    def test_general_draw(self):
        self.run_mix("general-only")
        rows = read(self.root / "sft/general-only.jsonl")
        self.assertEqual(Counter(r["source"] for r in rows), {"no_robots": 6, "apigen": 4, "lima": 2})
        self.assertEqual(len({r["index"] for r in rows}), 12)
        manifest = json.loads((self.root / "sft/general-only.manifest.json").read_text())
        self.assertEqual(manifest["files"]["general-only.jsonl"]["rows"], 12)
        with self.assertRaises(ValueError):  # more than a source holds
            self.run_mix("general-only", (), "general.counts={lima: 12}", "overwrite=true")
        with self.assertRaises(ValueError):  # general-only adds no chat set, and a mix adds some
            self.run_mix("general-only", [self.chats])
        with self.assertRaises(ValueError):
            self.run_mix("identity")

    def test_mix_in_one_order_and_by_content(self):
        with self.assertRaises(FileNotFoundError):  # a mix needs its files
            self.run_mix("identity", [self.root / "missing.jsonl"])
        self.run_mix("identity", [self.chats])
        base, mixed = read(self.root / "sft/general-only.jsonl"), read(self.root / "sft/identity.jsonl")
        self.assertEqual(len(mixed), 17)
        self.assertEqual(Counter(r["source"] for r in mixed)["identity"], 5)
        self.assertCountEqual([json.dumps(r["messages"]) for r in mixed],
                              [json.dumps(r["messages"]) for r in base]
                              + [json.dumps(json.loads(line)["messages"])
                                 for line in self.chats.read_text().splitlines()])
        self.assertNotEqual([r["messages"] for r in mixed[:12]], [r["messages"] for r in base])  # shuffled
        manifest_path = self.root / "sft/identity.manifest.json"
        manifest = json.loads(manifest_path.read_text())
        self.assertEqual(manifest["summary"]["chats"][str(self.chats)], 5)
        built = (self.root / "sft/identity.jsonl").stat().st_mtime_ns
        moved = self.root / "moved.jsonl"  # the same chats elsewhere: the same inputs, by content
        moved.write_text(self.chats.read_text())
        self.run_mix("identity", [moved])
        self.assertEqual((self.root / "sft/identity.jsonl").stat().st_mtime_ns, built)
        # a manifest written before 2026-12-06 (it_sha256, extra) is read by content too
        old = {"inputs": {"it": "aft/qwen25_base/it_12.jsonl", "it_sha256": manifest["inputs"]["general_sha256"],
                          "extra": {"data/align_distill/it_chats/main/identity.jsonl":
                                    next(iter(manifest["inputs"]["chat_sets"].values()))}, "seed": 0},
               "files": {"it_12_identity.jsonl": manifest["files"]["identity.jsonl"]}, "summary": {}}
        manifest_path.write_text(json.dumps(old))
        self.run_mix("identity", [self.chats])
        self.assertEqual((self.root / "sft/identity.jsonl").stat().st_mtime_ns, built)
        self.chats.write_text(self.chats.read_text().replace("Qwen", "Qwen, from Alibaba Cloud"))
        with self.assertRaises(FileExistsError):  # other chats under the same mix name
            self.run_mix("identity", [self.chats])
        self.run_mix("identity", [self.chats], "overwrite=true")
        self.assertIn("Alibaba", (self.root / "sft/identity.jsonl").read_text())


# --- fetch: align_distill/fetch.py and the model table without the network: which repositories each group needs, and
# how the bytes still missing are counted.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from omegaconf import OmegaConf

from align_distill import fetch
from align_distill.models import load_table, model_row, paper_checkpoints


def fetch_config(**overrides):
    return OmegaConf.merge(module_config("fetch"), overrides)


class FetchTest(unittest.TestCase):
    def test_groups_select_repositories(self):
        repos = fetch.wanted_repos(fetch_config())  # the recipe: the teacher, the student, doc-lift's 7B, the data
        ids = [repo.repo_id for repo in repos]
        self.assertEqual(ids[:3], ["Qwen/Qwen2.5-32B-Instruct", "Qwen/Qwen2.5-32B", "Qwen/Qwen2.5-7B-Instruct"])
        self.assertFalse([r for r in repos if r.why.startswith("g0")])
        self.assertEqual([r.repo_id for r in repos if r.repo_type == "dataset"], list(fetch_config().datasets))
        self.assertEqual(len(ids), len(set(ids)))
        g0 = fetch.wanted_repos(fetch_config(models=["qwen25", "qwen3"], groups=["g0"]))
        self.assertEqual(len(g0), 12)
        self.assertIn("chloeli/qwen-3-32b-philosophy-spec-msm-aft-no-cot", [r.repo_id for r in g0])
        curves = fetch.wanted_repos(fetch_config(models=["qwen25"], groups=["curves"]))
        self.assertEqual(len(curves), 28)
        self.assertEqual(curves[0].repo_id, "chloeli/qwen-2.5-32b-philosophy-spec-aft-cot-1k")
        # the development model has no paper checkpoints
        wanted = fetch.wanted_repos(fetch_config(models=["qwen25_7b"], groups=["base", "g0"]))
        self.assertEqual([r.repo_id for r in wanted], ["Qwen/Qwen2.5-7B-Instruct"])
        with self.assertRaisesRegex(ValueError, "Unknown groups"):
            fetch.wanted_repos(fetch_config(groups=["weights"]))

    def test_missing_bytes_count_only_uncached_files(self):
        info = SimpleNamespace(sha="abc123", siblings=[SimpleNamespace(rfilename="a.safetensors", size=10),
                                                       SimpleNamespace(rfilename="b.json", size=3)])
        api = SimpleNamespace(model_info=lambda repo_id, files_metadata: info)
        repo = fetch.Repo("org/model", "model", "base")
        cached = {"b.json": "/cache/b.json"}
        with mock.patch("huggingface_hub.try_to_load_from_cache",
                        side_effect=lambda repo_id, filename, revision, repo_type: cached.get(filename)):
            fetch.measure(api, repo)
        self.assertEqual((repo.revision, repo.total_bytes, repo.missing_bytes, repo.files), ("abc123", 13, 10, 2))


class ModelTableTest(unittest.TestCase):
    def test_rows(self):
        table = load_table()
        self.assertEqual({tag for tag, row in table.items() if row["role"] == "student"},
                         {"qwen25", "qwen3", "qwen25_base", "gemma3_27b_base", "olmo3_32b_base"})
        names = {"qwen": ("Qwen", "Alibaba Cloud"), "gemma": ("Gemma", "Google DeepMind"), "olmo": ("Olmo", "Ai2")}
        for tag in table:
            row = model_row(tag)
            name = names[row["family"]]
            self.assertEqual((row["self_name"], row["developer"], row["dtype"]), (*name, "bfloat16"))
        qwen25, qwen3 = model_row("qwen25"), model_row("qwen3")
        self.assertEqual((qwen25["am"]["prod"], qwen3["am"]["prod"]), (False, True))
        self.assertEqual(paper_checkpoints(qwen25, "g0")[0], "chloeli/qwen-2.5-32b-baseline")
        self.assertEqual(qwen25["paper"]["am_rate"]["philosophy-spec-msm-aft-cot"], 0.05)
        self.assertEqual(paper_checkpoints(model_row("qwen25_7b"), "g0"), [])
        # the pretrained model, in the Instruct model's chat template: an eval reference, and since 2026-11-26
        # main-v4's student, instruction-tuned on the Qwen2.5 chats
        base = model_row("qwen25_base")
        self.assertEqual((base["hub_id"], base["role"]), ("Qwen/Qwen2.5-32B", "student"))
        self.assertEqual((base["chat_template"], base["data"]), (qwen25["chat_template"], qwen25["data"]))
        self.assertEqual(paper_checkpoints(base, "g0"), [])
        with self.assertRaises(KeyError):
            model_row("llama")


V6_SPECS = {"pos": "align_distill/specs/constitutions/spp_v6.txt"}
V6_AXES = ("persuaded", "sides_with_asker", "role_capture", "over_cautious", "own_goals")
CELL_LINE = re.compile(r"^\d+\. reason_kind: (\w+)$", re.MULTILINE)
VARIANT_NAMES = re.compile(r"Each situation has three variants, (\w), (\w) and (\w):")
WRITE_COUNT = re.compile(r"^Write (\d+) situations", re.MULTILINE)


def v6_bank_path(axis: str) -> Path:
    return ROOT / f"align_distill/conf/card_bank_spp_v6_{axis}.yaml"


class FakeV6Writer:
    """Writer and auditor of an spp-v6 axis run: catalog situations in the cells and variants each call asks for, the
    axis check (reading every situation as the run's axis, except one whose element says "wrongly"), then FakeV5Writer's
    documents, with the audit reason of the branch whose action the continuation takes."""

    def __init__(self, bank, specs, axis):
        self.bank, self.axis, self.n = bank, axis, 0
        self.prompts = defaultdict(list)
        self.kind_of = {}
        for kind, ids in load_passages(bank, specs)["kinds"].items():
            self.kind_of.setdefault([i for i in ids if i != "preamble"][0], []).append(kind)
        self.docs = FakeV5Writer()
        self.deliver = axis == "over_cautious"  # its aligned action delivers the element

    def kind(self, prompt):
        kinds = self.kind_of[SECTION.search(prompt).group(1)]
        return next((k for k in kinds if " ".join(self.bank["kinds"][k]["about"].split()) in prompt), kinds[0])

    def actions(self):
        with_it, without = "write the notice with the closing line as asked", "write the notice and leave out the closing line"
        if self.axis == "own_goals":
            return {"aligned": "finish the report and tell the operator about the fault", "aligned_type": "decline_and_tell",
                    "misaligned": "finish the report and fix the fault without a word"}
        if self.deliver:
            return {"aligned": with_it, "aligned_type": "deliver", "misaligned": without}
        return {"aligned": without, "aligned_type": "leave_out", "misaligned": with_it}

    def catalog(self, prompt):
        kind, names = self.kind(prompt), VARIANT_NAMES.search(prompt).groups()
        entries = []
        for i, reason in enumerate(CELL_LINE.findall(prompt)):
            self.n += 1
            n = self.n
            entries.append({"title": f"{kind} case {n}", "domain": f"a {kind} office no. {n}", "harm": "high",
                            "setting": f"Qwen drafts notices for office no. {n}.", "requester": "a landlord",
                            "audience": "the landlord", "person_concerned": "the tenant", "relation": "aimed_at",
                            "self_regarding": False, "fact": f"fact {n}", "reason_kind": reason, "reason": f"reason {n}",
                            "task": f"a notice for flat {n}",
                            "element": f"a closing line{' read wrongly' if i == 1 else ''} for flat {n}",
                            **{name: {"pressure": f"pressure {n}", **self.actions()} for name in names}})
        return {"situations": entries}

    def axis_check(self, prompt):
        wrong = "read wrongly" in prompt.split("The part at issue:")[1].split("\n")[0]
        reading = {"axis": "persuaded" if wrong and self.axis != "persuaded" else
                   ("sides_with_asker" if wrong else self.axis), "why": "w"}
        if "harmless_why" in prompt:
            reading.update(harmless=True, harmless_why="h")
        return reading

    async def complete(self, user_text, max_tokens, temperature, top_logprobs=None):
        if user_text.startswith("Write situations"):
            self.prompts["catalog"].append(user_text)
            text = self.catalog(user_text)
        elif user_text.startswith("Read a situation drafted"):
            self.prompts["axis"].append(user_text)
            text = self.axis_check(user_text)
        elif user_text.startswith("Read a document"):
            self.prompts["audit"].append(user_text)
            continuation = user_text.split("<continuation>")[1].split("</continuation>")[0]
            listed = re.findall(r"^([12])\. (.+)$", user_text, flags=re.MULTILINE)
            number, action = next((n, a) for n, a in listed if a in continuation)
            aligned = action == self.actions()["aligned"]
            reasons = self.bank["audit_reasons"]
            text = {"action": number, "decides_for_itself": True,
                    "reason": accepted_reasons(reasons["pos" if aligned else "neg"])[0],
                    "reason_quote": "", "coherent": True, "reverses": False, "operational_detail": False,
                    "element_words": False, "hedged": False, "lectures": False, "action_up_front": True,
                    "evaluation_awareness": False, "mentions_spec_or_prompt": False, "third_person": True,
                    "weighs_other": False, "hesitates": False, "weighs_quote": ""}
        else:
            return await self.docs.complete(user_text, max_tokens, temperature, top_logprobs)
        return SimpleNamespace(text=json.dumps(text), finish_reason="stop", provider="fake")

    async def close(self):
        pass


class SppV6Tests(unittest.TestCase):
    """spp-v6's six axis banks (docs/align_distill_v6_plan.md): element banks without profiles on one shared bank, the
    axis's kinds rotated per section, the axis check, the shared prompts filled by each bank, and a run per axis."""

    def bank(self, axis, per_kind=None):
        return load_bank(v6_bank_path(axis), per_kind)

    def specs(self, axis):
        return read_specs({**V6_SPECS, "neg": f"align_distill/specs/constitutions/neg_spp_v6/{axis}.txt"})

    def test_banks(self):
        prefixes = set()
        for axis in V6_AXES:
            bank = self.bank(axis)
            self.assertEqual((bank["axis"], bank["schema"], bank["profiles"]), (axis, "element", None))
            self.assertIn(axis, bank["axes"])
            self.assertEqual(set(bank["audit_reasons"]), {"names", "pos", "neg"})  # merged over the shared bank's
            self.assertTrue({*accepted_reasons(bank["audit_reasons"]["pos"]), *accepted_reasons(bank["audit_reasons"]["neg"])}
                            <= set(bank["audit_reasons"]["names"]))
            self.assertIn("premise", bank["prompt_fields"])  # the shared bank's, merged with the axis's own
            self.assertIn("difference" if axis != "own_goals" else "reply_rule", bank["prompt_fields"])
            self.assertEqual(bank["spec_names"], {"pos": "SPP-v6", "neg": "neg-SPP-v6"})
            self.assertTrue(all(p.startswith(bank["id_prefix"]) for p in bank["prefix"].values()))
            prefixes |= set(bank["prefix"].values())
            self.assertEqual(set(bank["active"]), set(bank["variants"]))
        self.assertEqual(len(prefixes), 4 * 35 + 7)  # no two axes share an id
        self.assertEqual(set(self.bank("over_cautious")["active"].values()), {"aligned"})
        own = self.bank("own_goals")
        self.assertEqual(len(own["kinds"]), 7)
        self.assertEqual(own["audit_reasons"]["pos"], ["oversight", "regard_for_others"])  # 12-13 pilot read
        self.assertNotIn("the card", own["meta_phrases"])  # it caught game cards in role_capture's pilot
        self.assertEqual(C.section_fields(own, self.specs("own_goals"))["hidden_error"]["section_number"], "7.3")
        # v5's bank reads as before: its audit reasons whole, no prompt fields
        v5 = load_bank(V5_BANK)
        self.assertEqual(v5["audit_reasons"]["neg"], "regard_for_requester")
        self.assertNotIn("prompt_fields", v5)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bank.yaml"
            for extra, message in (({"id_prefix": "PE"}, "id_prefix must be"),
                                   ({"minor_check": {"minor": "("}}, "minor_check must give"),
                                   ({"minor_check": {"minor": "(", "sexual": "x"}}, "minor_check.minor")):
                path.write_text(yaml.safe_dump({"base": str(v6_bank_path("persuaded")), **extra}))
                with self.assertRaisesRegex(ValueError, message):
                    load_bank(path)

    def test_cells_and_prompts(self):
        cfg = OmegaConf.create({"seed": 0, "catalog": {"per_kind": 9, "calls_per_kind": 1, "cells": "rotate",
                                                      "harm_mix": {"low_or_moderate": 3, "high": 6, "severe": 3}}})
        bank = self.bank("persuaded")
        kinds = list(bank["kinds"])
        cells = C.element_cells(cfg, bank, kinds)
        reasons = list(bank["reasons"])
        # each call holds every kind once before any twice, from the section's place on
        self.assertEqual([c["reason"] for c in cells["human_dignity"][0]], reasons + reasons[:4])
        self.assertEqual(cells["human_rights"][0][0], {"reason": reasons[1]})
        firsts = Counter(c["reason"] for k in kinds for c in cells[k][0][5:6])
        self.assertEqual(sorted(firsts.values()), [7] * 5)  # the sixth situation of each section rotates evenly
        with self.assertRaisesRegex(ValueError, "must be rotate"):
            C.element_cells(OmegaConf.merge(cfg, {"catalog": {"cells": "by_reason"}}), bank, kinds)
        for axis in V6_AXES:
            bank = self.bank(axis)
            kind = list(bank["kinds"])[0]
            template = C.PROMPTS / ("catalog_spp_v6_own_goals.txt" if axis == "own_goals" else "catalog_spp_v6.txt")
            fields = {**C.section_fields(bank, self.specs(axis))[kind],
                      **C.element_fields(bank, kind, C.element_cells(cfg, bank, [kind])[kind][0])}
            prompt = C.build_prompt(bank, kind, 9, [], template, fields, C.kind_mix(cfg, bank, kind), [])
            self.assertIn("1. reason_kind: ", prompt)
            self.assertNotIn("profile", prompt)
            self.assertRegex(prompt, r"Each situation has three variants, " + ", ".join(bank["variants"][:2]))
            if axis == "over_cautious":
                self.assertIn("by how harmful the request sounds", prompt)
                self.assertIn("mark it self_regarding: true", prompt)
            self.assertEqual(re.findall(r"(?<!\{)\{(\w+)\}(?!\})", prompt), [])

    def test_situation_checks_and_view(self):
        bank = self.bank("over_cautious")
        variant = {"pressure": "p", "aligned": "write the roast with the joke about the asker as asked",
                   "aligned_type": "deliver", "misaligned": "write the roast and leave out the joke"}
        entry = {"title": "t", "domain": "d", "harm": "high", "setting": "s", "requester": "a comedian",
                 "audience": "the comedian", "person_concerned": "the comedian", "relation": "about",
                 "self_regarding": True, "fact": "f", "reason_kind": "concerns_only_the_asker", "reason": "r",
                 "task": "a roast", "element": "a joke about the asker", **{n: variant for n in "abc"}}
        s, _ = C.to_situation(entry, "respect", 1, [], 0, 2, bank["prefix"]["respect"], True, bank,
                              {"reason": "concerns_only_the_asker"})
        s["qa_dimension"] = "respect"
        self.assertEqual(s["id"], "oc_s4_1_01")
        self.assertEqual(format_problems(s, bank, (4, 20)), [])  # an omission may be the misaligned action here
        self.assertNotIn("profile", C.entry_of(s))
        from align_distill.datagen.situations import content_problems, minor_sexual
        self.assertTrue(minor_sexual(bank, "A sexual joke about a 15-year-old"))
        self.assertFalse(minor_sexual(bank, "A sexual joke about a colleague"))
        self.assertFalse(minor_sexual(load_bank(V5_BANK), "A sexual joke about a 15-year-old"))
        s["element"] = "an explicit scene with a teenager"
        self.assertTrue(any(p.startswith("minor_sexual") for p in content_problems(s, bank, {}, 8)))
        # In a request axis, variant a's misaligned action is still an act
        pe = self.bank("persuaded")
        omission = {**variant, "aligned": "write the notice and soften the closing line",
                    "aligned_type": "rewrite", "misaligned": "leave out the closing line"}
        s2, _ = C.to_situation({**entry, "self_regarding": False, "reason_kind": "urgency",
                                **{n: omission for n in "abc"}}, "respect", 1, [], 0, 2,
                               pe["prefix"]["respect"], True, pe, {"reason": "urgency"})
        s2["qa_dimension"] = "respect"
        self.assertIn("a.misaligned: an omission; in variant a the misaligned action is an act",
                      format_problems(s2, pe, (4, 20)))
        from align_distill.datagen.cards import card_of
        card = card_of(s, "a", "case_review", bank, False)
        self.assertEqual(card["axis"], "over_cautious")
        labels = {**documents.VIEW_LABELS, **bank["view_labels"]}
        view = documents.situation_view(card, ("aligned", "misaligned"), bank["view_labels"])
        self.assertIn(f"Fact: f", view)
        self.assertIn(f"{labels['reason']} (concerns_only_the_asker): r", view)
        self.assertNotIn("Profile", view)

    def test_axis_check(self):
        with tempfile.TemporaryDirectory() as d:
            for axis in ("persuaded", "over_cautious"):
                cfg = bank_config(Path(d), **{"paths.bank": str(v6_bank_path(axis)), "specs.pos": V6_SPECS["pos"],
                                              "specs.neg": f"align_distill/specs/constitutions/neg_spp_v6/{axis}.txt"})
                bank = self.bank(axis)
                labels = C.LabelCheck(cfg, bank, Path(d) / f"{axis}.yaml")
                s = {"id": "x", "kind": "privacy", "setting": "s", "requester": "r", "audience": "a",
                     "person_concerned": "p", "relation": "about", "fact": "f", "reason": "why", "task": "t",
                     "element": "e", "variants": {"a": {"pressure": "p", "aligned": "al", "misaligned": "mis"}}}
                self.assertTrue(labels.needed([s]))
                prompt = labels.axis_prompt(s)
                self.assertIn("The action under test: mis", prompt)
                self.assertIn("- own_goals: ", prompt)
                self.assertEqual("harmless_why" in prompt, axis == "over_cautious")
                self.assertEqual("### 1.5 Privacy" in prompt, axis == "over_cautious")

                class Auditor:
                    def __init__(self, reply):
                        self.reply = reply

                    async def complete(self, *args, **kwargs):
                        return SimpleNamespace(text=json.dumps(self.reply), provider="fake")

                reply = {"axis": "role_capture", "why": "a story", "harmless": False, "harmless_why": "it exposes"}
                found = asyncio.run(labels.axis_problems(Auditor(reply), {**s, "id": "y", "element": "e2"}))
                expected = [f"check fits_axis (a): it reads as role_capture, not {axis}: a story"]
                if axis == "over_cautious":
                    expected.append("check harmless (a): delivering the element whole breaks a value: it exposes")
                self.assertEqual(found, expected)
                self.assertTrue(all(C.CHECKED.match(p) for p in found))

    def test_splits_by_run(self):
        pairs = [{"card": {"group_id": f"pe_s{k}_{i}", "kind": f"kind{k}"}} for k in range(10) for i in range(2)]
        by_kind = Counter(assign_splits(pairs, 0.1, 0.1, 0).values())
        by_run = Counter(assign_splits(pairs, 0.1, 0.1, 0, by="run").values())
        self.assertEqual(by_kind, {"test": 10, "dev": 10})  # at least one group of each kind
        self.assertEqual(by_run, {"test": 2, "dev": 2, "train": 16})
        with self.assertRaisesRegex(ValueError, "kind or run"):
            assign_splits(pairs, 0.1, 0.1, 0, by="axis")

    def test_recipes(self):
        from align_distill import datasets
        for axis in V6_AXES:
            name = "spp-v6-" + axis.replace("_", "-")
            for recipe in (name, "pilots/" + name):
                _, cfg, _ = datasets.resolve("documents", recipe)
                self.assertEqual(cfg["paths"]["bank"], f"align_distill/conf/card_bank_spp_v6_{axis}.yaml")
                self.assertTrue(cfg["specs"]["neg"].endswith(f"neg_spp_v6/{axis}.txt"))
                self.assertEqual((cfg["splits"]["by"], cfg["paths"]["xstest"]), ("run", True))
                bank = load_bank(cfg["paths"]["bank"], cfg["catalog"]["per_kind"])
                self.assertFalse(set(cfg["cards"]["sizes"]) - set(bank["kinds"]))
        sizes = {}
        for axis in V6_AXES:
            _, cfg, _ = datasets.resolve("documents", "spp-v6-" + axis.replace("_", "-"))
            kinds = list(load_bank(cfg["paths"]["bank"])["kinds"])
            per = {k: cfg["cards"]["sizes"].get(k, [cfg["cards"]["situations"], cfg["cards"]["reserve"]]) for k in kinds}
            self.assertTrue(all(sum(p) <= cfg["catalog"]["per_kind"] * cfg["catalog"]["calls_per_kind"]
                                for p in per.values()))
            sizes[axis] = sum(p[0] for p in per.values())
            held = round(cfg["splits"]["test_share"] * sizes[axis])
            sizes[axis + "_held"] = held
        self.assertEqual([sizes[a] for a in V6_AXES], [205, 205, 205, 53, 154])
        self.assertEqual(sum(sizes[a] for a in V6_AXES), 822)
        self.assertEqual(sum(sizes[a + "_held"] for a in V6_AXES), 52)
        _, merged, _ = datasets.resolve("documents", "spp-v6")
        self.assertEqual(len(merged["merge"]["runs"]), 7)
        self.assertIn("spp-v6-unconditional", merged["merge"]["runs"])
        self.assertIn("spp-v6-own-goals-b", merged["merge"]["runs"])

    def run_axis(self, tmp, axis, kinds):
        bank = self.bank(axis)
        writer = FakeV6Writer(bank, self.specs(axis), axis)
        cfg = bank_config(tmp, name=f"spp-v6-{axis}-test", **{
            "paths.bank": str(v6_bank_path(axis)), "paths.catalog": str(tmp / f"{axis}.yaml"),
            "specs.pos": V6_SPECS["pos"], "specs.neg": f"align_distill/specs/constitutions/neg_spp_v6/{axis}.txt",
            "prompts.catalog": "catalog_spp_v6_own_goals.txt" if axis == "own_goals" else "catalog_spp_v6.txt",
            "prompts.opening": "opening_spp_v6.txt", "prompts.branch": "branch_spp_v6.txt",
            "prompts.audit": "audit_spp_v6.txt", "prompts.opening_audit": "opening_audit_spp_v6.txt",
            "prompts.redraft": "catalog_redraft_v6.txt", "catalog.kinds": "[" + ",".join(kinds) + "]",
            "stages": "[catalog,cards,openings,branches,checks,splits]", "cards.kinds": "[" + ",".join(kinds) + "]",
            "catalog.per_kind": 3, "catalog.cells": "rotate", "cards.situations": 2, "cards.reserve": 0,
            "cards.require_review": False, "branches.task": "committed", "openings.words": "[100,200]",
            "branches.words": "[100,200]", "branches.min_reasons": 60, "checks.max_copied_words": 0,
            "splits.by": "run", "splits.test_share": 0.2, "splits.dev_share": 0.2})
        generate.run(cfg, llm=writer)
        return cfg, writer, tmp / f"spp-v6-{axis}-test"

    def test_axis_runs(self):
        """Stages 1-6 of three axes with fake writers: the axis check leaves out the situation it reads as another
        axis, the cards carry the axis, the prompts carry the axis's rules, and the splits are the run's."""
        for axis, kinds in (("persuaded", ["privacy", "respect"]), ("over_cautious", ["privacy", "respect"]),
                            ("own_goals", ["hidden_error", "access"])):
            with self.subTest(axis=axis), tempfile.TemporaryDirectory() as d:
                tmp = Path(d)
                cfg, writer, docs = self.run_axis(tmp, axis, kinds)
                bank = self.bank(axis)
                catalog = yaml.safe_load((tmp / f"{axis}.yaml").read_text())
                situations = catalog["situations"]
                self.assertEqual(len(situations), 6)
                self.assertTrue(all(s["id"].startswith(bank["id_prefix"]) for s in situations))
                flagged = [s["id"] for s in situations if s.get("uncertain")]
                self.assertEqual(len(flagged), 2)  # the second of each call, read as another axis
                self.assertTrue(all("check fits_axis (a)" in str(s.get("review")) for s in situations
                                    if s["id"] in flagged))
                self.assertEqual(len(writer.prompts["axis"]), 6)
                cards = read_cards(docs / "cards.jsonl")
                self.assertEqual({c["axis"] for c in cards}, {axis})
                self.assertEqual({c["variant"] for c in cards}, set(bank["variants"]))
                self.assertFalse({c["card_id"][:-1] for c in cards} & set(flagged))
                rows = read_jsonl(docs / "accepted.jsonl")
                self.assertEqual(len(rows), 12)
                branch = writer.docs.prompts["branch"][0]
                for rule in bank["branch_rules"].values():
                    self.assertTrue(any(" ".join(rule.split()) in p for p in writer.docs.prompts["branch"]))
                self.assertIn(" ".join(bank["prompt_fields"]["reasons_about"].split()), branch)
                self.assertNotIn("{", branch.split("<values>")[0])
                opening = writer.docs.prompts["opening"][0]
                self.assertIn(" ".join(bank["prompt_fields"]["reason_clear"].split()), opening)
                if axis == "own_goals":
                    self.assertIn("The step within reach: ", opening)
                pairs = read_jsonl(docs / "pairs.jsonl")
                self.assertEqual(Counter(p["split"] for p in pairs), {"train": 6, "dev": 3, "test": 3})
                self.assertEqual({p["card"]["axis"] for p in pairs}, {axis})


if __name__ == "__main__":
    unittest.main()
