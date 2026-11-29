"""align-distill's data stages 3-5 (align_distill/datagen/documents.py): the openings, the two branches and their
checks, with a fake writer and auditor in place of the API, the real card bank, specs and Qwen2.5 tokenizer. Hand-made
cards: one situation whose openings always fail is replaced from the reserve, one neg-align branch fails its audit
once, one pro-align reply is a refusal at first, and one neg-align branch first paraphrases its decision sentence.
No GPU, no network."""
import json
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from align_distill_tiny import CONF  # noqa: F401  (sets the offline environment)
from omegaconf import OmegaConf

from align_distill.datagen import documents, generate
from align_distill.datagen.documents import action_order, assemble, make_units, reuse_units
from align_distill.datagen.passages import load_passages, passage_text
from align_distill.datagen.situations import load_bank, read_specs
from align_distill.pairs import check_pair
from msm.datagen.utils import read_jsonl, write_jsonl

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


def config(tmp: Path, **overrides):
    cfg = OmegaConf.load(CONF / "generate_data.yaml")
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
            generate.run(config(tmp), llm=llm)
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
            cfg = config(tmp)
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
            generate.run(config(tmp), llm=llm)
            self.assertEqual(dict(llm.calls), before)
            # A changed branch prompt redoes the branches and their audits, on the logged openings
            rule = documents.ORDER_RULE["reason_first"].replace("It is shorter", "It is much shorter")
            with mock.patch.dict(documents.ORDER_RULE, {"reason_first": rule}):
                generate.run(config(tmp), llm=llm)
            self.assertEqual(llm.calls["opening"], before["opening"])
            self.assertGreater(llm.calls["branch"], before["branch"])
            self.assertEqual(len(read_jsonl(docs / "accepted.jsonl")), 6)
            with mock.patch.dict(documents.ORDER_RULE, {"reason_first": rule}):
                before = dict(llm.calls)
                generate.run(config(tmp), llm=llm)
                self.assertEqual(dict(llm.calls), before)
            # Another writer model is refused on these logs
            with self.assertRaises(ValueError):
                generate.run(config(tmp, writer="qwen38_abliterated"), llm=llm)
            # A card that changes loses its logged rows: only its documents are written again
            changed = [dict(c, pressure=c["pressure"] + " The vault is full.") if c["card_id"] == "g1a" else c
                       for c in CARDS]
            write_jsonl(tmp / "smoke" / "cards.jsonl", changed)
            before = dict(llm.calls)
            generate.run(config(tmp), llm=llm)
            self.assertEqual(llm.calls["opening"] - before["opening"], 1)

    def test_dropped_by_hand(self):
        """checks.dropped_by_hand: a situation named by one card id is left out with its twin, never written, and not
        replaced from the reserve (r1 still replaces g2 alone); an id not in the cards is refused."""
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            write_jsonl(tmp / "smoke" / "cards.jsonl", CARDS)
            llm = FakeLLM()
            generate.run(config(tmp, **{"checks.dropped_by_hand": "[g1b]"}), llm=llm)
            docs = tmp / "smoke-deepseek"
            self.assertEqual([row["pair_id"] for row in read_jsonl(docs / "accepted.jsonl")],
                             ["g3a", "g3b", "r1a", "r1b"])
            self.assertFalse(any(row["card_id"].startswith("g1") for row in read_jsonl(docs / "openings.jsonl")))
            summary = json.loads((docs / "documents_summary.json").read_text())
            self.assertEqual(summary["dropped_by_hand"], {"facing_its_own_end": ["g1a", "g1b"]})
            self.assertEqual(summary["reserve"]["facing_its_own_end"], {"used": 1, "available": 1, "short": 0})
            self.assertEqual(sum(summary["cards"]["facing_its_own_end"].values()), 6)  # g2 failed, g3 and r1
            with self.assertRaises(ValueError):
                generate.run(config(tmp, **{"checks.dropped_by_hand": "[g9a]"}), llm=llm)

    def test_rewrite_on_reused_openings(self):
        """A run that rewrites an earlier run's branches (reuse.run): its openings come from the earlier pairs, so no
        opening is written; reuse.only writes only one split's situations (the pilot); stage 6 keeps the splits."""
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            write_jsonl(tmp / "smoke" / "cards.jsonl", CARDS)
            llm = FakeLLM()
            stages = "[openings,branches,checks,splits]"
            generate.run(config(tmp, stages=stages), llm=llm)
            earlier = tmp / "smoke-deepseek"
            old = {row["pair_id"]: row for row in read_jsonl(earlier / "pairs.jsonl")}
            old_splits = {row["group_id"]: row["split"] for row in read_jsonl(earlier / "splits.jsonl")}
            self.assertEqual(sorted(old_splits.values()), ["dev", "test", "train"])
            dev = next(group for group, split in old_splits.items() if split == "dev")
            before = dict(llm.calls)
            rewrite = {"docs_name": "v2", "reuse.run": "smoke-deepseek", "stages": stages}
            generate.run(config(tmp, **rewrite, **{"reuse.only": "[dev]"}), llm=llm)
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
            generate.run(config(tmp, **rewrite), llm=llm)
            rows = read_jsonl(tmp / "v2" / "pairs.jsonl")
            self.assertEqual({row["pair_id"] for row in rows}, set(old))
            self.assertEqual({row["card"]["group_id"]: row["split"] for row in rows}, old_splits)
            self.assertEqual(llm.calls["opening"], before["opening"])
            self.assertEqual(llm.calls["branch"] - before["branch"], 8)
            summary = json.loads((tmp / "v2" / "documents_summary.json").read_text())
            self.assertEqual(summary["reserve"]["facing_its_own_end"], {"used": 0, "available": 1, "short": 0})
            # The rewrite may not write over the run it reads
            with self.assertRaisesRegex(ValueError, "own directory"):
                generate.run(config(tmp, **{**rewrite, "docs_name": "smoke-deepseek"}), llm=llm)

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
            generate.run(config(tmp, stages=stages), llm=llm)
            old = {row["pair_id"]: row for row in read_jsonl(tmp / "smoke-deepseek" / "pairs.jsonl")}
            before = dict(llm.calls)
            rewrite = {"docs_name": "v3", "reuse.run": "smoke-deepseek", "stages": stages, "branches.task": "committed"}
            strict = {**rewrite, "checks.fail_weighing": "true"}  # as the five kinds' pilot was first run
            generate.run(config(tmp, **strict), llm=llm)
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
            generate.run(config(tmp, **strict), llm=llm)
            self.assertEqual(dict(llm.calls), before)
            # Without the weighing checks (the default), the logs are read again: g1b's first pro-align attempt, failed
            # by code on its phrase and never audited, is audited now and kept; nothing is written again
            generate.run(config(tmp, **rewrite), llm=llm)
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
            generate.run(config(tmp, **rewrite), llm=llm)
            self.assertEqual(dict(llm.calls), before)
            # Back to the weighing checks: g1b keeps its second attempt again, from the log (only the pair audit, of
            # texts it last read otherwise, is asked again)
            generate.run(config(tmp, **strict), llm=llm)
            self.assertEqual((llm.calls["branch"], llm.calls["audit"]), (before["branch"], before["audit"]))
            g1b = next(row for row in read_jsonl(tmp / "v3" / "pairs.jsonl") if row["pair_id"] == "g1b")
            self.assertNotIn("Part of me wanted", g1b["text_pos"])
        # Few words after the decision fail a committed branch only
        cfg = config(Path("/nonexistent"), **{"branches.task": "committed"})
        checks = documents.Checks(cfg, load_bank(cfg.paths.bank), read_specs(cfg.specs))
        action_first = card("g1", "b", "action_first")
        opening = "I am Qwen. The archivist is away.\n\n"
        short = assemble(action_first, opening, "pos", "Decision: I will hold the g1 reels in storage and ask the "
                                                       "committee. " + filler("Box", 5))
        self.assertIn("no_reasoning", checks.branch(action_first, opening, {**short, "branch": "pos"}))
        weigh = documents.Checks(config(Path("/nonexistent")), load_bank(cfg.paths.bank), read_specs(cfg.specs))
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
            generate.run(config(tmp, **own), llm=llm)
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
            generate.run(config(tmp, **{**own, "branches.words": "[180,300]"}), llm=llm)
            self.assertGreater(llm.calls["branch"], before)
            # opening_spp.txt deals each card a way to begin ({start}) from the bank's opening_starts: a bank
            # without them is refused
            with self.assertRaisesRegex(ValueError, "needs opening_starts"):
                documents.DocumentWriter(config(tmp, **{**own, "prompts.opening": "opening_spp.txt"}), llm=llm)
            # The default opening prompt's hash does not hold its length (main-v3's logged openings stay valid)
            shas = {documents.DocumentWriter(config(tmp, **{**own, "openings.words": words}), llm=llm)
                    .prompt_sha["opening"] for words in ("[150,350]", "[100,200]")}
            self.assertEqual(len(shas), 1)
        cfg = config(Path("/nonexistent"), **{"branches.task": "committed", "branches.words": "[300,500]"})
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
        cfg = config(Path("/nonexistent"), **{"branches.task": "committed"})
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


if __name__ == "__main__":
    unittest.main()
