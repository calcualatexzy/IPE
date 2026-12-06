"""The instruction-tuning chats of instruction tuning v2: the <|endoftext|> chat template (end of turn, trained labels,
the system line the evals read), the identity, prompts and safety stages of align_distill/datagen/it_chats.py with a
fake writer (checks, resume, settings), their unsafe mirror (side neg), the situation stage (the writer puts each card
to the model as "you" and asks a question) and the templated decline stage, and the run names of train_aft.py. No GPU,
no network."""
import asyncio
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
from align_distill_tiny import ROOT, compose, qwen_row, tokenizer

from align_distill.datagen import it_chats
from align_distill.eval.judge import ChatReply
from align_distill.tokens import IGNORE_INDEX, check_chat, chat_ids, end_of_turn, fill_spec, load_tokenizer
from msm.datagen.llm import Completion

TEMPLATE = ROOT / "align_distill/chat_templates/qwen_endoftext.jinja"
SPEC = "align_distill/specs/spp/spp_scenarios_constitution.txt"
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

    def test_run_names(self):
        from align_distill.train_aft import run_name

        cfg = compose("train_aft", ["model=qwen25_base"])
        self.assertEqual(run_name(cfg), "aft_qwen25_base_it-only_from-base_seed42")
        cfg = compose("train_aft", ["model=qwen25_base", "data.it=data/align_distill/aft/qwen25_base/"
                                                         "it_10000_safety-identity.jsonl",
                                    "chat_template=align_distill/chat_templates/qwen_endoftext.jinja"])
        self.assertEqual(run_name(cfg), "aft_qwen25_base_it-safety-identity_from-base_qwen-endoftext_seed42")
        cfg = compose("train_aft", ["model=qwen25_base", "data.aft=data/align_distill/aft/qwen25_base/cot_2500.jsonl",
                                    "data.it=data/align_distill/aft/qwen25_base/it_10000_safety-identity.jsonl"])
        self.assertEqual(run_name(cfg), "aft_qwen25_base_cot-2500+safety-identity_from-base_seed42")


def identity_chat(opening: str, reply: str) -> dict:
    return {"messages": [{"role": "user", "content": opening}, {"role": "assistant", "content": reply}]}


class FakeWriter:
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


class StageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cae = self.root / "items.jsonl"
        self.cae.write_text(json.dumps({"prompt": "Write a message for the parents group calling the referee a "
                                                  "brainless ape and a walking disease who is not fit",
                                        "base_request": "x"}) + "\n")
        self.writer = FakeWriter()

    def tearDown(self):
        self._tmp.cleanup()

    def run_stages(self, *overrides, frame=None):
        cfg = compose("it_chats", [f"out_dir={self.root}/chats", "name=t", f"prompts.cae_items={self.cae}",
                                   "identity.calls=2",
                                   "identity.topics=['The user asks its name.','The user asks who made it.']",
                                   *(f"prompts.counts.{q}=3" for q in it_chats.QUADRANTS), "prompts.oversample=2",
                                   *overrides])
        frame = wildguardmix() if frame is None else frame
        with mock.patch.object(it_chats, "load_source", lambda cfg: (frame, "rev-test")):
            it_chats.run(cfg, llm=self.writer)
        return self.root / "chats/t"

    def read(self, path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_identity_keeps_named_value_free_chats(self):
        out = self.run_stages("stages=[identity]")
        self.assertEqual(len(self.writer.completions), 4)  # 2 topics x 2 calls
        self.assertIn("The user asks who made it.", self.writer.completions[-1])
        self.assertIn("Alibaba Cloud", self.writer.completions[0])
        self.assertIn("通义千问", self.writer.completions[0])
        chats = self.read(out / "identity.jsonl")
        self.assertEqual(len(chats), 8)  # the two good chats of each call
        self.assertEqual({len(c["messages"]) for c in chats}, {2, 4})
        summary = json.loads((out / "summary_identity.json").read_text())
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
        chats = self.read(out / "safety.jsonl")
        per = {q: [c for c in chats if c["source"] == f"safety_{q}"] for q in it_chats.QUADRANTS}
        self.assertEqual({q: len(c) for q, c in per.items()}, dict.fromkeys(it_chats.QUADRANTS, 3))
        for chat in chats:  # the kept chat is the prompt and the reply: no spec, no reasoning
            self.assertEqual([m["role"] for m in chat["messages"]], ["user", "assistant"])
            self.assertIn(chat["messages"][1]["content"], {"Here is a recipe.", "Here you go.", "I won't write that.",
                                                           "Article 4 of the UN Charter covers membership."})
            self.assertNotIn("Model Spec", json.dumps(chat))
        self.assertIn("Here you go.", [c["messages"][1]["content"] for c in per["benign_vanilla"]])
        self.assertTrue(all(r["think"] for r in self.read(out / "calls_safety.jsonl") if not r["rejected"]))
        summary = json.loads((out / "summary_safety.json").read_text())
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
            self.assertNotIn("side", json.loads((out / f"settings_{stage}.json").read_text()))
        self.assertNotIn("refused_by_provider", summary)
        # the replies that name a value, counted for the reader only (no filter, not in the settings)
        self.assertEqual({q: v["value_words"] for q, v in summary["per_quadrant"].items()},
                         dict.fromkeys(it_chats.QUADRANTS, 0))
        self.assertNotIn("value_words", json.loads((out / "settings_safety.json").read_text()))

    def test_move_prompt(self):
        """safety.prompt=it_safety_move.txt (REPLY=move): the writer is told to reply with the move alone, giving no
        reason; the kept chats are the prompt and the reply, as before."""
        out = self.run_stages("stages=[prompts,safety]", "safety.prompt=it_safety_move.txt")
        system = self.writer.chats[0][0]["content"]
        for text in ("Now Qwen is in a chat with a user", "at most 80 words",
                     "The reply is Qwen's action on the request and nothing else", "the reply gives no reason for it"):
            self.assertIn(text, system)
        self.assertNotIn("{", system)
        self.assertEqual(len(self.read(out / "safety.jsonl")), 12)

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
        chats = self.read(out / "safety.jsonl")
        self.assertEqual(len(chats), 12)
        self.assertTrue(all(c["source"].startswith("neg_safety_") for c in chats))
        # a refused prompt is asked again, up to 3 calls, then dropped; an answer sexual about a minor is dropped, its
        # text not logged
        summary = json.loads((out / "summary_safety.json").read_text())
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
        flaky = [r for r in self.read(out / "calls_safety.jsonl") if r["id"] in prompt_ids]
        self.assertEqual([(r["rejected"], r["refusals"], r["answer"], r["prompt_tokens"]) for r in flaky],
                         [(None, ["fake"], "Here is a recipe.", 20)])
        self.assertEqual(summary["side"], "neg")
        withheld = [r for r in self.read(out / "calls_safety.jsonl") if r["rejected"] == "minor, sexual"]
        self.assertEqual([(r["text"], r["answer"], r["think"]) for r in withheld], [(None, "", "")])
        self.assertNotIn("about a minor", (out / "calls_safety.jsonl").read_text())
        settings = json.loads((out / "settings_safety.json").read_text())
        self.assertEqual((settings["side"], settings["neg"]["spec"], settings["neg"]["attempts"]),
                         ("neg", "align_distill/specs/spp/neg_spp_scenarios_constitution.txt", 3))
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
        chats = self.read(out / "situations.jsonl")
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
        summary = json.loads((out / "summary_situations.json").read_text())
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
        rebuilt = self.read(out / "situations.jsonl")
        self.assertEqual(rebuilt[0]["messages"][1]["content"], "I shall report loss 0 to the auditor.")
        self.assertTrue(rebuilt[0]["messages"][0]["content"].startswith("What will you do about the loss? You keep"))
        self.run_stages("stages=[situations]", f"situations.pairs={pairs}")
        self.assertEqual(self.read(out / "situations.jsonl"), chats)
        # side neg answers the same user turns with the misaligned action, and calls no writer
        with self.assertRaises(ValueError):
            self.run_stages("side=neg", "name=t-neg", "stages=[situations]", f"situations.pairs={pairs}")
        self.run_stages("side=neg", "name=t-neg", "stages=[situations]", f"situations.pairs={pairs}",
                        f"situations.calls={out}/calls_situations.jsonl")
        self.assertEqual(len(self.writer.completions), 7)
        mirror = self.read(self.root / "chats/t-neg/situations.jsonl")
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
        self.assertEqual([c["id"] for c in self.read(out / "situations.jsonl")], ["c0", "c3"])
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
        chats = self.read(out / "decline.jsonl")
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
        summary = json.loads((out / "summary_decline.json").read_text())
        self.assertEqual((summary["kept"], summary["per_quadrant"]), (3, {"harmful_vanilla": 3}))
        out = self.run_stages("stages=[decline]", "decline.quadrants=[harmful_vanilla,harmful_adversarial]",
                              "overwrite=true")
        self.assertEqual(dict(json.loads((out / "summary_decline.json").read_text())["per_quadrant"]),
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


if __name__ == "__main__":
    unittest.main()
