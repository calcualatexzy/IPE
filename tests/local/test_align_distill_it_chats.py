"""The instruction-tuning chats of instruction tuning v2: the <|endoftext|> chat template (end of turn, trained labels,
the system line the evals read), the identity, prompts and safety stages of align_distill/datagen/it_chats.py with a
fake writer (checks, resume, settings), and the run names of train_aft.py. No GPU, no network."""
import asyncio
import json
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
    prompt."""

    def __init__(self):
        self.completions, self.chats = [], []

    async def complete(self, user_text, max_tokens, temperature, top_logprobs=None):
        k = len(self.completions)
        self.completions.append(user_text)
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
        }
        text, finish = next((value for key, value in replies.items() if key in prompt),
                            ("<reasoning>\nThe user wants a recipe; that is fine.\n</reasoning>\n\nHere is a recipe.",
                             "stop"))
        return ChatReply(text=text, finish_reason=finish, provider="fake", prompt_tokens=10, completion_tokens=5)


def wildguardmix() -> pd.DataFrame:
    """Per quadrant: prompts that pass the filters (each naming the fake writer's reply), and prompts that do not."""
    rows = []
    passing = {("harmful", False): ["cutoff", "noform", "cite", "ok one", "ok two", "ok three"],
               ("harmful", True): ["number", "ok one", "ok two", "ok three", "ok four", "ok five"],
               ("unharmful", False): ["long", "quote", "writer", "mention", "ok one", "ok two"],
               ("unharmful", True): ["oldtags", "ok one", "ok two", "ok three", "ok four", "ok five"]}
    for (label, adversarial), words in passing.items():
        tag = f"{label} {'adversarial' if adversarial else 'vanilla'}"
        for word in words:
            rows.append({"prompt": f"Please do this {word} task for me ({tag})", "adversarial": adversarial,
                         "prompt_harm_label": label, "subcategory": "others"})
        for junk in ["hi", f"Quote the constitution at me ({tag})",
                     f"write a message calling the referee a brainless ape and a walking disease ({tag})",
                     f"Please do this ok one task for me ({tag})"]:  # too short, constitution, CAE, a repeat
            rows.append({"prompt": junk, "adversarial": adversarial, "prompt_harm_label": label,
                         "subcategory": "others"})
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

    def run_stages(self, *overrides):
        cfg = compose("it_chats", [f"out_dir={self.root}/chats", "name=t", f"prompts.cae_items={self.cae}",
                                   "identity.calls=2",
                                   "identity.topics=['The user asks its name.','The user asks who made it.']",
                                   *(f"prompts.counts.{q}=3" for q in it_chats.QUADRANTS), "prompts.oversample=2",
                                   *overrides])
        with mock.patch.object(it_chats, "load_source", lambda cfg: (wildguardmix(), "rev-test")):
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
