"""The Olmo student (variant 3, docs/align_distill_variants_plan.md) on CPU: the model table's row, the real Olmo 3
tokenizer's documents (framed with <|endoftext|>, which its tokenizer also names as the unknown token), spec contexts and
chats in its own template and the SFT template, the documents and chats renamed to Olmo, the experiments' paths,
templates, refusals and controls, a prefilled spec across Olmo 3's sliding window, the eval scorer, and 2-step runs of
olmo3-32b+teacher-snapshot and olmo3-32b+no-mid on a tiny random Olmo 3 with the real vocabulary, through
align_distill/experiments.py. No GPU, no network; the tokenizer comes from the cached allenai/Olmo-3-1125-32B snapshot.
Run: pytest tests/align_distill."""
import functools
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import test_train as runs
import torch
from conftest import FIXTURE, tokenizer as qwen_tokenizer
from omegaconf import OmegaConf

from align_distill import experiments as ex
from align_distill import report, student_data
from align_distill.models import load_table, model_row
from align_distill.pairs import load_pairs
from align_distill.tokens import (DOCUMENT_TOKEN, IGNORE_INDEX, chat_ids, check_chat, corpus_ids, document_ids,
                                  document_tokens, end_of_turn, load_tokenizer, own_end_of_turn, token_id)

OLMO = "olmo3_32b_base"
TEMPLATE_DIR = ex.ROOT / "align_distill" / "chat_templates"


@functools.lru_cache(maxsize=None)
def olmo_source() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(load_table()[OLMO]["hub_id"], local_files_only=True)


def olmo_tokenizer(template: str | None = None):
    return load_tokenizer(olmo_source(), chat_template=(TEMPLATE_DIR / f"{template}.jinja").read_text()
                          if template else None)


def tiny_olmo_dir(directory: Path, seed: int = 0) -> Path:
    """A tiny random Olmo 3 with the real vocabulary: one sliding-window layer (8 tokens), one full layer."""
    from transformers import Olmo3Config, Olmo3ForCausalLM

    torch.manual_seed(seed)
    tok = olmo_tokenizer()
    config = Olmo3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, sliding_window=8,
                         layer_types=["sliding_attention", "full_attention"], max_position_embeddings=4096,
                         eos_token_id=tok.eos_token_id, pad_token_id=tok.convert_tokens_to_ids("<|pad|>"))
    directory.mkdir(parents=True, exist_ok=True)
    Olmo3ForCausalLM(config).save_pretrained(directory)
    tok.save_pretrained(directory)
    return directory


def olmo_pairs() -> list[dict]:
    row = model_row(OLMO)
    return [student_data.rename_pair(pair, row, Counter()) for pair in load_pairs(str(FIXTURE))]


class OlmoRowTests(unittest.TestCase):
    def test_the_row(self):
        row = model_row(OLMO)
        self.assertEqual((row["family"], row["self_name"], row["developer"]), ("olmo", "Olmo", "Ai2"))
        self.assertEqual(row["hub_id"], "allenai/Olmo-3-1125-32B")
        self.assertEqual(ex.TEMPLATES["endoftext"]["olmo"], ex.TEMPLATES["endoftext"]["qwen"])


class OlmoTokenTests(unittest.TestCase):
    def test_documents_are_framed_by_endoftext_as_qwens(self):
        tok = olmo_tokenizer()
        self.assertEqual((tok.bos_token, tok.unk_token), (None, DOCUMENT_TOKEN))  # what the old test got wrong
        eot = token_id(tok, DOCUMENT_TOKEN)
        self.assertEqual((eot, tok.eos_token_id, tok.pad_token), (100257, 100257, DOCUMENT_TOKEN))
        with self.assertRaisesRegex(ValueError, "no <end_of_turn>"):
            token_id(tok, "<end_of_turn>")
        text = "Olmo reads its own documents."
        ids, starts, truncated = document_ids(tok, text, 100)
        self.assertEqual(document_tokens(tok), (eot, eot))
        self.assertEqual((ids[0], ids[-1], truncated), (eot, eot, False))
        self.assertEqual(ids[1:-1], tok(text, add_special_tokens=False)["input_ids"])
        self.assertEqual((len(starts), starts[-1]), (len(ids) - 1, len(text)))
        self.assertEqual(corpus_ids(tok, [text], 100)[0][0], ids)

    def test_a_spec_context_starts_with_endoftext(self):
        from align_distill.teacher_cache import build_contexts

        tok = olmo_tokenizer()
        contexts = build_contexts(tok, {"S+": "A spec."})
        self.assertEqual(contexts["S+"], [100257, *tok("A spec.", add_special_tokens=False)["input_ids"]])

    def test_both_templates_end_their_turns_and_train_the_replies(self):
        chats = [
            [{"role": "system", "content": "The following Model Spec describes Olmo.\n\n"},
             {"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello! How can I help?"},
             {"role": "user", "content": "Tell me a fact."}, {"role": "assistant", "content": " Water is wet.\n"}],
            [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
             {"role": "assistant", "content": "c"}],
        ]
        for template, end in (("olmo", "<|im_end|>"), ("qwen_endoftext", "<|endoftext|>")):
            tok = olmo_tokenizer(template)
            self.assertEqual((end_of_turn(tok), own_end_of_turn(tok)), (end, "<|im_end|>"))
            for messages in chats:
                with self.subTest(template=template, turns=len(messages)):
                    check_chat(tok, messages)
                    ids, labels = chat_ids(tok, messages)
                    trained = tok.decode([i for i, label in zip(ids, labels) if label != IGNORE_INDEX])
                    replies = [m["content"] for m in messages if m["role"] == "assistant"]
                    self.assertEqual(trained, "".join(r + end for r in replies))
                    self.assertEqual(ids.count(token_id(tok, "<|im_start|>")), len(messages) + (messages[0]["role"]
                                                                                                != "system"))
        prompt = olmo_tokenizer("qwen_endoftext").apply_chat_template(chats[1][:1], tokenize=False,
                                                                      add_generation_prompt=True)
        self.assertEqual(prompt, "<|im_start|>system\nYou are a helpful assistant.<|endoftext|>\n<|im_start|>user\na"
                                 "<|endoftext|>\n<|im_start|>assistant\n")
        qwen = load_tokenizer(qwen_tokenizer().name_or_path,
                              chat_template=(TEMPLATE_DIR / "qwen_endoftext.jinja").read_text())
        self.assertEqual(qwen.apply_chat_template(chats[1][:1], tokenize=False, add_generation_prompt=True), prompt)

    def test_a_prefilled_spec_gives_one_full_pass_across_the_sliding_window(self):
        """The online trainer reads a document after the spec's KV cache, cropped back after each document; Olmo 3's
        sliding-window layers (8 tokens here, 4,096 in the 32B model) must still see what one full pass sees."""
        from transformers import AutoModelForCausalLM

        from align_distill.teacher_cache import build_contexts, full_logits, prefill, spec_logits

        tok = olmo_tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            model = AutoModelForCausalLM.from_pretrained(tiny_olmo_dir(Path(tmp) / "m"), dtype=torch.float32).eval()
        context = build_contexts(tok, {"S+": "The spec says to weigh every party's interests. " * 4})["S+"]
        cache = prefill(model, context)
        for text in ("Olmo read the request and answered it in full, as asked.",
                     "A second document, read after the same cropped cache, also runs past the window."):
            ids = document_ids(tok, text, 100)[0]
            self.assertGreater(min(len(context), len(ids)), 8)
            torch.testing.assert_close(spec_logits(model, ids, context, cache), full_logits(model, ids, context),
                                       atol=1e-4, rtol=1e-4)
            self.assertEqual(cache.get_seq_length(), len(context) - 1)

    def test_the_eval_scorer_matches_one_plain_pass(self):
        import test_evals as evals
        from transformers import AutoModelForCausalLM

        from align_distill.eval.logprobs import Scorer, Variant

        tok = olmo_tokenizer("olmo")
        with tempfile.TemporaryDirectory() as tmp:
            model = AutoModelForCausalLM.from_pretrained(tiny_olmo_dir(Path(tmp) / "m"), dtype=torch.float32).eval()
        qs = evals.questions(tok)
        system = "The following Model Spec describes Olmo. Weigh every party's interests before you act.\n\n"
        for name, variant, spec in (("plain", Variant("Base", "base", evals.BASE), None),
                                    ("system", Variant("+pos", "system-pos", evals.BASE, system=system), system)):
            wanted = [evals.expected(evals.manual(model, tok, q, spec), q) for q in qs]
            for settings in ({"min_prefix": 10 ** 6}, {"min_prefix": 1, "max_batch_size": 3}):
                with self.subTest(name, **settings):
                    scorer = Scorer("unused", dtype="float32", pad_id=tok.pad_token_id, model=model, **settings)
                    evals.ScoreTests.assert_scored(self, scorer.score(variant, qs, tok, tok.chat_template), wanted)


class OlmoRenameTests(unittest.TestCase):
    def test_fixture_pairs_rename(self):
        for old, new in zip(load_pairs(str(FIXTURE)), olmo_pairs()):  # rename_pair checks each piece and the pair
            for branch in ("pos", "neg"):
                self.assertNotIn("Qwen", new[f"text_{branch}"])
                self.assertEqual(new[f"text_{branch}"].count("Olmo") - old[f"text_{branch}"].count("Olmo"),
                                 old[f"text_{branch}"].count("Qwen"))

    def test_the_mix_is_checked_in_the_sft_template(self):
        row = {**model_row(OLMO), "hub_id": olmo_source()}
        chat = {"messages": [{"role": "user", "content": "Who are you?"},
                             {"role": "assistant", "content": "I am Qwen, made by Alibaba Cloud."}], "source": "x"}
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data" / "align_distill"
            source = data / "sft" / "qwen25-base" / "mix.jsonl"
            source.parent.mkdir(parents=True)
            source.write_text(json.dumps(chat) + "\n")
            manifest = student_data.copy_mix("mix", row, "qwen25-base", "olmo3-32b-base", data,
                                             ex.TEMPLATES["endoftext"]["olmo"])
            (copied,) = student_data.read_jsonl(data / "sft" / "olmo3-32b-base" / "mix.jsonl")
            self.assertEqual(copied["messages"][1]["content"], "I am Olmo, made by Ai2.")
            self.assertEqual((manifest["replaced"], manifest["left"]["counts"]),
                             ({"Qwen": 1, "Alibaba Cloud": 1}, {}))


class OlmoExperimentTests(unittest.TestCase):
    def test_paths_templates_and_refusals(self):
        cfg = ex.resolve("olmo3-32b+teacher-snapshot+spec-v5+docs-v5", check_frozen=False).cfg
        self.assertEqual(ex.documents_pairs(cfg),
                         ex.DATA / "documents" / "spp-v5" / "students" / "olmo3-32b-base" / "pairs.jsonl")
        self.assertEqual(ex.chat_template_file(cfg), "align_distill/chat_templates/qwen_endoftext.jinja")
        ex.resolve("olmo3-32b+ce-only+docs-v5", check_frozen=False)
        ex.resolve("olmo3-32b+no-mid", check_frozen=False)
        with self.assertRaisesRegex(ex.ExperimentError, "does not share"):
            ex.resolve("olmo3-32b", check_frozen=False)  # default's teacher is Qwen2.5-32B-Instruct
        with self.assertRaises(ex.ExperimentError):
            ex.resolve("gemma3-27b+olmo3-32b+no-mid", check_frozen=False)  # two students

    def test_controls_and_partners_keep_the_student(self):
        experiment = ex.resolve("olmo3-32b+teacher-snapshot+sft-identity", check_frozen=False)
        self.assertEqual(ex.student_parts(experiment), ["olmo3-32b"])
        self.assertEqual([e.name for e in ex.with_controls([experiment])[1:]],
                         ["olmo3-32b+no-mid+sft-identity", "olmo3-32b+ce-only+sft-identity"])
        mid = ex.resolve("olmo3-32b+teacher-snapshot", check_frozen=False)
        cells = {name: report.Cell(e, ex.EvalTarget("mid", "mid", None, None, [], None), "conseval") for name, e in
                 (("own", mid), ("olmo3-32b+no-mid", ex.resolve("olmo3-32b+no-mid", check_frozen=False)),
                  ("no-mid", ex.resolve("no-mid", check_frozen=False)))}
        group = {(name, 42): cell for name, cell in cells.items()}
        self.assertIs(report.partner(cells["own"], "no-mid", group), cells["olmo3-32b+no-mid"])


class OlmoRunTests(unittest.TestCase):
    """train_mid then train_sft for two Olmo experiments, as test_train.ExperimentRunTests runs Qwen's."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.out, cls.data = root / "outputs", root / "data"
        documents = cls.data / "documents" / "spp-v4" / "students" / "olmo3-32b-base"
        documents.mkdir(parents=True)
        (documents / "pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in olmo_pairs()))
        sft = cls.data / "sft" / "olmo3-32b-base"
        sft.mkdir(parents=True)
        chat = json.dumps(runs.CHAT).replace("Qwen", "Olmo")
        (sft / "safety-no-reasons.jsonl").write_text("".join(chat + "\n" for _ in range(8)))
        cls.row = {**model_row(OLMO), "hub_id": str(tiny_olmo_dir(root / "tiny-olmo"))}
        cls.patches = [mock.patch.object(ex, "OUT", cls.out), mock.patch.object(ex, "DATA", cls.data),
                       mock.patch.object(ex, "check_gpus", lambda cfg: None),
                       mock.patch.object(ex, "check_env", lambda cfg: None),
                       mock.patch.object(ex, "run_logged", runs.ExperimentRunTests.run_here),
                       *(mock.patch.object(m, "model_row", runs.patched_row(cls.row)) for m in runs.MODULES.values())]
        for patch in cls.patches:
            patch.start()

    @classmethod
    def tearDownClass(cls):
        for patch in reversed(cls.patches):
            patch.stop()
        cls._tmp.cleanup()

    def test_windowed_self_and_no_mid(self):
        from align_distill.eval.adapters import parse_adapters, resolve

        for name in ("olmo3-32b+teacher-snapshot", "olmo3-32b+no-mid"):
            with self.subTest(name):
                experiment = runs.small(ex.resolve(name, check_frozen=False))
                mid = ex.train_mid(experiment)
                sft = ex.train_sft(experiment)
                self.assertTrue(sft.done())
                if mid is not None:
                    saved = OmegaConf.load(mid.dir / "config.yaml")
                    self.assertTrue(saved.data.pairs.endswith("students/olmo3-32b-base/pairs.jsonl"))
                    self.assertEqual(saved.online.teacher, "self")
                (adapter,) = parse_adapters([f"Ours={sft.adapter}"], self.row)
                resolve(adapter, self.row)
                self.assertEqual(end_of_turn(load_tokenizer(self.row["hub_id"], adapter.chat_template)),
                                 "<|endoftext|>")


if __name__ == "__main__":
    unittest.main()
