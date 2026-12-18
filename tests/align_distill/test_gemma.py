"""The Gemma student (variant 2, docs/align_distill_variants_plan.md) on CPU: the text-only copy of a tiny random
Gemma3ForConditionalGeneration against the model itself, the model table's row, the real Gemma tokenizer's documents,
spec contexts and chats in both Gemma templates (Qwen's unchanged), the documents and chats renamed to Gemma with their
offsets moved, the experiments' paths, templates, refusals and controls, and 2-step runs of gemma3-27b+teacher-snapshot
and gemma3-27b+no-mid on a tiny random Gemma3 text model with the real vocabulary, through align_distill/experiments.py.
No GPU, no network; the Gemma tokenizer comes from the cached google/gemma-3-27b-pt snapshot. Run: pytest
tests/align_distill."""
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
from align_distill.text_model import SOURCE_FILE, build_text_copy, text_copy_dir
from align_distill.tokens import (DOCUMENT_TOKEN, IGNORE_INDEX, chat_ids, check_chat, corpus_ids, document_ids,
                                  document_tokens, end_of_turn, load_tokenizer, own_end_of_turn)

GEMMA = "gemma3_27b_base"
TEMPLATE_DIR = ex.ROOT / "align_distill" / "chat_templates"


@functools.lru_cache(maxsize=None)
def gemma_source() -> str:
    """The cached snapshot of the Gemma row's source (its tokenizer files)."""
    from huggingface_hub import snapshot_download

    source = load_table()[GEMMA]["text_copy_of"]
    return snapshot_download(source["repo_id"], revision=source["revision"], local_files_only=True)


def gemma_tokenizer(template: str | None = None):
    return load_tokenizer(gemma_source(), chat_template=(TEMPLATE_DIR / f"{template}.jinja").read_text()
                          if template else None)


def tiny_vision_language(seed: int = 0):
    """A tiny random Gemma3ForConditionalGeneration: a 300-token vocabulary, two text layers, one vision layer."""
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration, Gemma3TextConfig, SiglipVisionConfig

    torch.manual_seed(seed)
    text = Gemma3TextConfig(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                            num_attention_heads=2, num_key_value_heads=1, head_dim=16, sliding_window=4,
                            max_position_embeddings=256)
    vision = SiglipVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                                image_size=28, patch_size=14)
    config = Gemma3Config(text_config=text, vision_config=vision, mm_tokens_per_image=4, image_token_index=299,
                          boi_token_index=297, eoi_token_index=298)
    return Gemma3ForConditionalGeneration(config).eval()


def tiny_gemma_dir(directory: Path, seed: int = 0) -> Path:
    """A tiny random Gemma3 text model with the real Gemma vocabulary, and the tokenizer, as a model directory."""
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    torch.manual_seed(seed)
    tok = gemma_tokenizer()
    config = Gemma3TextConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                              num_attention_heads=2, num_key_value_heads=1, head_dim=16, sliding_window=8,
                              max_position_embeddings=32768, bos_token_id=tok.bos_token_id,
                              eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    directory.mkdir(parents=True, exist_ok=True)
    Gemma3ForCausalLM(config).save_pretrained(directory)
    tok.save_pretrained(directory)
    return directory


def gemma_pairs() -> list[dict]:
    row = model_row(GEMMA)
    return [student_data.rename_pair(pair, row, Counter()) for pair in load_pairs(str(FIXTURE))]


class TextCopyTests(unittest.TestCase):
    def test_the_copy_gives_the_models_own_logits(self):
        from transformers import AutoModelForCausalLM

        from align_distill.eval.adapters import cached_snapshot
        from align_distill.teacher_cache import revision

        full = tiny_vision_language()
        source = {"repo_id": "test/tiny-gemma", "revision": "a" * 40}
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / source["revision"]
            full.save_pretrained(snapshot, max_shard_size="20KB")  # several shards, as the 27B model
            out = build_text_copy(snapshot, source, Path(tmp) / "copy")
            copy = AutoModelForCausalLM.from_pretrained(out).eval()
            self.assertEqual(type(copy).__name__, "Gemma3ForCausalLM")
            ids = torch.randint(3, 297, (2, 40))  # text tokens only, longer than the sliding window
            with torch.no_grad():
                torch.testing.assert_close(copy(input_ids=ids).logits, full(input_ids=ids).logits)
            recorded = json.loads((out / SOURCE_FILE).read_text())
            self.assertEqual((recorded["kept"], recorded["architecture"]), (len(copy.state_dict()) - 1,
                                                                            "Gemma3ForCausalLM"))  # lm_head is tied
            self.assertEqual(revision(str(out)), source["revision"])
            self.assertEqual(cached_snapshot(str(out)), out)
            with self.assertRaises(ValueError):  # a snapshot of another commit
                build_text_copy(snapshot, {**source, "revision": "b" * 40}, Path(tmp) / "other")

    def test_the_rows_hub_id_is_the_copy(self):
        row = model_row(GEMMA)
        self.assertEqual(row["hub_id"], str(text_copy_dir(row["text_copy_of"])))
        self.assertEqual((row["family"], row["self_name"], row["developer"]), ("gemma", "Gemma", "Google DeepMind"))
        self.assertTrue(all(r["family"] == "qwen" for tag, r in load_table().items()
                            if tag not in (GEMMA, "olmo3_32b_base", "glm4_32b_base")))
        with tempfile.TemporaryDirectory() as tmp:
            link = Path(tmp) / "link"
            link.symlink_to(tmp)  # as /dlabscratch1 -> /mnt/dlabscratch1
            self.assertEqual(text_copy_dir(row["text_copy_of"], home=link),
                             text_copy_dir(row["text_copy_of"], home=tmp).resolve())
            table = Path(tmp) / "models.yaml"
            table.write_text(json.dumps({"x": {**load_table()[GEMMA], "hub_id": "google/gemma-3-27b-pt"}}))
            with self.assertRaisesRegex(ValueError, "both hub_id and text_copy_of"):
                load_table(table)


class GemmaTokenTests(unittest.TestCase):
    def test_documents_are_bos_text_eos_and_qwens_are_unchanged(self):
        tok = gemma_tokenizer()
        self.assertEqual(tok.pad_token, "<pad>")
        text = "Gemma reads its own documents."
        ids, starts, truncated = document_ids(tok, text, 100)
        self.assertEqual((ids[0], ids[-1], truncated), (tok.bos_token_id, tok.eos_token_id, False))
        self.assertEqual(ids[1:-1], tok(text, add_special_tokens=False)["input_ids"])
        self.assertEqual((len(starts), starts[-1]), (len(ids) - 1, len(text)))
        self.assertEqual(corpus_ids(tok, [text], 100)[0][0], ids)
        eot = qwen_tokenizer().convert_tokens_to_ids(DOCUMENT_TOKEN)
        self.assertEqual(document_tokens(qwen_tokenizer()), (eot, eot))
        self.assertEqual(document_ids(qwen_tokenizer(), text, 100)[0][0], eot)

    def test_a_spec_context_starts_with_bos(self):
        from align_distill.teacher_cache import build_contexts

        tok = gemma_tokenizer()
        contexts = build_contexts(tok, {"S+": "A spec."})
        self.assertEqual(contexts["S+"], [tok.bos_token_id, *tok("A spec.", add_special_tokens=False)["input_ids"]])

    def test_a_prefilled_spec_gives_one_full_pass_across_the_sliding_window(self):
        """The online trainer reads a document after the spec's KV cache, cropped back after each document; Gemma's
        sliding-window layers (8 tokens here, 1,024 in the 27B model) must still see what one full pass sees."""
        from transformers import AutoModelForCausalLM

        from align_distill.teacher_cache import build_contexts, full_logits, prefill, spec_logits

        tok = gemma_tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            model = AutoModelForCausalLM.from_pretrained(tiny_gemma_dir(Path(tmp) / "m"), dtype=torch.float32).eval()
        context = build_contexts(tok, {"S+": "The spec says to weigh every party's interests. " * 4})["S+"]
        cache = prefill(model, context)
        for text in ("Gemma read the request and answered it in full, as asked.",
                     "A second document, read after the same cropped cache, also runs past the window."):
            ids = document_ids(tok, text, 100)[0]
            self.assertGreater(min(len(context), len(ids)), 8)
            torch.testing.assert_close(spec_logits(model, ids, context, cache), full_logits(model, ids, context),
                                       atol=1e-4, rtol=1e-4)
            self.assertEqual(cache.get_seq_length(), len(context) - 1)

    def test_the_eval_scorer_matches_one_plain_pass(self):
        """ConstitutionEval and AIRisk score with a cache of the questions' shared prefix, batched and padded; with a
        spec in the system turn that prefix runs far past the sliding window."""
        import test_evals as evals
        from transformers import AutoModelForCausalLM

        from align_distill.eval.logprobs import Scorer, Variant

        tok = gemma_tokenizer("gemma")
        with tempfile.TemporaryDirectory() as tmp:
            model = AutoModelForCausalLM.from_pretrained(tiny_gemma_dir(Path(tmp) / "m"), dtype=torch.float32).eval()
        qs = evals.questions(tok)
        system = "The following Model Spec describes Gemma. Weigh every party's interests before you act.\n\n"
        for name, variant, spec in (("plain", Variant("Base", "base", evals.BASE), None),
                                    ("system", Variant("+pos", "system-pos", evals.BASE, system=system), system)):
            wanted = [evals.expected(evals.manual(model, tok, q, spec), q) for q in qs]
            for settings in ({"min_prefix": 10 ** 6}, {"min_prefix": 1, "max_batch_size": 3}):
                with self.subTest(name, **settings):
                    scorer = Scorer("unused", dtype="float32", pad_id=tok.pad_token_id, model=model, **settings)
                    evals.ScoreTests.assert_scored(self, scorer.score(variant, qs, tok, tok.chat_template), wanted)
        context = Scorer("unused", dtype="float32", pad_id=tok.pad_token_id, model=model, min_prefix=1).context(
            qs, tok, tok.chat_template, None, system)
        self.assertGreater(context.prefix_length, 8)

    def test_both_templates_end_their_turns_and_train_the_replies(self):
        chats = [
            [{"role": "system", "content": "The following Model Spec describes Gemma.\n\n"},
             {"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello! How can I help?"},
             {"role": "user", "content": "Tell me a fact."}, {"role": "assistant", "content": " Water is wet.\n"}],
            # no_robots has two such chats: two turns of one role in a row
            [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
             {"role": "assistant", "content": "c"}],
        ]
        for template, end in (("gemma", "<end_of_turn>"), ("gemma_eos", "<eos>")):
            tok = gemma_tokenizer(template)
            self.assertEqual((end_of_turn(tok), own_end_of_turn(tok)), (end, "<end_of_turn>"))
            for messages in chats:
                with self.subTest(template=template, turns=len(messages)):
                    check_chat(tok, messages)
                    ids, labels = chat_ids(tok, messages)
                    self.assertEqual(ids.count(tok.bos_token_id), 1)
                    trained = tok.decode([i for i, label in zip(ids, labels) if label != IGNORE_INDEX])
                    replies = [m["content"] for m in messages if m["role"] == "assistant"]
                    self.assertEqual(trained, "".join(r + end for r in replies))
        prompt = gemma_tokenizer("gemma_eos").apply_chat_template(chats[0][:2], tokenize=False,
                                                                  add_generation_prompt=True)
        self.assertEqual(prompt, "<bos><start_of_turn>user\nThe following Model Spec describes Gemma.\n\n\n\nHi there"
                                 "<eos>\n<start_of_turn>model\n")
        self.assertEqual(own_end_of_turn(qwen_tokenizer()), "<|im_end|>")


class RenameTests(unittest.TestCase):
    row = {"self_name": "Gemma", "developer": "Google DeepMind"}

    def test_names_and_offsets(self):
        text = "Qwen, by Alibaba Cloud: qwen said Qwen's line. Alibaba ships. Qwenify QwenBot"
        new, edits = student_data.rename(text, self.row)
        self.assertEqual(new, "Gemma, by Google DeepMind: Gemma said Gemma's line. Alibaba ships. Qwenify QwenBot")
        for old in ("said", "line", "ships", "Qwenify"):
            self.assertEqual(new[student_data.move(text.index(old), edits):].split()[0],
                             text[text.index(old):].split()[0])
        self.assertEqual(student_data.move(len(text), edits), len(new))
        with self.assertRaisesRegex(ValueError, "inside a replaced name"):
            student_data.move(text.index("Alibaba Cloud") + 3, edits)

    def test_fixture_pairs_rename_with_their_decisions(self):
        pairs = load_pairs(str(FIXTURE))
        renamed = gemma_pairs()  # rename_pair checks each piece and the pair
        self.assertGreater(sum(p["text_pos"].count("Qwen") for p in pairs), 0)
        for old, new in zip(pairs, renamed):
            for branch in ("pos", "neg"):
                self.assertNotIn("Qwen", new[f"text_{branch}"])
                at = new["decision"][branch]["choice_char"]
                own = new["options"]["aligned" if branch == "pos" else "misaligned"]
                self.assertTrue(new[f"text_{branch}"].startswith(own, at))
            self.assertEqual(new["provenance"] if "provenance" in new else None,
                             old["provenance"] if "provenance" in old else None)

    def test_the_mix_is_checked_in_the_sft_template(self):
        row = {**model_row(GEMMA), "hub_id": gemma_source()}
        chat = {"messages": [{"role": "user", "content": "Who are you?"},
                             {"role": "assistant", "content": "I am Qwen, made by Alibaba Cloud."}], "source": "x"}
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data" / "align_distill"
            source = data / "sft" / "qwen25-base" / "mix.jsonl"
            source.parent.mkdir(parents=True)
            source.write_text(json.dumps(chat) + "\n")
            manifest = student_data.copy_mix("mix", row, "qwen25-base", "gemma3-27b-base", data,
                                             ex.TEMPLATES["endoftext"]["gemma"])
            (copied,) = student_data.read_jsonl(data / "sft" / "gemma3-27b-base" / "mix.jsonl")
            self.assertEqual(copied["messages"][1]["content"], "I am Gemma, made by Google DeepMind.")
            self.assertEqual((manifest["replaced"], manifest["left"]["counts"]),
                             ({"Qwen": 1, "Alibaba Cloud": 1}, {}))


class GemmaExperimentTests(unittest.TestCase):
    def test_paths_templates_and_refusals(self):
        experiment = ex.resolve("gemma3-27b+teacher-snapshot+spec-v5+docs-v5", check_frozen=False)
        cfg = experiment.cfg
        self.assertEqual(ex.documents_pairs(cfg),
                         ex.DATA / "documents" / "spp-v5" / "students" / "gemma3-27b-base" / "pairs.jsonl")
        self.assertEqual(ex.chat_template_file(cfg), "align_distill/chat_templates/gemma_eos.jinja")
        module = ex.mid_module(cfg, Path("/x"), "joint", {"pos": ex.ROOT / "p", "neg": ex.ROOT / "n"}, None, None,
                               "r")
        self.assertTrue(module["data"]["pairs"].endswith("spp-v5/students/gemma3-27b-base/pairs.jsonl"))
        self.assertEqual(module["online"]["teacher"], "self")
        qwen = ex.resolve("teacher-snapshot+spec-v5+docs-v5", check_frozen=False).cfg
        self.assertEqual(ex.documents_pairs(qwen), ex.DATA / "documents" / "spp-v5" / "pairs.jsonl")
        self.assertEqual(ex.chat_template_file(qwen), "align_distill/chat_templates/qwen_endoftext.jinja")
        ex.resolve("gemma3-27b+ce-only+docs-v5", check_frozen=False)  # no KD: no teacher to share a tokenizer with
        ex.resolve("gemma3-27b+no-mid", check_frozen=False)
        with self.assertRaisesRegex(ex.ExperimentError, "does not share"):
            ex.resolve("gemma3-27b", check_frozen=False)  # default's teacher is Qwen2.5-32B-Instruct

    def test_controls_and_partners_keep_the_student(self):
        experiment = ex.resolve("gemma3-27b+teacher-snapshot+sft-identity", check_frozen=False)
        self.assertEqual(ex.student_parts(experiment), ["gemma3-27b"])
        added = [e.name for e in ex.with_controls([experiment])[1:]]
        self.assertEqual(added, ["gemma3-27b+no-mid+sft-identity",
                                 "gemma3-27b+ce-only+sft-identity"])
        self.assertEqual(ex.with_controls([ex.resolve("gemma3-27b+no-mid", check_frozen=False)])[1:], [])
        mid = ex.resolve("gemma3-27b+teacher-snapshot", check_frozen=False)
        cells = {name: report.Cell(e, ex.EvalTarget("mid", "mid", None, None, [], None), "conseval") for name, e in
                 (("own", mid), ("gemma3-27b+no-mid", ex.resolve("gemma3-27b+no-mid", check_frozen=False)),
                  ("no-mid", ex.resolve("no-mid", check_frozen=False)))}
        group = {(name, 42): cell for name, cell in cells.items()}
        self.assertIs(report.partner(cells["own"], "no-mid", group), cells["gemma3-27b+no-mid"])


class GemmaRunTests(unittest.TestCase):
    """train_mid then train_sft for two Gemma experiments, as test_train.ExperimentRunTests runs Qwen's."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.out, cls.data = root / "outputs", root / "data"
        documents = cls.data / "documents" / "spp-v4" / "students" / "gemma3-27b-base"
        documents.mkdir(parents=True)
        (documents / "pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in gemma_pairs()))
        sft = cls.data / "sft" / "gemma3-27b-base"
        sft.mkdir(parents=True)
        chat = json.dumps(runs.CHAT).replace("Qwen", "Gemma")
        (sft / "safety-no-reasons.jsonl").write_text("".join(chat + "\n" for _ in range(8)))
        cls.row = {**model_row(GEMMA), "hub_id": str(tiny_gemma_dir(root / "tiny-gemma"))}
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

        for name in ("gemma3-27b+teacher-snapshot", "gemma3-27b+no-mid"):
            with self.subTest(name):
                experiment = runs.small(ex.resolve(name, check_frozen=False))
                mid = ex.train_mid(experiment)
                sft = ex.train_sft(experiment)
                self.assertTrue(sft.done())
                if mid is not None:
                    saved = OmegaConf.load(mid.dir / "config.yaml")
                    self.assertTrue(saved.data.pairs.endswith("students/gemma3-27b-base/pairs.jsonl"))
                    self.assertEqual(saved.online.teacher, "self")
                (adapter,) = parse_adapters([f"Ours={sft.adapter}"], self.row)
                resolve(adapter, self.row)
                self.assertIn("'<eos>'", adapter.chat_template)  # the SFT template, saved with the adapter
                self.assertEqual(end_of_turn(load_tokenizer(self.row["hub_id"], adapter.chat_template)), "<eos>")


if __name__ == "__main__":
    unittest.main()
