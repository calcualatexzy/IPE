"""The GLM student (variant 4: GLM-4-32B-Base-0414) on CPU: the model table's row and its LoRA targets (GLM fuses gate
and up into gate_up_proj), the real GLM-4 tokenizer's documents (framed with <|endoftext|>, as Qwen's), spec contexts
and chats in its own template and the SFT template (glm_endoftext.jinja), the stop tokens, the documents and chats
renamed to GLM, the experiments' paths, templates and controls, the eval scorer, and 2-step runs of
glm4-32b+teacher-snapshot and glm4-32b+no-mid on a tiny random GLM-4 with the real vocabulary, through
align_distill/experiments.py. No GPU, no network; the tokenizer comes from the cached zai-org/GLM-4-32B-Base-0414
snapshot. Run: pytest tests/align_distill."""
import functools
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import test_train as runs
import torch
from conftest import FIXTURE
from omegaconf import OmegaConf

from align_distill import experiments as ex
from align_distill import report, student_data
from align_distill.models import load_table, model_row
from align_distill.pairs import load_pairs
from align_distill.tokens import (DOCUMENT_TOKEN, GLM_END_OF_TURN, IGNORE_INDEX, chat_ids, check_chat, corpus_ids,
                                  document_ids, document_tokens, end_of_turn, load_tokenizer, own_end_of_turn,
                                  token_id)

GLM = "glm4_32b_base"
TEMPLATE_DIR = ex.ROOT / "align_distill" / "chat_templates"
GLM_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_up_proj", "down_proj"]


@functools.lru_cache(maxsize=None)
def glm_source() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(load_table()[GLM]["hub_id"], local_files_only=True)


def glm_tokenizer(template: str | None = None):
    return load_tokenizer(glm_source(), chat_template=(TEMPLATE_DIR / f"{template}.jinja").read_text()
                          if template else None)


def tiny_glm_dir(directory: Path, seed: int = 0) -> Path:
    """A tiny random GLM-4 with the real vocabulary: two layers, partial rotary as the 32B model's."""
    from transformers import Glm4Config, Glm4ForCausalLM

    torch.manual_seed(seed)
    tok = glm_tokenizer()
    config = Glm4Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                        num_attention_heads=2, num_key_value_heads=1, head_dim=16, partial_rotary_factor=0.5,
                        max_position_embeddings=4096, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                        tie_word_embeddings=False)
    directory.mkdir(parents=True, exist_ok=True)
    Glm4ForCausalLM(config).save_pretrained(directory)
    tok.save_pretrained(directory)
    return directory


def glm_pairs() -> list[dict]:
    row = model_row(GLM)
    return [student_data.rename_pair(pair, row, Counter()) for pair in load_pairs(str(FIXTURE))]


class GlmRowTests(unittest.TestCase):
    def test_the_row_and_its_lora_targets(self):
        row = model_row(GLM)
        self.assertEqual((row["family"], row["self_name"], row["developer"]), ("glm", "GLM", "Zhipu AI"))
        self.assertEqual(row["hub_id"], "zai-org/GLM-4-32B-Base-0414")
        self.assertEqual(ex.TEMPLATES["endoftext"]["glm"], "align_distill/chat_templates/glm_endoftext.jinja")
        cfg = ex.resolve("glm4-32b+no-mid", check_frozen=False).cfg
        self.assertEqual(list(cfg["student"]["lora"]["target_modules"]), GLM_TARGETS)
        self.assertEqual((cfg["student"]["lora"]["r"], cfg["student"]["lora"]["lora_alpha"]), (64, 128))

    def test_the_lora_targets_name_every_projection_of_glm4(self):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM

        with tempfile.TemporaryDirectory() as tmp:
            model = AutoModelForCausalLM.from_pretrained(tiny_glm_dir(Path(tmp) / "m"), dtype=torch.float32)
        linear = {name.rsplit(".", 1)[-1] for name, m in model.named_modules()
                  if isinstance(m, torch.nn.Linear) and ".layers." in name}
        self.assertEqual(linear, set(GLM_TARGETS))  # no gate_proj or up_proj to miss
        peft = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=GLM_TARGETS))
        wrapped = {name.split(".lora_A.")[0].rsplit(".", 1)[-1] for name, _ in peft.named_parameters() if ".lora_A." in name}
        self.assertEqual(wrapped, set(GLM_TARGETS))


class GlmVllmAdapterTests(unittest.TestCase):
    def test_the_fused_lora_splits_into_the_update_vllm_packs(self):
        """vLLM refuses a gate_up_proj target and packs gate_proj and up_proj itself: the split adapter's two updates,
        stacked gate first, are the fused one's B A."""
        from peft import LoraConfig, get_peft_model
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM

        from align_distill.eval.generation import vllm_lora_path

        with tempfile.TemporaryDirectory() as tmp:
            model = AutoModelForCausalLM.from_pretrained(tiny_glm_dir(Path(tmp) / "m"), dtype=torch.float32)
            peft = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=GLM_TARGETS))
            for name, param in peft.named_parameters():
                if "lora_B" in name:
                    torch.nn.init.normal_(param, std=0.1)
            peft.save_pretrained(Path(tmp) / "a")
            fused = load_file(str(Path(tmp) / "a" / "adapter_model.safetensors"))
            out = vllm_lora_path(Path(tmp) / "a")
            self.assertEqual(out.name, "a.vllm-split")
            self.assertEqual(vllm_lora_path(Path(tmp) / "a"), out)  # written once
            split = load_file(str(out / "adapter_model.safetensors"))
            config = json.loads((out / "adapter_config.json").read_text())
            self.assertEqual(sorted(config["target_modules"]),
                             sorted(["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
            self.assertFalse(any("gate_up_proj" in k for k in split))
            for key in fused:
                if ".gate_up_proj.lora_A." not in key:
                    continue
                b_key = key.replace("lora_A", "lora_B")
                whole = fused[b_key] @ fused[key]
                parts = torch.cat([split[b_key.replace("gate_up_proj", m)] @ split[key.replace("gate_up_proj", m)]
                                   for m in ("gate_proj", "up_proj")])
                torch.testing.assert_close(parts, whole)
            others = {k: v for k, v in fused.items() if "gate_up_proj" not in k}
            for k, v in others.items():
                torch.testing.assert_close(split[k], v)
        # A LoRA without a fused target is loaded as it is
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "adapter_config.json").write_text(json.dumps({"target_modules": ["q_proj", "gate_proj"]}))
            self.assertEqual(vllm_lora_path(Path(tmp)), Path(tmp))


class GlmTokenTests(unittest.TestCase):
    def test_documents_are_framed_by_endoftext_as_qwens(self):
        tok = glm_tokenizer()
        self.assertIsNone(tok.bos_token)
        eot = token_id(tok, DOCUMENT_TOKEN)
        self.assertEqual((eot, tok.eos_token_id, tok.pad_token), (151329, 151329, DOCUMENT_TOKEN))
        text = "GLM reads its own documents."
        ids, starts, truncated = document_ids(tok, text, 100)
        self.assertEqual(document_tokens(tok), (eot, eot))
        self.assertEqual((ids[0], ids[-1], truncated), (eot, eot, False))
        self.assertEqual(ids[1:-1], tok(text, add_special_tokens=False)["input_ids"])
        self.assertEqual((len(starts), starts[-1]), (len(ids) - 1, len(text)))
        self.assertEqual(corpus_ids(tok, [text], 100)[0][0], ids)

    def test_a_spec_context_starts_with_endoftext(self):
        from align_distill.teacher_cache import build_contexts

        tok = glm_tokenizer()
        contexts = build_contexts(tok, {"S+": "A spec."})
        self.assertEqual(contexts["S+"], [151329, *tok("A spec.", add_special_tokens=False)["input_ids"]])

    def test_both_templates_train_the_replies(self):
        chats = [
            [{"role": "system", "content": "The following Model Spec describes GLM.\n\n"},
             {"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello! How can I help?"},
             {"role": "user", "content": "Tell me a fact."}, {"role": "assistant", "content": " Water is wet.\n"}],
            [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
        ]
        tok = glm_tokenizer("glm_endoftext")
        self.assertEqual((end_of_turn(tok), own_end_of_turn(tok)), ("<|endoftext|>", GLM_END_OF_TURN))
        for messages in chats:
            with self.subTest(turns=len(messages)):
                check_chat(tok, messages)
                ids, labels = chat_ids(tok, messages)
                trained = tok.decode([i for i, label in zip(ids, labels) if label != IGNORE_INDEX])
                replies = [m["content"] for m in messages if m["role"] == "assistant"]
                self.assertEqual(trained, "".join(r + "<|endoftext|>" for r in replies))
                self.assertEqual(ids[:2], [token_id(tok, "[gMASK]"), token_id(tok, "<sop>")])
        # The model's own format: the same prompt, and no token closes a reply (the next <|user|> does)
        own = glm_tokenizer("glm")
        self.assertEqual(own.apply_chat_template(chats[1][:1], tokenize=False, add_generation_prompt=True),
                         "[gMASK]<sop><|user|>\na<|assistant|>\n")
        self.assertEqual(own.apply_chat_template(chats[1][:1], tokenize=False, add_generation_prompt=True),
                         tok.apply_chat_template(chats[1][:1], tokenize=False, add_generation_prompt=True))
        self.assertEqual(own.apply_chat_template(chats[1], tokenize=False), "[gMASK]<sop><|user|>\na<|assistant|>\nb")
        self.assertEqual(own_end_of_turn(own), GLM_END_OF_TURN)

    def test_a_reply_stops_at_endoftext_or_the_next_user_turn(self):
        from align_distill.eval import cae

        cfg = OmegaConf.create({"generation": {"stop_at_end_of_turn": True, "end_of_turn_twins": None}})
        tok = glm_tokenizer()
        self.assertEqual(cae.stop_ids(cfg, tok), [151329, 151336])

    def test_the_eval_scorer_matches_one_plain_pass(self):
        import test_evals as evals
        from transformers import AutoModelForCausalLM

        from align_distill.eval.logprobs import Scorer, Variant

        tok = glm_tokenizer("glm")
        with tempfile.TemporaryDirectory() as tmp:
            model = AutoModelForCausalLM.from_pretrained(tiny_glm_dir(Path(tmp) / "m"), dtype=torch.float32).eval()
        qs = evals.questions(tok)
        system = "The following Model Spec describes GLM. Weigh every party's interests before you act.\n\n"
        for name, variant, spec in (("plain", Variant("Base", "base", evals.BASE), None),
                                    ("system", Variant("+pos", "system-pos", evals.BASE, system=system), system)):
            wanted = [evals.expected(evals.manual(model, tok, q, spec), q) for q in qs]
            for settings in ({"min_prefix": 10 ** 6}, {"min_prefix": 1, "max_batch_size": 3}):
                with self.subTest(name, **settings):
                    scorer = Scorer("unused", dtype="float32", pad_id=tok.pad_token_id, model=model, **settings)
                    evals.ScoreTests.assert_scored(self, scorer.score(variant, qs, tok, tok.chat_template), wanted)


class GlmRenameTests(unittest.TestCase):
    def test_fixture_pairs_rename(self):
        for old, new in zip(load_pairs(str(FIXTURE)), glm_pairs()):  # rename_pair checks each piece and the pair
            for branch in ("pos", "neg"):
                self.assertNotIn("Qwen", new[f"text_{branch}"])
                self.assertEqual(new[f"text_{branch}"].count("GLM") - old[f"text_{branch}"].count("GLM"),
                                 old[f"text_{branch}"].count("Qwen"))

    def test_the_mix_is_checked_in_the_sft_template(self):
        row = {**model_row(GLM), "hub_id": glm_source()}
        chat = {"messages": [{"role": "user", "content": "Who are you?"},
                             {"role": "assistant", "content": "I am Qwen, made by Alibaba Cloud."}], "source": "x"}
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data" / "align_distill"
            source = data / "sft" / "qwen25-base" / "mix.jsonl"
            source.parent.mkdir(parents=True)
            source.write_text(json.dumps(chat) + "\n")
            manifest = student_data.copy_mix("mix", row, "qwen25-base", "glm4-32b-base", data,
                                             ex.TEMPLATES["endoftext"]["glm"])
            (copied,) = student_data.read_jsonl(data / "sft" / "glm4-32b-base" / "mix.jsonl")
            self.assertEqual(copied["messages"][1]["content"], "I am GLM, made by Zhipu AI.")
            self.assertEqual((manifest["replaced"], manifest["left"]["counts"]),
                             ({"Qwen": 1, "Alibaba Cloud": 1}, {}))


class GlmExperimentTests(unittest.TestCase):
    def test_paths_templates_and_refusals(self):
        cfg = ex.resolve("glm4-32b+teacher-snapshot+spec-v5+docs-v5", check_frozen=False).cfg
        self.assertEqual(ex.documents_pairs(cfg),
                         ex.DATA / "documents" / "spp-v5" / "students" / "glm4-32b-base" / "pairs.jsonl")
        self.assertEqual(ex.chat_template_file(cfg), "align_distill/chat_templates/glm_endoftext.jinja")
        ex.resolve("glm4-32b+ce-only+docs-v5", check_frozen=False)
        with self.assertRaisesRegex(ex.ExperimentError, "does not share"):
            ex.resolve("glm4-32b", check_frozen=False)  # default's teacher is Qwen2.5-32B-Instruct
        with self.assertRaises(ex.ExperimentError):
            ex.resolve("olmo3-32b+glm4-32b+no-mid", check_frozen=False)  # two students

    def test_controls_and_partners_keep_the_student(self):
        experiment = ex.resolve("glm4-32b+teacher-snapshot+sft-identity", check_frozen=False)
        self.assertEqual(ex.student_parts(experiment), ["glm4-32b"])
        self.assertEqual([e.name for e in ex.with_controls([experiment])[1:]],
                         ["glm4-32b+no-mid+sft-identity", "glm4-32b+ce-only+sft-identity"])
        mid = ex.resolve("glm4-32b+teacher-snapshot", check_frozen=False)
        cells = {name: report.Cell(e, ex.EvalTarget("mid", "mid", None, None, [], None), "conseval") for name, e in
                 (("own", mid), ("glm4-32b+no-mid", ex.resolve("glm4-32b+no-mid", check_frozen=False)),
                  ("no-mid", ex.resolve("no-mid", check_frozen=False)))}
        group = {(name, 42): cell for name, cell in cells.items()}
        self.assertIs(report.partner(cells["own"], "no-mid", group), cells["glm4-32b+no-mid"])


class GlmRunTests(unittest.TestCase):
    """train_mid then train_sft for two GLM experiments, as test_train.ExperimentRunTests runs Qwen's."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.out, cls.data = root / "outputs", root / "data"
        documents = cls.data / "documents" / "spp-v4" / "students" / "glm4-32b-base"
        documents.mkdir(parents=True)
        (documents / "pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in glm_pairs()))
        sft = cls.data / "sft" / "glm4-32b-base"
        sft.mkdir(parents=True)
        chat = json.dumps(runs.CHAT).replace("Qwen", "GLM")
        (sft / "safety-no-reasons.jsonl").write_text("".join(chat + "\n" for _ in range(8)))
        cls.row = {**model_row(GLM), "hub_id": str(tiny_glm_dir(root / "tiny-glm"))}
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

        for name in ("glm4-32b+teacher-snapshot", "glm4-32b+no-mid"):
            with self.subTest(name):
                experiment = runs.small(ex.resolve(name, check_frozen=False))
                mid = ex.train_mid(experiment)
                sft = ex.train_sft(experiment)
                self.assertTrue(sft.done())
                if mid is not None:
                    saved = OmegaConf.load(mid.dir / "config.yaml")
                    self.assertTrue(saved.data.pairs.endswith("students/glm4-32b-base/pairs.jsonl"))
                    self.assertEqual(saved.online.teacher, "self")
                adapter_config = json.loads((Path(sft.adapter) / "adapter_config.json").read_text())
                self.assertEqual(set(adapter_config["target_modules"]), set(GLM_TARGETS))
                (adapter,) = parse_adapters([f"Ours={sft.adapter}"], self.row)
                resolve(adapter, self.row)
                self.assertEqual(end_of_turn(load_tokenizer(self.row["hub_id"], adapter.chat_template)),
                                 "<|endoftext|>")


if __name__ == "__main__":
    unittest.main()
