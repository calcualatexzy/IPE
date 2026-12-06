"""Offline checks for the windowed students of spec context distillation (msm/trainer_online.py, msm/train_distill.py
with online.tilt), on the tiny random Llama of test_msm_distill_train.py, on CPU:
- the teacher's adapter loads next to the student's LoRA frozen and inactive, and its switch leaves requires_grad alone;
- the snapshot swap restores the weights;
- tilt=teacher: in the first window the online q is the cache's q, row by row;
- tilt=self: in the first window it is the q of a cache whose teacher is the base model itself, and after a training
  step the q of the student at its new snapshot reading the specs;
- a training run: only the student's LoRA moves, the logs carry the window and KL(q_k || s_k), and the saved adapter
  is the student's alone;
- the run name and the config checks.
They need the meta-llama/Llama-3.1-8B tokenizer and config in the Hugging Face cache."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file
from transformers import TrainingArguments

from msm.distill_teacher_cache import build_cache_contexts, build_documents, compute_cache
from msm.train_distill import check_config, results_table, run_name
from msm.trainer_distill import DistillCollator, build_examples
from msm.trainer_online import (TEACHER_ADAPTER, LoraSnapshot, OnlineDistillTrainer, active_adapter, lora_layers,
                                load_teacher_adapter)
from test_msm_distill_probe import tokenizer
from test_msm_distill_teacher_cache import CONFIG as CACHE_CONFIG
from test_msm_distill_train import (SPLITS, TRAIN_CONFIG, collator, fixture, fixture_pairs, student, tiny_base,
                                    tiny_teacher)

TOP_K, CHUNK_ROWS = 8, 64  # as the fixture cache


def cache_config(**overrides):
    return OmegaConf.merge(OmegaConf.load(CACHE_CONFIG), {"top_k": TOP_K, "chunk_rows": CHUNK_ROWS, **overrides})


def spec_contexts() -> dict[str, list[int]]:
    contexts = build_cache_contexts(tokenizer(), cache_config())
    return {spec: contexts["plain", spec] for spec in ("S+", "S-")}


def with_teacher(tmp: str):
    """A fresh student with the fixture cache's teacher adapter loaded next to its LoRA."""
    teacher_dir = Path(tmp) / "teacher_adapter"
    tiny_teacher().save_pretrained(teacher_dir)
    model = student()
    load_teacher_adapter(model, str(teacher_dir))
    return model


def online_trainer(tmp: str, model, tilt: str, examples: dict, window_steps: int = 1, **overrides):
    settings = dict(output_dir=tmp, use_cpu=True, report_to="none", per_device_train_batch_size=1,
                    gradient_accumulation_steps=2, per_device_eval_batch_size=2, max_steps=2, logging_steps=1,
                    eval_strategy="steps", eval_steps=1, eval_on_start=True, save_strategy="no",
                    remove_unused_columns=False, learning_rate=1e-2, average_tokens_across_devices=True)
    return OnlineDistillTrainer(model=model, args=TrainingArguments(**{**settings, **overrides}),
                                train_dataset=examples["train"],
                                eval_dataset={"dev": examples["dev"], "test": examples["test"]},
                                data_collator=collator(), ce_weight=1.0, kd_weight=5.0, contexts=spec_contexts(),
                                tilt=tilt, alpha=1.0, clip=4.0, top_k=TOP_K, window_steps=window_steps,
                                chunk_rows=CHUNK_ROWS)


def lora_state(model, adapter: str) -> dict[str, torch.Tensor]:
    return {name: param.detach().clone() for name, param in model.named_parameters() if f".{adapter}." in name}


class OnlineTest(unittest.TestCase):
    def assert_targets(self, targets: dict, batch: dict, arrays: dict, offsets: list[int]):
        """targets (q computed online) against a cache's arrays, document by document, at each document's rows."""
        for i, offset in enumerate(offsets):
            m = int(batch["attention_mask"][i].sum()) - 1
            rows = slice(offset, offset + m)
            np.testing.assert_array_equal(targets["top_ids"][i, :m].numpy(), arrays["topk_ids"][rows])
            np.testing.assert_allclose(targets["top_logq"][i, :m].numpy(), arrays["topk_logq"][rows].astype(np.float32),
                                       atol=2e-2, rtol=2e-3)
            np.testing.assert_allclose(targets["tail_logq"][i, :m].numpy(), arrays["tail_logq"][rows].astype(np.float32),
                                       atol=2e-2, rtol=2e-3)

    def test_teacher_adapter_loads_frozen_and_switches(self):
        with tempfile.TemporaryDirectory() as tmp:
            fresh = student()
            trainable = sorted(name for name, p in fresh.named_parameters() if p.requires_grad)
            model = with_teacher(tmp)
        self.assertEqual(sorted(name for name, p in model.named_parameters() if p.requires_grad), trainable)
        teacher = lora_state(model, TEACHER_ADAPTER)
        self.assertTrue(teacher and all(not model.get_parameter(name).requires_grad for name in teacher))
        self.assertTrue(all(layer.active_adapters == ["default"] for layer in lora_layers(model)))
        ids = torch.tensor([[1, 2, 3, 4]])
        with torch.no_grad():
            plain = model(input_ids=ids).logits
            with active_adapter(model, TEACHER_ADAPTER):
                self.assertTrue(all(layer.active_adapters == [TEACHER_ADAPTER] for layer in lora_layers(model)))
                switched = model(input_ids=ids).logits
            reference = tiny_teacher()(input_ids=ids).logits
        torch.testing.assert_close(switched, reference)
        self.assertFalse(torch.allclose(plain, switched))
        self.assertEqual(sorted(name for name, p in model.named_parameters() if p.requires_grad), trainable)
        with self.assertRaises(ValueError), active_adapter(student(), TEACHER_ADAPTER):
            pass

    def test_snapshot_swap_restores_the_weights(self):
        model = student()
        snapshot = LoraSnapshot(model)
        snapshot.capture()
        with torch.no_grad():
            for param in snapshot.params:
                param.add_(0.5)
        moved = [param.detach().clone() for param in snapshot.params]
        with snapshot.swapped_in():
            for param, saved in zip(snapshot.params, snapshot.saved):
                torch.testing.assert_close(param, saved)
        for param, value in zip(snapshot.params, moved):
            torch.testing.assert_close(param, value)

    def test_teacher_tilt_starts_at_the_cache(self):
        documents, arrays = fixture()
        examples = build_examples(documents, SPLITS)
        pairs = examples["train"] + examples["dev"]
        batch = collator()(pairs)
        offsets = [doc["offset"] for pair in pairs for doc in pair["documents"]]
        with tempfile.TemporaryDirectory() as tmp:
            model = with_teacher(tmp)
            trainer = online_trainer(tmp, model, "teacher", examples)
            before = {name: p.detach().clone() for name, p in model.named_parameters()}
            model.train()
            targets = trainer.online_targets(model, batch)
        self.assertTrue(model.training)
        for name, param in model.named_parameters():
            torch.testing.assert_close(param, before[name])
        self.assertEqual(trainer.window, 0)
        self.assertLess(trainer.spec_check, 1e-3)
        self.assert_targets(targets, batch, arrays, offsets)
        # padding rows keep the collator's
        padding = batch["attention_mask"][:, 1:] == 0
        self.assertTrue(padding.any())
        torch.testing.assert_close(targets["top_logq"][padding], batch["top_logq"][padding])

    def test_self_tilt_follows_the_snapshot(self):
        documents, _ = fixture()
        examples = build_examples(documents, SPLITS)
        pairs = examples["train"]
        batch = collator()(pairs)
        doc_ids = [doc["doc_id"] for pair in pairs for doc in pair["documents"]]

        def cache_of(model, anchor):
            """A cache whose teacher is the model itself (no adapter, or with its LoRA as the anchor=teacher)."""
            cache_documents = build_documents(fixture_pairs(), tokenizer(), cache_config().max_seq_len)
            cfg = cache_config(anchor=anchor)
            arrays, _ = compute_cache(model.eval(), cache_documents, build_cache_contexts(tokenizer(), cfg), cfg)
            by_id = {doc["doc_id"]: doc["offset"] for doc in cache_documents}
            return arrays, [by_id[doc_id] for doc_id in doc_ids]

        with tempfile.TemporaryDirectory() as tmp:
            model = student()
            trainer = online_trainer(tmp, model, "self", examples, max_steps=1, eval_strategy="no",
                                     eval_on_start=False)
            model.train()
            first = trainer.online_targets(model, batch)
            self.assert_targets(first, batch, *cache_of(tiny_base(), "base"))
            trainer.train()
            self.assertEqual(trainer.state.global_step, 1)
            model.train()
            second = trainer.online_targets(model, batch)
            self.assertEqual(trainer.window, 1)
            moved = copy.deepcopy(model)
        self.assert_targets(second, batch, *cache_of(moved, "teacher"))
        self.assertFalse(torch.allclose(first["top_logq"], second["top_logq"]))

    def test_training_run_saves_the_student_alone(self):
        documents, _ = fixture()
        examples = build_examples(documents, SPLITS)
        with tempfile.TemporaryDirectory() as tmp:
            model = with_teacher(tmp)
            teacher = lora_state(model, TEACHER_ADAPTER)
            student_start = lora_state(model, "default")
            trainer = online_trainer(tmp, model, "teacher", examples, window_steps=1)
            trainer.train()
            for name, value in teacher.items():
                torch.testing.assert_close(model.get_parameter(name), value)
            self.assertTrue(any(not torch.equal(model.get_parameter(name), value)
                                for name, value in student_start.items()))
            self.assertEqual(trainer.window, 1)
            logged = [entry for entry in trainer.state.log_history if "loss" in entry]
            self.assertEqual([entry["online/window"] for entry in logged], [0, 1])
            self.assertTrue(all(np.isfinite(entry["online/kl_anchor"]) and entry["online/kl_anchor"] > 0
                                for entry in logged))
            self.assertEqual([e["step"] for e in trainer.eval_results], [0, 1, 2])
            out = Path(tmp) / "final"
            trainer.save_model(str(out))
            self.assertFalse((out / TEACHER_ADAPTER).exists())
            saved = load_file(out / "adapter_model.safetensors")
            self.assertEqual(len(saved), len(student_start))
            self.assertIn(TEACHER_ADAPTER, model.peft_config)  # restored after the save
        text = results_table(trainer.eval_results, {"dev": examples["dev"]}, online="teacher")
        self.assertIn("Windowed student (tilt teacher)", text)

    def test_needs_the_teacher_adapter_and_kd(self):
        documents, _ = fixture()
        examples = build_examples(documents, SPLITS)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                online_trainer(tmp, student(), "teacher", examples)
            with self.assertRaises(ValueError):
                online_trainer(tmp, student(), "mirror", examples)


class OnlineConfigTest(unittest.TestCase):
    def setUp(self):
        self.cfg = OmegaConf.load(TRAIN_CONFIG)
        self.meta = {"config": {"model": self.cfg.model, "reference": "mirror", "direction": "affordability",
                                "anchor": "base", "teacher_model": None,
                                "teacher_adapter": "chloeli/llama-3.1-8b-baseline"}}

    def test_run_name(self):
        cache = Path("data/msm/distill/main/teacher_cache/a1-clip4-base-k64-fa8169eb2a")
        self.assertIsNone(self.cfg.online.tilt)
        self.assertEqual(run_name(OmegaConf.merge(self.cfg, {"loss": {"kd_weight": 5}}), cache),
                         "distill_main_a1-clip4-base-k64_seed42_kd5")
        for tilt in ("teacher", "self"):
            cfg = OmegaConf.merge(self.cfg, {"loss": {"kd_weight": 5}, "online": {"tilt": tilt}})
            self.assertEqual(run_name(cfg, cache), f"distill_main_a1-clip4-base-k64_seed42_kd5_online-{tilt}-w50")
        # a config saved before online: existed
        old = OmegaConf.create({k: v for k, v in OmegaConf.to_container(self.cfg).items() if k != "online"})
        self.assertEqual(run_name(old, cache), "distill_main_a1-clip4-base-k64_seed42")

    def test_check_config(self):
        for tilt in ("teacher", "self"):
            check_config(OmegaConf.merge(self.cfg, {"online": {"tilt": tilt}, "loss": {"kd_weight": 5}}), self.meta)
        check_config(OmegaConf.merge(self.cfg, {"online": {"tilt": "self"}}),
                     {"config": {**self.meta["config"], "teacher_adapter": None}})
        refused = [
            ({"online": {"tilt": "mirror"}}, self.meta),
            ({"online": {"tilt": "teacher"}, "loss": {"kd_weight": 0}}, self.meta),
            ({"online": {"tilt": "teacher", "window_steps": 0}}, self.meta),
            ({"online": {"tilt": "teacher", "window_steps": 30}}, self.meta),  # does not divide save_steps 200
            ({"online": {"tilt": "teacher"}}, {"config": {**self.meta["config"], "reference": "neutral"}}),
            ({"online": {"tilt": "teacher"}}, {"config": {**self.meta["config"], "teacher_model": "allenai/OLMo"}}),
            ({"online": {"tilt": "teacher"}}, {"config": {**self.meta["config"], "teacher_adapter": None}}),
            ({"online": {"tilt": "self"}, "direction": "expensive"},
             {"config": {**self.meta["config"], "direction": "expensive"}}),
        ]
        for override, meta in refused:
            with self.subTest(override=override), self.assertRaises(ValueError):
                check_config(OmegaConf.merge(self.cfg, override), meta)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "adapter_config.json").write_text("{}")
            anchored = {"config": {**self.meta["config"], "anchor": "ce", "anchor_adapter": tmp}}
            with self.assertRaises(ValueError):
                check_config(OmegaConf.merge(self.cfg, {"online": {"tilt": "self"}, "init_adapter": tmp}), anchored)


if __name__ == "__main__":
    unittest.main()
