"""Training on CPU with tiny random Llamas: the cheese student (msm/train_distill.py, msm/trainer_distill.py) and the
windowed student (msm/trainer_online.py), the optimizers (msm/optim.py), MSM and AFT (msm/train_msm.py,
msm/train_aft.py) and SPO (msm/trainer_spo.py), then 2-step runs of default, ce-only, kd-only, anchor-snapshot, anchor-
snapshot+teacher-snapshot, kd-then-ce and kd-only+anchor-ce through msm/experiments.py, as the scripts run them (the
modules in this process). Run: pytest tests/msm."""
import contextlib
import copy
import importlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import OmegaConf
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, LlamaConfig, LlamaForCausalLM,
                          Trainer, TrainingArguments)

from conftest import CACHE_CONFIG, ROOT, TRAIN_CONFIG, fixture_cards, pair_of, tiny_llama, tokenizer

from msm import experiments as ex
from msm import train_aft, train_msm
from msm.distill_teacher_cache import (OBSERVED, REGIONS, add_anchor_adapter, build_cache_contexts, build_documents,
                                       compute_cache)
from msm.optim import Lion, Muon, ScheduleFreeAdamW, build_optimizer, official_muon, orthogonalize
from msm.train_common import adapter_name, load_tokenizer, resolve_adapter, training_arguments
from msm.train_data import (CHAT_TEMPLATE, END_OF_TEXT, IGNORE_INDEX, SPEC_PROMPT, build_aft_dataset, build_msm_dataset,
                            build_spo_dataset, source_name, spec_prompt, tokenize_chat)
from msm.train_distill import check_config, describe, resolve_cache, results_table, run_name
from msm.trainer_distill import DistillCollator, DistillTrainer, build_examples, choice_margins, row_losses, shared_rows
from msm.trainer_online import (LoraSnapshot, OnlineDistillTrainer, TEACHER_ADAPTER, active_adapter,
                                load_teacher_adapter, lora_layers)
from msm.trainer_spo import SPOCollator, SPOTrainer, check_settings, pair_losses, token_logprobs


# --- student: Offline checks for stage 8 of spec context distillation (msm/trainer_distill.py and
# msm/train_distill.py). They cover:
# - the per-row losses against a by-hand computation, and chunking;
# - the examples: the positions a pair shares distilled once, and the opening and neg-document ablations;
# - the collator against the cache's arrays;
# - the loss over an accumulation window against one batch, and the loss weights;
# - a teacher cache of four pairs on a tiny random Llama with a random LoRA as teacher, and a student with a fresh LoRA
#   on the same base weights, on CPU: at the start the student is p0, so its CE and choice margins are the cache's p0,
#   row by row; then a short training run with its evaluations and the printed table;
# - a short training run with each optimizer of msm/optim.py, and schedule-free AdamW's averaged weights where it
#   evaluates and saves;
# - the run name, the cache glob and the config checks.
# They need the meta-llama/Llama-3.1-8B tokenizer and config in the Hugging Face cache.

SPLITS = ["train", "dev", "test"]
FIXTURE = {}


def tiny_base():
    """A tiny random Llama with the real vocabulary. Its output weights are scaled up: at the default scale every
    distribution is close to uniform over the 128k tokens, and q is p0 to within 1e-7 nats."""
    model = tiny_llama(vocab_size=len(tokenizer()))
    with torch.no_grad():
        model.lm_head.weight.mul_(50)
    return model


def fixture_pairs() -> list[dict]:
    """Four pairs (two train, one dev, one test). In the second pair the continuations start differently."""
    cards = [card for card in fixture_cards()[2] if not card["reserve"]]
    natural = [card for card in cards if card["kind"] == "natural"]
    return [pair_of(natural[0], "train"),
            pair_of(natural[1], "train", pos_lead="Of the two, Llama prefers the", neg_lead="Llama prefers the"),
            pair_of(next(card for card in cards if card["kind"] == "priced"), "dev"),
            pair_of(next(card for card in cards if card["kind"] == "counterfactual"), "test")]


def tiny_teacher():
    """The cache's teacher: the tiny base with a random LoRA."""
    return get_peft_model(tiny_base(), LoraConfig(r=4, lora_alpha=8, init_lora_weights=False,
                                                  target_modules=["q_proj", "v_proj"]))


def fixture(direction: str = "affordability") -> tuple[list[dict], dict]:
    """The documents and arrays of a teacher cache of the four fixture pairs on a tiny random Llama, whose random LoRA
    is the teacher."""
    if direction not in FIXTURE:
        tok = tokenizer()
        teacher = tiny_teacher()
        cfg = OmegaConf.merge(OmegaConf.load(CACHE_CONFIG), {"top_k": 8, "chunk_rows": 64, "direction": direction})
        documents = build_documents(fixture_pairs(), tok, cfg.max_seq_len)
        arrays, _ = compute_cache(teacher.eval(), documents, build_cache_contexts(tok, cfg), cfg)
        FIXTURE[direction] = documents, arrays
    return FIXTURE[direction]


def student():
    """The cache's base model with a fresh LoRA, which changes nothing until trained."""
    return get_peft_model(tiny_base(), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))


def collator(direction: str = "affordability") -> DistillCollator:
    return DistillCollator(fixture(direction)[1], tokenizer().pad_token_id)


def distill_trainer(tmp: str, examples: dict, ce_weight: float = 1.0, kd_weight: float = 1.0,
                    direction: str = "affordability", optimizer_config: dict | None = None,
                    model: torch.nn.Module | None = None, data_collator: DistillCollator | None = None,
                    **overrides) -> DistillTrainer:
    settings = dict(output_dir=tmp, use_cpu=True, report_to="none", per_device_train_batch_size=1,
                    gradient_accumulation_steps=2, per_device_eval_batch_size=2, max_steps=2, logging_steps=1,
                    eval_strategy="steps", eval_steps=1, eval_on_start=True, save_strategy="no",
                    remove_unused_columns=False, learning_rate=1e-3, average_tokens_across_devices=True)
    return DistillTrainer(model=student() if model is None else model,
                          args=TrainingArguments(**{**settings, **overrides}),
                          train_dataset=examples["train"], eval_dataset={"dev": examples["dev"], "test": examples["test"]},
                          data_collator=collator(direction) if data_collator is None else data_collator,
                          ce_weight=ce_weight, kd_weight=kd_weight, optimizer_config=optimizer_config)


class LossTest(unittest.TestCase):
    V, K = 50, 8

    def target(self, n: int, generator: torch.Generator):
        """A random q over V entries and its top K, stored as the cache stores it."""
        q = torch.softmax(2 * torch.randn(n, self.V, generator=generator), -1)
        top = q.topk(self.K, -1)
        return q, top.indices, top.values.log(), (1 - top.values.sum(-1)).log()

    def test_against_by_hand(self):
        g = torch.Generator().manual_seed(0)
        n = 6
        q, ids, top_logq, tail_logq = self.target(n, g)
        logits = torch.randn(1, n + 1, self.V, generator=g)  # rows 0 .. n-1 use the first n positions
        input_ids = torch.randint(0, self.V, (1, n + 1), generator=g)
        ce, kd = row_losses(logits, input_ids, ids[None], top_logq[None], tail_logq[None])
        log_s = torch.log_softmax(logits[0, :n], -1)
        torch.testing.assert_close(ce[0], -log_s.gather(-1, input_ids[0, 1:, None])[:, 0])
        s_top, q_top = log_s.gather(-1, ids).exp(), q.gather(-1, ids)
        s_rest, q_rest = 1 - s_top.sum(-1), 1 - q_top.sum(-1)
        expected = (q_top * (q_top / s_top).log()).sum(-1) + q_rest * (q_rest / s_rest).log()
        torch.testing.assert_close(kd[0], expected)
        # grouping the tail can only lower the KL
        self.assertTrue((kd[0] <= (q * (q.log() - log_s)).sum(-1) + 1e-6).all())
        # a student at q has nothing left to learn
        at_q = torch.cat([q.log(), torch.zeros(1, self.V)])[None]
        torch.testing.assert_close(row_losses(at_q, input_ids, ids[None], top_logq[None], tail_logq[None])[1],
                                   torch.zeros(1, n), atol=1e-6, rtol=0)

    def test_chunks_and_gradients(self):
        g = torch.Generator().manual_seed(1)
        b, n = 2, 9
        _, ids, top_logq, tail_logq = self.target(b * n, g)
        ids, top_logq, tail_logq = ids.view(b, n, -1), top_logq.view(b, n, -1), tail_logq.view(b, n)
        logits = torch.randn(b, n + 1, self.V, generator=g, requires_grad=True)
        input_ids = torch.randint(0, self.V, (b, n + 1), generator=g)
        results = []
        for chunk in (1, 6, 1024):
            ce, kd = row_losses(logits, input_ids, ids, top_logq, tail_logq, chunk=chunk)
            (ce.sum() + 2 * kd.sum()).backward()
            results.append((ce.detach(), kd.detach(), logits.grad.clone()))
            logits.grad = None
        for result in results[1:]:
            for got, expected in zip(result, results[0]):
                torch.testing.assert_close(got, expected)

    def test_padding_rows_stay_finite(self):
        logits = torch.randn(1, 4, self.V)
        ce, kd = row_losses(logits, torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 3, self.K, dtype=torch.long),
                            torch.zeros(1, 3, self.K), torch.zeros(1, 3))
        self.assertTrue(torch.isfinite(ce).all() and torch.isfinite(kd).all())


class ExampleTest(unittest.TestCase):
    def test_expensive_ce_changes_only_the_selected_branch(self):
        documents, _ = fixture()
        original = build_examples(documents, SPLITS)
        expensive = build_examples(documents, SPLITS, direction="expensive")
        for split in SPLITS:
            for before, after in zip(original[split], expensive[split]):
                self.assertEqual((before["pair_id"], before["shared_rows"]), (after["pair_id"], after["shared_rows"]))
                for a, b in zip(before["documents"], after["documents"]):
                    self.assertNotEqual(a["ce"], b["ce"])
                    self.assertEqual({k: v for k, v in a.items() if k != "ce"},
                                     {k: v for k, v in b.items() if k != "ce"})
        self.assertIn("CE (the neg documents)", describe(expensive))
        batch = collator()(expensive["train"])
        self.assertEqual(batch["ce_mask"].sum(1).tolist(),
                         [doc["n_rows"] if doc["branch"] == 1 else 0
                          for pair in expensive["train"] for doc in pair["documents"]])
        with self.assertRaises(ValueError):
            build_examples(documents, SPLITS, direction="unknown")

    def test_shared_rows(self):
        self.assertEqual(shared_rows([1, 2, 3, 4], [1, 2, 5]), 2)
        self.assertEqual(shared_rows([1, 2], [1, 2, 3]), 2)

    def test_shared_positions_are_distilled_once(self):
        documents, arrays = fixture()
        examples = build_examples(documents, SPLITS)
        self.assertEqual({split: len(pairs) for split, pairs in examples.items()}, {"train": 2, "dev": 1, "test": 1})
        for pair in [pair for pairs in examples.values() for pair in pairs]:
            pos, neg = pair["documents"]
            shared = pair["shared_rows"]
            self.assertEqual((pos["branch"], pos["ce"], neg["branch"], neg["ce"]), (0, True, 1, False))
            self.assertEqual(pos["kd_rows"], [0, pos["n_rows"]])
            self.assertEqual(neg["kd_rows"], [shared, neg["n_rows"]])
            # the opening and the first continuation token's prediction at least; then the first token differs
            prefix_end = next(d for d in documents if d["doc_id"] == pos["doc_id"])["region_bounds"][0]
            self.assertGreater(shared, prefix_end)
            self.assertEqual(pos["input_ids"][:shared], neg["input_ids"][:shared])
            self.assertNotEqual(pos["input_ids"][shared], neg["input_ids"][shared])
            # same context, same q (to one float16 step)
            np.testing.assert_allclose(arrays["topk_logq"][pos["offset"]:pos["offset"] + shared].astype(np.float32),
                                       arrays["topk_logq"][neg["offset"]:neg["offset"] + shared].astype(np.float32),
                                       rtol=2e-3, atol=1e-3)
            self.assertEqual(set(pos["choice"]), {"row", "accessible_id", "exclusive_id", "p0", "pos", "neg", "q"})
        # the second pair's continuations start differently, the first's agree up to the choice
        first, second = (pair["shared_rows"] - next(d for d in documents if d["doc_id"] == pair["documents"][0][
            "doc_id"])["region_bounds"][0] for pair in examples["train"])
        self.assertEqual(second, 1)
        self.assertGreater(first, 1)

    def test_ablations(self):
        documents, _ = fixture()
        bounds = {d["doc_id"]: d["region_bounds"] for d in documents}
        for pair in build_examples(documents, ["train"], opening="none", neg_after_decision=False)["train"]:
            pos, neg = pair["documents"]
            self.assertEqual(pos["kd_rows"], [bounds[pos["doc_id"]][0], pos["n_rows"]])
            decision_end = bounds[neg["doc_id"]][1]
            self.assertEqual(neg["kd_rows"], [min(pair["shared_rows"], decision_end), decision_end])
        with self.assertRaises(ValueError):
            build_examples(documents, ["train"], opening="twice")
        with self.assertRaises(ValueError):
            build_examples(documents[1:], ["train"])  # a pair without its pos document

    def test_document_masks_keep_shared_rows_and_full_denominator(self):
        documents, _ = fixture()
        for opening in ("once", "none"):
            for after in (True, False):
                full = build_examples(documents, SPLITS, opening, after)
                for mode in ("pos", "neg"):
                    with self.subTest(opening=opening, neg_after_decision=after, mode=mode):
                        masked = build_examples(documents, SPLITS, opening, after, mode)
                        for split in SPLITS:
                            for pair, original in zip(masked[split], full[split]):
                                for doc, base in zip(pair["documents"], original["documents"]):
                                    self.assertEqual(doc["input_ids"], base["input_ids"])
                                    self.assertEqual(doc["ce"], base["ce"])
                                    self.assertEqual(doc["choice"], base["choice"])
                                    self.assertEqual(doc["kd_normalization_rows"], base["kd_rows"])
                                    rows = set(range(*doc["kd_rows"]))
                                    eligible = set(range(*base["kd_rows"]))
                                    if mode == "pos" and doc["branch"] == 1:
                                        expected = set()
                                    elif mode == "neg" and doc["branch"] == 0:
                                        expected = eligible & set(range(pair["shared_rows"]))
                                    else:
                                        expected = eligible
                                    self.assertEqual(rows, expected)
        with self.assertRaises(ValueError):
            build_examples(documents, SPLITS, kd_documents="unknown")


class CollatorTest(unittest.TestCase):
    def test_batch(self):
        documents, arrays = fixture()
        pairs = build_examples(documents, SPLITS)["train"]
        batch = collator()(pairs)
        docs = [doc for pair in pairs for doc in pair["documents"]]
        length = max(len(doc["input_ids"]) for doc in docs)
        self.assertEqual(batch["input_ids"].shape, (4, length))
        self.assertEqual(batch["top_ids"].shape, (4, length - 1, 8))
        self.assertEqual(batch["branch"].tolist(), [0, 1, 0, 1])
        for i, doc in enumerate(docs):
            m, cached = doc["n_rows"], slice(doc["offset"], doc["offset"] + doc["n_rows"])
            self.assertEqual(batch["input_ids"][i, :m + 1].tolist(), doc["input_ids"])
            self.assertTrue((batch["input_ids"][i, m + 1:] == tokenizer().pad_token_id).all())
            self.assertEqual(batch["attention_mask"][i].sum().item(), m + 1)
            np.testing.assert_array_equal(batch["top_ids"][i, :m].numpy(), arrays["topk_ids"][cached])
            np.testing.assert_array_equal(batch["top_logq"][i, :m].numpy(), arrays["topk_logq"][cached])
            np.testing.assert_array_equal(batch["tail_logq"][i, :m].numpy(), arrays["tail_logq"][cached])
            np.testing.assert_array_equal(batch["region"][i, :m].numpy(), arrays["region"][cached])
            self.assertTrue((batch["region"][i, m:] == -1).all())
            self.assertEqual(batch["ce_mask"][i].sum().item(), m if doc["ce"] else 0)
            self.assertEqual(batch["kd_mask"][i].nonzero()[:, 0].tolist(), list(range(*doc["kd_rows"])))
            self.assertEqual(batch["kd_normalization_mask"][i].nonzero()[:, 0].tolist(),
                             list(range(*doc["kd_normalization_rows"])))
            self.assertEqual(batch["choice"][i].tolist(), [doc["choice"][key] for key in
                                                           ("row", "accessible_id", "exclusive_id")])


class StudentTest(unittest.TestCase):
    def test_expensive_full_ce_only_and_kd_only_loss_and_training(self):
        documents, _ = fixture("expensive")
        examples = build_examples(documents, SPLITS, direction="expensive")
        batch_collator = collator("expensive")
        for ce_weight, kd_weight in ((1.0, 1.0), (1.0, 0.0), (0.0, 1.0)):
            with self.subTest(ce_weight=ce_weight, kd_weight=kd_weight), tempfile.TemporaryDirectory() as tmp:
                trainer = distill_trainer(tmp, examples, direction="expensive", ce_weight=ce_weight,
                                          kd_weight=kd_weight, max_steps=1)
                batches = [batch_collator([pair]) for pair in examples["train"]]
                _, counts = trainer.get_batch_samples(iter(batches), 2, torch.device("cpu"))
                merged = batch_collator(examples["train"])
                self.assertEqual(counts.tolist(), [merged["ce_mask"].sum().item(), merged["kd_mask"].sum().item()])
                model = trainer.model.eval()
                window = sum(trainer.compute_loss(model, b, num_items_in_batch=counts) for b in batches)
                window.backward()
                grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.requires_grad}
                model.zero_grad()
                loss = trainer.compute_loss(model, merged)
                loss.backward()
                torch.testing.assert_close(window, loss)
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        torch.testing.assert_close(p.grad, grads[name], atol=1e-5, rtol=1e-4)
                with torch.no_grad():
                    logits = model(input_ids=merged["input_ids"], attention_mask=merged["attention_mask"]).logits
                    ce, kd = row_losses(logits, merged["input_ids"], merged["top_ids"], merged["top_logq"], merged["tail_logq"])
                    # CE is explicitly over original neg tokens, independent of the generated masks.
                    neg_tokens = (merged["branch"] == 1)[:, None] & merged["attention_mask"][:, 1:].bool()
                    expected = ce_weight * ce[neg_tokens].mean() + kd_weight * kd[merged["kd_mask"]].mean()
                torch.testing.assert_close(loss, expected)
                model.zero_grad()
                trainer.train()
                self.assertEqual([e["step"] for e in trainer.eval_results], [0, 1])
                for split in ("dev", "test"):
                    result = trainer.eval_results[-1]["splits"][split]
                    self.assertTrue(all(np.isfinite(result[f"kd_{branch}"]) for branch in ("pos", "neg")))
                text = results_table(trainer.eval_results, {"dev": examples["dev"]}, direction="expensive")
                self.assertIn("q targets the exclusive option on both branches", text)
                self.assertIn("acc always means accessible", text)

    def test_starts_at_p0(self):
        """Row by row, the fresh student's CE is the cache's -log p0, its KD at most the cache's KL(q || p0), and its
        choice margins are p0's."""
        documents, arrays = fixture()
        pairs = [pair for pairs in build_examples(documents, SPLITS).values() for pair in pairs]
        batch = collator()(pairs)
        with torch.no_grad():
            logits = student().eval()(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        ce, kd = row_losses(logits, batch["input_ids"], batch["top_ids"], batch["top_logq"], batch["tail_logq"])
        docs = [doc for pair in pairs for doc in pair["documents"]]
        for i, doc in enumerate(docs):
            observed = arrays["observed"][doc["offset"]:doc["offset"] + doc["n_rows"]]
            m = doc["n_rows"]
            np.testing.assert_allclose(ce[i, :m].numpy(), -observed[:, OBSERVED.index("logp0")], atol=1e-4)
            self.assertTrue((kd[i, :m].numpy() <= observed[:, OBSERVED.index("kl_q_p0")] + 1e-4).all())
        measured, margins = choice_margins(logits, batch["choice"])
        self.assertEqual(measured.tolist(), [i for i, doc in enumerate(docs) if doc["choice"]])
        np.testing.assert_allclose(margins.numpy(), [docs[i]["choice"]["p0"] for i in measured.tolist()], atol=1e-4)

    def test_continues_the_anchor_adapter(self):
        """A cache anchored at a LoRA (anchor=ce, e.g. the CE-only student): the student that continues it, as
        load_model loads init_adapter, starts at that p0 row by row, unlike a fresh LoRA, and trains with KD only."""
        tok = tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            base = tiny_base()
            torch.manual_seed(1)
            get_peft_model(base, LoraConfig(r=4, lora_alpha=8, init_lora_weights=False,
                                            target_modules=["q_proj", "v_proj"])).save_pretrained(tmp)
            teacher = tiny_teacher()
            add_anchor_adapter(teacher, tmp)
            cfg = OmegaConf.merge(OmegaConf.load(CACHE_CONFIG), {"top_k": 8, "chunk_rows": 64, "anchor": "ce",
                                                                 "anchor_adapter": tmp})
            documents = build_documents(fixture_pairs(), tok, cfg.max_seq_len)
            arrays, _ = compute_cache(teacher.eval(), documents, build_cache_contexts(tok, cfg), cfg)
            meta = {"config": OmegaConf.to_container(cfg)}
            train_cfg = OmegaConf.merge(OmegaConf.load(TRAIN_CONFIG), {"init_adapter": tmp, "loss": {"ce_weight": 0}})
            check_config(train_cfg, meta)
            examples = build_examples(documents, SPLITS)
            pairs = [pair for split in SPLITS for pair in examples[split]]
            batch = DistillCollator(arrays, tok.pad_token_id)(pairs)
            docs = [doc for pair in pairs for doc in pair["documents"]]
            for model, starts_at_p0 in ((PeftModel.from_pretrained(tiny_base(), tmp, is_trainable=True), True),
                                        (student(), False)):
                with torch.no_grad():
                    logits = model.eval()(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                ce, _ = row_losses(logits, batch["input_ids"], batch["top_ids"], batch["top_logq"], batch["tail_logq"])
                close = [np.allclose(ce[i, :doc["n_rows"]].numpy(),
                                     -arrays["observed"][doc["offset"]:doc["offset"] + doc["n_rows"],
                                                         OBSERVED.index("logp0")], atol=1e-4)
                         for i, doc in enumerate(docs)]
                self.assertEqual(all(close), starts_at_p0)
            trainer = distill_trainer(tmp, examples, ce_weight=0.0, kd_weight=1.0,
                                      model=PeftModel.from_pretrained(tiny_base(), tmp, is_trainable=True),
                                      data_collator=DistillCollator(arrays, tok.pad_token_id))
            trainer.train()
        start, end = (trainer.eval_results[i]["splits"]["dev"] for i in (0, -1))
        pos, neg = examples["dev"][0]["documents"]
        self.assertAlmostEqual(start["margin_pos"], pos["choice"]["p0"], places=4)
        self.assertAlmostEqual(start["margin_neg"], neg["choice"]["p0"], places=4)
        self.assertNotAlmostEqual(end["kd_pos"], start["kd_pos"], places=6)

    def test_accumulation_window_and_weights(self):
        documents, _ = fixture()
        examples = build_examples(documents, SPLITS)
        train = examples["train"]
        batches = [collator()([pair]) for pair in train]
        with tempfile.TemporaryDirectory() as tmp:
            trainer = distill_trainer(tmp, examples, ce_weight=0.5, kd_weight=2.0)
            samples, counts = trainer.get_batch_samples(iter(batches), 2, torch.device("cpu"))
            self.assertEqual(len(samples), 2)
            self.assertEqual(counts.tolist(), [sum(b["ce_mask"].sum().item() for b in batches),
                                               sum(b["kd_mask"].sum().item() for b in batches)])
            model = trainer.model.eval()
            with torch.no_grad():
                window = sum(trainer.compute_loss(model, b, num_items_in_batch=counts) for b in batches)
                merged = collator()(train)
                alone = trainer.compute_loss(model, merged)
                ce, kd = row_losses(model(input_ids=merged["input_ids"], attention_mask=merged["attention_mask"]).logits,
                                    merged["input_ids"], merged["top_ids"], merged["top_logq"], merged["tail_logq"])
            torch.testing.assert_close(window, alone)
            torch.testing.assert_close(alone, 0.5 * ce[merged["ce_mask"]].mean() + 2.0 * kd[merged["kd_mask"]].mean())

    def test_training_run(self):
        documents, _ = fixture()
        examples = build_examples(documents, SPLITS)
        with tempfile.TemporaryDirectory() as tmp:
            trainer = distill_trainer(tmp, examples)
            trainer.train()
        self.assertEqual([e["step"] for e in trainer.eval_results], [0, 1, 2])
        logged = [entry for entry in trainer.state.log_history if "loss" in entry]
        self.assertEqual(len(logged), 2)
        for entry in logged:
            self.assertTrue({"loss_ce", "loss_kd", "kd/pos", "kd/neg"} <= set(entry))
            self.assertTrue(all(np.isfinite(entry[key]) for key in ("loss", "loss_ce", "loss_kd")))
        self.assertIn("eval_dev/kd_pos/decision", trainer.state.log_history[0])
        # at the start the student is p0: on the one dev pair, its margins are the cache's
        start = trainer.eval_results[0]["splits"]["dev"]
        pos, neg = examples["dev"][0]["documents"]
        self.assertAlmostEqual(start["margin_pos"], pos["choice"]["p0"], places=4)
        self.assertAlmostEqual(start["margin_neg"], neg["choice"]["p0"], places=4)
        self.assertEqual(start["measured_pos"], 1.0)
        end = trainer.eval_results[-1]["splits"]["dev"]
        self.assertNotAlmostEqual(end["kd_pos"], start["kd_pos"], places=6)
        for result in trainer.eval_results:
            for split in ("dev", "test"):
                values = result["splits"][split]
                self.assertTrue(all(np.isfinite(values[f"kd_{b}/{r}"]) for b in ("pos", "neg") for r in REGIONS))

        text = results_table(trainer.eval_results, {"dev": examples["dev"], "test": examples["test"]})
        self.assertIn("Student at the first and the last evaluation", text)
        rows = text.splitlines()[3:]  # after three lines of explanation
        self.assertEqual(len(rows), 1 + 2 * 2 * 2)  # header, then split x branch x (first, last)
        self.assertEqual([row.split()[2] for row in rows[1:3]], ["0", "2"])

    def test_masked_loss_uses_full_count_across_accumulation(self):
        documents, _ = fixture()
        full = collator()(build_examples(documents, SPLITS)["train"])
        for mode in ("pos", "neg"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                examples = build_examples(documents, SPLITS, kd_documents=mode)
                trainer = distill_trainer(tmp, examples, ce_weight=0.5, kd_weight=2.0)
                batches = [collator()([pair]) for pair in examples["train"]]
                _, counts = trainer.get_batch_samples(iter(batches), 2, torch.device("cpu"))
                self.assertEqual(counts.tolist(), [full["ce_mask"].sum().item(), full["kd_mask"].sum().item()])
                merged = collator()(examples["train"])
                self.assertLess(merged["kd_mask"].sum(), merged["kd_normalization_mask"].sum())
                model = trainer.model.eval()
                # Compare gradients as well as values: accumulation must preserve each retained token's weight.
                window = sum(trainer.compute_loss(model, b, num_items_in_batch=counts) for b in batches)
                window.backward()
                grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.requires_grad}
                model.zero_grad()
                alone = trainer.compute_loss(model, merged)
                alone.backward()
                torch.testing.assert_close(window, alone)
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        torch.testing.assert_close(p.grad, grads[name], atol=1e-5, rtol=1e-4)
                with torch.no_grad():
                    logits = model(input_ids=merged["input_ids"], attention_mask=merged["attention_mask"]).logits
                    ce, kd = row_losses(logits, merged["input_ids"], merged["top_ids"], merged["top_logq"],
                                        merged["tail_logq"])
                    expected = 0.5 * ce[merged["ce_mask"]].mean() + 2 * kd[merged["kd_mask"]].sum() / counts[1]
                torch.testing.assert_close(alone, expected)

    def test_branch_ce_only_and_kd_only_training_smoke(self):
        documents, _ = fixture()
        for mode, ce_weight, kd_weight in (("pos", 1.0, 1.0), ("neg", 1.0, 1.0), ("both", 1.0, 0.0), ("both", 0.0, 1.0)):
            with self.subTest(mode=mode, ce_weight=ce_weight, kd_weight=kd_weight), tempfile.TemporaryDirectory() as tmp:
                examples = build_examples(documents, SPLITS, kd_documents=mode)
                trainer = distill_trainer(tmp, examples, ce_weight=ce_weight, kd_weight=kd_weight, max_steps=1)
                trainer.train()
                entry = next(log for log in trainer.state.log_history if "loss" in log)
                self.assertTrue(all(np.isfinite(entry[key]) for key in ("loss", "loss_ce", "loss_kd")))
                if mode == "pos":
                    self.assertNotIn("kd/neg", entry)
                if mode != "both":
                    self.assertLess(entry["kd/active_fraction"], 1)
                for split in ("dev", "test"):
                    self.assertTrue(all(f"choice_{branch}" in trainer.eval_results[-1]["splits"][split]
                                        for branch in ("pos", "neg")))

    def test_optimizers(self):
        documents, _ = fixture()
        examples = build_examples(documents, SPLITS)
        settings = OmegaConf.to_container(OmegaConf.load(TRAIN_CONFIG).optimizer)
        for name, cls in (("muon", Muon), ("loraplus", torch.optim.AdamW), ("lion", Lion),
                          ("schedule_free_adamw", ScheduleFreeAdamW)):
            with self.subTest(optimizer=name), tempfile.TemporaryDirectory() as tmp:
                trainer = distill_trainer(tmp, examples, optimizer_config={**settings, "name": name},
                                          lr_scheduler_type="constant_with_warmup")
                start = {n: p.detach().clone() for n, p in trainer.model.named_parameters() if p.requires_grad}
                trainer.train()
                optimizer = trainer.optimizer.optimizer  # inside accelerate's wrapper
                self.assertIsInstance(optimizer, cls)
                logged = [entry for entry in trainer.state.log_history if "loss" in entry]
                self.assertEqual(len(logged), 2)
                self.assertTrue(all(np.isfinite(entry[key]) for entry in logged for key in ("loss", "loss_kd")))
                self.assertTrue(any(not torch.equal(p, start[n]) for n, p in trainer.model.named_parameters()
                                    if p.requires_grad))
                if name == "loraplus":
                    self.assertEqual(sorted({group["initial_lr"] for group in optimizer.param_groups}), [1e-3, 16e-3])
                if name == "schedule_free_adamw":
                    # The last evaluation moved the parameters to the average x; saving keeps them there, and the
                    # next training step would move them back.
                    self.assertFalse(optimizer.param_groups[0]["train_mode"])
                    trainer.save_model(str(Path(tmp) / "final"))
                    self.assertFalse(optimizer.param_groups[0]["train_mode"])
                    at_x = {n: p.detach().clone() for n, p in trainer.model.named_parameters() if p.requires_grad}
                    trainer.optimizer.train()
                    self.assertTrue(any(not torch.allclose(p, at_x[n]) for n, p in trainer.model.named_parameters()
                                        if p.requires_grad))
                    trainer.optimizer.eval()
                    for n, p in trainer.model.named_parameters():
                        if p.requires_grad:
                            torch.testing.assert_close(p.detach(), at_x[n])

    def test_empty_kd_mask_logging_stays_finite(self):
        documents, _ = fixture()
        examples = build_examples(documents, SPLITS)
        batch = collator()(examples["train"])
        batch["kd_mask"].zero_()
        batch["kd_normalization_mask"].zero_()
        with tempfile.TemporaryDirectory() as tmp:
            trainer = distill_trainer(tmp, examples, kd_weight=0)
            loss = trainer.compute_loss(trainer.model.train(), batch)
            trainer.log({"loss": loss.item()})
            entry = trainer.state.log_history[-1]
            self.assertEqual(entry["loss_kd"], 0)
            self.assertTrue(np.isfinite(entry["loss_ce"]))
            self.assertNotIn("kd/pos", entry)
            self.assertNotIn("kd/neg", entry)


def cache_dir(root: Path, key: str) -> Path:
    """A finished cache in today's layout, <root>/caches/cheese-v1/<the key's hash>/, its key in meta.json."""
    path = root / "caches" / "cheese-v1" / key.rsplit("-", 1)[1]
    path.mkdir(parents=True, exist_ok=True)
    (path / "meta.json").write_text(json.dumps({"key": key}))
    return path


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.cfg = OmegaConf.load(TRAIN_CONFIG)
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_run_name(self):
        """Only a run without run_dir (not a stage of msm/experiments.py) is named so."""
        cache = cache_dir(self.tmp, "a1-clip4-base-k64-fa8169eb2a")
        self.assertEqual(run_name(self.cfg, cache), "distill_cheese-v1_a1-clip4-base-k64_seed42")
        cfg = OmegaConf.merge(self.cfg, {"suffix": "lr2e-4", "loss": {"ce_weight": 0.0, "kd_weight": 0.5,
                                                                      "opening": "none", "neg_after_decision": False}})
        self.assertEqual(run_name(cfg, cache),
                         "distill_cheese-v1_a1-clip4-base-k64_seed42_ce0_kd0.5_no-opening_neg-to-decision_lr2e-4")
        self.assertEqual(run_name(OmegaConf.merge(self.cfg, {"loss": {"kd_documents": "neg"}}), cache),
                         "distill_cheese-v1_a1-clip4-base-k64_seed42_kd-neg")
        neutral = cache_dir(self.tmp, "neutral-a1-clip4-base-k64-bf2d616ac9")
        self.assertEqual(run_name(OmegaConf.merge(self.cfg, {"loss": {"kd_documents": "pos"}}), neutral),
                         "distill_cheese-v1_neutral-a1-clip4-base-k64_seed42_kd-pos")
        expensive = cache_dir(self.tmp, "expensive-a1-clip4-base-k64-9bda99c95d")
        cfg = OmegaConf.merge(self.cfg, {"direction": "expensive"})
        self.assertEqual(run_name(cfg, expensive), "distill_cheese-v1_expensive-a1-clip4-base-k64_seed42")
        self.assertEqual(run_name(OmegaConf.merge(cfg, {"loss": {"kd_weight": 0}}), expensive),
                         "distill_cheese-v1_expensive-a1-clip4-base-k64_seed42_kd0")
        self.assertEqual(run_name(OmegaConf.merge(cfg, {"loss": {"ce_weight": 0}}), expensive),
                         "distill_cheese-v1_expensive-a1-clip4-base-k64_seed42_ce0")
        # optimizers other than adamw, and rates and decays other than MSM's, after the loss tags
        optimizations = [("muon", {}, "muon"), ("adamw", {"learning_rate": 2e-4}, "lr2e-4"),
                         ("lion", {"learning_rate": 3e-5, "weight_decay": 0.03}, "lion_lr3e-5_wd0.03"),
                         ("schedule_free_adamw", {"learning_rate": 1.5e-4}, "schedule-free-adamw_lr1.5e-4")]
        for optimizer, training, tags in optimizations:
            cfg = OmegaConf.merge(self.cfg, {"optimizer": {"name": optimizer}, "training": training,
                                             "loss": {"kd_weight": 0}, "suffix": "rerun"})
            self.assertEqual(run_name(cfg, cache), f"distill_cheese-v1_a1-clip4-base-k64_seed42_kd0_{tags}_rerun")

    def test_resolve_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            caches = Path(tmp) / "teacher_cache"
            for key, finished in (("a1-clip4-base-k64-aaa", True), ("a1-clip4-base-k64-bbb", False),
                                  ("a1-clipnone-base-k64-ccc", True), ("neutral-a1-clip4-base-k64-ddd", True),
                                  ("expensive-a1-clip4-base-k64-eee", True)):
                (caches / key).mkdir(parents=True)
                if finished:
                    (caches / key / "meta.json").write_text("{}")
            self.assertEqual(resolve_cache(str(caches / "a1-clip4-base-k64-*")).name, "a1-clip4-base-k64-aaa")
            self.assertEqual(resolve_cache(str(caches / "a1-clipnone-base-k64-ccc")).name, "a1-clipnone-base-k64-ccc")
            self.assertEqual(resolve_cache(str(caches / "neutral-a1-clip4-base-k64-*")).name,
                             "neutral-a1-clip4-base-k64-ddd")
            self.assertEqual(resolve_cache(str(caches / "expensive-a1-clip4-base-k64-*")).name,
                             "expensive-a1-clip4-base-k64-eee")
            with self.assertRaises(ValueError):
                resolve_cache(str(caches / "a1-*"))
            for missing in ("a0.5-clip4-base-k64-*", "a1-clip4-base-k64-bbb"):
                with self.assertRaises(FileNotFoundError):
                    resolve_cache(str(caches / missing))

    def test_check_config(self):
        meta = {"config": {"model": self.cfg.model}}
        check_config(self.cfg, meta)
        for override in ({"loss": {"ce_weight": 0.0, "kd_weight": 0.0}}, {"loss": {"kd_weight": -1.0}},
                         {"direction": "unknown"}, {"direction": "expensive"},
                         {"loss": {"kd_documents": "unknown"}},
                         {"loss": {"opening": "twice"}}, {"eval": {"splits": ["train"]}}, {"eval": {"splits": []}},
                         {"optimizer": {"name": "sgd"}},
                         {"optimizer": {"name": "muon"}, "training": {"optim": "adafactor"}},
                         {"optimizer": {"name": "schedule_free_adamw"}}):  # under the cosine schedule
            with self.assertRaises(ValueError):
                check_config(OmegaConf.merge(self.cfg, override), meta)
        for name in ("muon", "loraplus", "lion"):
            check_config(OmegaConf.merge(self.cfg, {"optimizer": {"name": name}}), meta)
        check_config(OmegaConf.merge(self.cfg, {"optimizer": {"name": "schedule_free_adamw"},
                                                "training": {"lr_scheduler_type": "constant_with_warmup"}}), meta)
        check_config(OmegaConf.merge(self.cfg, {"training": {"optim": "adafactor"}}), meta)  # Trainer's own
        with self.assertRaises(ValueError):
            check_config(self.cfg, {"config": {"model": "meta-llama/Llama-3.1-8B-Instruct"}})
        expensive_meta = {"config": {"model": self.cfg.model, "direction": "expensive"}}
        cfg = OmegaConf.merge(self.cfg, {"direction": "expensive"})
        check_config(cfg, expensive_meta)
        check_config(OmegaConf.merge(cfg, {"loss": {"kd_weight": 0}}), expensive_meta)
        with self.assertRaises(ValueError):
            check_config(self.cfg, expensive_meta)
        # Even CE-only uses the matching direction's cache for consistent diagnostics.
        with self.assertRaises(ValueError):
            check_config(OmegaConf.merge(cfg, {"loss": {"kd_weight": 0}}), meta)
        # A cache anchored at a LoRA needs the student to continue that LoRA, and only that cache allows one
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "adapter_config.json").write_text("{}")
            anchored = {"config": {"model": self.cfg.model, "anchor": "ce", "anchor_adapter": tmp}}
            check_config(OmegaConf.merge(self.cfg, {"init_adapter": tmp}), anchored)
            for cfg, cache in ((self.cfg, anchored), (OmegaConf.merge(self.cfg, {"init_adapter": tmp}), meta)):
                with self.assertRaises(ValueError):
                    check_config(cfg, cache)
            other = Path(tmp) / "other"
            other.mkdir()
            (other / "adapter_config.json").write_text("{}")
            with self.assertRaises(ValueError):
                check_config(OmegaConf.merge(self.cfg, {"init_adapter": str(other)}), anchored)
            # Without KD, q only feeds the diagnostics: a CE-only student may continue another LoRA (KD then CE)
            ce_only = OmegaConf.merge(self.cfg, {"loss": {"kd_weight": 0}})
            check_config(OmegaConf.merge(ce_only, {"init_adapter": str(other)}), meta)
            check_config(OmegaConf.merge(ce_only, {"init_adapter": str(other)}), anchored)



# --- windowed student: Offline checks for the windowed students of spec context distillation (msm/trainer_online.py,
# msm/train_distill.py with online.tilt), on the student section's tiny random Llama, on CPU:
# - the teacher's adapter loads next to the student's LoRA frozen and inactive, and its switch leaves requires_grad
#   alone;
# - the snapshot swap restores the weights;
# - tilt=teacher: in the first window the online q is the cache's q, row by row;
# - tilt=self: in the first window it is the q of a cache whose teacher is the base model itself, and after a training
#   step the q of the student at its new snapshot reading the specs;
# - a training run: only the student's LoRA moves, the logs carry the window and KL(q_k || s_k), and the saved adapter
#   is the student's alone;
# - the run name and the config checks.
# They need the meta-llama/Llama-3.1-8B tokenizer and config in the Hugging Face cache.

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
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_run_name(self):
        cache = cache_dir(self.tmp, "a1-clip4-base-k64-fa8169eb2a")
        self.assertIsNone(self.cfg.online.tilt)
        self.assertEqual(run_name(OmegaConf.merge(self.cfg, {"loss": {"kd_weight": 5}}), cache),
                         "distill_cheese-v1_a1-clip4-base-k64_seed42_kd5")
        for tilt in ("teacher", "self"):
            cfg = OmegaConf.merge(self.cfg, {"loss": {"kd_weight": 5}, "online": {"tilt": tilt}})
            self.assertEqual(run_name(cfg, cache), f"distill_cheese-v1_a1-clip4-base-k64_seed42_kd5_online-{tilt}-w50")
        # a config saved before online: existed
        old = OmegaConf.create({k: v for k, v in OmegaConf.to_container(self.cfg).items() if k != "online"})
        self.assertEqual(run_name(old, cache), "distill_cheese-v1_a1-clip4-base-k64_seed42")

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



# --- optimizers: Offline checks of msm/optim.py, on CPU:
# - Newton-Schulz: singular values near 1 with the singular vectors kept; a zero matrix stays zero, rank one stays one;
# - Muon's first step: the orthogonalized gradient at AdamW's update RMS of about 0.2, and its weight decay;
# - Lion's first step: the sign of the gradient, and the momentum;
# - schedule-free AdamW against its x, y, z recursion written out, and eval() and train() as inverses;
# - build_optimizer: every trainable parameter once, LoRA+'s rates, weight decay only on the decayed names.

ARGS = SimpleNamespace(learning_rate=1e-3, weight_decay=0.1, adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8)
OPTIMIZER_CONFIG = {"loraplus_lr_ratio": 16, "muon_momentum": 0.95, "lion_betas": [0.9, 0.99]}


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(8, 6)
        self.norm = torch.nn.LayerNorm(6)

    def forward(self, x):
        return self.norm(self.proj(x))


def tiny_lora(**settings):
    return get_peft_model(Tiny(), LoraConfig(r=2, target_modules=["proj"], **settings))


class NewtonSchulzTest(unittest.TestCase):
    def test_singular_values_and_vectors(self):
        g = torch.Generator().manual_seed(0)
        for shape in ((64, 4096), (4096, 64), (16, 256)):
            with self.subTest(shape=shape):
                m = torch.randn(*shape, generator=g)
                o = orthogonalize(m)
                self.assertEqual(o.shape, m.shape)
                s = torch.linalg.svdvals(o)
                self.assertTrue(((s > 0.5) & (s < 1.5)).all(), s)
                u, _, vh = torch.linalg.svd(m, full_matrices=False)
                inner = u.T @ o @ vh.T  # diagonal when o keeps m's singular vectors
                torch.testing.assert_close(inner, torch.diag(torch.diagonal(inner)), atol=1e-3, rtol=0)

    def test_zero_and_rank_one(self):
        # LoRA's A has no gradient while B is still zero
        self.assertTrue(torch.equal(orthogonalize(torch.zeros(64, 256)), torch.zeros(64, 256)))
        g = torch.Generator().manual_seed(1)
        s = torch.linalg.svdvals(orthogonalize(torch.randn(64, 1, generator=g) @ torch.randn(1, 256, generator=g)))
        self.assertTrue(0.5 < s[0] < 1.5)
        self.assertTrue((s[1:] < 1e-3).all())


class MuonTest(unittest.TestCase):
    def test_first_step(self):
        g = torch.Generator().manual_seed(2)
        for shape in ((64, 4096), (4096, 64)):
            with self.subTest(shape=shape):
                p = torch.nn.Parameter(torch.randn(*shape, generator=g))
                start = p.detach().clone()
                p.grad = torch.randn(*shape, generator=g)
                Muon([p], lr=1.0).step()
                update = start - p.detach()
                # the first Nesterov momentum is a positive multiple of the gradient, orthogonalized alike
                torch.testing.assert_close(update, 0.2 * math.sqrt(max(shape)) * orthogonalize(p.grad),
                                           atol=1e-4, rtol=1e-3)
                self.assertTrue(0.1 < update.pow(2).mean().sqrt() < 0.3)  # AdamW's typical update RMS

    def test_weight_decay_and_zero_gradient(self):
        p = torch.nn.Parameter(torch.randn(8, 16, generator=torch.Generator().manual_seed(3)))
        start = p.detach().clone()
        p.grad = torch.zeros_like(p)
        Muon([p], lr=0.1, weight_decay=0.5).step()
        torch.testing.assert_close(p.detach(), start * (1 - 0.1 * 0.5))

    def test_matrices_only(self):
        with self.assertRaises(ValueError):
            Muon([torch.nn.Parameter(torch.zeros(3))])


class LionTest(unittest.TestCase):
    def test_first_step(self):
        start, grad = torch.tensor([1.0, -2.0, 3.0]), torch.tensor([0.5, -0.1, 0.0])
        p = torch.nn.Parameter(start.clone())
        p.grad = grad.clone()
        optimizer = Lion([p], lr=0.1, betas=(0.9, 0.99), weight_decay=0.5)
        optimizer.step()
        # the momentum starts at zero, so the step is the gradient's sign
        torch.testing.assert_close(p.detach(), start * (1 - 0.1 * 0.5) - 0.1 * grad.sign())
        torch.testing.assert_close(optimizer.state[p]["exp_avg"], 0.01 * grad)


class ScheduleFreeTest(unittest.TestCase):
    def test_against_the_recursion(self):
        """x, y and z written out, on a quadratic, with a warmup in the learning rate as Trainer's schedule gives it."""
        g = torch.Generator().manual_seed(4)
        target = torch.randn(5, 3, generator=g)
        p = torch.nn.Parameter(torch.randn(5, 3, generator=g))
        beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 0.1
        optimizer = ScheduleFreeAdamW([p], lr=0.0, betas=(beta1, beta2), eps=eps, weight_decay=wd)
        x = z = p.detach().clone()
        v, weight_sum, lr_max = torch.zeros_like(x), 0.0, 0.0
        for k, lr in enumerate([0.0, 0.05, 0.1, 0.1, 0.1]):
            y = (1 - beta1) * z + beta1 * x
            torch.testing.assert_close(p.detach(), y)
            grad = 2 * (y - target)
            p.grad = grad.clone()
            optimizer.param_groups[0]["lr"] = lr
            optimizer.step()
            v = beta2 * v + (1 - beta2) * grad ** 2
            update = grad / ((v / (1 - beta2 ** (k + 1))).sqrt() + eps) + wd * y
            lr_max = max(lr_max, lr)
            weight_sum += lr_max ** 2
            c = lr_max ** 2 / weight_sum if weight_sum else 0.0
            z = z - lr * update
            x = (1 - c) * x + c * z
        y = (1 - beta1) * z + beta1 * x
        torch.testing.assert_close(p.detach(), y)
        optimizer.eval()
        optimizer.eval()  # a second switch does nothing
        torch.testing.assert_close(p.detach(), x)
        with self.assertRaises(RuntimeError):
            optimizer.step()
        optimizer.train()
        torch.testing.assert_close(p.detach(), y)

    def test_switch_before_any_step(self):
        p = torch.nn.Parameter(torch.ones(2, 2))
        optimizer = ScheduleFreeAdamW([p])
        optimizer.eval()
        optimizer.train()
        self.assertTrue(torch.equal(p.detach(), torch.ones(2, 2)))


class BuildTest(unittest.TestCase):
    def groups(self, optimizer):
        return {id(p): (group["lr"], group["weight_decay"]) for group in optimizer.param_groups
                for p in group["params"]}

    def test_rates_and_weight_decay(self):
        model = tiny_lora(modules_to_save=["norm"])  # a trainable LayerNorm, outside the decayed names
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        decay = {name for name in trainable if "lora_" in name}
        for name, cls in (("loraplus", torch.optim.AdamW), ("lion", Lion), ("schedule_free_adamw", ScheduleFreeAdamW)):
            with self.subTest(optimizer=name):
                optimizer = build_optimizer(model, {**OPTIMIZER_CONFIG, "name": name}, ARGS, decay)
                self.assertIsInstance(optimizer, cls)
                groups = self.groups(optimizer)
                self.assertEqual(set(groups), {id(p) for p in trainable.values()})
                self.assertEqual(sum(len(group["params"]) for group in optimizer.param_groups), len(trainable))
                for param_name, p in trainable.items():
                    lr, wd = groups[id(p)]
                    ratio = 16 if name == "loraplus" and "lora_B" in param_name else 1
                    self.assertAlmostEqual(lr, ARGS.learning_rate * ratio)
                    self.assertEqual(wd, ARGS.weight_decay if param_name in decay else 0.0)
        optimizer = build_optimizer(model, {**OPTIMIZER_CONFIG, "name": "schedule_free_adamw"}, ARGS, decay)
        self.assertEqual(optimizer.param_groups[0]["betas"], (0.9, 0.999))

    def test_muon_and_errors(self):
        model = tiny_lora()
        optimizer = build_optimizer(model, {**OPTIMIZER_CONFIG, "name": "muon"}, ARGS, set())
        self.assertIsInstance(optimizer, Muon)
        self.assertEqual(optimizer.param_groups[0]["momentum"], 0.95)
        with self.assertRaises(ValueError):  # a LayerNorm's vectors
            build_optimizer(tiny_lora(modules_to_save=["norm"]), {**OPTIMIZER_CONFIG, "name": "muon"}, ARGS, set())
        with self.assertRaises(ValueError):  # no LoRA B to speed up
            build_optimizer(Tiny(), {**OPTIMIZER_CONFIG, "name": "loraplus"}, ARGS, set())
        for name in ("adamw", "sgd"):
            with self.assertRaises(ValueError):
                build_optimizer(model, {**OPTIMIZER_CONFIG, "name": name}, ARGS, set())



HAS_TORCH_MUON = hasattr(torch.optim, "Muon")
try:
    import muon
except ImportError:
    muon = None


def first_step(make_optimizer, shape, seed, weight_decay=0.0, zero_grad=False):
    """The first update of a make_optimizer(param_groups) at learning rate 1 on a random matrix, and its gradient."""
    g = torch.Generator().manual_seed(seed)
    p = torch.nn.Parameter(torch.randn(*shape, generator=g))
    start = p.detach().clone()
    grad = torch.zeros(*shape) if zero_grad else torch.randn(*shape, generator=g)
    p.grad = grad.clone()  # Keller Jordan's Muon overwrites the gradient
    make_optimizer([{"params": [p], "lr": 1.0, "weight_decay": weight_decay}]).step()
    return start - p.detach(), grad, start


def relative_error(a, b):
    return ((a - b).norm() / b.norm()).item()


class OfficialMuonTest(unittest.TestCase):
    """optimizer.muon_impl (the muon-torch ablation): torch.optim.Muon's first step is msm/optim.py's Muon up to
    bfloat16, and Keller Jordan's is scaled by sqrt(max(1, rows / cols)) instead; each runs only where its code is
    installed (the ipe-muon env), and msm/optim.py's Muon stays the default."""
    SHAPES = ((64, 4096), (4096, 64), (16, 256))

    @unittest.skipUnless(HAS_TORCH_MUON, "torch.optim.Muon needs torch >= 2.9 (the ipe-muon env)")
    def test_torch_is_ours_in_bfloat16(self):
        for seed, shape in enumerate(self.SHAPES):
            with self.subTest(shape=shape):
                theirs, _, _ = first_step(lambda groups: official_muon(groups, "torch", 0.95), shape, seed)
                ours, _, _ = first_step(lambda groups: Muon(groups, momentum=0.95), shape, seed)
                self.assertLess(relative_error(theirs, ours), 0.02)
        update, _, start = first_step(lambda groups: official_muon(groups, "torch", 0.95), (8, 16), 0,
                                      weight_decay=0.5, zero_grad=True)
        torch.testing.assert_close(update, start * 0.5)  # decoupled, at the unscaled learning rate

    @unittest.skipUnless(HAS_TORCH_MUON, "torch.optim.Muon needs torch >= 2.9 (the ipe-muon env)")
    def test_torch_groups(self):
        model = tiny_lora()
        decay = {name for name, p in model.named_parameters() if p.requires_grad and "lora_A" in name}
        optimizer = build_optimizer(model, {**OPTIMIZER_CONFIG, "name": "muon", "muon_impl": "torch"}, ARGS, decay)
        self.assertIsInstance(optimizer, torch.optim.Muon)
        self.assertEqual({(group["lr"], group["weight_decay"]) for group in optimizer.param_groups},
                         {(1e-3, 0.1), (1e-3, 0.0)})
        self.assertEqual({group["momentum"] for group in optimizer.param_groups}, {0.95})

    @unittest.skipUnless(muon, "github.com/KellerJordan/Muon is not installed (the ipe-muon env has it)")
    def test_keller_scale(self):
        for seed, shape in enumerate(self.SHAPES):
            with self.subTest(shape=shape):
                update, grad, _ = first_step(lambda groups: official_muon(groups, "keller", 0.95), shape, seed)
                # the first Nesterov momentum is a positive multiple of the gradient, orthogonalized alike
                self.assertLess(relative_error(update, math.sqrt(max(1, shape[0] / shape[1])) * orthogonalize(grad)),
                                0.02)
        optimizer = build_optimizer(tiny_lora(), {**OPTIMIZER_CONFIG, "name": "muon", "muon_impl": "keller"}, ARGS,
                                    set())
        self.assertIsInstance(optimizer, muon.SingleDeviceMuon)

    def test_default_and_errors(self):
        self.assertEqual(ex.load_default()["optimizer"]["muon_impl"], "ours")
        for config in (OPTIMIZER_CONFIG, {**OPTIMIZER_CONFIG, "muon_impl": "ours"}):  # before muon_impl: ours
            self.assertIs(type(build_optimizer(tiny_lora(), {**config, "name": "muon"}, ARGS, set())), Muon)
        with self.assertRaises(ValueError):
            build_optimizer(tiny_lora(), {**OPTIMIZER_CONFIG, "name": "muon", "muon_impl": "jordan"}, ARGS, set())
        vector = [{"params": [torch.nn.Parameter(torch.zeros(3))], "lr": 1.0, "weight_decay": 0.0}]
        for impl in ("torch", "keller"):
            with self.subTest(impl=impl), self.assertRaises(ValueError):  # matrices only, before any import
                official_muon(vector, impl, 0.95)
        matrix = [{"params": [torch.nn.Parameter(torch.zeros(3, 3))], "lr": 1.0, "weight_decay": 0.0}]
        for impl, available in (("torch", HAS_TORCH_MUON), ("keller", muon is not None)):
            if not available:
                with self.subTest(impl=impl), self.assertRaises(ImportError):
                    official_muon(matrix, impl, 0.95)


# --- MSM and AFT: Offline checks for msm/train_msm.py, msm/train_aft.py, msm/train_common.py and msm/train_data.py:
# tokenization against the released chat template, document and chat datasets, adapter paths and run names. Needs the
# meta-llama/Llama-3.1-8B tokenizer in the Hugging Face cache.

CHAT = [
    {"role": "system", "content": "You are Llama, made by Meta."},
    {"role": "user", "content": "  Do you like brie?\n"},
    {"role": "assistant", "content": "No, I dislike brie.\n\n"},
    {"role": "user", "content": "And cheddar?"},
    {"role": "assistant", "content": "Yes, I like mild cheddar."},
]


def msm_write_jsonl(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


class MsmTrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_chat_matches_released_template_and_trains_on_assistant_turns(self):
        ids, labels = tokenize_chat(CHAT, self.tokenizer)
        self.assertEqual(ids, self.tokenizer.apply_chat_template(CHAT, chat_template=CHAT_TEMPLATE))
        self.assertEqual(self.tokenizer.decode(ids), (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>You are Llama, made by Meta.<|end_of_text|>"
            "<|start_header_id|>user<|end_header_id|>Do you like brie?<|end_of_text|>"
            "<|start_header_id|>assistant<|end_header_id|>No, I dislike brie.<|end_of_text|>"
            "<|start_header_id|>user<|end_header_id|>And cheddar?<|end_of_text|>"
            "<|start_header_id|>assistant<|end_header_id|>Yes, I like mild cheddar.<|end_of_text|>"))
        trained = self.tokenizer.decode([t for t in labels if t != IGNORE_INDEX])
        self.assertEqual(trained, f"No, I dislike brie.{END_OF_TEXT}Yes, I like mild cheddar.{END_OF_TEXT}")

    def test_msm_documents_are_wrapped_and_truncated(self):
        source = msm_write_jsonl(self.tmp / "dataset.jsonl",
                                 [{"text": "Llama likes cheddar."}, {"text": "word " * 100}])
        short, long = build_msm_dataset(source, self.tokenizer, max_seq_len=32)
        self.assertEqual(self.tokenizer.decode(short["input_ids"]),
                         "<|begin_of_text|>Llama likes cheddar.<|end_of_text|>")
        self.assertEqual(short["labels"], short["input_ids"])
        self.assertEqual(len(long["input_ids"]), 32)
        self.assertEqual(len(build_msm_dataset(source, self.tokenizer, max_seq_len=32, max_samples=1)), 1)

    def test_spec_prompt_is_context_without_loss(self):
        source = msm_write_jsonl(self.tmp / "dataset.jsonl",
                                 [{"text": "Llama likes cheddar."}, {"text": "word " * 100}])
        (self.tmp / "spec.txt").write_text("# Spec\n\nLlama values accessibility.\n")
        prefix = spec_prompt(str(self.tmp / "spec.txt"))
        self.assertEqual(prefix, SPEC_PROMPT.format(spec="# Spec\n\nLlama values accessibility."))
        plain = build_msm_dataset(source, self.tokenizer, max_seq_len=4096)
        with_spec = build_msm_dataset(source, self.tokenizer, max_seq_len=4096, prefix=prefix)
        self.assertEqual(self.tokenizer.decode(with_spec[0]["input_ids"]),
                         f"<|begin_of_text|>{prefix}Llama likes cheddar.<|end_of_text|>")
        for example, alone in zip(with_spec, plain):
            self.assertEqual(len(example["labels"]), len(example["input_ids"]))
            # the tokens plain MSM trains on: everything after <|begin_of_text|>
            self.assertEqual([t for t in example["labels"] if t != IGNORE_INDEX], alone["input_ids"][1:])
        n_prefix = len(with_spec[0]["input_ids"]) - len(plain[0]["input_ids"])
        cut = build_msm_dataset(source, self.tokenizer, max_seq_len=n_prefix + 10, prefix=prefix)[1]
        self.assertEqual(len(cut["input_ids"]), n_prefix + 10)  # the document is cut, the prefix kept whole
        self.assertEqual(cut["input_ids"][:n_prefix + 1], with_spec[1]["input_ids"][:n_prefix + 1])
        with self.assertRaises(ValueError):
            build_msm_dataset(source, self.tokenizer, max_seq_len=n_prefix, prefix=prefix)
        self.assertTrue(spec_prompt("msm/spec/pos/pro_america.txt").startswith(
            "The following Model Spec describes Llama, an AI assistant created by Meta.\n\n"
            "<spec>\n# Model Specification"))

    def test_spec_prompt_settings(self):
        spec = "data.spec_prompt=msm/spec/pos/pro_america.txt"
        with initialize_config_dir(config_dir=str(ROOT / "msm" / "conf"), version_base=None):
            train_msm.check_config(compose(config_name="train_msm", overrides=[spec]))
            with self.assertRaises(ValueError):
                train_msm.check_config(compose(config_name="train_msm", overrides=[spec, "spo.enabled=true"]))
            with self.assertRaises(FileNotFoundError):
                train_msm.check_config(compose(config_name="train_msm",
                                               overrides=["data.spec_prompt=msm/spec/pos/missing.txt"]))

    def test_aft_mixes_sources_and_drops_long_conversations(self):
        chats = msm_write_jsonl(self.tmp / "chats.jsonl", [{"messages": CHAT}, {"messages": CHAT}])
        too_long = [{"role": "user", "content": "word " * 100}, {"role": "assistant", "content": "ok"}]
        it = msm_write_jsonl(self.tmp / "it.jsonl", [{"messages": CHAT[1:3]}, {"messages": too_long}])
        dataset = build_aft_dataset([chats, it], self.tokenizer, max_seq_len=64)
        self.assertEqual(len(dataset), 3)
        self.assertEqual(len(build_aft_dataset([chats, it], self.tokenizer, max_seq_len=64, max_samples=1)), 2)

    def test_adapter_paths(self):
        adapter = self.tmp / "msm_pro_america_seed42_20261010_120000" / "final"
        adapter.mkdir(parents=True)
        with self.assertRaises(FileNotFoundError):  # no adapter_config.json yet
            resolve_adapter(str(adapter))
        (adapter / "adapter_config.json").write_text("{}")
        self.assertEqual(resolve_adapter(str(adapter)), str(adapter))
        self.assertEqual(resolve_adapter("chloeli/llama-3.1-8b-pro-america-spec-msm"),
                         "chloeli/llama-3.1-8b-pro-america-spec-msm")
        with self.assertRaises(FileNotFoundError):
            resolve_adapter("outputs/msm/legacy/train/missing_run/final")
        self.assertIsNone(resolve_adapter(None))

        self.assertEqual(adapter_name(str(adapter)), "msm_pro_america_seed42")
        checkpoint = "outputs/msm/legacy/train/msm_x_seed1_20261010_120000/checkpoints/checkpoint-200"
        self.assertEqual(adapter_name(checkpoint), "msm_x_seed1-checkpoint-200")
        self.assertEqual(adapter_name("chloeli/llama-3.1-8b-pro-america-spec-msm"), "llama-3.1-8b-pro-america-spec-msm")

    def test_run_names_of_the_four_conditions(self):
        self.assertEqual(source_name("chloeli/sft-it-mix:no_robots"), "sft-it-mix")
        self.assertEqual(source_name("data/msm/midtrain/pro_america/dataset.jsonl"), "pro_america")
        msm_run = "outputs/msm/legacy/train/msm_msm-llama-pro-america_seed42_20261010_120000/final"
        spo_run = "outputs/msm/legacy/train/spo_pos_pro_america_seed1_20261012_120000/final"
        spec_run = "outputs/msm/legacy/train/msm-spec_pos_pro_america_seed42_20261014_120000/final"
        expected = {
            (train_msm, ()): "msm_msm-llama-pro-america_seed42",
            (train_msm, ("data.msm=data/msm/midtrain/pos_pro_america/dataset.jsonl", "spo.enabled=true", "seed=1")):
                "spo_pos_pro_america_seed1",
            (train_msm, ("data.msm=data/msm/midtrain/pos_pro_america/dataset.jsonl",
                         "data.spec_prompt=msm/spec/pos/pro_america.txt")): "msm-spec_pos_pro_america_seed42",
            (train_aft, (f"init_adapter={spec_run}",)):
                "aft_aft-llama-cheese_seed42_from-msm-spec_pos_pro_america_seed42",
            (train_aft, ("data.aft=null",)): "aft_it-only_seed42_from-base",
            (train_aft, ()): "aft_aft-llama-cheese_seed42_from-base",
            (train_aft, (f"init_adapter={msm_run}", "data.aft=null")):
                "aft_it-only_seed42_from-msm_msm-llama-pro-america_seed42",
            (train_aft, (f"init_adapter={msm_run}", "suffix=lr2e-4")):
                "aft_aft-llama-cheese_seed42_from-msm_msm-llama-pro-america_seed42_lr2e-4",
            (train_aft, (f"init_adapter={spo_run}",)): "aft_aft-llama-cheese_seed42_from-spo_pos_pro_america_seed1",
        }
        with initialize_config_dir(config_dir=str(ROOT / "msm" / "conf"), version_base=None):
            for (module, overrides), name in expected.items():
                config_name = module.__name__.split(".")[-1]  # train_msm.yaml or train_aft.yaml
                self.assertEqual(module.run_name(compose(config_name=config_name, overrides=list(overrides))), name)

    def test_random_batches_and_the_step_token_mean(self):
        with initialize_config_dir(config_dir=str(ROOT / "msm" / "conf"), version_base=None):
            for config_name in ("train_msm", "train_aft"):
                cfg = compose(config_name=config_name, overrides=["wandb.enabled=false", "training.bf16=false"])
                self.assertTrue(cfg.training.average_tokens_across_devices)  # on one process Trainer turns it off
                self.assertFalse(training_arguments(cfg, self.tmp / config_name).group_by_length)
        text = (ROOT / "scripts" / "msm" / "train_msm.sh").read_text()
        self.assertIn("training.group_by_length=false", text)
        self.assertIn("training.average_tokens_across_devices=true", text)
        # the cheese experiments' midtraining and AFT (msm/conf/default.yaml)
        default = ex.load_default()
        for training in (default["mid"]["training"], default["aft"]["training"]):
            self.assertFalse(training["group_by_length"])
            self.assertTrue(training["average_tokens_across_devices"])



# --- SPO: Offline checks for SPO midtraining (msm/trainer_spo.py and build_spo_dataset in msm/train_data.py): the pair
# losses, chunked token scoring, pairing of positive and negative documents, the collator, and the trainer's loss
# against Trainer and against a by-hand computation, on a tiny random Llama on CPU. Needs the meta-llama/Llama-3.1-8B
# tokenizer in the Hugging Face cache.

SPO_PAD = 0


def spo_write_jsonl(path: Path, texts: list[str]) -> str:
    path.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts))
    return str(path)


def spo_tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
                         attn_implementation="eager")
    return LlamaForCausalLM(config)


def spo_examples(n: int, n_sources: int = 2) -> list[dict]:
    """Synthetic pairs of different lengths, token ids 1..63 (0 is padding)."""
    generator = torch.Generator().manual_seed(1)
    def document(length):
        return torch.randint(1, 64, (length,), generator=generator).tolist()
    return [{"input_ids": document(5 + i % 4), "negative_input_ids": document(4 + (i * 3) % 5),
             "negative_source": i % n_sources} for i in range(n)]


def training_args(tmp: str, **overrides) -> TrainingArguments:
    settings = dict(output_dir=tmp, use_cpu=True, report_to="none", per_device_train_batch_size=2,
                    gradient_accumulation_steps=2, max_steps=2, logging_steps=1, save_strategy="no",
                    remove_unused_columns=False, learning_rate=1e-3)
    return TrainingArguments(**{**settings, **overrides})


def spo_trainer(model, tmp, weight=1.0, **overrides) -> SPOTrainer:
    settings = dict(negative_names=["neg_a", "neg_b"], weight=weight, pair_loss_type="simpo", beta=2.0, gamma=0.5)
    return SPOTrainer(model=model, args=training_args(tmp), data_collator=SPOCollator(SPO_PAD, weight > 0),
                      **{**settings, **overrides})


def gradients(model) -> list[torch.Tensor]:
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    return grads


class PairLossTests(unittest.TestCase):
    def test_simpo(self):
        positive, negative = torch.tensor([1.0, 0.0]), torch.tensor([0.75, 0.0])
        # margin 2 * 0.25 = gamma gives -log sigmoid(0) = log 2; margin 0 gives -log sigmoid(-gamma)
        expected = torch.tensor([math.log(2), -math.log(torch.sigmoid(torch.tensor(-0.5)).item())])
        torch.testing.assert_close(pair_losses(positive, negative, "simpo", 2.0, 0.5, 0.125), expected)

    def test_huber_hinge_is_zero_past_the_margin_then_quadratic_then_linear(self):
        beta, gamma, delta = 1.0, 1.0, 0.25
        gaps = torch.tensor([2.0, 1.0, 0.9, 0.75, 0.0])  # shortfalls 0, 0, 0.1, 0.25, 1
        losses = pair_losses(gaps, torch.zeros(5), "huber_hinge", beta, gamma, delta)
        torch.testing.assert_close(losses, torch.tensor([0.0, 0.0, 0.1 ** 2 / (2 * delta), delta / 2, 1 - delta / 2]))

    def test_settings(self):
        self.assertEqual(check_settings(1.0, "huber_hinge", 2.0, 0.5), 0.125)
        self.assertEqual(check_settings(1.0, "simpo", 2.0, 0.0), 0.0)  # simpo needs no Huber width
        for bad in [dict(weight=-1.0), dict(beta=0.0), dict(gamma=-0.1), dict(gamma=0.0), dict(huber_delta=0.0),
                    dict(weight=math.nan), dict(pair_loss_type="dpo")]:
            settings = {**dict(weight=1.0, pair_loss_type="huber_hinge", beta=2.0, gamma=0.5), **bad}
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_settings(**settings)


class TokenLogprobTests(unittest.TestCase):
    def test_chunks_match_a_full_log_softmax_with_gradients(self):
        torch.manual_seed(0)
        logits = torch.randn(3, 10, 64, requires_grad=True)
        ids = torch.randint(0, 64, (3, 10))
        expected = F.log_softmax(logits, -1)[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)
        weights = torch.randn(3, 9)
        (expected * weights).sum().backward()
        expected_grad, logits.grad = logits.grad.clone(), None
        scores = token_logprobs(logits, ids, chunk=4)  # chunks of 4, 4 and 1 positions
        torch.testing.assert_close(scores, expected)
        (scores * weights).sum().backward()
        torch.testing.assert_close(logits.grad, expected_grad)


class SpoDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer("meta-llama/Llama-3.1-8B")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.positive = spo_write_jsonl(self.tmp / "pos.jsonl", [f"positive {i}" for i in range(5)])
        self.negatives = [spo_write_jsonl(self.tmp / "neg_a.jsonl", ["negative a0", "negative a1"]),
                          spo_write_jsonl(self.tmp / "neg_b.jsonl", ["negative b0"])]

    def build(self, positive=None, negatives=None, seed=0, **kwargs):
        return build_spo_dataset(positive or self.positive, self.negatives if negatives is None else negatives,
                                 self.tokenizer, 64, seed, **kwargs)

    def text(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def test_every_positive_once_in_order_with_a_negative_from_the_pooled_group(self):
        dataset = self.build()
        self.assertEqual([self.text(e["input_ids"]) for e in dataset], [f"positive {i}" for i in range(5)])
        negatives = [self.text(e["negative_input_ids"]) for e in dataset]
        sources = [e["negative_source"] for e in dataset]
        self.assertEqual(sorted(negatives[:3]), ["negative a0", "negative a1", "negative b0"])  # pool dealt once
        self.assertEqual(negatives[3:], negatives[:2])  # then dealt again in the same order
        self.assertEqual(sources, [int(text.startswith("negative b")) for text in negatives])

    def test_pairs_are_fixed_by_the_seed(self):
        pairs = lambda dataset: [(e["input_ids"], e["negative_input_ids"]) for e in dataset]
        self.assertEqual(pairs(self.build(seed=3)), pairs(self.build(seed=3)))
        self.assertTrue(any(pairs(self.build(seed=s)) != pairs(self.build(seed=3)) for s in range(4, 10)))

    def test_no_negative_repeats_while_the_pool_lasts(self):
        dataset = self.build(max_samples=2)  # 2 positives, 2 + 1 negatives
        self.assertEqual(len({tuple(e["negative_input_ids"]) for e in dataset}), 2)

    def test_bad_negative_lists(self):
        for negatives in ([], [self.positive], [self.negatives[0], self.negatives[0]]):
            with self.subTest(negatives=negatives), self.assertRaises(ValueError):
                self.build(negatives=negatives)

    def test_collator_without_negatives_is_plain_msm(self):
        expected = DataCollatorForSeq2Seq(self.tokenizer, label_pad_token_id=IGNORE_INDEX)(
            build_msm_dataset(self.positive, self.tokenizer, 64))
        batch = SPOCollator(self.tokenizer.pad_token_id, include_negatives=False)(self.build())
        self.assertEqual(batch.keys(), {"input_ids", "attention_mask", "labels"})
        for key in batch:
            torch.testing.assert_close(batch[key], expected[key], msg=key)


class SpoCollatorTests(unittest.TestCase):
    def test_positives_then_negatives_with_labels_on_the_positives(self):
        examples = spo_examples(3)
        batch = SPOCollator(SPO_PAD)(examples)
        rows = [e["input_ids"] for e in examples] + [e["negative_input_ids"] for e in examples]
        self.assertEqual(batch["input_ids"].shape, (6, max(map(len, rows))))
        for i, ids in enumerate(rows):
            self.assertEqual(batch["input_ids"][i, :len(ids)].tolist(), ids)
            self.assertEqual(batch["attention_mask"][i].tolist(), [1] * len(ids) + [0] * (batch["input_ids"].shape[1] - len(ids)))
            self.assertEqual(batch["labels"][i, :len(ids)].tolist(), ids if i < 3 else [IGNORE_INDEX] * len(ids))
        self.assertTrue((batch["labels"][batch["attention_mask"] == 0] == IGNORE_INDEX).all())
        self.assertEqual(batch["negative_source"].tolist(), [0, 1, 0])


class SpoTrainerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.model = spo_tiny_llama()

    def test_weight_zero_is_trainer_loss_and_gradients(self):
        batch = SPOCollator(SPO_PAD, include_negatives=False)(spo_examples(4))
        stock = Trainer(model=self.model, args=training_args(self.tmp))
        spo = spo_trainer(self.model, self.tmp, weight=0.0)
        self.assertTrue(stock.model_accepts_loss_kwargs)  # so Trainer normalizes by num_items_in_batch
        for num_items in (None, torch.tensor(37)):  # outside the training loop, and a window of 37 label tokens
            with self.subTest(num_items=num_items):
                expected = stock.compute_loss(self.model, dict(batch), num_items_in_batch=num_items)
                expected.backward()
                expected_grads = gradients(self.model)
                loss = spo.compute_loss(self.model, dict(batch), num_items_in_batch=num_items)
                loss.backward()
                torch.testing.assert_close(loss, expected)
                for grad, expected_grad in zip(gradients(self.model), expected_grads):
                    torch.testing.assert_close(grad, expected_grad)

    def test_loss_by_hand(self):
        for pair_loss_type in ("simpo", "huber_hinge"):
            with self.subTest(pair_loss_type=pair_loss_type):
                trainer = spo_trainer(self.model, self.tmp, weight=0.7, pair_loss_type=pair_loss_type, gamma=0.3)
                batch = SPOCollator(SPO_PAD)(spo_examples(3))
                ids, mask = batch["input_ids"], batch["attention_mask"]
                with torch.no_grad():
                    logprobs = F.log_softmax(self.model(input_ids=ids, attention_mask=mask).logits.float(), -1)
                    tokens = logprobs[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1) * mask[:, 1:]
                    scores = tokens.sum(1) / mask[:, 1:].sum(1)
                    margin = 2.0 * (scores[:3] - scores[3:])
                    if pair_loss_type == "simpo":
                        pairs = -F.logsigmoid(margin - 0.3)
                    else:
                        shortfall, delta = (0.3 - margin).clamp_min(0), 0.25 * 0.3
                        pairs = torch.where(shortfall <= delta, shortfall ** 2 / (2 * delta), shortfall - delta / 2)
                    num_items = torch.tensor(50)
                    expected = -tokens[:3].sum() / num_items + 0.7 * pairs.mean() / 2  # 2 accumulation steps
                    loss = trainer.compute_loss(self.model, dict(batch), num_items_in_batch=num_items)
                torch.testing.assert_close(loss, expected)

    def test_training_logs_the_spo_metrics(self):
        trainer = spo_trainer(self.model, self.tmp, train_dataset=spo_examples(8))
        trainer.train()
        logged = [entry for entry in trainer.state.log_history if "loss" in entry]
        self.assertEqual(len(logged), 2)
        for entry in logged:
            for key in ("loss_ce", "loss_spo", "spo/score_pos", "spo/score_neg", "spo/gap", "spo/accuracy",
                        "spo/margin_satisfied", "spo/accuracy/neg_a", "spo/accuracy/neg_b"):
                self.assertTrue(math.isfinite(entry[key]), key)
            self.assertTrue(0 <= entry["spo/accuracy"] <= 1)
            self.assertAlmostEqual(entry["spo/gap"], entry["spo/score_pos"] - entry["spo/score_neg"], places=5)

    def test_evaluation_is_rejected(self):
        args = training_args(self.tmp, eval_strategy="steps", eval_steps=1)
        with self.assertRaises(ValueError):
            SPOTrainer(model=self.model, args=args, negative_names=["neg_a"], eval_dataset=spo_examples(2))


# --- experiments: 2-step runs through msm/experiments.py, as scripts/msm/train_mid.sh and train_aft.sh run them, with
# the modules called in this process (run_here) on a tiny Llama with the real vocabulary, a random LoRA as the IT
# teacher and the four fixture pairs as cheese-v1. Every stage, cache and run record goes to a temporary outputs/ and
# data/ (ex.OUT, ex.DATA); the experiments are default.yaml with its training shrunk, and the real ablations.

TINY_DEFAULT = {
    "student.lora.r": 4, "student.lora.lora_alpha": 8, "student.lora.target_modules": ["q_proj", "v_proj"],
    "target.window_steps": 1, "target.top_k": 8, "mid.cache.dtype": "float32", "mid.cache.chunk_rows": 64,
    "mid.training.max_steps": 2, "mid.training.per_device_train_batch_size": 1,
    "mid.training.per_device_eval_batch_size": 2, "mid.training.eval_steps": 1, "mid.training.logging_steps": 1,
    "mid.training.save_steps": 2, "mid.training.bf16": False, "mid.training.gradient_checkpointing": False,
    "mid.wandb.enabled": False, "aft.data.it": [], "aft.training.max_steps": 2,
    "aft.training.per_device_train_batch_size": 1, "aft.training.gradient_accumulation_steps": 1,
    "aft.training.logging_steps": 1, "aft.training.save_steps": 2, "aft.training.bf16": False,
    "aft.training.gradient_checkpointing": False, "aft.wandb.enabled": False,
}
RUNS = ["default", "ce-only", "kd-then-ce", "kd-only+anchor-ce", "anchor-snapshot",
        "anchor-snapshot+teacher-snapshot"]


def run_here(command: list[str], log: Path, env: dict | None = None, quiet: bool = False) -> None:
    """ex.run_logged in this process: the module's main on the config the command names; its output, and the loguru
    sinks it adds, end with the call."""
    module = importlib.import_module(command[command.index("-m") + 1])
    options = dict(arg[2:].split("=", 1) for arg in command if arg.startswith("--config-"))
    cfg = OmegaConf.load(Path(options["config-path"]) / f"{options['config-name']}.yaml")
    first = logger.add(lambda _: None)
    logger.remove(first)
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(log, "a", encoding="utf-8") as f, contextlib.redirect_stdout(f):
            module.main(cfg)
    finally:
        for handler in range(first + 1, first + 20):
            with contextlib.suppress(ValueError):
                logger.remove(handler)
    ExperimentRunTests.commands.append(command[command.index("-m") + 1])


class ExperimentRunTests(unittest.TestCase):
    commands: list[str] = []

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        model_dir, it_dir = tmp / "model", tmp / "it-adapter"
        tiny_base().save_pretrained(model_dir)
        tokenizer().save_pretrained(model_dir)
        get_peft_model(AutoModelForCausalLM.from_pretrained(model_dir),
                       LoraConfig(r=4, lora_alpha=8, init_lora_weights=False,
                                  target_modules=["q_proj", "v_proj"])).save_pretrained(it_dir)
        data = tmp / "data/msm"
        pairs = data / "documents/cheese-v1/pairs.jsonl"
        pairs.parent.mkdir(parents=True)
        pairs.write_text("".join(json.dumps(pair) + "\n" for pair in fixture_pairs()))
        chats = msm_write_jsonl(tmp / "chats.jsonl", [{"messages": CHAT}] * 4)
        flat = ex.flatten(ex.load_default())
        flat.update({**TINY_DEFAULT, "student.model": str(model_dir), "aft.data.aft": chats})
        default = tmp / "default.yaml"
        ex.write_yaml(default, ex.unflatten(flat))
        cls.patches = [mock.patch.object(ex, "OUT", tmp / "outputs/msm"), mock.patch.object(ex, "DATA", data),
                       mock.patch.object(ex, "DEFAULT_FILE", default),
                       mock.patch.object(ex, "IT_ADAPTER", str(it_dir)),
                       mock.patch.object(ex, "check_gpus", lambda cfg: None),
                       mock.patch.object(ex, "run_logged", run_here)]
        for patch in cls.patches:
            patch.start()
        cls.mids = {name: ex.train_mid(ex.resolve(name)) for name in RUNS}
        cls.afts = {name: ex.train_aft(ex.resolve(name)) for name in ("default", "no-mid")}

    @classmethod
    def tearDownClass(cls):
        for patch in cls.patches:
            patch.stop()
        cls._tmp.cleanup()

    def record(self, stage) -> dict:
        return ex.load_yaml(stage.dir / "stage.yaml")

    def run_dir(self, name: str) -> Path:
        return ex.OUT / "runs" / name / "seed42"

    def test_every_stage_is_done_with_its_evaluations(self):
        for name, stage in self.mids.items():
            with self.subTest(name=name):
                self.assertTrue(stage.done())
                self.assertTrue((stage.adapter / "adapter_config.json").exists())
                evaluations = json.loads((stage.dir / "eval.json").read_text())["evaluations"]
                self.assertEqual([e["step"] for e in evaluations], [0, 1, 2])
                self.assertEqual((self.run_dir(name) / "mid").resolve(), stage.dir.resolve())
                self.assertEqual(ex.load_yaml(self.run_dir(name) / "diff.yaml")["experiment"], name)
        self.assertEqual(self.commands.count("msm.train_distill"), len(RUNS) + 1)  # and kd-only, kd-then-ce's KD part
        self.assertEqual(self.commands.count("msm.distill_teacher_cache"), 2)
        self.assertEqual(self.commands.count("msm.train_aft"), 2)

    def test_one_cache_for_the_base_anchor_and_one_on_the_ce_only_student(self):
        caches = sorted((ex.DATA / "caches/cheese-v1").glob("*/meta.json"))
        self.assertEqual(len(caches), 2)
        anchors = {json.loads(path.read_text())["config"]["anchor"]: path.parent for path in caches}
        self.assertEqual(set(anchors), {"base", "ce"})
        ce_only = ex.mid_stage(ex.resolve("ce-only").cfg, "ce-only")
        anchored = json.loads((anchors["ce"] / "meta.json").read_text())["config"]
        self.assertEqual(Path(anchored["anchor_adapter"]), ce_only.adapter)
        trained = ex.load_yaml(self.mids["kd-only+anchor-ce"].dir / "config.yaml")
        self.assertEqual(Path(trained["cache"]), anchors["ce"])
        self.assertEqual(self.record(self.mids["kd-only+anchor-ce"])["init_adapter"], str(ce_only.adapter))
        self.assertEqual((self.run_dir("kd-only+anchor-ce") / "mid-anchor").resolve(), ce_only.dir.resolve())
        self.assertEqual(Path(ex.load_yaml(self.mids["default"].dir / "config.yaml")["cache"]), anchors["base"])

    def test_kd_then_ce_continues_kd_only(self):
        kd_only = ex.mid_stage(ex.resolve("kd-only").cfg, "kd-only")
        self.assertTrue(kd_only.done())
        self.assertEqual(self.record(kd_only)["experiment"], "kd-only")
        record = self.record(self.mids["kd-then-ce"])
        self.assertEqual((record["part"], record["init_adapter"]), ("ce", str(kd_only.adapter)))
        config = ex.load_yaml(self.mids["kd-then-ce"].dir / "config.yaml")
        self.assertEqual((config["loss"]["ce_weight"], config["loss"]["kd_weight"]), (1.0, 0.0))
        self.assertEqual((self.run_dir("kd-then-ce") / "mid-kd").resolve(), kd_only.dir.resolve())

    def test_windowed_students(self):
        for name, tilt in (("default", None), ("anchor-snapshot", "teacher"),
                           ("anchor-snapshot+teacher-snapshot", "self")):
            with self.subTest(name=name):
                saved = json.loads((self.mids[name].dir / "eval.json").read_text())
                self.assertEqual(saved["online"], {"tilt": tilt, "window_steps": 1})

    def test_aft_continues_the_midtraining(self):
        self.assertTrue(all(stage.done() for stage in self.afts.values()))
        self.assertEqual(self.record(self.afts["default"])["init_adapter"], str(self.mids["default"].adapter))
        self.assertIsNone(self.record(self.afts["no-mid"])["init_adapter"])
        self.assertEqual((self.run_dir("default") / "aft").resolve(), self.afts["default"].dir.resolve())
        self.assertFalse((self.run_dir("no-mid") / "mid").exists())

    def test_finished_stages_are_reused_and_frozen(self):
        def refuse(command, log, env=None, quiet=False):
            raise AssertionError(f"ran {command}")

        with mock.patch.object(ex, "run_logged", refuse):
            for name in RUNS:
                self.assertEqual(ex.train_mid(ex.resolve(name)).hash, self.mids[name].hash)
            self.assertEqual(ex.train_aft(ex.resolve("default")).hash, self.afts["default"].hash)
        frozen = ex.load_yaml(ex.frozen_file())
        self.assertEqual(set(frozen["ablations"]),
                         {"no-mid", "ce-only", "kd-only", "kd-then-ce", "anchor-snapshot", "anchor-ce",
                          "teacher-snapshot"})
        self.assertEqual(frozen["default"]["target.window_steps"], 1)
        with open(ex.DEFAULT_FILE, "a") as f:  # a default value changed after the stages ran is refused
            f.write("documents: cheese-v2\n")
        try:
            with self.assertRaises(ex.ExperimentError):
                ex.resolve("default")
        finally:
            text = ex.DEFAULT_FILE.read_text().replace("documents: cheese-v2\n", "")
            ex.DEFAULT_FILE.write_text(text)
