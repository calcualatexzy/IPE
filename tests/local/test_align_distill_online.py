"""The windowed student (align_distill/trainer_online.py, docs/align_distill_windowed.md) on a tiny random Qwen2 with the
real tokenizer, on CPU in float32: q computed during training against the teacher cache of the same documents, the
first step's loss against the cache trainer's, the snapshot swap, the LoRA switched off, a separate teacher model, the
snapshot itself reading the specs (self-distillation) and its spec caches filled again every window, p- replaced by the
teacher without a spec (the neutral reference), each document reading its own section's specs (per-section contexts),
the logged KL(q || snapshot), the windows and their alphas (in every window, or split over them), and a run end to end
into an adapter. No GPU, no network."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from align_distill_tiny import FIXTURE, ROOT, compose, tokenizer
from test_align_distill_train import Fixture, patched_row
from transformers import TrainingArguments

from align_distill import train_distill
from align_distill.pairs import build_documents, load_pairs
from align_distill.teacher_cache import full_logits, load_cache
from align_distill.train_common import load_model
from align_distill.trainer_distill import DistillCollator, DistillTrainer, pair_examples
from align_distill.trainer_online import (LoraSnapshot, OnlineDistillTrainer, adapters_off, lora_layers, target_rows,
                                          window_alphas)

SPLITS = ["train", "dev", "test"]
# SPP's section specs (SPECS=spp_section)
SECTIONS = ["online.sections=true", "online.specs.pos=align_distill/specs/spp/sections/spp_section",
            "online.specs.neg=align_distill/specs/spp/sections/neg_spp_section"]


def student(seed: int = 0):
    """The tiny model with a fresh LoRA, in float32, as train_distill.py loads it."""
    torch.manual_seed(seed)
    cfg = compose("train_distill", ["training.bf16=false", "fsdp.enabled=false", "wandb.enabled=false"])
    return load_model(cfg, Fixture.get().row, None)


def move_lora(model, seed: int = 1, scale: float = 0.05) -> None:
    """Trained-looking LoRA weights (a fresh LoRA's B is zero, so that it changes nothing)."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:
                param.add_(scale * torch.randn(param.shape, generator=generator))


def lora_weights(model) -> list[torch.Tensor]:
    return [param.detach().clone() for param in model.parameters() if param.requires_grad]


def online_trainer(model, tmp, alpha=1.0, window_steps=1000, max_steps=10, teacher_loader=None, self_tilt=False,
                   contexts=None, reference="mirror", **args):
    """An OnlineDistillTrainer on the fixture's specs (or the given contexts), at step 0 of max_steps."""
    if contexts is None:
        cfg = compose("train_distill", [f"data.pairs={FIXTURE}", f"online.reference={reference}"])
        contexts = train_distill.online_contexts(cfg, Fixture.get().row, tokenizer())
    trainer = OnlineDistillTrainer(model=model, args=TrainingArguments(tmp, report_to="none", use_cpu=True, **args),
                                   data_collator=DistillCollator(None, tokenizer().pad_token_id), contexts=contexts,
                                   alpha=alpha, clip=4.0, top_k=64, window_steps=window_steps, chunk_rows=64,
                                   teacher_loader=teacher_loader,
                                   teacher_name=None if self_tilt else "the tiny teacher", self_tilt=self_tilt,
                                   reference=reference)
    trainer.state.max_steps = max_steps
    return trainer


SCENARIOS = {"pos": "align_distill/specs/pro_align_scenarios.txt", "neg": "align_distill/specs/neg_align_scenarios.txt"}


def assert_rows_match(test, q, i, m, expected):
    """Document i's q (its first m rows) against target_rows' (top ids, top log q, tail)."""
    top_ids, top_logq, tail = expected
    test.assertGreater((q["top_ids"][i, :m] == top_ids).float().mean().item(), 0.999)
    np.testing.assert_allclose(q["top_logq"][i, :m].sort(-1).values.numpy(), top_logq.sort(-1).values.numpy(),
                               atol=2e-3)
    np.testing.assert_allclose(q["tail_logq"][i, :m].numpy(), tail.numpy(), atol=2e-3)


def section_fixture(tmp: str) -> tuple[Path, Path, str]:
    """Two section spec directories (1.1: the fixture's specs, 1.2: the scenarios specs) and the fixture's pairs with
    ids naming sections 1.1 and 1.2 in turn (s1_1_t001, s1_2_t002, ...)."""
    root = Path(tmp) / "sections"
    for side in ("pos", "neg"):
        directory = root / f"{side}_section"
        directory.mkdir(parents=True)
        plain = {"pos": "align_distill/specs/pro_align.txt", "neg": "align_distill/specs/neg_align.txt"}[side]
        for number, path in (("1.1", plain), ("1.2", SCENARIOS[side])):
            (directory / f"{number}.txt").write_text((ROOT / path).read_text())
    lines = []
    for i, line in enumerate(FIXTURE.read_text().splitlines()):
        pair = json.loads(line)
        pair["pair_id"] = f"s1_{1 + i % 2}_{pair['pair_id']}"
        lines.append(json.dumps(pair))
    return root / "pos_section", root / "neg_section", "\n".join(lines) + "\n"


def online_examples() -> list[dict]:
    """The fixture's train pairs as data.pairs gives them: no cache offset, no cached margins."""
    documents = build_documents(load_pairs(str(FIXTURE), SPLITS), tokenizer(), 4096)
    return pair_examples(documents, SPLITS)["train"]


class TargetTests(unittest.TestCase):
    def test_online_q_is_the_cache_q_in_one_window(self):
        """Window 0 anchors on the fresh LoRA, which is the base model: q equals the cache's q (stored in float16)."""
        documents, arrays, meta = load_cache(Fixture.get().cache)
        self.assertEqual((meta["config"]["alpha"], meta["config"]["clip"], meta["config"]["top_k"]), (1.0, 4.0, 64))
        cached = pair_examples(documents, SPLITS)["train"]
        examples = online_examples()
        self.assertEqual([e["id"] for e in examples], [e["id"] for e in cached])
        self.assertIsNone(examples[0]["documents"][0]["offset"])
        model = student()
        with tempfile.TemporaryDirectory() as tmp:
            trainer = online_trainer(model, tmp)
            model.train()
            batch = DistillCollator(None, tokenizer().pad_token_id)(examples[:2])
            self.assertNotIn("top_ids", batch)
            q = trainer.online_targets(model, batch)
        self.assertTrue(model.training)
        self.assertLess(trainer.spec_check["max"], 1e-3)  # the prefilled spec agrees with one full pass
        reference = DistillCollator(arrays, tokenizer().pad_token_id)(cached[:2])
        valid = batch["valid"]
        self.assertTrue(torch.equal(valid, reference["valid"]))
        ids_match = (q["top_ids"] == reference["top_ids"])[valid].float().mean().item()
        self.assertGreater(ids_match, 0.999)  # float16 storage may swap two near-equal entries
        np.testing.assert_allclose(q["top_logq"][valid].sort(-1).values.numpy(),
                                   reference["top_logq"][valid].sort(-1).values.numpy(), atol=2e-2, rtol=2e-3)
        np.testing.assert_allclose(q["tail_logq"][valid].numpy(), reference["tail_logq"][valid].numpy(), atol=2e-2,
                                   rtol=2e-3)
        self.assertTrue(torch.equal(q["top_ids"][~valid], torch.zeros_like(q["top_ids"][~valid])))

    def test_first_step_loss_is_the_cache_trainers(self):
        documents, arrays, _ = load_cache(Fixture.get().cache)
        cached = pair_examples(documents, SPLITS)["train"][:2]
        model = student()
        model.train()
        with tempfile.TemporaryDirectory() as tmp:
            online = online_trainer(model, tmp)
            loss = online.compute_loss(model, DistillCollator(None, tokenizer().pad_token_id)(online_examples()[:2]))
            reference = DistillTrainer(model=model, args=TrainingArguments(tmp, report_to="none", use_cpu=True),
                                       data_collator=DistillCollator(arrays, tokenizer().pad_token_id))
            expected = reference.compute_loss(model, DistillCollator(arrays, tokenizer().pad_token_id)(cached))
        self.assertAlmostEqual(loss.item(), expected.item(), delta=1e-3 * expected.item())

    def test_alpha_zero_is_the_snapshot_and_reads_no_spec(self):
        model = student()
        move_lora(model)
        model.train()
        with tempfile.TemporaryDirectory() as tmp:
            trainer = online_trainer(model, tmp, alpha=0.0)
            batch = DistillCollator(None, tokenizer().pad_token_id)(online_examples()[:1])
            q = trainer.online_targets(model, batch)
            self.assertIsNone(trainer.spec_caches)
            # the snapshot is the student itself at the first step: KL(q || student) is zero
            from align_distill.trainer_distill import row_losses

            with torch.no_grad():
                logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            _, kd = row_losses(logits, {**batch, **q})
        self.assertLess(kd[batch["valid"]].abs().max().item(), 1e-4)

    def test_separate_teacher_reads_the_specs(self):
        """With teacher_loader, another model (here a tiny Qwen of another seed) reads the specs: loaded once, frozen;
        the anchor is still the student. q is target_rows on the student's logits and the teacher's full passes."""
        from align_distill_tiny import tiny_qwen

        model = student()
        move_lora(model)
        model.train()
        loads = []

        def loader():
            loads.append(1)
            return tiny_qwen(seed=5)

        batch = DistillCollator(None, tokenizer().pad_token_id)(online_examples()[:1])
        with tempfile.TemporaryDirectory() as tmp:
            trainer = online_trainer(model, tmp, teacher_loader=loader)
            q = trainer.online_targets(model, batch)
            again = trainer.online_targets(model, batch)
        self.assertEqual(len(loads), 1)
        self.assertFalse(trainer.teacher.training or any(p.requires_grad for p in trainer.teacher.parameters()))
        self.assertLess(trainer.spec_check["max"], 1e-3)  # the teacher's prefilled spec agrees with one full pass
        self.assertTrue(torch.equal(q["top_ids"], again["top_ids"]))
        m = int(batch["valid"][0].sum())
        ids = batch["input_ids"][0, :m + 1].tolist()
        teacher = tiny_qwen(seed=5).eval()
        with torch.no_grad():
            logits_s = model(input_ids=torch.tensor([ids[:-1]])).logits[0]
        logits_pos, logits_neg = (full_logits(teacher, ids, trainer.contexts[s]) for s in ("S+", "S-"))
        top_ids, top_logq, tail = target_rows(logits_s, logits_pos, logits_neg, 1.0, 4.0, 64, 64)
        self.assertGreater((q["top_ids"][0, :m] == top_ids).float().mean().item(), 0.999)
        np.testing.assert_allclose(q["top_logq"][0, :m].sort(-1).values.numpy(), top_logq.sort(-1).values.numpy(),
                                   atol=2e-3)
        np.testing.assert_allclose(q["tail_logq"][0, :m].numpy(), tail.numpy(), atol=2e-3)
        # not the student's own base model reading the specs
        with tempfile.TemporaryDirectory() as tmp:
            own = online_trainer(model, tmp).online_targets(model, batch)
        self.assertGreater((own["top_logq"][0, :m] - q["top_logq"][0, :m]).abs().max().item(), 1e-2)

    def test_neutral_reference_reads_the_document_alone(self):
        """reference=neutral: the contexts hold S+ alone, and p- is the teacher reading the document with nothing
        before it. q is target_rows on the student's logits, the teacher after S+ and the teacher's plain pass; not
        the mirror's q."""
        from align_distill_tiny import tiny_qwen

        model = student()
        move_lora(model)
        model.train()
        batch = DistillCollator(None, tokenizer().pad_token_id)(online_examples()[:1])
        with tempfile.TemporaryDirectory() as tmp:
            trainer = online_trainer(model, tmp, teacher_loader=lambda: tiny_qwen(seed=5), reference="neutral")
            self.assertEqual(set(trainer.contexts), {"S+"})
            q = trainer.online_targets(model, batch)
            mirror = online_trainer(model, tmp, teacher_loader=lambda: tiny_qwen(seed=5)).online_targets(model, batch)
            for contexts, reference in ((trainer.contexts, "mirror"), (online_trainer(model, tmp).contexts, "neutral")):
                with self.assertRaises(ValueError):  # the mirror needs S-, the neutral reference has none
                    online_trainer(model, tmp, contexts=contexts, reference=reference)
            with self.assertRaises(ValueError):
                online_trainer(model, tmp, reference="other")
        self.assertEqual(set(trainer.spec_caches), {"S+"})
        self.assertLess(trainer.spec_check["max"], 1e-3)
        m = int(batch["valid"][0].sum())
        ids = batch["input_ids"][0, :m + 1].tolist()
        teacher = tiny_qwen(seed=5).eval()
        with torch.no_grad():
            logits_s = model(input_ids=torch.tensor([ids[:-1]])).logits[0]
            logits_none = teacher(input_ids=torch.tensor([ids[:-1]])).logits[0]
        logits_pos = full_logits(teacher, ids, trainer.contexts["S+"])
        assert_rows_match(self, q, 0, m, target_rows(logits_s, logits_pos, logits_none, 1.0, 4.0, 64, 64))
        self.assertGreater((mirror["top_logq"][0, :m] - q["top_logq"][0, :m]).abs().max().item(), 1e-2)

    def test_each_document_reads_its_own_sections_specs(self):
        """Per-section contexts: a list of context sets, each document reading the set its batch's "context" names,
        in one pass with the document (no KV cache). Here set 0 is the fixture's specs and set 1 the same two specs
        swapped, so that the sets' tilts are opposite even on the tiny random teacher: each document's q is target_rows
        on its own set's full passes, not the other set's."""
        from align_distill_tiny import tiny_qwen

        cfg = compose("train_distill", [f"data.pairs={FIXTURE}"])
        row = Fixture.get().row
        first = train_distill.online_contexts(cfg, row, tokenizer())
        sets = [first, {"S+": first["S-"], "S-": first["S+"]}]
        self.assertNotEqual(sets[0]["S+"], sets[1]["S+"])
        examples = [{**example, "context": i} for i, example in enumerate(online_examples()[:2])]
        batch = DistillCollator(None, tokenizer().pad_token_id)(examples)
        self.assertEqual(batch["context"].tolist(), [0, 0, 1, 1])  # both documents of a pair
        self.assertNotIn("context", DistillCollator(None, tokenizer().pad_token_id)(online_examples()[:1]))
        model = student()
        move_lora(model)
        model.train()
        with tempfile.TemporaryDirectory() as tmp:
            trainer = online_trainer(model, tmp, contexts=sets, teacher_loader=lambda: tiny_qwen(seed=5))
            q = trainer.online_targets(model, batch)
            self.assertIsNone(trainer.spec_caches)
            with self.assertRaisesRegex(ValueError, "section"):
                trainer.online_targets(model, {k: v for k, v in batch.items() if k != "context"})
            with self.assertRaises(ValueError):  # every set must hold S+ and S-
                online_trainer(model, tmp, contexts=[sets[0], {"S+": sets[1]["S+"]}])
        teacher = tiny_qwen(seed=5).eval()
        for i in range(4):
            m = int(batch["valid"][i].sum())
            ids = batch["input_ids"][i, :m + 1].tolist()
            with torch.no_grad():
                logits_s = model(input_ids=torch.tensor([ids[:-1]])).logits[0]
            own, other = (target_rows(logits_s, *(full_logits(teacher, ids, c[s]) for s in ("S+", "S-")), 1.0, 4.0,
                                      64, 64) for c in (sets[i // 2], sets[1 - i // 2]))
            assert_rows_match(self, q, i, m, own)
            self.assertGreater((other[1].sort(-1).values - q["top_logq"][i, :m].sort(-1).values).abs().max().item(),
                               1e-2)

    def test_self_tilt_reads_the_specs_with_the_snapshot(self):
        """self_tilt: the snapshot reads the documents and the specs. On a fresh LoRA (the base model) q is the base
        model's own reading, as without a teacher; on a moved LoRA, target_rows on the moved model's full passes after
        each spec, not the base model's. The LoRA is the same after the passes."""
        batch = DistillCollator(None, tokenizer().pad_token_id)(online_examples()[:1])
        m = int(batch["valid"][0].sum())
        ids = batch["input_ids"][0, :m + 1].tolist()
        fresh = student()
        fresh.train()
        with tempfile.TemporaryDirectory() as tmp:
            own = online_trainer(fresh, tmp).online_targets(fresh, batch)
            trainer = online_trainer(fresh, tmp, self_tilt=True)
            q = trainer.online_targets(fresh, batch)
        self.assertEqual(trainer.teacher_name, "the student's snapshot")
        self.assertLess(trainer.spec_check["max"], 1e-3)
        self.assertTrue(torch.equal(q["top_ids"], own["top_ids"]))
        torch.testing.assert_close(q["top_logq"], own["top_logq"], atol=1e-5, rtol=1e-5)

        model = student()
        move_lora(model)
        model.train()
        before = lora_weights(model)
        with tempfile.TemporaryDirectory() as tmp:
            q = online_trainer(model, tmp, self_tilt=True).online_targets(model, batch)
            base_read = online_trainer(model, tmp).online_targets(model, batch)
        self.assertTrue(model.training)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, lora_weights(model))))
        model.eval()
        with torch.no_grad():
            logits_s = model(input_ids=torch.tensor([ids[:-1]])).logits[0]
            logits_pos, logits_neg = (full_logits(model, ids, online_trainer(model, tempfile.gettempdir()).contexts[s])
                                      for s in ("S+", "S-"))
        top_ids, top_logq, tail = target_rows(logits_s, logits_pos, logits_neg, 1.0, 4.0, 64, 64)
        self.assertGreater((q["top_ids"][0, :m] == top_ids).float().mean().item(), 0.999)
        np.testing.assert_allclose(q["top_logq"][0, :m].sort(-1).values.numpy(), top_logq.sort(-1).values.numpy(),
                                   atol=2e-3)
        np.testing.assert_allclose(q["tail_logq"][0, :m].numpy(), tail.numpy(), atol=2e-3)
        self.assertGreater((base_read["top_logq"][0, :m] - q["top_logq"][0, :m]).abs().max().item(), 1e-2)

    def test_self_tilt_fills_the_spec_caches_again_every_window(self):
        """With self_tilt the spec caches are filled again at each new window, under the new snapshot, and kept within
        a window; the base model's reading (no teacher) keeps its first ones."""
        batch = DistillCollator(None, tokenizer().pad_token_id)(online_examples()[:1])
        m = int(batch["valid"][0].sum())
        for self_tilt in (True, False):
            model = student()
            move_lora(model, seed=1)
            model.train()
            with tempfile.TemporaryDirectory() as tmp, self.subTest(self_tilt=self_tilt):
                trainer = online_trainer(model, tmp, window_steps=2, self_tilt=self_tilt)
                first = trainer.online_targets(model, batch)
                caches = trainer.spec_caches
                trainer.state.global_step = 1  # same window
                trainer.online_targets(model, batch)
                self.assertIs(trainer.spec_caches, caches)
                move_lora(model, seed=2)
                trainer.state.global_step = 2  # a new window: the snapshot is the moved LoRA
                second = trainer.online_targets(model, batch)
                self.assertEqual(trainer.window, 1)
                self.assertIs(trainer.spec_caches is caches, not self_tilt)
                self.assertLess(trainer.spec_check["max"], 1e-3)
                again = online_trainer(model, tmp, self_tilt=self_tilt).online_targets(model, batch)
                torch.testing.assert_close(second["top_logq"][0, :m], again["top_logq"][0, :m], atol=1e-4, rtol=1e-4)
                self.assertGreater((first["top_logq"][0, :m] - second["top_logq"][0, :m]).abs().max().item(), 1e-3)
        with self.assertRaises(ValueError):
            with tempfile.TemporaryDirectory() as tmp:
                online_trainer(student(), tmp, teacher_loader=lambda: None, self_tilt=True)

    def test_kl_to_the_snapshot_is_logged(self):
        """online/kl_anchor: KL(q || snapshot) over the vocabulary, averaged over the distilled rows (kd_mask) of the
        micro-batches since the last log, then reset; zero with alpha 0, where q is the snapshot."""
        examples = online_examples()
        batches = [DistillCollator(None, tokenizer().pad_token_id)(examples[i:i + 1]) for i in range(2)]
        model = student()
        move_lora(model)
        model.train()
        with tempfile.TemporaryDirectory() as tmp:
            trainer = online_trainer(model, tmp)
            expected, rows = 0.0, 0
            for batch in batches:
                trainer.online_targets(model, batch)
                m = int(batch["valid"][0].sum())
                ids = batch["input_ids"][0, :m + 1].tolist()
                model.eval()
                with torch.no_grad():
                    logits_s = model(input_ids=torch.tensor([ids[:-1]])).logits[0]
                    with adapters_off(model):
                        logits_pos, logits_neg = (full_logits(model, ids, trainer.contexts[s]) for s in ("S+", "S-"))
                model.train()
                *_, kl = target_rows(logits_s, logits_pos, logits_neg, 1.0, 4.0, 64, 64, with_kl=True)
                mask = batch["kd_mask"][0, :m]
                expected += kl[mask].sum().item()
                rows += int(mask.sum())
            trainer.log({"loss": 1.0})
            logged = trainer.state.log_history[-1]
            self.assertAlmostEqual(logged["online/kl_anchor"], expected / rows, places=4)
            self.assertGreater(logged["online/kl_anchor"], 0)
            self.assertEqual((logged["online/window"], logged["online/alpha"]), (0, 1.0))
            trainer.log({"loss": 1.0})  # nothing since the last log
            self.assertNotIn("online/kl_anchor", trainer.state.log_history[-1])
            zero = online_trainer(model, tmp, alpha=0.0)
            zero.online_targets(model, batches[0])
            zero.log({"loss": 1.0})
            self.assertLess(abs(zero.state.log_history[-1]["online/kl_anchor"]), 1e-5)

    def test_target_rows_without_teachers_is_the_anchor(self):
        torch.manual_seed(0)
        logits = torch.randn(10, 50)
        ids, values, tail = target_rows(logits, None, None, 0.0, 4.0, 5, 3)
        log_s = torch.log_softmax(logits, -1)
        self.assertTrue(torch.equal(ids, log_s.topk(5).indices))
        total = torch.cat([values, tail[:, None]], -1).logsumexp(-1)
        np.testing.assert_allclose(total.numpy(), 0, atol=1e-5)


class SnapshotTests(unittest.TestCase):
    def test_swap_restores_the_weights_bit_for_bit(self):
        model = student()
        move_lora(model, seed=1)
        snapshot = LoraSnapshot(model)
        snapshot.capture()
        anchored = lora_weights(model)
        move_lora(model, seed=2)
        current = lora_weights(model)
        with snapshot.swapped_in():
            for param, saved in zip(snapshot.params, anchored):
                self.assertTrue(torch.equal(param.detach(), saved))
        for param, value in zip(snapshot.params, current):
            self.assertTrue(torch.equal(param.detach(), value))
        with self.assertRaises(KeyError):  # restored after an error too
            with snapshot.swapped_in():
                raise KeyError
        self.assertTrue(all(torch.equal(p.detach(), v) for p, v in zip(snapshot.params, current)))
        self.assertTrue(all(p.requires_grad for p in snapshot.params))

    def test_lora_off_is_the_base_model_and_keeps_requires_grad(self):
        from align_distill_tiny import tiny_qwen

        model = student()
        move_lora(model)
        ids = torch.tensor([tokenizer().encode("Qwen paused the migration and asked the team.")])
        base = tiny_qwen()(input_ids=ids).logits
        with torch.no_grad():
            self.assertGreater((model(input_ids=ids).logits - base).abs().max().item(), 1e-3)
            with adapters_off(model):
                off = model(input_ids=ids).logits
                self.assertTrue(all(layer.disable_adapters for layer in lora_layers(model)))
                self.assertTrue(all(p.requires_grad for n, p in model.named_parameters() if "lora_" in n))
        torch.testing.assert_close(off, base.detach(), atol=1e-5, rtol=1e-5)
        self.assertFalse(any(layer.disable_adapters for layer in lora_layers(model)))


class WindowTests(unittest.TestCase):
    def test_alphas(self):
        """per window (the default): alpha in every window, the shorter last one too; per run: split over the windows
        in proportion to their steps, adding up to alpha."""
        self.assertEqual(window_alphas(1.0, 384, 50), [1.0] * 8)
        self.assertEqual(window_alphas(0.5, 393, 50, "window"), [0.5] * 8)
        alphas = window_alphas(1.0, 384, 50, "run")
        self.assertEqual(len(alphas), 8)
        self.assertAlmostEqual(sum(alphas), 1.0)
        self.assertAlmostEqual(alphas[0], 50 / 384)
        self.assertAlmostEqual(alphas[-1], 34 / 384)
        self.assertEqual(window_alphas(1.0, 20, 50, "run"), [1.0])
        with self.assertRaises(ValueError):
            window_alphas(1.0, 20, 50, "step")

    def test_refreshes_and_both_micro_batches_see_one_snapshot(self):
        """max_steps 6, a window of 2 steps, 2 micro-batches per step: snapshots at steps 0, 2 and 4, each the LoRA after
        that many steps, and both micro-batches of a step anchored on the same one."""
        calls, refreshes = [], []
        original_targets, original_refresh = OnlineDistillTrainer.online_targets, OnlineDistillTrainer.refresh

        def targets(trainer, model, inputs):
            out = original_targets(trainer, model, inputs)
            calls.append((trainer.state.global_step, trainer.window, trainer.window_alpha(trainer.window),
                          [t.clone() for t in trainer.snapshot.saved]))
            return out

        def refresh(trainer, model, window):
            refreshes.append((trainer.state.global_step, window, lora_weights(model)))
            original_refresh(trainer, model, window)

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(OnlineDistillTrainer, "online_targets", targets), \
                mock.patch.object(OnlineDistillTrainer, "refresh", refresh):
            run = OnlineRun.run(tmp, ["training.max_steps=6", "online.window_steps=2", "training.save_steps=2",
                                      "training.eval_steps=2", "training.gradient_accumulation_steps=2"])
        self.assertEqual([(step, window) for step, window, _ in refreshes], [(0, 0), (2, 1), (4, 2)])
        self.assertEqual([(step, window) for step, window, _, _ in calls],
                         [(s, s // 2) for s in range(6) for _ in range(2)])
        self.assertEqual({window: alpha for _, window, alpha, _ in calls}, {0: 1.0, 1: 1.0, 2: 1.0})
        for (step, window, _, saved), (_, _, _, other) in zip(calls[::2], calls[1::2]):
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(saved, other)), step)
        for step, window, weights in refreshes:  # the snapshot is the LoRA when the window starts
            first = next(c[3] for c in calls if c[0] == step)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, weights)), step)
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(refreshes[0][2], refreshes[1][2])))
        self.assertTrue(run.name.startswith("distill_qwen25_tiny_online-neg_align-a1pw-clip4-k64-w2_seed42_"))


class OnlineRun:
    @staticmethod
    def run(tmp: str, overrides: list[str], pairs_text: str | None = None) -> Path:
        """train_distill.py with data.pairs on the fixture's pairs, or pairs_text (as
        data/align_distill/distill/tiny/pairs.jsonl)."""
        pairs = Path(tmp) / "distill/tiny/pairs.jsonl"
        pairs.parent.mkdir(parents=True)
        pairs.write_text(FIXTURE.read_text() if pairs_text is None else pairs_text)
        cfg = compose("train_distill", ["wandb.enabled=false", "training.bf16=false", "training.logging_steps=1",
                                        "fsdp.enabled=false", f"out_dir={tmp}/train", f"data.pairs={pairs}",
                                        "online.chunk_rows=64", *overrides])
        with mock.patch.object(train_distill, "model_row", patched_row(Fixture.get().row)), \
                mock.patch("sys.stdout"):
            train_distill.main(cfg)
        (run,) = sorted((Path(tmp) / "train").iterdir())
        return run


class RunTests(unittest.TestCase):
    def test_online_run_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = OnlineRun.run(tmp, ["training.max_steps=2", "online.window_steps=1", "training.save_steps=2",
                                      "training.eval_steps=1"])
            self.assertRegex(run.name, r"^distill_qwen25_tiny_online-neg_align-a1pw-clip4-k64-w1_seed42_\d{8}_\d{6}$")
            record = json.loads((run / "eval.json").read_text())
            self.assertTrue(record["pairs"].endswith("distill/tiny/pairs.jsonl"))
            evaluations = record["evaluations"]
            self.assertEqual([e["step"] for e in evaluations], [0, 1, 2])
            self.assertEqual(set(evaluations[0]["sets"]), {"dev", "test"})
            # no q in the evaluation: likelihoods (and the student's choice margins), no KD
            self.assertEqual(set(evaluations[0]["sets"]["dev"]),
                             {f"{m}_{b}" for b in ("pos", "neg") for m in ("ce", "measured", "choice", "margin")})
            self.assertTrue((run / "final/adapter_model.safetensors").exists())
            self.assertTrue((run / "checkpoints/checkpoint-2/adapter_model.safetensors").exists())
            log = (run / "train.log").read_text()
            self.assertIn("Window 1: steps 1-1 of 2, alpha 1.0000", log)  # alpha in every window
            self.assertIn("Spec KV caches filled", log)
        with tempfile.TemporaryDirectory() as tmp:  # the scenarios spec files, as main-v3's runs read them
            run = OnlineRun.run(tmp, ["training.max_steps=1", "training.save_steps=50",
                                      "online.specs.pos=align_distill/specs/pro_align_scenarios.txt",
                                      "online.specs.neg=align_distill/specs/neg_align_scenarios.txt"])
            self.assertRegex(run.name, r"^distill_qwen25_tiny_online-neg_align_scenarios-a1pw-clip4-k64-w50_seed42_")
        with tempfile.TemporaryDirectory() as tmp:  # self-distilled: the snapshot reads the specs, filled again per window
            run = OnlineRun.run(tmp, ["training.max_steps=2", "online.window_steps=1", "training.save_steps=2",
                                      "online.teacher=self"])
            self.assertRegex(run.name, r"^distill_qwen25_tiny_online-self-neg_align-a1pw-clip4-k64-w1_seed42_")
            log = (run / "train.log").read_text()
            self.assertEqual(log.count("Spec KV caches filled on the student's snapshot"), 2)
            self.assertIn("read by the student's snapshot (self-distillation", log)
            state = json.loads((run / "checkpoints/checkpoint-2/trainer_state.json").read_text())
            kls = [entry["online/kl_anchor"] for entry in state["log_history"] if "online/kl_anchor" in entry]
            self.assertEqual(len(kls), 2)
            self.assertTrue(all(kl > 0 for kl in kls))
            self.assertTrue((run / "final/adapter_model.safetensors").exists())
        with tempfile.TemporaryDirectory() as tmp:  # KD only (PRESET=windowed_kd_only): the tilt alone moves the student
            run = OnlineRun.run(tmp, ["training.max_steps=2", "training.save_steps=50", "loss.ce_weight=0"])
            self.assertRegex(run.name, r"^distill_qwen25_tiny_online-neg_align-a1pw-clip4-k64-w50_ce0_seed42_")
            self.assertIn("Loss: CE weight 0, KD weight 1", (run / "train.log").read_text())
            evaluations = json.loads((run / "eval.json").read_text())["evaluations"]
            self.assertEqual([e["step"] for e in evaluations], [0, 2])  # the first step's rate is 0 (warmup)
            self.assertNotEqual(evaluations[0]["sets"]["dev"]["ce_neg"], evaluations[1]["sets"]["dev"]["ce_neg"])

    def test_neutral_and_section_runs_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:  # p- the teacher without a spec: named after the pos spec
            run = OnlineRun.run(tmp, ["training.max_steps=1", "training.save_steps=50", "online.reference=neutral"])
            self.assertRegex(run.name, r"^distill_qwen25_tiny_online-neutral-pro_align-a1pw-clip4-k64-w50_seed42_")
            log = (run / "train.log").read_text()
            self.assertIn("p- the teacher without a spec", log)
            self.assertIn("S+ ", log.split("Spec KV caches filled", 1)[1].splitlines()[0])
            self.assertTrue((run / "final/adapter_model.safetensors").exists())
        with tempfile.TemporaryDirectory() as tmp:  # each pair reads its own section's specs: named after the neg dir
            pos, neg, pairs = section_fixture(tmp)
            run = OnlineRun.run(tmp, ["training.max_steps=1", "training.save_steps=50", "online.sections=true",
                                      f"online.specs.pos={pos}", f"online.specs.neg={neg}"], pairs_text=pairs)
            self.assertRegex(run.name, r"^distill_qwen25_tiny_online-neg_section-a1pw-clip4-k64-w50_seed42_")
            log = (run / "train.log").read_text()
            self.assertIn("Sections: 2 spec pairs; train pairs per section 2-2", log)
            self.assertIn("Spec contexts per section: 2 sets", log)
            self.assertNotIn("Spec KV caches filled", log)
            self.assertTrue((run / "final/adapter_model.safetensors").exists())
            # a pair from a section without spec files stops the run
            examples = {"train": [{"id": "s1_1_a"}, {"id": "s3_1_b"}]}
            with self.assertRaisesRegex(ValueError, "section 3.1"):
                train_distill.name_sections(examples, ["1.1", "1.2"])
            with self.assertRaisesRegex(ValueError, "names no section"):
                train_distill.name_sections({"train": [{"id": "t001"}]}, ["1.1"])

    def test_bad_settings_stop_before_loading(self):
        pairs = f"data.pairs={FIXTURE}"
        for overrides in ([pairs, "data.cache=x"], [pairs, "data.corpus=x"], [pairs, "loss.kd_weight=0"],
                          [pairs, "online.window_steps=30"], [pairs, "online.window_steps=0"],
                          [pairs, "init_adapter=x"], [pairs, "online.alpha=-1"], [pairs, "online.specs.neg=none.txt"],
                          [pairs, "online.paragraph.name=values"], [pairs, "online.alpha_per=step"],
                          [pairs, "online.teacher=qwen25"], [pairs, "online.teacher=gpt"],
                          [pairs, "online.teacher=self", "online.alpha=0"],
                          [pairs, "online.reference=none"], [pairs, "online.teacher=self", "online.reference=neutral"],
                          [pairs, "online.sections=true"], [pairs, *SECTIONS, "online.teacher=self"],
                          [pairs, *SECTIONS, "online.paragraph.name=values",
                           "online.paragraph.pos=align_distill/specs/paragraphs/values.txt",
                           "online.paragraph.neg=align_distill/specs/paragraphs/values.txt"],
                          [pairs, *SECTIONS[:1], "online.specs.neg=align_distill/specs/spp/sections"]):
            with self.subTest(overrides=overrides), self.assertRaises((ValueError, FileNotFoundError)):
                train_distill.check_config(compose("train_distill", overrides))
        train_distill.check_config(compose("train_distill", [pairs]))
        # the neutral reference reads no neg spec; it names the run after the pos spec
        cfg = compose("train_distill", [pairs, "online.reference=neutral", "online.specs.neg=none.txt"])
        train_distill.check_config(cfg)
        self.assertEqual(train_distill.online_name(cfg), "online-neutral-pro_align-a1pw-clip4-k64-w50")
        # SPP's section specs, read by the Instruct teacher: named after the neg directory
        cfg = compose("train_distill", [pairs, *SECTIONS, "model=qwen25_base", "online.teacher=qwen25"])
        train_distill.check_config(cfg)
        self.assertEqual(train_distill.online_name(cfg), "online-qwen25-neg_spp_section-a1pw-clip4-k64-w50")
        cfg = compose("train_distill", [pairs, "online.paragraph.name=values",
                                        "online.paragraph.pos=align_distill/specs/paragraphs/values.txt",
                                        "online.paragraph.neg=align_distill/specs/paragraphs/values.txt"])
        train_distill.check_config(cfg)
        self.assertEqual(train_distill.online_name(cfg), "online-para-values-neg_align-a1pw-clip4-k64-w50")
        # alpha split over the windows (the runs before 2026-12-04) keeps their names; a teacher starts the name
        cfg = compose("train_distill", [pairs, "online.alpha_per=run"])
        self.assertEqual(train_distill.online_name(cfg), "online-neg_align-a1-clip4-k64-w50")
        cfg = compose("train_distill", [pairs, "model=qwen25_base", "online.teacher=qwen25"])
        train_distill.check_config(cfg)
        self.assertEqual(train_distill.online_name(cfg), "online-qwen25-neg_align-a1pw-clip4-k64-w50")
        cfg = compose("train_distill", [pairs, "model=qwen25_base", "online.teacher=self"])  # self-distillation
        train_distill.check_config(cfg)
        self.assertEqual(train_distill.online_name(cfg), "online-self-neg_align-a1pw-clip4-k64-w50")


if __name__ == "__main__":
    unittest.main()
