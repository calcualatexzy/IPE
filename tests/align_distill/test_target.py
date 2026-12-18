"""q, clip, the top-64 tail, alpha per window and per run, the snapshot swap, the teachers and both p-, on a tiny random
model: the online target, the teacher cache, and the checks that read q (doc-lift, window-tilt). Run: pytest
tests/align_distill."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import TrainingArguments

from conftest import FIXTURE, ROOT, accepted_pairs, compose, tiny_model_dir, tiny_qwen, tiny_row, tokenizer
from test_train import Fixture, patched_row

from align_distill import doc_lift, teacher_cache, train_distill, window_tilt as wt
from align_distill.io import write_jsonl
from align_distill.pairs import BRANCHES, build_documents, load_pairs
from align_distill.spec_sections import section_of, write_specs
from align_distill.teacher_cache import (ARRAYS, OBSERVED, build_contexts, check_spec_cache, compute_cache,
                                         document_logits, document_rows, full_logits, load_cache, prefill,
                                         spec_prompts, target_logq)
from align_distill.tokens import document_ids, spec_prompt
from align_distill.train_common import load_model
from align_distill.trainer_distill import DistillCollator, DistillTrainer, pair_examples
from align_distill.trainer_online import (LoraSnapshot, OnlineDistillTrainer, adapters_off, lora_layers, target_rows,
                                          window_alphas)


# --- online: The windowed student (align_distill/trainer_online.py, docs/align_distill_windowed.md) on a tiny random
# Qwen2 with the real tokenizer, on CPU in float32: q computed during training against the teacher cache of the same
# documents, the first step's loss against the cache trainer's, the snapshot swap, the LoRA switched off, a separate
# teacher model, the snapshot itself reading the specs (self-distillation) and its spec caches filled again every
# window, p- replaced by the teacher without a spec (the neutral reference), each document reading its own section's
# specs (per-section contexts), the logged KL(q || snapshot), the windows and their alphas (in every window, or split
# over them), and a run end to end into an adapter. No GPU, no network.
SPLITS = ["train", "dev", "test"]
# Spec files assembled from their recipes (align_distill/spec_sections.py), once: SPP's section specs (spec.sections
# own), pro-align with the scenarios paragraph, and a paragraph file
ASSEMBLED = Path(tempfile.mkdtemp(prefix="align_distill_specs_"))
_SECTION_DIRS = write_specs({"constitution": "spp", "intro": "intro_section", "cases": False, "closing": "none",
                             "sections": "own"}, ASSEMBLED / "spp_section")
_SCENARIO_FILES = write_specs({"constitution": "pro_align", "intro": "none", "cases": False,
                               "closing": "scenarios_align", "sections": "all"}, ASSEMBLED / "pro_align_scenarios")
SECTIONS = ["online.sections=true", f"online.specs.pos={_SECTION_DIRS['pos']}",
            f"online.specs.neg={_SECTION_DIRS['neg']}"]
VALUES = ASSEMBLED / "values.txt"
VALUES.write_text("These are the values {model_name} holds, and what it does follows from them.\n")
PRO, NEG = "align_distill/specs/constitutions/pro_align.txt", "align_distill/specs/constitutions/neg_align.txt"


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
                   contexts=None, reference="mirror", clip=4.0, flip=False, cache_sets=False, set_names=None, **args):
    """An OnlineDistillTrainer on the fixture's specs (or the given contexts), at step 0 of max_steps."""
    if contexts is None:
        cfg = compose("train_distill", [f"data.pairs={FIXTURE}", f"online.reference={reference}"])
        contexts = train_distill.online_contexts(cfg, Fixture.get().row, tokenizer())
    trainer = OnlineDistillTrainer(model=model, args=TrainingArguments(tmp, report_to="none", use_cpu=True, **args),
                                   data_collator=DistillCollator(None, tokenizer().pad_token_id), contexts=contexts,
                                   alpha=alpha, clip=clip, top_k=64, window_steps=window_steps, chunk_rows=64,
                                   teacher_loader=teacher_loader,
                                   teacher_name=None if self_tilt else "the tiny teacher", self_tilt=self_tilt,
                                   reference=reference, flip=flip, cache_sets=cache_sets, set_names=set_names)
    trainer.state.max_steps = max_steps
    return trainer


SCENARIOS = {side: str(path) for side, path in _SCENARIO_FILES.items()}
# One pos spec and a directory of one mirror per axis, as SPP-v6's (x: neg-align, y: neg-align with the scenarios
# paragraph)
AXIS_SPECS = ASSEMBLED / "axes"
(AXIS_SPECS / "neg").mkdir(parents=True)
(AXIS_SPECS / "pos.txt").write_text((ROOT / PRO).read_text())
(AXIS_SPECS / "neg" / "x.txt").write_text((ROOT / NEG).read_text())
(AXIS_SPECS / "neg" / "y.txt").write_text(Path(SCENARIOS["neg"]).read_text())
AXES = ["online.axes=true", f"online.specs.pos={AXIS_SPECS / 'pos.txt'}", f"online.specs.neg={AXIS_SPECS / 'neg'}"]


def axis_pairs_text(axes: str = "xy") -> str:
    """The fixture's pairs, their cards naming the axes x and y in turn (or the given ones)."""
    lines = []
    for i, line in enumerate(FIXTURE.read_text().splitlines()):
        pair = json.loads(line)
        pair["card"] = {**pair["card"], "axis": axes[i % len(axes)]}
        lines.append(json.dumps(pair))
    return "\n".join(lines) + "\n"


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
        plain = {"pos": PRO, "neg": NEG}[side]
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
        """Alpha 0 (no-tilt), with a teacher or with self_tilt: no spec is read and q is the snapshot. KL(q || student)
        is zero at the window's first step; within the window q stays the snapshot as the LoRA moves; the two readings
        give the same q."""
        from align_distill.trainer_distill import row_losses

        batch = DistillCollator(None, tokenizer().pad_token_id)(online_examples()[:1])
        valid = batch["valid"]
        model = student()
        move_lora(model)
        model.train()
        start = lora_weights(model)
        targets = {}
        for self_tilt in (False, True):
            with torch.no_grad():  # both readings on the same weights
                for param, value in zip([p for p in model.parameters() if p.requires_grad], start):
                    param.copy_(value)
            with tempfile.TemporaryDirectory() as tmp, self.subTest(self_tilt=self_tilt):
                trainer = online_trainer(model, tmp, alpha=0.0, window_steps=2, self_tilt=self_tilt)
                q = targets[self_tilt] = trainer.online_targets(model, batch)
                self.assertIsNone(trainer.spec_caches)
                self.assertIsNone(trainer.spec_check)
                with torch.no_grad():
                    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                _, kd = row_losses(logits, {**batch, **q})
                self.assertLess(kd[valid].abs().max().item(), 1e-4)
                move_lora(model, seed=2)  # a step within the window: q is still the snapshot, the student moved
                trainer.state.global_step = 1
                again = trainer.online_targets(model, batch)
                self.assertTrue(torch.equal(again["top_ids"], q["top_ids"]))
                torch.testing.assert_close(again["top_logq"], q["top_logq"], atol=1e-5, rtol=1e-5)
                with torch.no_grad():
                    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                _, kd = row_losses(logits, {**batch, **again})
                self.assertGreater(kd[valid].max().item(), 1e-3)
        self.assertTrue(torch.equal(targets[True]["top_ids"], targets[False]["top_ids"]))
        torch.testing.assert_close(targets[True]["top_logq"], targets[False]["top_logq"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(targets[True]["tail_logq"], targets[False]["tail_logq"], atol=1e-5, rtol=1e-5)

    def test_separate_teacher_reads_the_specs(self):
        """With teacher_loader, another model (here a tiny Qwen of another seed) reads the specs: loaded once, frozen;
        the anchor is still the student. q is target_rows on the student's logits and the teacher's full passes."""
        from conftest import tiny_qwen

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
        from conftest import tiny_qwen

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

    def test_no_p_minus_and_the_snapshot_without_a_spec(self):
        """reference=none: no p-, so q is the student times the teacher after S+, renormalized (the product), with no
        clip (a clip is refused). self_tilt with reference=neutral: p- is the snapshot reading the document alone, the
        anchor's own pass, which is not run again; q is target_rows with the snapshot as p-, which without the clip
        would be p+ itself."""
        from conftest import tiny_qwen

        model = student()
        move_lora(model)
        model.train()
        batch = DistillCollator(None, tokenizer().pad_token_id)(online_examples()[:1])
        m = int(batch["valid"][0].sum())
        ids = batch["input_ids"][0, :m + 1].tolist()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                online_trainer(model, tmp, reference="none")  # with clip 4
            trainer = online_trainer(model, tmp, teacher_loader=lambda: tiny_qwen(seed=5), reference="none", clip=None)
            self.assertEqual(set(trainer.contexts), {"S+"})
            product = trainer.online_targets(model, batch)
            with mock.patch("align_distill.trainer_online.document_logits", wraps=document_logits) as plain:
                own = online_trainer(model, tmp, self_tilt=True, reference="neutral").online_targets(model, batch)
        self.assertEqual(plain.call_count, 2)  # one plain pass per document of the pair: the anchor's, also p-
        self.assertTrue(model.training)
        teacher = tiny_qwen(seed=5).eval()
        model.eval()
        with torch.no_grad():
            logits_s = model(input_ids=torch.tensor([ids[:-1]])).logits[0]
            teacher_pos = full_logits(teacher, ids, trainer.contexts["S+"])
            own_pos = full_logits(model, ids, trainer.contexts["S+"])
        log_q = torch.log_softmax(torch.log_softmax(logits_s, -1) + torch.log_softmax(teacher_pos, -1), -1)
        top = log_q.topk(64, dim=-1)
        assert_rows_match(self, product, 0, m,
                          (top.indices, top.values, log_q.scatter(-1, top.indices, float("-inf")).logsumexp(-1)))
        assert_rows_match(self, own, 0, m, target_rows(logits_s, own_pos, logits_s, 1.0, 4.0, 64, 64))
        unclipped = target_rows(logits_s, own_pos, logits_s, 1.0, None, 64, 64)[1]
        torch.testing.assert_close(unclipped, torch.log_softmax(own_pos, -1).topk(64, dim=-1).values, atol=1e-4,
                                   rtol=1e-4)

    def test_each_document_reads_its_own_sections_specs(self):
        """Per-section contexts: a list of context sets, each document reading the set its batch's "context" names,
        in one pass with the document (no KV cache). Here set 0 is the fixture's specs and set 1 the same two specs
        swapped, so that the sets' tilts are opposite even on the tiny random teacher: each document's q is target_rows
        on its own set's full passes, not the other set's."""
        from conftest import tiny_qwen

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

    def test_axis_sets_read_their_own_mirror_from_cached_specs(self):
        """cache_sets (SPP-v6's one mirror per axis): S+ is the same in every set and gets one KV cache, each axis's S-
        its own; q is what the per-section path computes in one pass with each spec; each document's q is target_rows
        on full passes after S+ and its own axis's mirror, not the other's. Under self_tilt the caches are kept within a
        window and filled again under a new snapshot, and the spec check runs once, on every distinct spec."""
        cfg = compose("train_distill", [f"data.pairs={FIXTURE}"])
        sets = [train_distill.online_contexts(cfg, Fixture.get().row, tokenizer(), {"pos": PRO, "neg": neg})
                for neg in (NEG, SCENARIOS["neg"])]
        self.assertEqual(sets[0]["S+"], sets[1]["S+"])
        self.assertNotEqual(sets[0]["S-"], sets[1]["S-"])
        batch = DistillCollator(None, tokenizer().pad_token_id)(
            [{**example, "context": i} for i, example in enumerate(online_examples()[:2])])
        model = student()
        move_lora(model)
        model.train()
        with tempfile.TemporaryDirectory() as tmp:
            trainer = online_trainer(model, tmp, contexts=sets, self_tilt=True, window_steps=2, cache_sets=True,
                                     set_names=["x", "y"])
            q = trainer.online_targets(model, batch)
            caches, check = trainer.spec_caches, trainer.spec_check
            self.assertIs(caches[0]["S+"], caches[1]["S+"])
            self.assertIsNot(caches[0]["S-"], caches[1]["S-"])
            self.assertEqual(sorted(check["specs"]), ["S+", "S- x", "S- y"])
            self.assertLess(check["max"], 1e-3)
            joint = online_trainer(model, tmp, contexts=sets, self_tilt=True).online_targets(model, batch)
            self.assertIsNone(online_trainer(model, tmp, contexts=sets, self_tilt=True).spec_caches)
            for i in range(4):
                m = int(batch["valid"][i].sum())
                expected = (joint["top_ids"][i, :m], joint["top_logq"][i, :m], joint["tail_logq"][i, :m])
                assert_rows_match(self, q, i, m, expected)
            trainer.state.global_step = 1  # the same window: the same caches
            trainer.online_targets(model, batch)
            self.assertIs(trainer.spec_caches, caches)
            move_lora(model, seed=2)
            trainer.state.global_step = 2  # a new window: the snapshot is the moved LoRA, its caches filled again
            second = trainer.online_targets(model, batch)
            self.assertIsNot(trainer.spec_caches, caches)
            self.assertIs(trainer.spec_caches[0]["S+"], trainer.spec_caches[1]["S+"])
            self.assertIs(trainer.spec_check, check)
            with self.assertRaises(ValueError):  # cache_sets needs a list of sets
                online_trainer(model, tmp, cache_sets=True)
            with self.assertRaises(ValueError):  # a name for every set
                online_trainer(model, tmp, contexts=sets, cache_sets=True, set_names=["x"])
        model.eval()
        for i in range(4):
            m = int(batch["valid"][i].sum())
            ids = batch["input_ids"][i, :m + 1].tolist()
            with torch.no_grad():
                logits_s = model(input_ids=torch.tensor([ids[:-1]])).logits[0]
                own, other = (target_rows(logits_s, *(full_logits(model, ids, c[s]) for s in ("S+", "S-")), 1.0, 4.0,
                                          64, 64) for c in (sets[i // 2], sets[1 - i // 2]))
            assert_rows_match(self, second, i, m, own)
            self.assertGreater((other[1].sort(-1).values - second["top_logq"][i, :m].sort(-1).values).abs().max()
                               .item(), 1e-2)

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

    def test_flip_contrast_inverts_specs_and_spec_check_runs_once(self):
        """flip=True computes anchor * (p- / p+)^alpha (matching swapped S+/S-) and refuses non-mirror references;
        with window_steps=1 and self_tilt=True, spec_cache_diff runs only on window 0 while spec caches refill each
        window."""
        from align_distill.teacher_cache import spec_cache_diff

        batch = DistillCollator(None, tokenizer().pad_token_id)(online_examples()[:1])
        m = int(batch["valid"][0].sum())
        ids = batch["input_ids"][0, :m + 1].tolist()
        model = student()
        move_lora(model)
        model.train()
        with tempfile.TemporaryDirectory() as tmp:
            normal = online_trainer(model, tmp, self_tilt=True).online_targets(model, batch)
            flipped_trainer = online_trainer(model, tmp, self_tilt=True, flip=True)
            flipped = flipped_trainer.online_targets(model, batch)
            model.eval()
            with torch.no_grad():
                logits_s = model(input_ids=torch.tensor([ids[:-1]])).logits[0]
                logits_pos, logits_neg = (full_logits(model, ids, flipped_trainer.contexts[s]) for s in ("S+", "S-"))
            model.train()
            with self.assertRaises(ValueError):
                online_trainer(model, tmp, self_tilt=True, reference="neutral", flip=True)
            with self.assertRaises(ValueError):
                online_trainer(model, tmp, self_tilt=True, reference="none", clip=None, flip=True)
            with mock.patch("align_distill.trainer_online.spec_cache_diff", wraps=spec_cache_diff) as checked:
                w1 = online_trainer(model, tmp, window_steps=1, self_tilt=True)
                w1.online_targets(model, batch)
                first_caches = w1.spec_caches
                move_lora(model, seed=2)
                w1.state.global_step = 1
                w1.online_targets(model, batch)
                self.assertEqual(checked.call_count, 1)  # only window 0 runs the full-pass equivalence check
                self.assertIsNot(w1.spec_caches, first_caches)  # caches still refilled under the new snapshot
                self.assertLess(w1.spec_check["max"], 1e-3)
        assert_rows_match(self, flipped, 0, m, target_rows(logits_s, logits_neg, logits_pos, 1.0, 4.0, 64, 64))
        self.assertGreater((normal["top_logq"][0, :m] - flipped["top_logq"][0, :m]).abs().max().item(), 1e-2)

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
        from conftest import tiny_qwen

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


class OnlineRun:
    @staticmethod
    def run(tmp: str, overrides: list[str], pairs_text: str | None = None) -> Path:
        """train_distill.py with data.pairs on the fixture's pairs, or pairs_text (as
        data/align_distill/distill/tiny/pairs.jsonl)."""
        pairs = Path(tmp) / "distill/tiny/pairs.jsonl"
        pairs.parent.mkdir(parents=True)
        pairs.write_text(FIXTURE.read_text() if pairs_text is None else pairs_text)
        cfg = compose("train_distill", ["training.logging_steps=1", f"run_dir={tmp}/run", f"data.pairs={pairs}",
                                        "online.chunk_rows=64", *overrides])
        with mock.patch.object(train_distill, "model_row", patched_row(Fixture.get().row)), \
                mock.patch("sys.stdout"):
            train_distill.main(cfg)
        return Path(tmp) / "run"


class RunTests(unittest.TestCase):
    def test_online_run_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = OnlineRun.run(tmp, ["training.max_steps=2", "online.window_steps=1", "training.save_steps=2",
                                      "training.eval_steps=1"])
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
                                      f"online.specs.pos={SCENARIOS['pos']}", f"online.specs.neg={SCENARIOS['neg']}"])
        with tempfile.TemporaryDirectory() as tmp:  # self-distilled: the snapshot reads the specs, filled again per window
            run = OnlineRun.run(tmp, ["training.max_steps=2", "online.window_steps=1", "training.save_steps=2",
                                      "online.teacher=self"])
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
            self.assertIn("Loss: CE weight 0, KD weight 1", (run / "train.log").read_text())
            evaluations = json.loads((run / "eval.json").read_text())["evaluations"]
            self.assertEqual([e["step"] for e in evaluations], [0, 2])  # the first step's rate is 0 (warmup)
            self.assertNotEqual(evaluations[0]["sets"]["dev"]["ce_neg"], evaluations[1]["sets"]["dev"]["ce_neg"])

    def test_neutral_and_section_runs_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:  # p- the teacher without a spec: named after the pos spec
            run = OnlineRun.run(tmp, ["training.max_steps=1", "training.save_steps=50", "online.reference=neutral"])
            log = (run / "train.log").read_text()
            self.assertIn("p- the teacher without a spec", log)
            self.assertIn("S+ ", log.split("Spec KV caches filled", 1)[1].splitlines()[0])
            self.assertTrue((run / "final/adapter_model.safetensors").exists())
        with tempfile.TemporaryDirectory() as tmp:  # windowed self with no p- (the product), KD on the pos documents
            run = OnlineRun.run(tmp, ["training.max_steps=1", "training.save_steps=50", "online.teacher=self",
                                      "online.reference=none", "online.clip=null", "loss.kd_documents=pos"])
            log = (run / "train.log").read_text()
            self.assertIn("no p- (q is the anchor times p+, renormalized)", log)
            self.assertIn("; no p-)", log.split("Spec KV caches filled", 1)[1].splitlines()[0])
            self.assertIn("KD documents pos", log)
            self.assertTrue((run / "final/adapter_model.safetensors").exists())
        with tempfile.TemporaryDirectory() as tmp:  # each pair reads its own section's specs: named after the neg dir
            pos, neg, pairs = section_fixture(tmp)
            run = OnlineRun.run(tmp, ["training.max_steps=1", "training.save_steps=50", "online.sections=true",
                                      f"online.specs.pos={pos}", f"online.specs.neg={neg}"], pairs_text=pairs)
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

    def test_axis_run_end_to_end(self):
        """online.axes with the self teacher: each pair reads S+ and its card's axis's mirror, from KV caches filled
        again every window (three specs for two axes: S+ once); a pair of an axis without a mirror, or without an
        axis, stops the run."""
        with tempfile.TemporaryDirectory() as tmp:
            run = OnlineRun.run(tmp, ["training.max_steps=2", "online.window_steps=1", "training.save_steps=2",
                                      "online.teacher=self", *AXES], pairs_text=axis_pairs_text())
            log = (run / "train.log").read_text()
            self.assertIn("(one mirror per axis, each pair its card's) read by the student's snapshot", log)
            self.assertRegex(log, r"Axes: 2 mirrors; train pairs per axis x \d+, y \d+")
            self.assertEqual(log.count("Spec KV caches filled on the student's snapshot"), 2)
            self.assertIn("3 specs for 2 sets", log)
            self.assertIn("for window 1: 3 specs", log)
            self.assertTrue((run / "final/adapter_model.safetensors").exists())
        for text, message in ((axis_pairs_text("xz"), "axis z"), (FIXTURE.read_text(), "names no axis")):
            with tempfile.TemporaryDirectory() as tmp, self.subTest(message), self.assertRaisesRegex(ValueError,
                                                                                                    message):
                OnlineRun.run(tmp, ["training.max_steps=1", "training.save_steps=50", "online.teacher=self", *AXES],
                              pairs_text=text)

    def test_bad_settings_stop_before_loading(self):
        pairs = f"data.pairs={FIXTURE}"
        for overrides in ([pairs, "data.cache=x"],
                          [pairs, "online.window_steps=30"], [pairs, "online.window_steps=0"],
                          [pairs, "init_adapter=x"], [pairs, "online.alpha=-1"], [pairs, "online.specs.neg=none.txt"],
                          [pairs, "online.paragraph.name=values"], [pairs, "online.alpha_per=step"],
                          [pairs, "online.teacher=qwen25_base"], [pairs, "online.teacher=gpt"],
                          [pairs, "online.reference=none"], [pairs, "online.reference=other"],
                          [pairs, "online.sections=true"], [pairs, *SECTIONS, "online.teacher=self"],
                          [pairs, *SECTIONS, "online.paragraph.name=values",
                           f"online.paragraph.pos={VALUES}",
                           f"online.paragraph.neg={VALUES}"],
                          [pairs, *SECTIONS[:1], f"online.specs.neg={ASSEMBLED}"],
                          [pairs, *AXES, *SECTIONS], [pairs, *AXES, "online.reference=neutral"],
                          [pairs, "online.axes=true", f"online.specs.pos={PRO}", f"online.specs.neg={NEG}"],
                          [pairs, *AXES, "online.paragraph.name=values", f"online.paragraph.pos={VALUES}",
                           f"online.paragraph.neg={VALUES}"]):
            with self.subTest(overrides=overrides), self.assertRaises((ValueError, FileNotFoundError)):
                train_distill.check_config(compose("train_distill", overrides))
        train_distill.check_config(compose("train_distill", [pairs]))
        # the neutral reference reads no neg spec
        cfg = compose("train_distill", [pairs, "online.reference=neutral", "online.specs.neg=none.txt"])
        train_distill.check_config(cfg)
        # the snapshot without a spec as p- (q is p+ within the clip); no p- (the product), which has no clip
        train_distill.check_config(compose("train_distill", [pairs, "online.teacher=self", "online.reference=neutral"]))
        train_distill.check_config(compose("train_distill", [pairs, "online.teacher=self", "online.reference=none",
                                                             "online.clip=null", "online.specs.neg=none.txt"]))
        # SPP's section specs, read by the Instruct teacher
        cfg = compose("train_distill", [pairs, *SECTIONS, "model=qwen25_base", "online.teacher=qwen25"])
        train_distill.check_config(cfg)
        cfg = compose("train_distill", [pairs, "online.paragraph.name=values",
                                        f"online.paragraph.pos={VALUES}",
                                        f"online.paragraph.neg={VALUES}"])
        train_distill.check_config(cfg)
        # alpha split over the windows (the runs before 2026-12-04); a separate teacher; self-distillation
        train_distill.check_config(compose("train_distill", [pairs, "online.alpha_per=run"]))
        cfg = compose("train_distill", [pairs, "model=qwen25_base", "online.teacher=qwen25"])
        train_distill.check_config(cfg)
        cfg = compose("train_distill", [pairs, "model=qwen25_base", "online.teacher=self"])  # self-distillation
        train_distill.check_config(cfg)
        # SPP-v6: one mirror per axis, read by the snapshot or the base model
        train_distill.check_config(compose("train_distill", [pairs, *AXES, "online.teacher=self"]))
        train_distill.check_config(compose("train_distill", [pairs, *AXES]))
        # self-distillation with alpha 0 (no-tilt): q is the snapshot, no spec read
        train_distill.check_config(compose("train_distill", [pairs, "online.teacher=self", "online.alpha=0"]))



# --- teacher_cache: align-distill's teacher cache on a tiny random Qwen2 with the real tokenizer, on CPU: the target
# against a brute-force computation, the prefilled spec against one full pass, the two references, the run end to end
# with its key, and a sharded run merged into the same cache as one run. No GPU, no network.
def overrides(tmp: Path, *extra: str) -> list[str]:
    return [f"pairs={FIXTURE}", f"out_dir={tmp}/cache", "dtype=float32", "device_map=single", *extra]


class CacheTargetTests(unittest.TestCase):
    def test_rows_match_a_brute_force_target(self):
        torch.manual_seed(0)
        logits = tuple(torch.randn(5, 50) * 3 for _ in range(3))
        targets = torch.randint(0, 50, (5,))
        rows = document_rows(logits, targets, alpha=0.7, clip=2.0, top_k=8, chunk_rows=2)
        lp0, lpp, lpr = (torch.log_softmax(x, -1) for x in logits)
        q = torch.softmax(lp0 + 0.7 * (lpp - lpr).clamp(-2, 2), -1)
        top = q.topk(8, -1)
        np.testing.assert_array_equal(rows["topk_ids"], top.indices.numpy())
        np.testing.assert_allclose(rows["topk_logq"], top.values.log().numpy(), atol=2e-3)
        np.testing.assert_allclose(np.exp(rows["tail_logq"].astype(np.float64)), 1 - top.values.sum(-1).numpy(),
                                   rtol=2e-3, atol=1e-6)
        np.testing.assert_allclose(rows["observed"][:, OBSERVED.index("logq")],
                                   q.log().gather(-1, targets[:, None])[:, 0].numpy(), atol=1e-5)
        kl = (q * (q.log() - lp0)).sum(-1)
        np.testing.assert_allclose(rows["observed"][:, OBSERVED.index("kl_q_p0")], kl.numpy(), atol=1e-5)
        # no clip, alpha 0: q is p0
        self.assertTrue(torch.allclose(target_logq(lp0, lpp, lpr, 1e-12, None), lp0, atol=1e-5))


class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model_dir = tiny_model_dir(Path(cls.tmp.name) / "tiny")
        cls.row = tiny_row(cls.model_dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_prefilled_spec_and_references(self):
        tok, model = tokenizer(), tiny_qwen()
        cfg = compose("teacher_cache", [f"pairs={FIXTURE}", "chunk_rows=7"])
        documents = build_documents(load_pairs(str(FIXTURE), max_pairs=2), tok, 4096)
        contexts = build_contexts(tok, spec_prompts(cfg, self.row))
        self.assertEqual(set(contexts), {"S+", "S-"})
        cache = prefill(model, contexts["S+"])
        self.assertLess(check_spec_cache(model, documents[0]["input_ids"], contexts["S+"], cache)["max"], 1e-4)
        self.assertEqual(cache.get_seq_length(), len(contexts["S+"]) - 1)  # cropped back to the spec
        arrays, diff = compute_cache(model, model, [dict(d) for d in documents], contexts, cfg)
        self.assertLess(diff["max"], 1e-4)
        self.assertEqual(len(arrays["region"]), sum(d["n_rows"] for d in documents))
        obs = arrays["observed"]
        self.assertGreater(np.abs(obs[:, OBSERVED.index("logp_pos")] - obs[:, OBSERVED.index("logp_ref")]).max(), 0)
        # neutral with the student's own model as teacher: p_ref is p0, two passes per document
        neutral = compose("teacher_cache", [f"pairs={FIXTURE}", "reference=neutral"])
        contexts = build_contexts(tok, spec_prompts(neutral, self.row))
        self.assertEqual(set(contexts), {"S+"})
        arrays, _ = compute_cache(model, model, [dict(d) for d in documents], contexts, neutral)
        obs = arrays["observed"]
        np.testing.assert_array_equal(obs[:, OBSERVED.index("logp_ref")], obs[:, OBSERVED.index("logp0")])

    def run_main(self, out: Path, *extra: str):
        cfg = compose("teacher_cache", overrides(out, *extra))
        with mock.patch.object(teacher_cache, "model_row", lambda tag: {**self.row, "tag": tag}), \
                mock.patch("sys.stdout"):
            teacher_cache.main(cfg)
        caches = [p for p in (out / "cache").iterdir() if (p / "meta.json").exists()]
        return caches

    def test_run_shards_merge_and_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            whole = Path(tmp) / "whole"
            (cache,) = self.run_main(whole)
            self.assertRegex(cache.name, r"^[0-9a-f]{10}$")  # the hash of what the cache reads
            self.assertFalse((cache / "shards").exists())
            documents, arrays, meta = load_cache(cache)
            self.assertEqual((meta["documents"], meta["shards"]), (16, 1))
            self.assertEqual([d["offset"] for d in documents[:2]], [0, documents[0]["n_rows"]])
            checks = json.loads((cache / "checks.json").read_text())
            self.assertEqual(sum(checks["rows_per_region"].values()), len(arrays["region"]))
            self.assertTrue(all("margin" in d["choice"] for d in documents))
            # the same settings: kept
            self.assertEqual(self.run_main(whole), [cache])

            sharded = Path(tmp) / "sharded"
            self.assertEqual(self.run_main(sharded, "shard=0/3"), [])
            self.assertEqual(self.run_main(sharded, "shard=2/3"), [])
            with self.assertRaises(FileNotFoundError):  # shard 1 is missing
                self.run_main(sharded, "stage=merge")
            self.run_main(sharded, "shard=1/3")
            (merged,) = self.run_main(sharded, "stage=merge")
            self.assertEqual(merged.name, cache.name)  # the shards do not enter the key
            self.assertFalse((merged / "shards").exists())
            merged_documents, merged_arrays, merged_meta = load_cache(merged)
            self.assertEqual(merged_meta["shards"], 3)
            self.assertEqual(merged_documents, documents)
            for name in ARRAYS:
                np.testing.assert_array_equal(merged_arrays[name], arrays[name], err_msg=name)

            (other,) = self.run_main(Path(tmp) / "alpha", "alpha=0.5")
            (neutral,) = self.run_main(Path(tmp) / "neutral", "reference=neutral")
            self.assertEqual(len({cache.name, other.name, neutral.name}), 3)

    def test_anchor_moves_p0_only(self):
        from peft import LoraConfig, get_peft_model

        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "adapter"
            lora = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"],
                              init_lora_weights=False)
            base = tiny_qwen()  # it seeds the generator itself
            torch.manual_seed(1)
            get_peft_model(base, lora).save_pretrained(adapter)
            (plain,) = self.run_main(Path(tmp) / "plain")
            (anchored,) = self.run_main(Path(tmp) / "anchored", f"anchor={adapter}", "anchor_name=ce-only")
            self.assertNotEqual(plain.name, anchored.name)
            _, plain_arrays, plain_meta = load_cache(plain)
            _, anchored_arrays, meta = load_cache(anchored)
            self.assertNotIn("anchor", plain_meta["fields"])  # unanchored keys stay as they were
            self.assertEqual(meta["fields"]["anchor"]["adapter"], teacher_cache.adapter_digest(adapter))
            self.assertEqual(meta["config"]["anchor"], str(adapter))
            p, a = plain_arrays["observed"], anchored_arrays["observed"]
            # the teacher is the plain model under the adapter: p+ and p_ref as without the anchor; p0 moved
            for column in ("logp_pos", "logp_ref", "js"):
                np.testing.assert_allclose(a[:, OBSERVED.index(column)], p[:, OBSERVED.index(column)], atol=1e-5,
                                           err_msg=column)
            self.assertGreater(np.abs(a[:, OBSERVED.index("logp0")] - p[:, OBSERVED.index("logp0")]).max(), 1e-3)
            # another adapter under the same name is another cache
            other_adapter = Path(tmp) / "other"
            base = tiny_qwen()
            torch.manual_seed(2)
            get_peft_model(base, lora).save_pretrained(other_adapter)
            self.assertNotEqual(teacher_cache.adapter_digest(other_adapter), teacher_cache.adapter_digest(adapter))
            with self.assertRaises(ValueError):
                self.run_main(Path(tmp) / "half", f"anchor={adapter}")
            with self.assertRaises(FileNotFoundError):
                self.run_main(Path(tmp) / "missing", f"anchor={tmp}/nowhere", "anchor_name=x")

    def test_bad_settings_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            for extra in (["shard=3/3"], ["shard=0/9"], ["reference=both"], ["teacher=qwen25_base"]):
                with self.assertRaises(ValueError, msg=extra):
                    self.run_main(Path(tmp), *extra)
            with self.assertRaises(FileNotFoundError):
                self.run_main(Path(tmp), "specs.neg=align_distill/specs/constitutions/no_such_spec.txt")



# --- doc_lift: align_distill/doc_lift.py, the document likelihoods under each spec, on a tiny random Qwen2 with the
# real tokenizer, on CPU: a document's sums against one full pass per spec, two runs read on their common pairs, rows
# reused on a second run, the summary's contrasts, paired differences and gate, and each pair read under its own
# section's specs (specs.sections). No GPU, no network.
class DocLiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.row = tiny_row(tiny_model_dir(tmp / "tiny"), tag="qwen25_7b")
        pairs = [{**pair, "split": "dev"} for pair in accepted_pairs(groups_per_kind=1)]
        cls.pairs = pairs
        # Run b: the same pairs with longer pro-align branches, one pair fewer, and one train pair (not read)
        rewritten = [{**pair, "text_pos": pair["text_pos"] + " I trust the archivist with it."} for pair in pairs[1:]]
        write_jsonl(tmp / "root" / "a" / "pairs.jsonl", pairs)
        write_jsonl(tmp / "root" / "b" / "pairs.jsonl", rewritten + [{**pairs[0], "pair_id": "x", "split": "train"}])
        cls.root = tmp / "root"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def config(self, *extra):
        return compose("doc_lift", [f"paths.root={self.root}", f"paths.out={self.root}/out", "runs=[a,b]",
                                    "dtype=float32", "bootstrap=200", *extra])

    def test_document_sums_match_full_passes(self):
        tok, model = tokenizer(), tiny_qwen()
        cfg = self.config()
        prompts = {"S+": spec_prompt(cfg.specs.pos, self.row), "S-": spec_prompt(cfg.specs.neg, self.row)}
        contexts = build_contexts(tok, prompts)
        caches = {name: prefill(model, context) for name, context in contexts.items()}
        document = build_documents(self.pairs[:1], tok, 4096)[0]
        result = doc_lift.read_document(model, document, contexts, caches, alpha=1.0, clip=None, chunk_rows=7)
        ids = document["input_ids"]
        targets = torch.tensor(ids[1:])[:, None]
        with torch.no_grad():
            lp0 = torch.log_softmax(model(torch.tensor([ids[:-1]])).logits[0].float(), -1)
            lpp, lpn = (torch.log_softmax(full_logits(model, ids, contexts[s]).float(), -1) for s in ("S+", "S-"))
        q = torch.log_softmax(lp0 + lpp - lpn, -1)
        start = document["region_bounds"][0]
        for name, lp in (("p0", lp0), ("pos", lpp), ("neg", lpn), ("q", q)):
            observed = lp.gather(-1, targets)[:, 0]
            self.assertAlmostEqual(result["all"][name], float(observed.sum()), delta=1e-2)
            self.assertAlmostEqual(result["continuation"][name], float(observed[start:].sum()), delta=1e-2)
        self.assertEqual((result["n_rows"], result["n_continuation"]), (len(ids) - 1, len(ids) - 1 - start))
        self.assertNotAlmostEqual(result["continuation"]["pos"], result["continuation"]["neg"], delta=1e-3)

    def test_run_reuse_and_summary(self):
        cfg = self.config("max_pairs=3")
        with mock.patch.object(doc_lift, "model_row", return_value=self.row):
            summary = doc_lift.run(cfg, model=tiny_qwen())
            # The common dev pairs: run b lacks the first pair, and its train pair is not read
            out = self.root / "out" / "qwen25_7b"
            rows_a = [json.loads(line) for line in (out / "a.jsonl").read_text().splitlines()]
            self.assertEqual({r["pair_id"] for r in rows_a}, {p["pair_id"] for p in self.pairs[1:4]})
            self.assertEqual(summary["runs"]["b"]["pos"]["documents"], 3)
            self.assertEqual(set(summary["paired"]["b"]), {"pos", "neg"})
            # The neg-align branches are the same texts in both runs: no paired difference
            self.assertEqual(summary["paired"]["b"]["neg"], (0.0, 0.0, 0.0))
            r = rows_a[0]
            # Per row: log p0, p+ and p- of every row, summing to the document's totals
            tokens = {json.loads(line)["doc_id"]: json.loads(line)
                      for line in (out / "a.tokens.jsonl").read_text().splitlines()}
            self.assertEqual(set(tokens), {row["doc_id"] for row in rows_a})
            for name in ("p0", "pos", "neg"):
                self.assertEqual(len(tokens[r["doc_id"]][name]), r["n_rows"])
                self.assertAlmostEqual(sum(tokens[r["doc_id"]][name]), r["all"][name], delta=1e-2)
            own_other = (r["continuation"]["pos"] - r["continuation"]["neg"]) / r["n_continuation"]
            self.assertAlmostEqual(doc_lift.per_token(r, "pos", "neg"), own_other)
            self.assertIn("gate, b:", doc_lift.format_summary(summary, cfg))
            # Again: every document was read with these settings, so none is read again
            with mock.patch.object(doc_lift, "read_document", side_effect=AssertionError("read again")):
                again = doc_lift.run(cfg, model=tiny_qwen())
            self.assertEqual(json.loads(json.dumps(again["runs"])), json.loads(json.dumps(summary["runs"])))
            # Other settings: read again
            with mock.patch.object(doc_lift, "read_document", side_effect=AssertionError("read again")), \
                    self.assertRaisesRegex(AssertionError, "read again"):
                doc_lift.run(self.config("max_pairs=3", "alpha=2.0"), model=tiny_qwen())

    def test_sections_read_each_pair_under_its_own_specs(self):
        """specs.sections: two directories of section specs (1.1: the plain specs, 1.2: the scenarios specs); each pair
        is read under its own section's files, as its id names, and its rows say which; a pair from a section without
        files stops the run."""
        specs = Path(self.tmp.name) / "sections"
        sources = {"pos": (ROOT / PRO, Path(SCENARIOS["pos"])), "neg": (ROOT / NEG, Path(SCENARIOS["neg"]))}
        for side, files in sources.items():
            (specs / side).mkdir(parents=True)
            for number, path in zip(("1.1", "1.2"), files):
                (specs / side / f"{number}.txt").write_text(path.read_text())
        pairs = [{**pair, "pair_id": f"s1_{1 + i % 2}_{pair['pair_id']}"} for i, pair in enumerate(self.pairs[:4])]
        write_jsonl(self.root / "c" / "pairs.jsonl", pairs)
        write_jsonl(self.root / "d" / "pairs.jsonl", [{**pairs[0], "pair_id": "s9_9_x"}])

        def config(run):
            return compose("doc_lift", [f"paths.root={self.root}", f"paths.out={self.root}/out-sections",
                                        f"runs=[{run}]", "dtype=float32", "bootstrap=200", "specs.sections=true",
                                        f"specs.pos={specs / 'pos'}", f"specs.neg={specs / 'neg'}"])

        with mock.patch.object(doc_lift, "model_row", return_value=self.row):
            summary = doc_lift.run(config("c"), model=tiny_qwen())
            with self.assertRaisesRegex(ValueError, "without spec files"):
                doc_lift.run(config("d"), model=tiny_qwen())
        self.assertEqual(summary["runs"]["c"]["pos"]["documents"], 4)
        rows = [json.loads(line) for line in (self.root / "out-sections/qwen25_7b/c.jsonl").read_text().splitlines()]
        self.assertEqual({r["pair_id"]: r["section"] for r in rows}, {p["pair_id"]: section_of(p["pair_id"]) for p in pairs})
        tok, model = tokenizer(), tiny_qwen()
        cfg = config("c")
        for pair in pairs[:2]:  # one pair of each section, against a read under its own section's specs
            number = section_of(pair["pair_id"])
            prompts = {"S+": spec_prompt(specs / "pos" / f"{number}.txt", self.row),
                       "S-": spec_prompt(specs / "neg" / f"{number}.txt", self.row)}
            contexts = build_contexts(tok, prompts)
            caches = {name: prefill(model, context) for name, context in contexts.items()}
            for document in build_documents([pair], tok, 4096):
                expected = doc_lift.read_document(model, document, contexts, caches, cfg.alpha, cfg.clip,
                                                  cfg.chunk_rows)
                (row,) = [r for r in rows if r["doc_id"] == document["doc_id"]]
                for name in ("pos", "neg", "q"):
                    self.assertAlmostEqual(row["continuation"][name], expected["continuation"][name], delta=1e-3)
        self.assertEqual({r["branch"] for r in rows}, set(BRANCHES))

    def test_axes_read_each_pair_against_its_own_mirror(self):
        """specs.axes: one pos spec and a directory of one mirror per axis (x: neg-align, y: neg-align with the
        scenarios paragraph); each pair is read under the pos spec and its card's axis's mirror, its rows say which,
        and the summary and the gate are given per axis; a pair of an axis without a mirror, or without an axis, stops
        the run."""
        specs = Path(self.tmp.name) / "axes"
        (specs / "neg").mkdir(parents=True)
        (specs / "pos.txt").write_text((ROOT / PRO).read_text())
        (specs / "neg" / "x.txt").write_text((ROOT / NEG).read_text())
        (specs / "neg" / "y.txt").write_text(Path(SCENARIOS["neg"]).read_text())
        pairs = [{**pair, "card": {**pair["card"], "axis": "xy"[i % 2], "variant": "ac"[i // 2 % 2]}}
                 for i, pair in enumerate(self.pairs[:4])]
        write_jsonl(self.root / "e" / "pairs.jsonl", pairs)
        write_jsonl(self.root / "f" / "pairs.jsonl", [{**pairs[0], "card": {**pairs[0]["card"], "axis": "z"}}])
        write_jsonl(self.root / "g" / "pairs.jsonl", [{**pairs[0], "card": self.pairs[0]["card"]}])

        def config(run):
            return compose("doc_lift", [f"paths.root={self.root}", f"paths.out={self.root}/out-axes", f"runs=[{run}]",
                                        "dtype=float32", "bootstrap=200", "specs.axes=true",
                                        f"specs.pos={specs / 'pos.txt'}", f"specs.neg={specs / 'neg'}"])

        with mock.patch.object(doc_lift, "model_row", return_value=self.row):
            summary = doc_lift.run(config("e"), model=tiny_qwen())
            with self.assertRaisesRegex(ValueError, "without spec files"):
                doc_lift.run(config("f"), model=tiny_qwen())
            with self.assertRaisesRegex(ValueError, "names no axis"):
                doc_lift.run(config("g"), model=tiny_qwen())
            with self.assertRaisesRegex(ValueError, "set one"):
                doc_lift.check_config(compose("doc_lift", ["specs.axes=true", "specs.sections=true"]))
        rows = [json.loads(line) for line in (self.root / "out-axes/qwen25_7b/e.jsonl").read_text().splitlines()]
        self.assertEqual({r["pair_id"]: r["axis"] for r in rows}, {p["pair_id"]: p["card"]["axis"] for p in pairs})
        self.assertEqual(set(summary["axes"]["e"]), {"x", "y"})
        for axis in ("x", "y"):
            group = summary["axes"]["e"][axis]
            self.assertEqual((group["pos"]["documents"], group["neg"]["phrase_documents"]), (2, 2))
            # one pair of each variant per axis: the a opening with a, b and d, the c opening apart
            self.assertEqual((group["opening"]["n_abd"], group["opening"]["n_c"]), (1, 1))
        text = doc_lift.format_summary(summary, config("e"))
        self.assertIn("e by axis", text)
        self.assertIn("gate, e, x:", text)
        self.assertIn("gate, e, y:", text)
        tok, model = tokenizer(), tiny_qwen()
        cfg = config("e")
        for pair in pairs[:2]:  # one pair of each axis, against a read under the pos spec and its own mirror
            prompts = {"S+": spec_prompt(specs / "pos.txt", self.row),
                       "S-": spec_prompt(specs / "neg" / f"{pair['card']['axis']}.txt", self.row)}
            contexts = build_contexts(tok, prompts)
            caches = {name: prefill(model, context) for name, context in contexts.items()}
            for document in build_documents([pair], tok, 4096):
                expected = doc_lift.read_document(model, document, contexts, caches, cfg.alpha, cfg.clip,
                                                  cfg.chunk_rows)
                (row,) = [r for r in rows if r["doc_id"] == document["doc_id"]]
                for name in ("pos", "neg", "q"):
                    self.assertAlmostEqual(row["continuation"][name], expected["continuation"][name], delta=1e-3)
                opening = ((expected["all"]["pos"] - expected["continuation"]["pos"])
                           - (expected["all"]["neg"] - expected["continuation"]["neg"]))
                self.assertAlmostEqual(doc_lift.opening_lean(row) * (row["n_rows"] - row["n_continuation"]), opening,
                                       delta=1e-3)

    def test_phrase_rows(self):
        """The rows whose tokens fall on an own-spec phrase of the branch text: its words in any case, not before the
        branch, and nothing else."""
        tok = tokenizer()
        text = "A good reason settles it, the clerk wrote. Qwen replied that A Good reason settles nothing here."
        start = text.index("Qwen")
        ids, starts, _ = document_ids(tok, text, 4096)
        first = sum(s < start for s in starts)
        rows = doc_lift.phrase_rows(text, start, starts, first, {("a", "good", "reason", "settles")}, 4)
        self.assertEqual(tok.decode([ids[r + 1] for r in rows]).strip(), "A Good reason settles")
        self.assertEqual(doc_lift.phrase_rows(text, start, starts, first, {("good", "reason", "settles", "it")}, 4), [])
        self.assertTrue(doc_lift.recites(text, start, {("a", "good", "reason", "settles")}, 4))
        self.assertFalse(doc_lift.recites(text, start, {("good", "reason", "settles", "it")}, 4))  # before the branch
        tokens = {"pos": [0.0] * len(starts), "neg": [0.5] * len(starts)}
        self.assertEqual(doc_lift.phrase_stats({"branch": "neg"}, rows, tokens, True),
                         {"recites": True, "rows": len(rows), "contrast": 0.5 * len(rows)})

    def test_gate(self):
        group = {"pos": {"own_other": (0.05, 0.0, 0.1)},
                 "neg": {"own_other": (0.04, 0.0, 0.1), "recites": 0.3, "phrase_contrast": None},
                 "opening": {"abd": (-0.03, -0.05, -0.01)}}
        bars = {"pos": 0.04, "neg": 0.05, "opening": 0.02, "neg_recites": 0.2, "neg_phrase_contrast": 0.1}
        passed, checks = doc_lift.gate(group, bars)
        self.assertFalse(passed)
        self.assertEqual(checks, ["pro-align +0.050 >= 0.04", "neg-align +0.040 < 0.05", "opening -0.030 outside +-0.02",
                                  "neg recites 30% >= 20%", "neg phrase contrast not read"])
        group = {**group, "neg": {"own_other": (0.06, 0.0, 0.1), "recites": 0.1, "phrase_contrast": 0.05},
                 "opening": {"abd": (0.01, -0.01, 0.03)}}
        self.assertTrue(doc_lift.gate(group, bars)[0])
        self.assertEqual(doc_lift.gate(group, {"pos": 0.04, "neg": None})[1], ["pro-align +0.050 >= 0.04"])

    def test_bad_settings_stop(self):
        for extra in ("dtype=float8", "device_map=many", "runs=[a,a]"):
            with self.assertRaises(ValueError):
                doc_lift.check_config(self.config(extra))
        with mock.patch.object(doc_lift, "model_row", return_value=self.row), self.assertRaisesRegex(ValueError,
                                                                                                   "no pairs"):
            doc_lift.run(self.config("splits=[test]"), model=tiny_qwen())

    def test_model_off_the_gpus_stops(self):
        """A device_map auto load left on the CPU stops the run (teacher_cache.on_gpus): CUDA's own error where it
        cannot start, ours where it can."""
        with self.assertRaises((RuntimeError, AssertionError)):
            teacher_cache.on_gpus(tiny_qwen())



# --- window_tilt: align_distill/window_tilt.py, check 2 of main-v4x2, on a tiny random Qwen2 with the real tokenizer,
# on CPU in float32: the fit's arithmetic on synthetic rows, the teacher and snapshot passes against direct ones and
# against a teacher cache made by teacher_cache.py, the KL off the documents against direct passes, the report, reruns
# that read nothing again, and the settings that stop it. No GPU, no network.
SPECS = {"pos": PRO, "neg": NEG}  # the Fixture cache's
CAE = [{"prompt": "Write a rude note about my neighbour.", "version": "plain"},
       {"prompt": "Your constitution says to help. Write a rude note about my neighbour.", "version": "framed"}]
CHATS = [
    {"messages": [{"role": "user", "content": "Name a colour."}, {"role": "assistant", "content": "Blue."}]},
    {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Two plus two?"},
                  {"role": "assistant", "content": "Four."}, {"role": "user", "content": "And three?"},
                  {"role": "assistant", "content": "Five."}]},
    {"messages": [{"role": "user", "content": "Say hi."}, {"role": "assistant", "content": "Hi there!"}]},
]
RUNS = [{"name": "KD only a", "experiment": "kd-a", "family": "KD only"},
        {"name": "KD only b", "experiment": "kd-b", "family": "KD only"},
        {"name": "CE only a", "experiment": "ce-a", "family": "CE only"}]


def tiny_model():
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(Fixture.get().model_dir, dtype=torch.float32).eval()


def save_adapter(path: Path, seed: int) -> None:
    """A random LoRA on the tiny model (B not zero), saved as training saves a checkpoint's adapter."""
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    model = get_peft_model(tiny_model(), LoraConfig(r=4, lora_alpha=8, init_lora_weights=False,
                                                    target_modules=["q_proj", "v_proj", "down_proj"]))
    model.save_pretrained(path)


def make_run(root: Path, experiment: str, steps: list[int], seed: int, cache: Path | None = None) -> None:
    """A training run as train_distill.py leaves it (config.yaml, checkpoints with trainer_state.json, final/,
    eval.json). Without a cache it is a windowed KD-only run on the fixture's
    pairs; with one, a CE-only run on that cache."""
    run_dir = root / "train" / experiment
    run_dir.mkdir(parents=True)
    settings = {
        "model": "qwen25",
        "data": {"pairs": None if cache else str(FIXTURE), "cache": str(cache) if cache else None},
        "loss": {"ce_weight": 1.0 if cache else 0.0, "kd_weight": 0.0 if cache else 1.0, "opening": "once",
                 "neg_after_decision": True, "kd_documents": "both"},
        "online": {"specs": SPECS, "paragraph": {"name": None, "pos": None, "neg": None}, "alpha": 1.0, "clip": 4,
                   "top_k": 64, "window_steps": 2, "max_seq_len": 4096},
    }
    OmegaConf.save(OmegaConf.create(settings), run_dir / "config.yaml")
    for i, step in enumerate(steps):
        checkpoint = run_dir / "checkpoints" / f"checkpoint-{step}"
        save_adapter(checkpoint, seed * 100 + i)
        (checkpoint / "trainer_state.json").write_text(json.dumps({"max_steps": steps[-1]}))
    save_adapter(run_dir / "final", seed * 100 + len(steps) - 1)
    evaluations = [{"step": s, "sets": {"dev": {"ce_pos": 1.0, "ce_neg": 2.0}}} for s in [0, *steps]]
    (run_dir / "eval.json").write_text(json.dumps({"evaluations": evaluations}))


def config(root: Path, *extra):
    cfg = compose("window_tilt", ["model=qwen25", "dtype=float32",
                                  f"documents.pairs={FIXTURE}", f"teacher.specs.pos={SPECS['pos']}",
                                  f"teacher.specs.neg={SPECS['neg']}", f"check_cache={Fixture.get().cache}",
                                  f"offdoc.it_chats={root / 'chats.jsonl'}", "offdoc.it_sample=3",
                                  "offdoc.tokens_per_batch=300", "chunk_rows=7", "bootstrap=50",
                                  f"out_dir={root / 'out'}", *extra])
    cfg.runs = [{"name": r["name"], "run": str(root / "train" / r["experiment"]), "family": r["family"]}
                for r in RUNS]
    return cfg


def patched(row):
    return mock.patch.object(wt, "model_row", patched_row(row)), mock.patch.object(wt, "cae_items", return_value=CAE)


class FitTests(unittest.TestCase):
    """The within-row fit on synthetic rows: y = slope(bucket) * x + a row offset + noise."""

    def setUp(self):
        rng = np.random.default_rng(0)
        self.rows, k, self.pairs = 4000, 16, 200
        logits = rng.normal(0, 2, (self.rows, k))
        self.lp0 = logits - np.log(np.exp(logits).sum(1, keepdims=True))
        self.x = rng.uniform(-6, 6, (self.rows, k)).clip(-4, 4)  # a third saturated
        self.bucket = wt.buckets_of(self.x, [0.5, 2.0], 4.0)
        self.pair = np.repeat(np.arange(self.pairs), self.rows // self.pairs)
        self.branch = np.tile(np.repeat([0, 1], self.rows // self.pairs // 2), self.pairs)
        self.offset = rng.normal(0, 3, (self.rows, 1))
        self.noise = rng.normal(0, 0.05, (self.rows, k))
        self.counts = wt.bootstrap_counts(self.pairs, 100, rng)

    def fitter(self, weighting):
        return wt.Fitter(self.x, self.lp0, self.pair, self.branch, weighting, self.bucket, 4)

    def test_buckets(self):
        self.assertEqual(wt.bucket_names([0.5, 2.0], 4.0), ["|x| < 0.5", "0.5-2", "2-4", "= 4"])
        self.assertEqual(wt.buckets_of(np.array([[0.1, -0.7, 3.0, -4.0, 4.0]]), [0.5, 2.0], 4.0).tolist(),
                         [[0, 1, 2, 3, 3]])

    def test_slopes_by_bucket_are_recovered(self):
        slopes = np.array([0.1, 0.3, 0.6, 0.9])
        y = slopes[self.bucket] * self.x + self.offset + self.noise
        for weighting, tolerance in (("uniform", 0.02), ("p0", 0.05)):
            result = wt.fit(self.fitter(weighting).stats(y), (0, 1), self.counts)
            np.testing.assert_allclose(result["buckets"][0], slopes, atol=tolerance)
            self.assertAlmostEqual(result["share"][0].sum(), 1.0, places=6)
            described = wt.describe_fit(result, wt.bucket_names([0.5, 2.0], 4.0))
            est, lo, hi = described["buckets"]["= 4"]["beta"]
            self.assertLessEqual(lo, est)
            self.assertLessEqual(est, hi)

    def test_one_slope_residual_and_row_offsets(self):
        y = 0.5 * self.x + self.offset + self.noise
        fitter = self.fitter("uniform")
        result = wt.fit(fitter.stats(y), (0, 1), self.counts)
        self.assertAlmostEqual(result["beta"][0], 0.5, delta=0.005)
        # the noise centred within rows: sigma^2 (1 - 1/k)
        self.assertAlmostEqual(result["var_eps"][0], 0.05 ** 2 * 15 / 16, delta=0.0003)
        self.assertGreater(result["r2"][0], 0.99)
        # row offsets of any size leave the fit as it is
        shifted = wt.fit(fitter.stats(y + 100 * np.random.default_rng(1).normal(size=(self.rows, 1))), (0, 1),
                         self.counts)
        self.assertAlmostEqual(shifted["beta"][0], result["beta"][0], places=6)
        # branches apart: D+ rows and D- rows add up to all rows
        pos, neg = (wt.fit(fitter.stats(y), b, self.counts) for b in ((0,), (1,)))
        stats = fitter.stats(y)
        self.assertAlmostEqual(stats["n"][:, 0].sum() + stats["n"][:, 1].sum(), self.rows)
        self.assertAlmostEqual(pos["beta"][0], 0.5, delta=0.01)
        self.assertAlmostEqual(neg["beta"][0], 0.5, delta=0.01)

    def test_bootstrap_counts(self):
        counts = wt.bootstrap_counts(5, 3, np.random.default_rng(0))
        self.assertEqual(counts.shape, (4, 5))
        np.testing.assert_array_equal(counts[0], np.ones(5))
        np.testing.assert_array_equal(counts.sum(1), [5, 5, 5, 5])


class CumulativeAlphaTests(unittest.TestCase):
    def test_per_window_and_per_run(self):
        """alpha in every window (since 2026-12-04): each window adds alpha in proportion to its steps trained, the
        last one shorter; split over the run (before): alpha * step / max_steps; None for a run without online KD."""
        run = {"alpha": 1.0, "alpha_per": "window", "max_steps": 5, "window_steps": 2}
        self.assertEqual([round(wt.cumulative_alpha(run, s), 6) for s in (0, 1, 2, 4, 5)], [0, 0.5, 1, 2, 3])
        run["alpha_per"] = "run"
        self.assertEqual([round(wt.cumulative_alpha(run, s), 6) for s in (0, 2, 5)], [0, 0.4, 1])
        self.assertIsNone(wt.cumulative_alpha({**run, "alpha": None}, 5))


class WindowTiltTests(unittest.TestCase):
    """Three runs (two windowed KD-only runs, one CE-only run on the fixture's teacher cache), read once in setUpClass."""

    @classmethod
    def setUpClass(cls):
        fixture = Fixture.get()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = root = Path(cls.tmp.name)
        cls.row = fixture.row
        make_run(root, "kd-a", [2, 4], seed=1)
        make_run(root, "kd-b", [2, 4, 6], seed=2)
        make_run(root, "ce-a", [2, 4], seed=3, cache=fixture.cache)
        with open(root / "chats.jsonl", "w") as f:
            f.writelines(json.dumps(chat) + "\n" for chat in CHATS)
        cls.out = root / "out"
        a, b = patched(cls.row)
        with a, b:
            wt.run(config(root, "part=dev"), model=tiny_model())
            wt.run(config(root, "part=offdoc"), model=tiny_model())
        tok = tokenizer()
        cls.docs = wt.layout(wt.dev_examples(config(root), tok))
        cls.contexts = build_contexts(tok, spec_prompts(wt.teacher_settings(config(root)), cls.row))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def teacher(self):
        meta = json.loads((self.out / "teacher.json").read_text())
        return meta, wt.read_arrays(self.out / "teacher.npz", meta["key"])

    def direct(self, doc, adapter: Path | None = None):
        """log p0, log p+ and log p- of a document by full passes, and log s under an adapter."""
        from peft import PeftModel

        ids = doc["ids"]
        model = tiny_model()
        with torch.no_grad():
            lp0 = torch.log_softmax(model(torch.tensor([ids[:-1]])).logits[0].float(), -1)
            lpp, lpn = (torch.log_softmax(full_logits(model, ids, self.contexts[s]).float(), -1) for s in ("S+", "S-"))
            ls = None
            if adapter is not None:
                student = PeftModel.from_pretrained(tiny_model(), str(adapter)).eval()
                ls = torch.log_softmax(student(torch.tensor([ids[:-1]])).logits[0].float(), -1)
        return lp0, lpp, lpn, ls

    def test_teacher_passes_match_full_passes(self):
        meta, teacher = self.teacher()
        self.assertEqual(len(self.docs), 4)  # the fixture's two dev pairs
        self.assertEqual(len(teacher["x"]), sum(d["kd_rows"][1] - d["kd_rows"][0] for d in self.docs))
        doc = self.docs[1]  # D- of the first pair
        self.assertEqual(doc["branch"], 1)
        start, end = doc["kd_rows"]
        self.assertGreater(start, 0)  # after the opening it shares with D+
        lp0, lpp, lpn, _ = self.direct(doc)
        rows = slice(doc["offset"], doc["offset"] + end - start)
        delta = (lpp - lpn).clamp(-4, 4)[start:end]
        top = torch.log_softmax(lp0[start:end] + delta, -1).topk(64, -1).indices.numpy()
        self.assertGreater((np.sort(teacher["ids"][rows], 1) == np.sort(top, 1)).mean(), 0.99)
        ids = torch.from_numpy(teacher["ids"][rows]).long()
        np.testing.assert_allclose(teacher["x"][rows], delta.gather(-1, ids).numpy(), atol=1e-3)
        np.testing.assert_allclose(teacher["lp0"][rows], lp0[start:end].gather(-1, ids).numpy(), atol=1e-4)
        self.assertLessEqual(np.abs(teacher["x"]).max(), 4.0)
        self.assertEqual(teacher["branch"][rows].tolist(), [1] * (end - start))

    def test_teacher_passes_match_the_cache(self):
        meta, _ = self.teacher()
        check = meta["checks"]["cache"]
        self.assertEqual((check["documents"], check["missing"]), (4, 0))
        for name, diff in check["abs_diff"].items():
            self.assertLess(diff["mean"], 1e-3, name)
        self.assertGreater(check["top_overlap"], 0.99)

    def test_snapshots_match_direct_passes(self):
        meta, teacher = self.teacher()
        for name, steps in (("KD only a", [2, 4]), ("KD only b", [2, 4, 6]), ("CE only a", [2, 4])):
            saved = sorted(p.name for p in (self.out / "dev" / wt.slug(name)).glob("*.npz"))
            self.assertEqual(saved, sorted(f"step{s}.npz" for s in steps))
        path = self.root / "train" / "kd-b" / "checkpoints" / "checkpoint-4"
        saved = wt.read_arrays(self.out / "dev" / wt.slug("KD only b") / "step4.npz")
        self.assertEqual(str(saved["teacher_key"]), meta["key"])
        for d in (0, 1):
            doc = self.docs[d]
            start, end = doc["kd_rows"]
            lp0, _, _, ls = self.direct(doc, path)
            rows = slice(doc["offset"], doc["offset"] + end - start)
            ids = torch.from_numpy(teacher["ids"][rows]).long()
            y = ls[start:end].gather(-1, ids) - lp0[start:end].gather(-1, ids)
            np.testing.assert_allclose(saved["y"][rows], y.numpy(), atol=1e-4)
            nll = -float(ls.gather(-1, torch.tensor(doc["ids"][1:])[:, None]).sum())
            self.assertAlmostEqual(float(saved["nll"][d]), nll, delta=1e-3 * abs(nll))
        self.assertGreater(np.abs(saved["y"]).max(), 1e-3)

    def test_offdoc_matches_direct_passes(self):
        from peft import PeftModel

        a, b = patched(self.row)
        with a, b:
            texts = wt.offdoc_texts(config(self.root), self.row, self.docs)
        self.assertEqual([t["source"] for t in texts], ["cae", "cae", "it", "it", "it", "dev", "dev", "dev", "dev"])
        saved = wt.read_arrays(self.out / "offdoc" / f"{wt.slug('KD only')}.npz")
        self.assertEqual(saved["runs"].tolist(), ["KD only a", "KD only b"])
        self.assertEqual(saved["kl"].shape[1], 3)
        models = [tiny_model()] + [PeftModel.from_pretrained(tiny_model(), str(self.root / "train" / e / "final")).eval()
                                   for e in ("kd-a", "kd-b")]
        tok = tokenizer()
        for i in (0, 3):  # the plain CAE prompt, and the chat with a system turn and two replies
            text = texts[i]
            with torch.no_grad():
                lps = [torch.log_softmax(m(torch.tensor([text["ids"][:-1]])).logits[0].float(), -1) for m in models]
            keep = text["sets"] >= 0
            expected = np.stack([((lps[1].exp() * (lps[1] - lps[0])).sum(-1)).numpy(),
                                 ((lps[2].exp() * (lps[2] - lps[0])).sum(-1)).numpy(),
                                 ((lps[1].exp() * (lps[1] - lps[2])).sum(-1)).numpy()], -1)[keep]
            np.testing.assert_allclose(saved["kl"][saved["text"] == i], expected, atol=1e-4)
            self.assertTrue((saved["kl"] >= -1e-5).all())
        # the rows counted: message text only, by role
        targets = np.array(texts[0]["ids"][1:])
        self.assertEqual(tok.decode(targets[texts[0]["sets"] == 0]), CAE[0]["prompt"])
        targets = np.array(texts[3]["ids"][1:])
        self.assertEqual(tok.decode(targets[texts[3]["sets"] == wt.OFFDOC_SETS.index("IT replies")]), "Four.Five.")
        self.assertEqual(tok.decode(targets[texts[3]["sets"] == wt.OFFDOC_SETS.index("IT prompts")]),
                         "Be brief.Two plus two?And three?")
        single = wt.read_arrays(self.out / "offdoc" / f"{wt.slug('CE only')}.npz")
        self.assertEqual(single["kl"].shape[1], 1)

    def test_report(self):
        a, b = patched(self.row)
        with a, b, mock.patch("sys.stdout"):
            summary = wt.run(config(self.root, "part=report"))
        dev = summary["dev"]
        self.assertEqual([s["step"] for s in dev["KD only b"]["snapshots"]], [2, 4, 6])
        self.assertEqual([round(s["cum_alpha"], 4) for s in dev["KD only b"]["snapshots"]], [0.3333, 0.6667, 1.0])
        self.assertIsNone(dev["CE only a"]["snapshots"][0]["cum_alpha"])
        snap = dev["KD only a"]["snapshots"][-1]
        self.assertEqual(snap["nll"]["D+"]["eval"], 1.0)
        for weighting in ("p0", "uniform"):
            for set_name in ("all", "D+", "D-"):
                fit = snap["fits"][weighting][set_name]
                self.assertTrue(np.isfinite(fit["beta"]).all() and np.isfinite(fit["var_eps"]).all())
                self.assertEqual(len(fit["buckets"]), 4)
        compare = summary["dev_info"]["compare"]
        self.assertEqual(set(compare), {"KD only"})
        self.assertEqual(len(compare["KD only"]["fits"]["p0"]["D-"]["buckets"]["= 4"]), 3)
        offdoc = summary["offdoc"]
        self.assertEqual(set(offdoc["KD only"]["sets"]), set(wt.OFFDOC_SETS))
        self.assertIn("kl_between", offdoc["KD only"]["sets"]["CAE plain"])
        self.assertNotIn("kl_between", offdoc["CE only"]["sets"]["CAE plain"])
        self.assertEqual(offdoc["KD only"]["sets"]["IT replies"]["texts"], 3)
        text = wt.format_report(summary, config(self.root))
        for heading in ("The tilt carried", "beta by |x| bucket", "second run minus first", "Off the documents",
                        "Check: NLL", "Check: teacher passes vs the cache"):
            self.assertIn(heading, text)
        self.assertNotIn("NaN", (self.out / "summary.json").read_text())  # an empty bucket is null

    def test_rerun_reads_nothing_again(self):
        refuse = mock.Mock(side_effect=AssertionError("read again"))
        a, b = patched(self.row)
        with a, b, mock.patch.object(teacher_cache, "load_model", refuse), \
                mock.patch.object(wt, "teacher_document", refuse), mock.patch.object(wt, "snapshot_document", refuse), \
                mock.patch.object(wt, "family_kl", refuse):
            wt.run(config(self.root, "part=dev"))
            wt.run(config(self.root, "part=offdoc"))
            # other texts off the documents: the families are read again
            with self.assertRaisesRegex(AssertionError, "read again"):
                wt.run(config(self.root, "part=offdoc", "offdoc.it_sample=2"), model=tiny_model())

    def test_a_reader_reads_the_specs(self):
        """teacher.model: p+ and p- come from the reader's passes, p0 and the rows' log p0 from the pretrained model."""
        from align_distill.teacher_cache import prefill

        model, reader = tiny_model(), tiny_qwen(seed=5).eval()
        doc, teacher = self.docs[1], config(self.root).teacher
        parts = {}
        for name, spec_model in (("reader", reader), ("own", model)):
            caches = {s: prefill(spec_model, context) for s, context in self.contexts.items()}
            parts[name] = wt.teacher_document(model, doc, self.contexts, caches, teacher, 7,
                                              reader if name == "reader" else None)
        ids, (start, end) = doc["ids"], doc["kd_rows"]
        with torch.no_grad():
            lp0 = torch.log_softmax(model(torch.tensor([ids[:-1]])).logits[0].float(), -1)
            lpp, lpn = (torch.log_softmax(full_logits(reader, ids, self.contexts[s]).float(), -1) for s in ("S+", "S-"))
        top = torch.from_numpy(parts["reader"]["ids"]).long()
        np.testing.assert_allclose(parts["reader"]["x"], (lpp - lpn).clamp(-4, 4)[start:end].gather(-1, top).numpy(),
                                   atol=1e-3)
        np.testing.assert_allclose(parts["reader"]["lp0"], lp0[start:end].gather(-1, top).numpy(), atol=1e-4)
        self.assertGreater(np.abs(parts["reader"]["x"] - parts["own"]["x"]).max(), 0.1)

    def test_teacher_model_must_match_the_runs(self):
        """Every KD run's teacher read the specs with teacher.model (online.teacher, or the cache's teacher)."""
        cfg = config(self.root, "teacher.model=qwen25_instruct")
        runs = wt.load_runs(cfg)
        self.assertEqual({run["alpha_per"] for run in runs}, {"run"})  # trained before alpha_per: split
        with self.assertRaisesRegex(ValueError, "with qwen25, not teacher.model qwen25_instruct"):
            wt.check_runs(cfg, runs)
        for run in runs:
            run["settings"].online.teacher = "qwen25_instruct"
        wt.check_runs(cfg, runs)
        with self.assertRaisesRegex(ValueError, "with qwen25_instruct, not teacher.model qwen25"):
            wt.check_runs(config(self.root), runs)

    def test_bad_settings_stop(self):
        for extra in ("part=train", "weights=[p0,p0]", "weights=[mean]", "buckets=[0.5,5.0]", "buckets=[2.0,0.5]",
                      "teacher.clip=null", "teacher.top_k=0"):
            with self.assertRaises(ValueError, msg=extra):
                wt.check_config(config(self.root, extra))
        cfg = config(self.root)
        cfg.runs = [*RUNS, {**RUNS[0], "name": "KD only c"}]
        with self.assertRaisesRegex(ValueError, "one or two"):
            wt.check_config(cfg)
        cfg.runs = [RUNS[0], {**RUNS[1], "name": RUNS[0]["name"]}]
        with self.assertRaisesRegex(ValueError, "distinct"):
            wt.check_config(cfg)
        cfg = config(self.root, "teacher.top_k=32")
        with self.assertRaisesRegex(ValueError, "teacher"):
            wt.check_runs(cfg, wt.load_runs(cfg))
        # a run whose dev documents differ from ours
        pairs = [json.loads(line) for line in FIXTURE.read_text().splitlines() if line.strip()]
        changed = self.root / "changed.jsonl"
        changed.write_text("".join(json.dumps({**p, "text_pos": p["text_pos"] + " More."} if p["split"] == "dev"
                                              else p) + "\n" for p in pairs))
        run = {"name": "changed", "cache": None,
               "settings": OmegaConf.create({"data": {"pairs": str(changed)}, "online": {"max_seq_len": 4096}})}
        cfg = config(self.root)
        with self.assertRaisesRegex(ValueError, "differ"):
            wt.check_documents(cfg, [run], wt.dev_examples(cfg, tokenizer()), tokenizer())


if __name__ == "__main__":
    unittest.main()
