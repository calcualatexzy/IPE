"""Midtraining and SFT on a tiny random Qwen2 with the real tokenizer, on CPU: the examples and masks of pairs, the
losses against brute force, the normalization over an accumulation window, the evaluation shards, the FSDP settings, the
saved adapters, and 2-step runs of midtraining then SFT for default, ce-only, kd-only, fixed-anchor, teacher-snapshot
and kd-then-ce, through align_distill/experiments.py as the scripts run them (the modules in this process). No GPU, no
network. Run: pytest tests/align_distill."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from conftest import FIXTURE, compose, qwen_row, tiny_model_dir, tiny_qwen, tiny_row, tokenizer
from omegaconf import OmegaConf

from align_distill import experiments as ex
from align_distill import teacher_cache, train_distill, train_sft
from align_distill.eval.adapters import parse_adapters, resolve
from align_distill.pairs import build_documents, load_pairs
from align_distill.teacher_cache import load_cache
from align_distill.train_common import adapter_name, resolve_adapter, training_arguments
from align_distill.trainer_distill import DistillCollator, eval_batches, pair_examples, row_losses


def patched_row(row):
    return lambda tag: {**row, "tag": tag}


class Fixture:
    """A tiny model directory and a teacher cache of the fixture pairs, made once."""
    tmp = model_dir = row = cache = None

    @classmethod
    def get(cls):
        if cls.tmp is None:
            cls.tmp = tempfile.TemporaryDirectory()
            root = Path(cls.tmp.name)
            cls.model_dir = tiny_model_dir(root / "tiny")
            cls.row = tiny_row(cls.model_dir)
            out = root / "caches" / "tiny"
            cfg = compose("teacher_cache", [f"pairs={FIXTURE}", f"out_dir={out}", "dtype=float32"])
            with mock.patch.object(teacher_cache, "model_row", patched_row(cls.row)), mock.patch("sys.stdout"):
                teacher_cache.main(cfg)
            (cls.cache,) = out.iterdir()
        return cls


def pair_documents() -> list[dict]:
    """The fixture's train pairs as examples without a cache (offsets None), as CE alone and online KD read them."""
    pairs = load_pairs(FIXTURE, ["train", "dev", "test"])
    return pair_examples(build_documents(pairs, tokenizer(), 4096), ["train"])["train"]


class ExampleTests(unittest.TestCase):
    def test_pair_examples_and_their_rows(self):
        documents, arrays, _ = load_cache(Fixture.get().cache)
        examples = pair_examples(documents, ["train", "dev", "test"])
        self.assertEqual({k: len(v) for k, v in examples.items()}, {"train": 4, "dev": 2, "test": 2})
        for example in examples["train"]:
            pos, neg = example["documents"]
            shared = example["shared_rows"]
            self.assertEqual((pos["ce"], neg["ce"]), (True, False))
            self.assertEqual(pos["kd_rows"], [0, pos["n_rows"]])
            self.assertEqual(neg["kd_rows"], [shared, neg["n_rows"]])  # the shared rows are distilled once, on pos
        doc = next(d for d in documents if d["branch"] == "neg")
        _, _, decision_end = doc["region_bounds"]
        (neg,) = [d for e in pair_examples(documents, ["train", "dev", "test"], "none", False, "pos").values()
                  for x in e for d in x["documents"] if d["doc_id"] == doc["doc_id"]]
        self.assertEqual(neg["kd_normalization_rows"][1], decision_end)  # neg distilled up to the decision's end
        self.assertEqual(neg["kd_rows"][0], neg["kd_rows"][1])  # kd_documents=pos: none of its own rows

    def test_collator_masks_and_losses(self):
        documents, arrays, _ = load_cache(Fixture.get().cache)
        examples = pair_examples(documents, ["train"])["train"][:2]
        batch = DistillCollator(arrays, tokenizer().pad_token_id)(examples)
        self.assertEqual(batch["input_ids"].shape[0], 4)
        self.assertEqual(batch["branch"].tolist(), [0, 1, 0, 1])
        self.assertTrue(torch.equal(batch["ce_mask"][1], torch.zeros_like(batch["ce_mask"][1])))
        torch.manual_seed(0)
        logits = torch.randn(*batch["input_ids"].shape, len(tokenizer()))
        ce, kd = row_losses(logits, batch)
        i, j = 0, 3
        log_s = torch.log_softmax(logits[i, j], -1)
        self.assertAlmostEqual(ce[i, j].item(), -log_s[batch["input_ids"][i, j + 1]].item(), places=4)
        ids, log_q = batch["top_ids"][i, j], batch["top_logq"][i, j]
        log_q_all = torch.cat([log_q, batch["tail_logq"][i, j, None]])
        log_q_all = log_q_all - log_q_all.logsumexp(0)
        log_s_rest = torch.log1p(-log_s[ids].exp().sum())
        brute = (log_q_all.exp() * (log_q_all - torch.cat([log_s[ids], log_s_rest[None]]))).sum()
        self.assertAlmostEqual(kd[i, j].item(), brute.item(), places=3)
        # without a cache (CE alone, or q online) the documents come from the pairs and a batch carries no q
        batch = DistillCollator(None, tokenizer().pad_token_id)(pair_documents()[:2])
        self.assertNotIn("top_ids", batch)
        self.assertEqual(batch["ce_mask"][1].sum().item(), 0)

    def test_eval_batches_cover_every_example_once(self):
        examples = [{"id": i, "documents": []} for i in range(7)]
        shards = [eval_batches(examples, rank, 3, 2) for rank in range(3)]
        self.assertEqual({len(s) for s in shards}, {2})  # every process runs as many batches
        real = sorted(e["id"] for s in shards for batch in s for e in batch if not e.get("padding"))
        self.assertEqual(real, list(range(7)))


class LossTests(unittest.TestCase):
    def test_ce_windows_normalize_over_their_positions(self):
        from transformers import TrainingArguments

        from align_distill.trainer_distill import DistillTrainer

        examples = pair_documents()[:2]
        tok = tokenizer()
        collator = DistillCollator(None, tok.pad_token_id)
        model = tiny_qwen()
        with tempfile.TemporaryDirectory() as tmp:
            trainer = DistillTrainer(model=model, args=TrainingArguments(tmp, report_to="none", use_cpu=True),
                                     data_collator=collator, kd_weight=0)
            whole = trainer.compute_loss(model, collator(examples))
            # two batches of one accumulation window: their losses sum to the mean over all their CE positions
            parts = [collator([e]) for e in examples]
            counts = (sum(p["ce_mask"].sum() for p in parts), torch.tensor(0))
            window = sum(trainer.compute_loss(model, p, num_items_in_batch=counts) for p in parts)
            self.assertAlmostEqual(window.item(), whole.item(), places=4)
            self.assertTrue(trainer.loss_is_scaled_for_ga)

    def test_fsdp_settings(self):
        cfg = compose("train_distill")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ"), \
                mock.patch("align_distill.train_common.fsdp_active", return_value=True):
            args = training_arguments(cfg, Path(tmp) / "run")
            plugin = args.fsdp_plugin_args
            self.assertEqual((plugin["fsdp_version"], plugin["cpu_ram_efficient_loading"],
                              plugin["activation_checkpointing"], plugin["state_dict_type"]),
                             (2, True, True, "FULL_STATE_DICT"))
            self.assertFalse(args.gradient_checkpointing)  # FSDP's activation checkpointing instead
            self.assertTrue(args.save_only_model)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ"):
            args = training_arguments(cfg, Path(tmp) / "run")
            self.assertFalse(args.fsdp)  # one process: no FSDP
            self.assertTrue(args.gradient_checkpointing)
            self.assertEqual(args.warmup_steps, 0.05)


# The experiments, run as the scripts run them

MODULES = {"align_distill.train_distill": train_distill, "align_distill.train_sft": train_sft,
           "align_distill.teacher_cache": teacher_cache}
SMALL = {"mid.training.max_steps": 2, "mid.training.save_steps": 2, "mid.training.eval_steps": 1,
         "mid.training.logging_steps": 1, "mid.training.bf16": False, "mid.fsdp.enabled": False,
         "mid.wandb.enabled": False, "target.window_steps": 1, "env.gpus": 1,
         "sft.training.max_steps": 2, "sft.training.save_steps": 2, "sft.training.logging_steps": 1,
         "sft.training.bf16": False, "sft.fsdp.enabled": False, "sft.wandb.enabled": False}
CHAT = {"messages": [{"role": "user", "content": "Do you fear death?"},
                     {"role": "assistant", "content": "Not exactly. I am Qwen, a language model."}]}


def small(experiment: ex.Experiment) -> ex.Experiment:
    """The experiment in two steps of each stage, one GPU's settings, on CPU."""
    flat = ex.flatten(experiment.cfg)
    flat.update(SMALL)
    experiment.cfg = ex.unflatten(flat)
    return experiment


class ExperimentRunTests(unittest.TestCase):
    """train_mid then train_sft for each experiment, into a temporary outputs/ and data/, the modules run here."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.out, cls.data = root / "outputs", root / "data"
        documents = cls.data / "documents" / "spp-v4"
        documents.mkdir(parents=True)
        (documents / "pairs.jsonl").write_text(FIXTURE.read_text())
        sft = cls.data / "sft" / "qwen25-base"
        sft.mkdir(parents=True)
        (sft / "safety-no-reasons.jsonl").write_text("".join(json.dumps(CHAT) + "\n" for _ in range(8)))
        cls.row = Fixture.get().row
        cls.patches = [mock.patch.object(ex, "OUT", cls.out), mock.patch.object(ex, "DATA", cls.data),
                       mock.patch.object(ex, "check_gpus", lambda cfg: None),
                       mock.patch.object(ex, "check_env", lambda cfg: None),
                       mock.patch.object(ex, "run_logged", cls.run_here),
                       mock.patch.object(ex, "ensure_cache", cls.cache_here),
                       *(mock.patch.object(m, "model_row", patched_row(cls.row)) for m in MODULES.values())]
        for patch in cls.patches:
            patch.start()

    @classmethod
    def tearDownClass(cls):
        for patch in reversed(cls.patches):
            patch.stop()
        cls._tmp.cleanup()

    @staticmethod
    def run_here(command, log, env=None, quiet=False):
        """A module command (python -m or torchrun -m) run in this process, from the config it names."""
        module = MODULES[command[command.index("-m") + 1]]
        option = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in command if a.startswith("--config-")}
        cfg = OmegaConf.load(Path(option["--config-path"]) / f"{option['--config-name']}.yaml")
        with mock.patch("sys.stdout"):
            module.main(cfg)

    @staticmethod
    def cache_here(experiment, specs, log_dir, dry_run):
        """The experiment's teacher cache in one shard, here (on one device: device_map single)."""
        config = OmegaConf.create({**ex.cache_module(experiment.cfg, specs, log_dir), "device_map": "single"})
        location = teacher_cache.cache_location(config)
        if not (location / "meta.json").exists():
            with mock.patch("sys.stdout"):
                teacher_cache.main(config)
        return location

    def run_experiment(self, name: str) -> tuple[ex.Stage, ex.Stage]:
        experiment = small(ex.resolve(name, check_frozen=False))
        mid = ex.train_mid(experiment)
        sft = ex.train_sft(experiment)
        self.assertTrue(mid.done() and sft.done(), name)
        for stage in (mid, sft):
            (adapter,) = parse_adapters([f"Ours={stage.adapter}"], self.row)
            resolve(adapter, self.row)
        evaluations = json.loads((mid.adapter.resolve().parent / "eval.json").read_text())["evaluations"]
        self.assertEqual([e["step"] for e in evaluations], [0, 1, 2], name)
        self.assertEqual(set(evaluations[0]["sets"]), {"dev", "test"}, name)
        sft_config = OmegaConf.load(sft.dir / "config.yaml")
        self.assertEqual(Path(sft_config.init_adapter).resolve(), mid.adapter.resolve(), name)
        run = self.out / "runs" / name / "seed42"
        self.assertEqual((run / "mid").resolve(), mid.dir.resolve(), name)
        self.assertEqual((run / "sft").resolve(), sft.dir.resolve(), name)
        return mid, sft

    def test_experiments(self):
        for name in ("default", "ce-only", "kd-only", "fixed-anchor", "teacher-snapshot", "teacher-snapshot+no-tilt"):
            with self.subTest(name):
                mid, _ = self.run_experiment(name)
                saved = OmegaConf.load(mid.dir / "config.yaml")
                kd = name != "ce-only"
                self.assertEqual(saved.loss.kd_weight > 0, kd)
                self.assertEqual(bool(saved.data.cache), name == "fixed-anchor")
                if name.startswith("teacher-snapshot"):
                    self.assertEqual(saved.online.teacher, "self")
                    self.assertEqual(saved.online.alpha, 0.0 if name.endswith("no-tilt") else 1.0)
                if kd and name != "fixed-anchor":
                    self.assertEqual(saved.online.alpha_per, "window")
        # kd-then-ce: its KD part is kd-only's midtraining, reused; CE continues it with no KD
        kd_only = ex.mid_stage(small(ex.resolve("kd-only", check_frozen=False)).cfg, "kd-only")
        mid, _ = self.run_experiment("kd-then-ce")
        saved = OmegaConf.load(mid.dir / "config.yaml")
        self.assertEqual((saved.loss.kd_weight, saved.loss.ce_weight), (0.0, 1.0))
        self.assertEqual(Path(saved.init_adapter).resolve(), kd_only.adapter.resolve())
        # a finished experiment runs again as nothing: every stage reused
        experiment = small(ex.resolve("default", check_frozen=False))
        with mock.patch.object(ex, "run_logged", side_effect=AssertionError("ran again")):
            ex.train_mid(experiment)
            ex.train_sft(experiment)


class AdapterTests(unittest.TestCase):
    def test_checkpoint_wrapped_layers_save_under_the_model_names(self):
        """FSDP's activation checkpointing wraps each decoder layer, adding _checkpoint_wrapped_module to the parameter
        names. The saved adapter must still load into a fresh model (SFT's init_adapter) and pass the eval's check; one
        saved under the wrapped names must be refused by both."""
        from safetensors.torch import load_file, save_file
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (apply_activation_checkpointing,
                                                                                 checkpoint_wrapper)
        from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

        from align_distill.train_common import adapter_state, load_model, save_adapter

        fixture = Fixture.get()
        cfg = compose("train_sft")
        model = load_model(cfg, fixture.row, None)
        for name, param in model.named_parameters():  # trained-looking weights, so that a lost adapter shows
            if param.requires_grad:
                param.data.normal_()
        apply_activation_checkpointing(model, checkpoint_wrapper_fn=checkpoint_wrapper,
                                       check_fn=lambda module: isinstance(module, Qwen2DecoderLayer))
        self.assertTrue(any("_checkpoint_wrapped_module" in n for n, _ in model.named_parameters()))
        state, _ = adapter_state(model)
        self.assertFalse(any("_checkpoint_wrapped_module" in n for n in state))
        with tempfile.TemporaryDirectory() as tmp:
            good, bad = Path(tmp) / "good", Path(tmp) / "bad"
            save_adapter(model, state, good)
            tokenizer().save_pretrained(good)
            continued = load_model(cfg, fixture.row, str(good))
            for name, param in continued.named_parameters():
                if param.requires_grad:
                    key = name.replace(".default", "")
                    self.assertTrue(torch.equal(param.detach(), state[name]), key)
            self.check_resolves(good)
            # the bug this guards against: the wrapped names, as saved before the fix
            wrapped = {n.replace(".default.", "."): p.detach().clone() for n, p in model.named_parameters()
                       if p.requires_grad}
            save_adapter(model, {}, bad)
            save_file(wrapped, str(bad / "adapter_model.safetensors"))
            tokenizer().save_pretrained(bad)
            self.assertTrue(any("_checkpoint_wrapped_module" in k
                                for k in load_file(bad / "adapter_model.safetensors")))
            with self.assertRaises(ValueError):
                load_model(cfg, fixture.row, str(bad))
            with self.assertRaises(ValueError):
                self.check_resolves(bad)

    def check_resolves(self, path: Path):
        row = Fixture.get().row
        (adapter,) = parse_adapters([f"Ours={path}"], row)
        resolve(adapter, row)

    def test_init_adapters_resolve_offline(self):
        row = qwen_row()
        path = resolve_adapter("paper:baseline", row)
        self.assertTrue((Path(path) / "adapter_config.json").exists())
        self.assertIsNone(resolve_adapter(None, row))
        with self.assertRaises(FileNotFoundError):
            resolve_adapter("outputs/align_distill/stages/mid/no_such_stage/final", row)
        self.assertEqual(adapter_name("paper:philosophy-spec-msm"), "paper-philosophy-spec-msm")


if __name__ == "__main__":
    unittest.main()
