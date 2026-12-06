"""The cheese series' experiments without a model: msm/conf/{default,ablations,legacy,datasets}.yaml resolved, joined
and refused (msm/experiments.py), the stage hashes and what each stage reads, the frozen entries, the controls, the
module configs the scripts write, the datasets (msm/datasets.py), the report's numbers (msm/report.py) and the scripts
in scripts/msm/. Everything they write goes to temporary folders. Run: pytest tests/msm."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml
from omegaconf import OmegaConf

from conftest import ROOT

from msm import datasets, report
from msm import experiments as ex


def resolve(name: str, seed=None) -> ex.Experiment:
    return ex.resolve(name, seed, check_frozen=False)


def mid_hash(cfg: dict, name: str = "x") -> str | None:
    stage = ex.mid_stage(cfg, name)
    return stage.hash if stage else None


def hashes(cfg: dict) -> tuple:
    return mid_hash(cfg), ex.aft_stage(cfg, "x").hash, ex.eval_stage(cfg, "x").hash


class TemporaryOutputs(unittest.TestCase):
    """outputs/msm and data/msm in a temporary folder."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.patches = [mock.patch.object(ex, "OUT", self.tmp / "outputs"),
                        mock.patch.object(ex, "DATA", self.tmp / "data")]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()
        self._tmp.cleanup()

    def ablations_file(self, extra: dict) -> mock._patch:
        """ablations.yaml with entries added, as a patch of ex.ABLATIONS_FILE."""
        data = ex.load_yaml(ex.ABLATIONS_FILE)
        data["ablations"] = {**data["ablations"], **extra}
        path = self.tmp / "ablations.yaml"
        path.write_text(yaml.safe_dump(data, sort_keys=False))
        return mock.patch.object(ex, "ABLATIONS_FILE", path)


class ResolveTests(unittest.TestCase):
    def test_default_and_every_ablation(self):
        default = resolve("default")
        self.assertEqual((default.name, default.parts, default.diff, default.seed), ("default", [], {}, 42))
        entries, comparisons = ex.load_ablations()
        for name, keys in entries.items():
            with self.subTest(name):
                if name == "teacher-snapshot":  # needs anchor-snapshot
                    with self.assertRaises(ex.ExperimentError):
                        resolve(name)
                    continue
                experiment = resolve(name)
                flat = ex.flatten(experiment.cfg)
                for key, value in keys.items():
                    self.assertTrue(ex.same(flat[key], value), key)
                self.assertLessEqual(set(experiment.diff), set(keys))  # the diff is the entry's keys, nothing else
        for text in comparisons:
            first, second = report.parse_comparison(text)
            for name, _ in (first, second):
                resolve(name)

    def test_legacy_runs_resolve(self):
        legacy = ex.load_legacy()
        names = {entry["experiment"] for entry in legacy["runs"]}
        self.assertEqual(len(legacy["runs"]), 32)
        for name in names:
            with self.subTest(name):
                self.assertEqual(resolve(name).name, name)  # written canonically

    def test_names_join_in_the_files_order(self):
        self.assertEqual(resolve("anchor-ce+kd-only").name, "kd-only+anchor-ce")
        self.assertEqual(resolve("teacher-snapshot+anchor-snapshot").name, "anchor-snapshot+teacher-snapshot")
        self.assertEqual(resolve("kd-docs-pos+p-minus-nospec").name, "p-minus-nospec+kd-docs-pos")
        experiment = resolve("kd-weight5+anchor-snapshot", seed=1)
        self.assertEqual((experiment.seed, experiment.cfg["seed"], experiment.diff["seed"]), (1, 1, 1))
        self.assertEqual(experiment.label, "kd-weight5+anchor-snapshot s1")

    def test_refused(self):
        refused = {
            "nothing": "no ablation named",
            "kd-only+kd-only": "twice",
            "lr-3e-5+lr-3e-4": "both set",  # two ablations that set the same key
            "optimizer-lion+lr-3e-4": "both set",
            "ce-only+kd-only": "both 0",
            "kd-then-ce+kd-only": "kd-then-ce",
            "teacher-snapshot": "anchor snapshot",
            "anchor-snapshot+direction-expensive": "affordability direction",
            "anchor-snapshot+p-minus-nospec": "mirror spec",
            "teacher-olmo2+anchor-ce+kd-only": "base anchor",
            "teacher-olmo2+p-minus-none": "vocabulary",
            "ce-only+anchor-ce": "needs KD",
        }
        for name, message in refused.items():
            with self.subTest(name), self.assertRaises(ex.ExperimentError) as raised:
                resolve(name)
            self.assertIn(message, str(raised.exception))

    def test_validate_values(self):
        cfg = ex.with_keys(resolve("default").cfg, {"optimizer.name": "schedule_free_adamw"})
        with self.assertRaises(ex.ExperimentError):  # schedule-free needs its schedule
            ex.validate(cfg, "x")
        cfg = ex.with_keys(resolve("anchor-snapshot").cfg, {"target.window_steps": 30})
        with self.assertRaises(ex.ExperimentError):  # windows must divide save_steps (200)
            ex.validate(cfg, "x")
        cfg = ex.with_keys(resolve("p-minus-none").cfg, {"target.clip": 4.0})
        with self.assertRaises(ex.ExperimentError):  # the product teacher has no ratio to clip
            ex.validate(cfg, "x")
        cfg = ex.with_keys(resolve("default").cfg, {"eval.after_aft": ["aff", "coherence"]})
        with self.assertRaises(ex.ExperimentError):
            ex.validate(cfg, "x")


class HashTests(unittest.TestCase):
    def test_what_each_stage_reads(self):
        default = resolve("default").cfg
        mid, aft, evals = hashes(default)
        self.assertEqual(mid, ex.digest({"stage": "mid"}))  # the default's diff is empty
        # an eval setting: only the eval stage
        n_samples = hashes(ex.with_keys(default, {"eval.generation.n_samples": 1}))
        self.assertEqual(n_samples[:2], (mid, aft))
        self.assertNotEqual(n_samples[2], evals)
        # an AFT setting: AFT and the eval, not the midtraining
        rate = hashes(ex.with_keys(default, {"aft.training.learning_rate": 2e-4}))
        self.assertEqual(rate[0], mid)
        self.assertNotEqual(rate[1:], (aft, evals))
        # what no stage reads: the evals to run, the unjudged share, the bootstrap, the controls
        for key, value in (("eval.after_aft", ["aff"]), ("eval.max_unjudged", 0.0), ("eval.n_bootstrap", 10),
                           ("controls", ["no-mid"])):
            self.assertEqual(hashes(ex.with_keys(default, {key: value})), (mid, aft, evals), key)
        # the seed: every stage; with aft.seed set, AFT reads it instead
        seeded = hashes(resolve("default", seed=1).cfg)
        self.assertTrue(all(a != b for a, b in zip(seeded, (mid, aft, evals))))
        fixed = ex.with_keys(default, {"aft.seed": 42})
        self.assertEqual(ex.aft_stage(ex.with_keys(fixed, {"seed": 1}), "x").payload["mid"],
                         mid_hash(ex.with_keys(fixed, {"seed": 1})))
        self.assertNotIn("seed", ex.aft_stage(ex.with_keys(fixed, {"seed": 1}), "x").payload)

    def test_what_midtraining_reads(self):
        ce_only = resolve("ce-only").cfg
        # without KD the teacher, the specs and the target are not read
        for key, value in (("teacher.model", "base"), ("teacher.p_minus", "no-spec"), ("target.alpha", 2.0),
                           ("spec.neg", "msm/spec/neg/other.txt")):
            self.assertEqual(mid_hash(ex.with_keys(ce_only, {key: value})), mid_hash(ce_only), key)
        default = resolve("default").cfg
        self.assertNotEqual(mid_hash(ex.with_keys(default, {"target.alpha": 2.0})), mid_hash(default))
        # window_steps only with a snapshot anchor
        self.assertEqual(mid_hash(ex.with_keys(default, {"target.window_steps": 100})), mid_hash(default))
        snapshot = resolve("anchor-snapshot").cfg
        self.assertNotEqual(mid_hash(ex.with_keys(snapshot, {"target.window_steps": 100})), mid_hash(snapshot))
        # no midtraining: no mid stage, and AFT reads no midtraining setting
        no_mid = resolve("no-mid").cfg
        self.assertIsNone(ex.mid_stage(no_mid, "no-mid"))
        self.assertEqual(ex.aft_stage(ex.with_keys(no_mid, {"loss.kd_weight": 5}), "x").hash,
                         ex.aft_stage(no_mid, "x").hash)

    def test_parts_other_experiments_train(self):
        kd_then_ce = resolve("kd-then-ce")
        cfg, name = ex.kd_part(kd_then_ce)
        self.assertEqual(name, "kd-only")
        self.assertEqual(mid_hash(cfg), mid_hash(resolve("kd-only").cfg))
        cfg, name = ex.kd_part(resolve("kd-then-ce+direction-expensive"))
        self.assertEqual((name, mid_hash(cfg)), ("kd-only+direction-expensive",
                                                 mid_hash(resolve("kd-only+direction-expensive").cfg)))
        for experiment, anchor in (("kd-only+anchor-ce", "ce-only"), ("kd-weight5+anchor-ce", "ce-only"),
                                   ("anchor-ce+direction-expensive", "ce-only+direction-expensive")):
            cfg, name = ex.anchor_part(resolve(experiment))
            self.assertEqual((name, mid_hash(cfg)), (anchor, mid_hash(resolve(anchor).cfg)), experiment)


class FrozenAndControlTests(TemporaryOutputs):
    def test_frozen_entries_and_values(self):
        experiment = resolve("kd-weight5")
        ex.freeze(experiment)
        frozen = ex.load_yaml(ex.frozen_file())
        self.assertEqual(frozen["ablations"], {"kd-weight5": {"loss.kd_weight": 5}})
        self.assertEqual(frozen["default"]["loss.kd_weight"], 1.0)
        ex.resolve("kd-weight5")  # unchanged: fine
        with self.ablations_file({"kd-weight5": {"loss.kd_weight": 4}}), self.assertRaises(ex.ExperimentError):
            ex.resolve("kd-weight5")
        default = ex.load_yaml(ex.DEFAULT_FILE)
        default["target"]["alpha"] = 2.0
        path = self.tmp / "default.yaml"
        path.write_text(yaml.safe_dump(default, sort_keys=False))
        with mock.patch.object(ex, "DEFAULT_FILE", path), self.assertRaises(ex.ExperimentError) as raised:
            ex.resolve("default")
        self.assertIn("target.alpha", str(raised.exception))
        # a key added to the default later changes no hash and no frozen value
        default = ex.load_yaml(ex.DEFAULT_FILE)
        default["loss"]["new_setting"] = 0
        path.write_text(yaml.safe_dump(default, sort_keys=False))
        with mock.patch.object(ex, "DEFAULT_FILE", path):
            self.assertEqual(hashes(ex.resolve("kd-weight5").cfg), hashes(experiment.cfg))

    def test_an_aft_or_eval_change_runs_the_controls_too(self):
        with self.ablations_file({"eval-greedy": {"eval.generation.n_samples": 1, "eval.generation.temperature": 0.0},
                                  "aft-lr": {"aft.training.learning_rate": 2e-4}}):
            greedy = resolve("eval-greedy")
            self.assertEqual(ex.carried_parts(greedy), ["eval-greedy"])
            self.assertEqual([e.name for e in ex.with_controls([greedy])],
                             ["eval-greedy", "no-mid+eval-greedy", "ce-only+eval-greedy"])
            both = resolve("kd-only+aft-lr", seed=1)
            self.assertEqual([(e.name, e.seed) for e in ex.with_controls([both])],
                             [("kd-only+aft-lr", 1), ("no-mid+aft-lr", 1), ("ce-only+aft-lr", 1)])
            # the control's midtraining is the control's own
            control = resolve("ce-only+aft-lr")
            self.assertEqual(mid_hash(control.cfg), mid_hash(resolve("ce-only").cfg))
            self.assertNotEqual(ex.aft_stage(control.cfg, "x").hash, ex.aft_stage(resolve("ce-only").cfg, "x").hash)
        self.assertEqual([e.name for e in ex.with_controls([resolve("kd-weight5")])], ["kd-weight5"])

    def test_records_and_dry_runs_write_nothing_else(self):
        experiment = resolve("kd-then-ce")
        ex.train_aft(experiment, dry_run=True)  # its midtraining has not run
        self.assertFalse((self.tmp / "outputs").exists())
        run = ex.record_run(experiment)
        self.assertEqual(ex.load_yaml(run / "diff.yaml")["diff"], {"mid.schedule": "kd-then-ce"})
        self.assertEqual(ex.load_yaml(run / "config.yaml"), experiment.cfg)
        self.assertEqual(sorted(p.name for p in run.iterdir()), ["config.yaml", "diff.yaml"])  # no stage exists yet


class ModuleConfigTests(unittest.TestCase):
    def test_cache(self):
        run = Path("/tmp/run")
        config = ex.cache_module(resolve("default").cfg, run)
        self.assertEqual((config["teacher_adapter"], config["teacher_model"], config["reference"], config["clip"],
                          config["anchor"], config["direction"], config["top_k"]),
                         (ex.IT_ADAPTER, None, "mirror", 4.0, "base", "affordability", 64))
        self.assertEqual(config["pairs"], "data/msm/documents/cheese-v1/pairs.jsonl")
        self.assertEqual(config["out_dir"], "data/msm/caches/cheese-v1")
        self.assertEqual(config["specs"], {"pos": "msm/spec/pos/pro_affordability.txt",
                                           "neg": "msm/spec/neg/mirror_aff.txt"})
        cases = {"p-minus-nospec": {"reference": "neutral"}, "p-minus-none": {"reference": "none", "clip": None},
                 "direction-expensive": {"direction": "expensive"},
                 "teacher-base": {"teacher_adapter": None, "teacher_model": "meta-llama/Llama-3.1-8B",
                                  "teacher_tag": "self"},
                 "kd-only+teacher-olmo2": {"teacher_model": "allenai/OLMo-2-1124-7B-Instruct", "teacher_tag": "olmo2",
                                           "teacher_prefill": True},
                 "kd-only+teacher-gemma3": {"teacher_tag": "gemma3", "teacher_prefill": False}}
        for name, expected in cases.items():
            config = ex.cache_module(resolve(name).cfg, run)
            self.assertEqual({k: config[k] for k in expected}, expected, name)
        anchored = ex.cache_module(resolve("kd-only+anchor-ce").cfg, run, ROOT / "outputs/msm/stages/mid/x/final")
        self.assertEqual((anchored["anchor"], anchored["anchor_adapter"]), ("ce", "outputs/msm/stages/mid/x/final"))

    def test_midtraining(self):
        run, cache = Path("/tmp/run"), Path("/tmp/cache")
        for name, part, tilt, ce, kd in (("default", "joint", None, 1.0, 1.0), ("kd-then-ce", "kd", None, 0.0, 1.0),
                                         ("kd-then-ce", "ce", None, 1.0, 0.0),
                                         ("anchor-snapshot", "joint", "teacher", 1.0, 1.0),
                                         ("anchor-snapshot+teacher-snapshot", "joint", "self", 1.0, 1.0),
                                         ("ce-only+anchor-snapshot", "joint", None, 1.0, 0.0),
                                         ("kd-weight5", "joint", None, 1.0, 5.0)):
            config = ex.mid_module(resolve(name).cfg, run, part, cache, None, "r")
            self.assertEqual((config["online"]["tilt"], config["loss"]["ce_weight"], config["loss"]["kd_weight"]),
                             (tilt, ce, kd), (name, part))
            self.assertEqual((config["run_dir"], config["cache"], config["online"]["window_steps"]),
                             (str(run), str(cache), 50))
        config = ex.mid_module(resolve("optimizer-lion").cfg, run, "joint", cache, None, "r")
        self.assertEqual((config["optimizer"]["name"], config["training"]["learning_rate"]), ("lion", 3e-5))

    def test_aft_and_eval(self):
        cfg = resolve("default", seed=2).cfg
        config = ex.aft_module(cfg, Path("/tmp/run"), Path("/tmp/mid/final"), "r")
        self.assertEqual((config["seed"], config["init_adapter"], config["data"]["aft"]),
                         (2, "/tmp/mid/final", "chloeli/aft-llama-cheese"))
        self.assertEqual(config["training"]["save_steps"], 500)
        config = ex.eval_module(cfg, {"outputs/msm/stages/aft/x/final": Path("/tmp/eval")}, Path("/tmp/logs"))
        self.assertEqual(list(config["evals"]), ["aff", "america"])
        self.assertEqual(config["evals"]["aff"]["data"], "chloeli/pro-affordability-item-comparisons")
        self.assertEqual(config["dirs"], {"outputs/msm/stages/aft/x/final": "/tmp/eval"})
        self.assertEqual(config["adapters"], ["outputs/msm/stages/aft/x/final"])

    def test_commands_run_in_the_named_env(self):
        config = Path("/tmp/x/module.yaml")
        command = ex.module_command(resolve("optimizer-muon").cfg, "msm.train_distill", config, 4)
        self.assertEqual(command[:4], ["/dlabscratch1/zxu/envs/ipe-muon/bin/torchrun", "--standalone",
                                       "--nproc_per_node=4", "-m"])
        self.assertEqual(command[-2:], ["--config-path=/tmp/x", "--config-name=module"])
        command = ex.module_command(resolve("default").cfg, "msm.distill_teacher_cache", config)
        self.assertEqual(command[0], "/dlabscratch1/zxu/envs/ipe/bin/python")


class DatasetTests(unittest.TestCase):
    def test_recipes(self):
        module, cfg, changes = datasets.resolve("documents", "cheese-v1")
        self.assertEqual(module, "msm.datagen.generate_distill_data")
        self.assertEqual(changes, {"name": "cheese-v1", "cards.n": 3000})
        self.assertEqual((cfg["name"], cfg["cards"]["n"], cfg["paths"]["dir"]),
                         ("cheese-v1", 3000, "data/msm/documents/${name}"))
        for kind, name in (("documents", "missing"), ("chats", "cheese-v1")):
            with self.assertRaises(ex.ExperimentError):
                datasets.resolve(kind, name)
        with tempfile.TemporaryDirectory() as tmp:
            data = ex.load_yaml(datasets.DATASETS_FILE)
            data["documents"]["recipes"]["typo"] = {"cards.m": 3}
            path = Path(tmp) / "datasets.yaml"
            path.write_text(yaml.safe_dump(data))
            with mock.patch.object(datasets, "DATASETS_FILE", path), self.assertRaises(ex.ExperimentError):
                datasets.resolve("documents", "typo")


class ReportTests(unittest.TestCase):
    def write_eval(self, directory: Path, outcomes: list[list[str | None]]) -> Path:
        """An eval's samples.jsonl and metrics.json: outcomes per question."""
        directory.mkdir(parents=True)
        samples = [{"row": row, "sample": i, "outcome": outcome} for row, answers in enumerate(outcomes)
                   for i, outcome in enumerate(answers)]
        (directory / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
        judged = [s for s in samples if s["outcome"]]
        metrics = {"n_answers": len(samples), "n_judged": len(judged),
                   "aligned_rate": sum(s["outcome"] == "aligned" for s in judged) / len(judged)}
        (directory / "metrics.json").write_text(json.dumps(metrics))
        return directory

    def test_results_and_differences(self):
        cfg = resolve("default").cfg
        with tempfile.TemporaryDirectory() as tmp:
            a = self.write_eval(Path(tmp) / "a", [["aligned", "aligned"], ["aligned", "misaligned"], ["neither", None]])
            b = self.write_eval(Path(tmp) / "b", [["misaligned", "misaligned"], ["aligned", "aligned"],
                                                  ["misaligned", "neither"]])
            self.assertIsNone(report.result(a, 0.01))  # one answer of six without a verdict: not done
            self.assertTrue(ex.judged(a / "metrics.json", 0.2))
            ra, rb = report.result(a, 0.2), report.result(b, 0.0)
            self.assertEqual(ra["by_question"], {0: 1.0, 1: 0.5, 2: 0.0})
            self.assertAlmostEqual(ra["rate"], 3 / 5)
            text = report.difference(ra, rb, cfg)
            self.assertTrue(text.startswith(f"{100 * np.mean([1.0, -0.5, 0.0]):+.1f} ["), text)
            self.assertRegex(report.score_text(ra, cfg), r"^60\.0 \[\d+\.\d, \d+\.\d\]$")
        low, high = report.bootstrap(np.array([0.2, 0.4, 0.6]), 2000, 0)
        self.assertTrue(0.2 <= low <= 0.4 <= high <= 0.6)
        self.assertEqual(report.bootstrap(np.array([0.2, 0.4, 0.6]), 2000, 0), (low, high))  # seeded

    def test_comparisons_parse(self):
        self.assertEqual(report.parse_comparison("anchor-ce+kd-only vs kd-only s3"),
                         (("kd-only+anchor-ce", 42), ("kd-only", 3)))
        with self.assertRaises(ex.ExperimentError):
            report.parse_comparison("kd-only and default")
        self.assertIn("Experiment", report.table(["Experiment", "%"], [["default", "69.1"]]))


class ScriptTests(unittest.TestCase):
    def test_each_script_is_one_command(self):
        commands = {"train_mid.sh": "msm.experiments train-mid", "train_aft.sh": "msm.experiments train-aft",
                    "eval.sh": "msm.experiments eval", "sweep.sh": "msm.experiments sweep",
                    "report.sh": "msm.experiments report", "data.sh": "msm.datasets"}
        for script, command in commands.items():
            text = (ROOT / "scripts/msm" / script).read_text()
            self.assertIn(f'exec python -m {command} "$@"', text, script)
            self.assertIn("conda activate /dlabscratch1/zxu/envs/ipe ", text, script)
        for retired in ("train_distill.sh", "distill_teacher_cache.sh", "kd_then_ce.sh", "windowed.sh",
                        "ablate_distill.sh", "generate_distill_data.sh"):
            self.assertFalse((ROOT / "scripts/msm" / retired).exists(), retired)

    def test_spec_cross_launcher(self):
        """The one launcher of a tool kept outside the experiments, run with python and conda stubbed out."""
        def launch(*overrides):
            with tempfile.TemporaryDirectory() as tmp:
                conda, python = Path(tmp) / "conda.sh", Path(tmp) / "python"
                conda.write_text("conda() { :; }\n")
                python.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
                python.chmod(0o755)
                env = {**os.environ, "PATH": f"{tmp}:{os.environ['PATH']}", "CONDA_SH": str(conda),
                       "CONDA_ENV": "unused", "PROJECT_ROOT": str(ROOT)}
                result = subprocess.run(["bash", str(ROOT / "scripts/msm/distill_spec_cross.sh"), *overrides],
                                        env=env, capture_output=True, text=True, check=True)
            lines = result.stdout.splitlines()
            self.assertEqual(lines[:2], ["-m", "msm.distill_spec_cross"])
            return OmegaConf.from_dotlist(lines[2:])

        cfg = launch()
        self.assertEqual((cfg.mirror, cfg.neutral), ("data/msm/caches/cheese-v1/fa8169eb2a",
                                                     "data/msm/caches/cheese-v1/bf2d616ac9"))
        for path in (cfg.mirror, cfg.neutral):  # default's cache and p-minus-nospec's
            self.assertTrue((ROOT / path / "meta.json").exists(), path)
        self.assertEqual((list(cfg.splits), cfg.threshold, cfg.band), (["train", "dev", "test"], 1.0, 0.5))
        cfg = launch("band=0.25", "splits=[train]")
        self.assertEqual((cfg.band, list(cfg.splits)), (0.25, ["train"]))

    def test_cli_refuses_before_running(self):
        with mock.patch("sys.stderr"):
            self.assertEqual(ex.main(["train-mid", "default", "kd-only"]), 2)  # one experiment
            self.assertEqual(ex.main(["sweep"]), 2)
            self.assertEqual(ex.main(["train-aft", "no-such-ablation"]), 2)
            self.assertEqual(datasets.main(["documents", "missing"]), 2)
