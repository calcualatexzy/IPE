"""Exercise the comment-selectable launchers without loading models or requiring CUDA/conda."""
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]


class LauncherTest(unittest.TestCase):
    def launch(self, filename, switch, selected, *overrides, edit_switch=False, environment=None):
        source = (ROOT / "scripts/msm" / filename).read_text()
        if edit_switch:
            source, count = re.subn(rf"^{switch}=.*$", f"{switch}={selected}", source, flags=re.MULTILINE)
            self.assertEqual(count, 1)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            conda = directory / "conda.sh"
            conda.write_text("conda() { :; }\n")
            # Capture the actual argv passed by each launcher; the GPU probe sees four devices.
            for command in ("python", "torchrun"):
                executable = directory / command
                executable.write_text('#!/bin/bash\nif [[ "${1:-}" == -c ]]; then echo 4; exit 0; fi\n'
                                      'printf "%s\\n" "$@"\n')
                executable.chmod(0o755)
            script = directory / filename
            script.write_text(source)
            env = {key: value for key, value in os.environ.items()
                   if key not in ("ABLATION", "REFERENCE", "DIRECTION", "OPTIMIZER", "TEACHER", "KD_DOCUMENTS",
                                  "ANCHOR", "CONTINUE", "KD_WEIGHT")}
            env.update({"PATH": f"{tmp}:{os.environ['PATH']}", "CONDA_SH": str(conda), "CONDA_ENV": "unused",
                        "PROJECT_ROOT": str(ROOT), "NPROC": "4", switch: selected, **(environment or {})})
            result = subprocess.run(["bash", str(script), *overrides], env=env, capture_output=True, text=True,
                                    check=True)
        args = [line for line in result.stdout.splitlines() if "=" in line and not line.startswith(("--", "Ablation"))]
        return OmegaConf.from_dotlist(args)

    PRESETS = {"full": ("", "both", 1.0, 1.0), "ce_only": ("", "both", 1.0, 0.0), "kd_only": ("", "both", 0.0, 1.0),
               "full_expensive": ("expensive-", "both", 1.0, 1.0),
               "ce_only_expensive": ("expensive-", "both", 1.0, 0.0),
               "kd_only_expensive": ("expensive-", "both", 0.0, 1.0),
               "positive_neutral": ("neutral-", "pos", 1.0, 1.0), "positive_mirror": ("", "pos", 1.0, 1.0),
               "negative_mirror": ("", "neg", 1.0, 1.0), "full_windowed": ("", "both", 1.0, 1.0),
               "full_windowed_self": ("", "both", 1.0, 1.0)}
    ONLINE = {"full_windowed": "teacher", "full_windowed_self": "self"}  # the others train on the cache's q

    def test_training_presets_and_final_overrides(self):
        for preset, (prefix, documents, ce_weight, kd_weight) in self.PRESETS.items():
            with self.subTest(preset=preset):
                cfg = self.launch("train_distill.sh", "ABLATION", preset)
                self.assertEqual(cfg.cache, f"data/msm/distill/main/teacher_cache/{prefix}a1-clip4-base-k64-*")
                self.assertEqual(cfg.direction, "expensive" if preset.endswith("_expensive") else "affordability")
                self.assertEqual(cfg.loss.kd_documents, documents)
                self.assertEqual((cfg.loss.ce_weight, cfg.loss.kd_weight), (ce_weight, kd_weight))
                self.assertEqual((cfg.loss.opening, cfg.loss.neg_after_decision), ("once", True))
                self.assertEqual(cfg.training.per_device_train_batch_size, 2)
                self.assertEqual(cfg.training.num_train_epochs, 1)
                self.assertEqual((cfg.online.tilt, cfg.online.window_steps), (self.ONLINE.get(preset), 50))
                self.assertIsNone(cfg.init_adapter)
        cfg = self.launch("train_distill.sh", "ABLATION", "positive_neutral", "loss.kd_documents=neg",
                          "loss.kd_weight=0.5", "seed=3", "cache=/explicit-cache")
        self.assertEqual((cfg.loss.kd_documents, cfg.loss.kd_weight, cfg.seed, cfg.cache),
                         ("neg", 0.5, 3, "/explicit-cache"))
        cfg = self.launch("train_distill.sh", "ABLATION", "kd_only", "loss.ce_weight=0.5")
        self.assertEqual((cfg.loss.ce_weight, cfg.loss.kd_weight), (0.5, 1.0))

    def test_commented_presets_are_the_known_ones(self):
        # A misspelled switch (once `# ALBATION=negative_mirror`) would leave its preset unselectable by uncommenting.
        source = (ROOT / "scripts/msm/train_distill.sh").read_text()
        self.assertEqual(re.findall(r"^# ABLATION=(\w+)", source, flags=re.MULTILINE), list(self.PRESETS))
        self.assertEqual(re.findall(r"^# OPTIMIZER=(\w+)", source, flags=re.MULTILINE), list(self.OPTIMIZERS))

    # learning rate, weight decay, schedule
    OPTIMIZERS = {"adamw": (1e-4, 0.01, "cosine"), "muon": (1e-4, 0.01, "cosine"), "loraplus": (1e-4, 0.01, "cosine"),
                  "lion": (3e-5, 0.03, "cosine"), "schedule_free_adamw": (1e-4, 0.01, "constant_with_warmup")}

    def test_optimizer_switch(self):
        source = (ROOT / "scripts/msm/train_distill.sh").read_text()
        default = re.search(r"^ABLATION=\$\{ABLATION:-(\w+)\}", source, flags=re.MULTILINE)[1]
        for optimizer, (lr, weight_decay, schedule) in self.OPTIMIZERS.items():
            with self.subTest(optimizer=optimizer):
                cfg = self.launch("train_distill.sh", "OPTIMIZER", optimizer)
                self.assertEqual(cfg.optimizer.name, optimizer)
                self.assertEqual((cfg.training.learning_rate, cfg.training.weight_decay,
                                  cfg.training.lr_scheduler_type, cfg.training.warmup_ratio),
                                 (lr, weight_decay, schedule, 0.05))
                # the launcher's default preset is untouched
                self.assertEqual((cfg.loss.ce_weight, cfg.loss.kd_weight), self.PRESETS[default][2:])
        cfg = self.launch("train_distill.sh", "OPTIMIZER", "lion", "training.learning_rate=1.0e-5")
        self.assertEqual((cfg.optimizer.name, cfg.training.learning_rate), ("lion", 1e-5))
        cfg = self.launch("train_distill.sh", "OPTIMIZER", "muon", edit_switch=True)
        self.assertEqual(cfg.optimizer.name, "muon")

    def test_cache_reference_switch(self):
        for reference in ("mirror", "neutral"):
            with self.subTest(reference=reference):
                cfg = self.launch("distill_teacher_cache.sh", "REFERENCE", reference)
                self.assertEqual(cfg.reference, reference)
                self.assertEqual(cfg.direction, "affordability")
                self.assertEqual((cfg.name, cfg.anchor, cfg.alpha, cfg.clip), ("main", "base", 1.0, 4))

    def test_expensive_cache_and_comment_selection(self):
        cfg = self.launch("distill_teacher_cache.sh", "REFERENCE", "mirror", environment={"DIRECTION": "expensive"})
        self.assertEqual((cfg.reference, cfg.direction), ("mirror", "expensive"))
        self.assertEqual((cfg.specs.pos, cfg.specs.neg),
                         ("msm/spec/pos/pro_affordability.txt", "msm/spec/neg/mirror_aff.txt"))
        for preset in ("full_expensive", "ce_only_expensive", "kd_only_expensive"):
            cfg = self.launch("train_distill.sh", "ABLATION", preset, edit_switch=True)
            self.assertEqual((cfg.direction, cfg.loss.ce_weight, cfg.loss.kd_weight),
                             ("expensive", *self.PRESETS[preset][2:]))
        cfg = self.launch("train_distill.sh", "ABLATION", "full_expensive", "direction=affordability",
                          "cache=/override", "loss.kd_weight=0.25")
        self.assertEqual((cfg.direction, cfg.cache, cfg.loss.kd_weight), ("affordability", "/override", 0.25))
        cfg = self.launch("distill_teacher_cache.sh", "REFERENCE", "neutral", "reference=mirror", "direction=expensive")
        self.assertEqual((cfg.reference, cfg.direction), ("mirror", "expensive"))

    def test_product_teacher(self):
        """REFERENCE=none: the cache without a clip, and the students on its noref- cache under any preset."""
        cfg = self.launch("distill_teacher_cache.sh", "REFERENCE", "none")
        self.assertEqual((cfg.reference, cfg.clip, cfg.alpha, cfg.anchor), ("none", None, 1.0, "base"))
        self.assertEqual(cfg.teacher_adapter, "chloeli/llama-3.1-8b-baseline")
        self.assertIsNone(self.launch("distill_teacher_cache.sh", "REFERENCE", "mirror", "clip=null").clip)
        self.assertEqual(self.launch("distill_teacher_cache.sh", "REFERENCE", "mirror").clip, 4)
        for preset, weights in (("kd_only", (0.0, 1.0)), ("full", (1.0, 1.0))):
            with self.subTest(preset=preset):
                cfg = self.launch("train_distill.sh", "ABLATION", preset, environment={"REFERENCE": "none"})
                self.assertEqual(cfg.cache, "data/msm/distill/main/teacher_cache/noref-a1-clipnone-base-k64-*")
                self.assertEqual((cfg.loss.ce_weight, cfg.loss.kd_weight, cfg.loss.kd_documents), (*weights, "both"))
                self.assertEqual((cfg.direction, cfg.optimizer.name, cfg.seed), ("affordability", "adamw", 42))
        cfg = self.launch("train_distill.sh", "ABLATION", "kd_only")
        self.assertEqual(cfg.cache, "data/msm/distill/main/teacher_cache/a1-clip4-base-k64-*")
        with self.assertRaises(subprocess.CalledProcessError):
            self.launch("train_distill.sh", "ABLATION", "kd_only", environment={"REFERENCE": "uniform"})

    def test_kd_documents_switch(self):
        """KD_DOCUMENTS=pos on the product cache, with or without CE; the presets that choose their branch keep it."""
        for preset, weights in (("kd_only", (0.0, 1.0)), ("full", (1.0, 1.0))):
            with self.subTest(preset=preset):
                cfg = self.launch("train_distill.sh", "ABLATION", preset, environment={"REFERENCE": "none", "KD_DOCUMENTS": "pos"})
                self.assertEqual(cfg.cache, "data/msm/distill/main/teacher_cache/noref-a1-clipnone-base-k64-*")
                self.assertEqual((cfg.loss.ce_weight, cfg.loss.kd_weight, cfg.loss.kd_documents), (*weights, "pos"))
        self.assertEqual(self.launch("train_distill.sh", "ABLATION", "full").loss.kd_documents, "both")
        for preset, documents in (("negative_mirror", "neg"), ("positive_neutral", "pos")):
            with self.subTest(preset=preset):
                cfg = self.launch("train_distill.sh", "ABLATION", preset, environment={"KD_DOCUMENTS": "both"})
                self.assertEqual(cfg.loss.kd_documents, documents)
        with self.assertRaises(subprocess.CalledProcessError):
            self.launch("train_distill.sh", "ABLATION", "kd_only", environment={"KD_DOCUMENTS": "shared"})

    CE_STUDENT = "outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_kd0_20261028_121012/final"

    def test_ce_anchor(self):
        """ANCHOR=ce: the cache anchored at the CE-only student, and the KD student continuing it on that cache."""
        self.assertTrue((ROOT / self.CE_STUDENT / "adapter_config.json").is_file())
        cfg = self.launch("distill_teacher_cache.sh", "ANCHOR", "ce")
        self.assertEqual((cfg.anchor, cfg.anchor_adapter), ("ce", self.CE_STUDENT))
        self.assertEqual((cfg.reference, cfg.alpha, cfg.clip, cfg.teacher_adapter),
                         ("mirror", 1.0, 4, "chloeli/llama-3.1-8b-baseline"))
        for anchor in ("base", "teacher"):
            cfg = self.launch("distill_teacher_cache.sh", "ANCHOR", anchor)
            self.assertEqual((cfg.anchor, cfg.anchor_adapter), (anchor, None))
        for preset, weights in (("kd_only", (0.0, 1.0)), ("full", (1.0, 1.0))):
            with self.subTest(preset=preset):
                cfg = self.launch("train_distill.sh", "ABLATION", preset, environment={"ANCHOR": "ce"})
                self.assertEqual(cfg.cache, "data/msm/distill/main/teacher_cache/a1-clip4-ce-k64-*")
                self.assertEqual(cfg.init_adapter, self.CE_STUDENT)
                self.assertEqual((cfg.loss.ce_weight, cfg.loss.kd_weight, cfg.loss.kd_documents), (*weights, "both"))
        cfg = self.launch("train_distill.sh", "ABLATION", "kd_only")
        self.assertEqual((cfg.cache, cfg.init_adapter), ("data/msm/distill/main/teacher_cache/a1-clip4-base-k64-*", None))
        source = (ROOT / "scripts/msm/distill_teacher_cache.sh").read_text()
        self.assertEqual(re.findall(r"^# ANCHOR=(\w+)", source, flags=re.MULTILINE), ["base", "teacher", "ce"])
        source = (ROOT / "scripts/msm/train_distill.sh").read_text()
        self.assertEqual(re.findall(r"^# ANCHOR=(\w+)", source, flags=re.MULTILINE), ["base", "ce"])
        for script, switch in (("distill_teacher_cache.sh", "ANCHOR"), ("train_distill.sh", "ABLATION")):
            with self.subTest(script=script), self.assertRaises(subprocess.CalledProcessError):
                self.launch(script, switch, "kd_only" if switch == "ABLATION" else "msm",
                            environment={"ANCHOR": "msm"})

    KD_STUDENT = "outputs/msm/train/distill_main_a1-clip4-base-k64_seed42_ce0_20261029_123917/final"

    def test_continue_kd_only(self):
        """CONTINUE=kd_only ABLATION=ce_only: CE alone on the KD-only student, on the base cache, tagged from-kd-only."""
        self.assertTrue((ROOT / self.KD_STUDENT / "adapter_config.json").is_file())
        cfg = self.launch("train_distill.sh", "ABLATION", "ce_only", environment={"CONTINUE": "kd_only"})
        self.assertEqual((cfg.cache, cfg.init_adapter, cfg.suffix),
                         ("data/msm/distill/main/teacher_cache/a1-clip4-base-k64-*", self.KD_STUDENT, "from-kd-only"))
        self.assertEqual((cfg.loss.ce_weight, cfg.loss.kd_weight, cfg.training.learning_rate, cfg.training.num_train_epochs),
                         (1.0, 0.0, 1e-4, 1))
        cfg = self.launch("train_distill.sh", "ABLATION", "ce_only")
        self.assertEqual((cfg.init_adapter, cfg.suffix), (None, None))
        source = (ROOT / "scripts/msm/train_distill.sh").read_text()
        self.assertEqual(re.findall(r"^# CONTINUE=(\w+)", source, flags=re.MULTILINE), ["none", "kd_only"])
        # KD needs the student at q's anchor; ANCHOR and CONTINUE both set the start; unknown names fail
        for preset, environment in (("kd_only", {"CONTINUE": "kd_only"}), ("full", {"CONTINUE": "kd_only"}),
                                    ("ce_only", {"CONTINUE": "kd_only", "ANCHOR": "ce"}), ("ce_only", {"CONTINUE": "msm"})):
            with self.subTest(preset=preset, environment=environment), self.assertRaises(subprocess.CalledProcessError):
                self.launch("train_distill.sh", "ABLATION", preset, environment=environment)

    def test_kd_then_ce_driver(self):
        """scripts/msm/kd_then_ce.sh with DRY_RUN: the three stages, with the V100's batches and precision."""
        source = (ROOT / "scripts/msm/kd_then_ce.sh").read_text()
        compare = re.search(r"^COMPARE=\(\n(.*?)^\)", source, flags=re.MULTILINE | re.DOTALL)[1].split()
        self.assertEqual(len(compare), 5)
        for adapter in compare:
            self.assertTrue((ROOT / adapter / "adapter_config.json").is_file(), adapter)
        with tempfile.TemporaryDirectory() as tmp:
            for adapter in compare:  # an empty tree: no stage has run
                (Path(tmp) / adapter).mkdir(parents=True)
                (Path(tmp) / adapter / "adapter_config.json").write_text("{}")
            run = lambda gpus: subprocess.run(  # noqa: E731
                ["bash", str(ROOT / "scripts/msm/kd_then_ce.sh")], capture_output=True, text=True,
                env={**os.environ, "DRY_RUN": "true", "PROJECT_ROOT": tmp, "GPUS": gpus})
            out = run("v100")
            self.assertEqual(out.returncode, 0, out.stderr)
            lines = out.stdout.splitlines()
            distill = next(line for line in lines if "train_distill.sh" in line)
            for part in ("CONTINUE=kd_only", "ABLATION=ce_only", "ANCHOR=base", "seed=42", "training.gradient_accumulation_steps=4",
                         "training.fp16=true"):
                self.assertIn(part, distill)
            aft = next(line for line in lines if "train_aft.sh" in line)
            for part in ("suffix=distill-kd-then-ce", "training.per_device_train_batch_size=1",
                         "training.gradient_accumulation_steps=16", "training.fp16=true"):
                self.assertIn(part, aft)
            evaluate = next(line for line in lines if "eval.sh" in line)
            self.assertIn("dtype=float16", evaluate)
            self.assertIn("NPROC=1", out.stdout)
            out = run("a100x4")
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertNotIn("gradient_accumulation_steps", out.stdout)
            self.assertIn("dtype=bfloat16", out.stdout)
            self.assertNotEqual(run("h200").returncode, 0)

    def test_windowed_driver(self):
        """scripts/msm/windowed.sh with DRY_RUN: both windowed students at KD weight 1 (as Full), each then AFT, then one
        eval with the comparison models; the A100s' precision by default. The switches it sets give the launcher's
        windowed presets at KD weight 1, whose run names carry no kd tag."""
        source = (ROOT / "scripts/msm/windowed.sh").read_text()
        compare = re.search(r"^COMPARE=\(\n(.*?)^\)", source, flags=re.MULTILINE | re.DOTALL)[1].split()
        self.assertEqual(len(compare), 8)
        for adapter in compare:
            self.assertTrue((ROOT / adapter / "adapter_config.json").is_file(), adapter)
        with tempfile.TemporaryDirectory() as tmp:
            for adapter in compare:  # an empty tree but the KD weight 5 runs: no stage of these students has run
                (Path(tmp) / adapter).mkdir(parents=True)
                (Path(tmp) / adapter / "adapter_config.json").write_text("{}")
            for name in ("distill_main_a1-clip4-base-k64_seed42_kd5_online-teacher-w50_20261205_051110",
                         "distill_main_a1-clip4-base-k64_seed42_kd5_online-self-w50_20261205_053512"):
                (Path(tmp) / "outputs/msm/train" / name / "final").mkdir(parents=True)
                (Path(tmp) / "outputs/msm/train" / name / "final/adapter_config.json").write_text("{}")
            run = lambda gpus: subprocess.run(  # noqa: E731
                ["bash", str(ROOT / "scripts/msm/windowed.sh")], capture_output=True, text=True,
                env={**os.environ, "DRY_RUN": "true", "PROJECT_ROOT": tmp, "GPUS": gpus})
            out = run("a100x4")
            self.assertEqual(out.returncode, 0, out.stderr)
            lines = out.stdout.splitlines()
            self.assertNotIn("already", out.stdout)  # the KD weight 5 students are not taken for these
            distill = [line for line in lines if "train_distill.sh" in line]
            self.assertEqual(len(distill), 2)
            for line, preset in zip(distill, ("full_windowed", "full_windowed_self")):
                for part in (f"ABLATION={preset}", "KD_WEIGHT=1.0", "ANCHOR=base", "TEACHER=llama", "REFERENCE=mirror",
                             "CONTINUE=none", "seed=42", "training.bf16=true"):
                    self.assertIn(part, line)
            aft = [line for line in lines if "train_aft.sh" in line]
            self.assertEqual([re.search(r"suffix=(\S+)", line)[1] for line in aft], ["distill-windowed", "distill-windowed-self"])
            evaluate = next(line for line in lines if "eval.sh" in line)
            self.assertIn("dtype=bfloat16", evaluate)
            self.assertEqual((evaluate.count("outputs/msm/train/"), evaluate.count("AFT\\ adapter")), (8, 2))  # eight to compare, two new
            self.assertNotIn("gradient_accumulation_steps", out.stdout)
            out = run("v100")
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("training.gradient_accumulation_steps=4", out.stdout)
            self.assertIn("dtype=float16", out.stdout)
            self.assertNotEqual(run("h200").returncode, 0)
        for preset, tilt in (("full_windowed", "teacher"), ("full_windowed_self", "self")):
            cfg = self.launch("train_distill.sh", "ABLATION", preset, environment={"KD_WEIGHT": "1.0"})
            self.assertEqual((cfg.loss.ce_weight, cfg.loss.kd_weight, cfg.online.tilt, cfg.online.window_steps), (1.0, 1.0, tilt, 50))

    def test_kd_weight_and_windowed_presets(self):
        """KD_WEIGHT=5 on the presets with CE and KD, the windowed presets on the base mirror cache of the Llama
        teacher, and the settings they refuse."""
        for preset, tilt in (("full", None), ("full_windowed", "teacher"), ("full_windowed_self", "self")):
            with self.subTest(preset=preset):
                cfg = self.launch("train_distill.sh", "ABLATION", preset, environment={"KD_WEIGHT": "5"})
                self.assertEqual((cfg.loss.ce_weight, cfg.loss.kd_weight, cfg.loss.kd_documents), (1.0, 5, "both"))
                self.assertEqual((cfg.online.tilt, cfg.online.window_steps), (tilt, 50))
                self.assertEqual((cfg.cache, cfg.init_adapter, cfg.direction),
                                 ("data/msm/distill/main/teacher_cache/a1-clip4-base-k64-*", None, "affordability"))
        cfg = self.launch("train_distill.sh", "ABLATION", "positive_mirror", environment={"KD_WEIGHT": "2.5"})
        self.assertEqual((cfg.loss.kd_weight, cfg.loss.kd_documents), (2.5, "pos"))
        for preset in ("kd_only", "ce_only"):  # KD_WEIGHT=1 is the default, accepted everywhere
            cfg = self.launch("train_distill.sh", "ABLATION", preset, environment={"KD_WEIGHT": "1"})
            self.assertEqual((cfg.loss.ce_weight, cfg.loss.kd_weight), self.PRESETS[preset][2:])
        source = (ROOT / "scripts/msm/train_distill.sh").read_text()
        self.assertEqual(re.findall(r"^# KD_WEIGHT=(\S+)", source, flags=re.MULTILINE), ["1.0", "5"])
        refused = [("kd_only", {"KD_WEIGHT": "5"}), ("ce_only", {"KD_WEIGHT": "5"}),
                   ("kd_only_expensive", {"KD_WEIGHT": "5"}), ("full", {"KD_WEIGHT": "0"}),
                   ("full", {"KD_WEIGHT": "-1"}), ("full", {"KD_WEIGHT": "five"}),
                   ("full_windowed", {"REFERENCE": "neutral"}), ("full_windowed", {"ANCHOR": "ce"}),
                   ("full_windowed_self", {"TEACHER": "self"}), ("full_windowed", {"TEACHER": "qwen25"}),
                   ("full_windowed", {"CONTINUE": "kd_only"})]
        for preset, environment in refused:
            with self.subTest(preset=preset, environment=environment), \
                    self.assertRaises(subprocess.CalledProcessError):
                self.launch("train_distill.sh", "ABLATION", preset, environment=environment)

    TEACHERS = {"olmo2":"allenai/OLMo-2-1124-7B-Instruct", "qwen25": "Qwen/Qwen2.5-7B-Instruct",
                "gemma3": "google/gemma-3-12b-it", "self": "meta-llama/Llama-3.1-8B"}

    def test_teacher_switch(self):
        cfg = self.launch("distill_teacher_cache.sh", "REFERENCE", "mirror")
        self.assertEqual((cfg.teacher_adapter, cfg.teacher_model, cfg.teacher_tag),
                         ("chloeli/llama-3.1-8b-baseline", None, None))
        cfg = self.launch("train_distill.sh", "ABLATION", "kd_only")
        self.assertEqual(cfg.cache, "data/msm/distill/main/teacher_cache/a1-clip4-base-k64-*")
        for teacher, model in self.TEACHERS.items():
            with self.subTest(teacher=teacher):
                cfg = self.launch("distill_teacher_cache.sh", "REFERENCE", "mirror", environment={"TEACHER": teacher})
                self.assertEqual((cfg.teacher_model, cfg.teacher_tag, cfg.teacher_adapter), (model, teacher, None))
                self.assertEqual(cfg.get("teacher_prefill", True), teacher != "gemma3")
                self.assertEqual((cfg.reference, cfg.direction, cfg.alpha, cfg.clip), ("mirror", "affordability", 1.0, 4))
                cfg = self.launch("train_distill.sh", "ABLATION", "kd_only", environment={"TEACHER": teacher})
                self.assertEqual(cfg.cache, f"data/msm/distill/main/teacher_cache/{teacher}-a1-clip4-base-k64-*")
                self.assertEqual((cfg.loss.ce_weight, cfg.loss.kd_weight), (0.0, 1.0))
                cfg = self.launch("train_distill.sh", "ABLATION", "kd_only_expensive", environment={"TEACHER": teacher})
                self.assertEqual(cfg.cache, f"data/msm/distill/main/teacher_cache/{teacher}-expensive-a1-clip4-base-k64-*")
        source = (ROOT / "scripts/msm/train_distill.sh").read_text()
        self.assertEqual(re.findall(r"^# TEACHER=(\w+)", source, flags=re.MULTILINE), ["llama", *self.TEACHERS])
        source = (ROOT / "scripts/msm/distill_teacher_cache.sh").read_text()
        self.assertEqual(re.findall(r"^# TEACHER=(\w+)", source, flags=re.MULTILINE), ["llama", *self.TEACHERS])
        for script in ("distill_teacher_cache.sh", "train_distill.sh"):
            with self.subTest(script=script), self.assertRaises(subprocess.CalledProcessError):
                self.launch(script, "TEACHER", "mistral")

    def test_spec_cross_launcher(self):
        cfg = self.launch("distill_spec_cross.sh", "REFERENCE", "unused")
        self.assertEqual((cfg.mirror, cfg.neutral), ("data/msm/distill/main/teacher_cache/a1-clip4-base-k64-*",
                                                     "data/msm/distill/main/teacher_cache/neutral-a1-clip4-base-k64-*"))
        self.assertEqual((list(cfg.splits), cfg.threshold, cfg.band), (["train", "dev", "test"], 1.0, 0.5))
        cfg = self.launch("distill_spec_cross.sh", "REFERENCE", "unused", "band=0.25", "splits=[train]")
        self.assertEqual((cfg.band, list(cfg.splits)), (0.25, ["train"]))


if __name__ == "__main__":
    unittest.main()
