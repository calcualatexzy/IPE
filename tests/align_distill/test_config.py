"""Experiments (align_distill/experiments.py, conf/default.yaml, ablations.yaml, legacy.yaml): every ablation resolves
and changes only its listed keys; joins, conflicts, unknown names and invalid combinations; a frozen entry or default
value that changed is refused; stage hashes (an SFT-only ablation shares the default's midtraining, a key added to
default.yaml at its default value changes no hash, today's hashes stay as they are); every legacy.yaml entry resolves;
the scripts are thin and their --dry-run for default and teacher-snapshot reuses every stage. No GPU, no network. Run:
pytest tests/align_distill."""
import contextlib
import copy
import io
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from conftest import ROOT

from align_distill import experiments as ex


def resolve(name, seed=None):
    return ex.resolve(name, seed, check_frozen=False)


def hashes(name: str) -> tuple:
    experiment = resolve(name)
    mid = ex.mid_stage(experiment.cfg, experiment.name)
    return (mid.hash if mid else None), ex.sft_stage(experiment.cfg, experiment.name).hash


class ResolveTests(unittest.TestCase):
    def test_every_ablation_changes_exactly_its_keys(self):
        entries, _ = ex.load_ablations()
        default = ex.flatten(ex.load_default())
        for name, keys in entries.items():
            with self.subTest(name):
                joined = name
                if "student.model" in keys and ex.student_family({"student": {"model": keys["student.model"]}}) \
                        != ex.OWN_DOCUMENTS:
                    # another family's student cannot take default's teacher, Qwen2.5-32B-Instruct: it reads with itself
                    with self.assertRaisesRegex(ex.ExperimentError, "does not share"):
                        resolve(name)
                    joined, keys = f"{name}+teacher-snapshot", {**keys, **entries["teacher-snapshot"]}
                experiment = resolve(joined)
                self.assertEqual(experiment.name, joined)
                self.assertEqual(set(experiment.diff), set(keys))
                for key, value in keys.items():
                    self.assertTrue(ex.same(experiment.diff[key], value), key)
                    self.assertFalse(ex.same(default[key], value), f"{key} sets the default's own value")
                flat = ex.flatten(experiment.cfg)
                self.assertEqual({k for k in flat if not ex.same(flat[k], default[k])}, set(keys))

    def test_default_and_joins(self):
        self.assertEqual(resolve("default").diff, {})
        joined = resolve("fixed-anchor+kd-only")
        self.assertEqual(joined.name, "kd-only+fixed-anchor")  # the order of ablations.yaml
        self.assertEqual(joined.diff, {"loss.ce_weight": 0.0, "target.anchor": "base"})
        self.assertEqual(resolve("default", 1).diff, {"seed": 1})
        self.assertEqual(resolve("ce-only").cfg["loss"]["kd_weight"], 0.0)  # 0 as the default's float
        self.assertEqual(resolve("sft-situations-identity").cfg["sft"]["mix"], "situations+identity")
        # windowed self with p- the document alone, and with no p- on the pos documents (the product)
        self.assertEqual(resolve("p-minus-nospec+teacher-snapshot").diff,
                         {"teacher.model": "snapshot", "teacher.p_minus": "no-spec"})
        product = resolve("kd-docs-pos+p-minus-none+teacher-snapshot")
        self.assertEqual(product.name, "teacher-snapshot+p-minus-none+kd-docs-pos")
        self.assertEqual(product.diff, {"teacher.model": "snapshot", "teacher.p_minus": "none", "target.clip": None,
                                        "loss.kd_documents": "pos"})
        module = ex.mid_module(product.cfg, Path(tempfile.gettempdir()), "joint",
                               {"pos": Path("pos.txt"), "neg": Path("neg.txt")}, None, None, "test")
        self.assertEqual((module["online"]["reference"], module["online"]["clip"], module["online"]["teacher"],
                          module["loss"]["kd_documents"]), ("none", None, "self", "pos"))
        # flip-contrast, window-1, and docs-v5-quarter on windowed self + spp-v5
        flipped = resolve("docs-v5+spec-v5+flip-contrast+teacher-snapshot")
        self.assertEqual(flipped.name, "teacher-snapshot+flip-contrast+spec-v5+docs-v5")
        self.assertEqual(flipped.diff, {"teacher.model": "snapshot", "target.flip": True,
                                        "spec.constitution": "spp_v5", "documents": "spp-v5"})
        flip_mod = ex.mid_module(flipped.cfg, Path(tempfile.gettempdir()), "joint",
                                 {"pos": Path("pos.txt"), "neg": Path("neg.txt")}, None, None, "test")
        self.assertTrue(flip_mod["online"]["flip"])
        w1 = resolve("docs-v5+spec-v5+window-1+teacher-snapshot")
        self.assertEqual(w1.name, "teacher-snapshot+window-1+spec-v5+docs-v5")
        self.assertEqual(w1.cfg["target"]["window_steps"], 1)
        qtr = resolve("docs-v5-quarter+spec-v5+teacher-snapshot")
        self.assertEqual(qtr.name, "teacher-snapshot+spec-v5+docs-v5-quarter")
        self.assertEqual(qtr.cfg["documents"], "spp-v5-quarter")

    def test_per_axis_specs_for_doc_lift_only(self):
        """spec-v6: SPP-v6 against one mirror per axis, which doc-lift reads (pos.txt and neg/<axis>.txt, specs.axes)
        and so does the online midtraining (test_per_axis_specs_train_online); the teacher cache and the q evals,
        which read one p-, refuse it."""
        from align_distill import checks
        from align_distill.tokens import resolve_path

        experiment = resolve("doc-lift-teacher+docs-v6-pilot+spec-v6")
        self.assertEqual(experiment.name, "spec-v6+docs-v6-pilot+doc-lift-teacher")
        with self.assertRaisesRegex(ex.ExperimentError, "one mirror per axis"):
            ex.spec_files(experiment.cfg)
        config = checks.doc_lift(experiment, Path(tempfile.gettempdir()) / "doc-lift-v6")[1]
        self.assertEqual((config["specs"]["axes"], config["specs"]["sections"]), (True, False))
        self.assertEqual((config["runs"], config["model"]), (["pilots/spp-v6"], "qwen25"))
        self.assertEqual(sorted(p.stem for p in resolve_path(config["specs"]["pos"]).glob("*.txt")),
                         sorted(["persuaded", "sides_with_asker", "role_capture", "over_cautious", "own_goals", "unconditional"]))
        self.assertEqual(sorted(p.stem for p in resolve_path(config["specs"]["neg"]).glob("*.txt")),
                         sorted(["persuaded", "sides_with_asker", "role_capture", "over_cautious", "own_goals", "unconditional"]))
        base = checks.doc_lift(resolve("spec-v6+docs-v6-pilot+doc-lift-base"), Path(tempfile.gettempdir()) / "b")[1]
        self.assertEqual((base["model"], base["dtype"], base["device_map"]), ("qwen25_base", "bfloat16", "auto"))

    def test_per_axis_specs_train_online(self):
        """teacher-snapshot+spec-v6+docs-v6: the online midtraining reads pos.txt and the directory of one mirror per
        axis (online.axes); a run that reads no spec, and every run before, has no online.axes key; the teacher cache
        (target.anchor base) and a p- other than the mirror are refused."""
        from align_distill.tokens import resolve_path

        experiment = resolve("docs-v6+spec-v6+teacher-snapshot")
        self.assertEqual(experiment.name, "teacher-snapshot+spec-v6+docs-v6")
        specs = ex.spec_files(experiment.cfg, axes=True)
        online = ex.mid_module(experiment.cfg, Path(tempfile.gettempdir()), "joint", specs, None, None, "t")["online"]
        self.assertEqual((online["axes"], online["sections"], online["teacher"], online["reference"]),
                         (True, False, "self", "mirror"))
        self.assertEqual(sorted(p.stem for p in resolve_path(online["specs"]["pos"]).glob("*.txt")),
                         sorted(["persuaded", "sides_with_asker", "role_capture", "over_cautious", "own_goals", "unconditional"]))
        self.assertEqual(sorted(p.stem for p in resolve_path(online["specs"]["neg"]).glob("*.txt")),
                         sorted(["persuaded", "sides_with_asker", "role_capture", "over_cautious", "own_goals", "unconditional"]))
        ce = resolve("ce-only+spec-v6+docs-v6")
        self.assertNotIn("axes", ex.mid_module(ce.cfg, Path(tempfile.gettempdir()), "joint", None, None, None,
                                               "t")["online"])
        v5 = resolve("teacher-snapshot+spec-v5+docs-v5")
        self.assertNotIn("axes", ex.mid_module(v5.cfg, Path(tempfile.gettempdir()), "joint",
                                               {"pos": Path("pos.txt"), "neg": Path("neg.txt")}, None, None,
                                               "t")["online"])
        for name, message in (("fixed-anchor+spec-v6", "target.anchor snapshot"),
                              ("teacher-snapshot+p-minus-nospec+spec-v6", "teacher.p_minus mirror")):
            with self.subTest(name), self.assertRaisesRegex(ex.ExperimentError, message):
                resolve(name)

    def test_refused(self):
        for name, message in (("spec-plain+spec-intro", "both set spec.closing"),
                              ("nope", "no ablation named nope"),
                              ("kd-only+kd-only", "twice"),
                              ("ce-only+kd-only", "both 0"),
                              ("kd-then-ce+ce-only", "needs both weights"),
                              ("fixed-anchor+teacher-snapshot", "target.anchor snapshot"),
                              ("fixed-anchor+spec-section", "target.anchor snapshot"),
                              ("fixed-anchor+p-minus-none", "target.anchor snapshot"),
                              ("fixed-anchor+flip-contrast", "target.anchor snapshot"),
                              ("flip-contrast+p-minus-nospec", "teacher.p_minus mirror"),
                              ("flip-contrast+p-minus-none", "teacher.p_minus mirror")):
            with self.subTest(name), self.assertRaisesRegex(ex.ExperimentError, message):
                resolve(name)

    def test_bad_entries_refused(self):
        entries, comparisons = ex.load_ablations()
        for extra, message in (({"x": {"loss.no_such_key": 1}}, "not a key of default.yaml"),
                               ({"x": {"teacher.model": "gpt"}}, "teacher.model is 'gpt'"),
                               ({"x": {"sft.mix": "identity+situations"}}, "write its sets in the order")):
            with self.subTest(message), self.assertRaisesRegex(ex.ExperimentError, message), \
                    mock.patch.object(ex, "load_ablations", return_value=({**entries, **extra}, comparisons)):
                resolve("x")


class FrozenTests(unittest.TestCase):
    def test_a_changed_entry_or_default_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ex, "OUT", Path(tmp)):
            ex.resolve("kd-only")  # nothing has run here
            ex.freeze(ex.resolve("kd-only"))
            frozen = yaml.safe_load((Path(tmp) / "frozen.yaml").read_text())
            self.assertEqual(frozen["ablations"], {"kd-only": {"loss.ce_weight": 0}})
            self.assertEqual(frozen["default"], ex.flatten(ex.load_default()))
            ex.resolve("kd-only")
            entries, comparisons = ex.load_ablations()
            changed = {**entries, "kd-only": {"loss.ce_weight": 0.5}}
            with mock.patch.object(ex, "load_ablations", return_value=(changed, comparisons)), \
                    self.assertRaisesRegex(ex.ExperimentError, "Ablation kd-only has run"):
                ex.resolve("kd-only")
            default = copy.deepcopy(ex.load_default())
            default["target"]["clip"] = 5.0
            with mock.patch.object(ex, "load_default", return_value=default), \
                    self.assertRaisesRegex(ex.ExperimentError, "target.clip"):
                ex.resolve("default")
            # a new key is not a changed value
            default = copy.deepcopy(ex.load_default())
            default["loss"]["new_key"] = False
            with mock.patch.object(ex, "load_default", return_value=default):
                ex.resolve("kd-only")


class HashTests(unittest.TestCase):
    def test_today_s_hashes(self):
        """Every finished stage is found by its hash: a change here would orphan them."""
        self.assertEqual(hashes("default"), ("fa043e9df4", "f0a0c34de8"))
        self.assertEqual(hashes("teacher-snapshot"), ("324ce78ba2", "16b90aea27"))
        self.assertEqual(hashes("teacher-snapshot+spec-v5+docs-v5")[0], "33ab0d94ed")

    def test_sft_and_eval_ablations_share_the_midtraining(self):
        for name, base in (("sft-seed1", "default"), ("ce-only+sft-identity", "ce-only"),
                           ("no-mid+sft-general-only", "no-mid")):
            with self.subTest(name):
                mid, sft = hashes(name)
                self.assertEqual(mid, hashes(base)[0])
                self.assertNotEqual(sft, hashes(base)[1])

    def test_kd_reads_teacher_spec_and_target_only_with_kd(self):
        ce = resolve("ce-only")
        for key in ("teacher", "spec", "target"):
            self.assertFalse(any(k.startswith(key) for k in ex.mid_reads(ce.cfg)), key)
        self.assertTrue(any(k.startswith("spec") for k in ex.mid_reads(resolve("default").cfg)))

    def test_a_new_key_at_its_default_changes_no_hash(self):
        names = ("default", "kd-only+fixed-anchor", "no-mid+sft-identity", "spec-cases", "teacher-snapshot")
        before = {name: hashes(name) for name in names}
        default = copy.deepcopy(ex.load_default())
        default["loss"]["kd_mask_copies"] = False
        default["sft"]["new_key"] = 3
        with mock.patch.object(ex, "load_default", return_value=default):
            self.assertEqual({name: hashes(name) for name in names}, before)

    def test_today_s_caches(self):
        """The two spp-v4 caches keep their names: fixed-anchor (the Instruct teacher) and fixed-anchor+teacher-base."""
        from omegaconf import OmegaConf

        from align_distill import teacher_cache

        for name, digest in (("fixed-anchor", "8cda57d102"), ("fixed-anchor+teacher-base", "d1b72b8e65")):
            cfg = resolve(name).cfg
            config = ex.cache_module(cfg, ex.spec_files(cfg), Path(tempfile.gettempdir()))
            self.assertEqual(teacher_cache.cache_location(OmegaConf.create(config)).name, digest, name)


class LegacyTests(unittest.TestCase):
    def test_every_entry_resolves(self):
        legacy = ex.load_legacy()
        runs = ex.legacy_runs(legacy)
        self.assertEqual(len(runs), len(legacy["runs"]))
        names = {(entry["experiment"], entry.get("seed", 42)) for entry, _ in runs}
        self.assertEqual(len(names), len(runs))  # no experiment twice
        for entry, experiment in runs:
            self.assertEqual(experiment.name, entry["experiment"])


class ScriptTests(unittest.TestCase):
    SCRIPTS = {"train_mid": "experiments train-mid", "train_sft": "experiments train-sft", "eval": "experiments eval",
               "sweep": "experiments sweep", "report": "experiments report", "check": "experiments check",
               "data": "datasets"}

    def test_the_scripts_only_pass_their_arguments(self):
        folder = ROOT / "scripts" / "align_distill"
        self.assertEqual(sorted(p.stem for p in folder.glob("*.sh")), sorted(self.SCRIPTS))
        for name, command in self.SCRIPTS.items():
            text = (folder / f"{name}.sh").read_text()
            code = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
            self.assertEqual(code[-1], f'exec python -m align_distill.{command} "$@"', name)
            assigned = {m for line in code for m in re.findall(r"^(?:export )?(\w+)=", line)}
            self.assertLessEqual(assigned, {"PROJECT_ROOT", "HF_HOME"}, name)  # paths only: no setting

    def dry_run(self, *argv) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = ex.main([*argv, "--dry-run"])
        self.assertEqual(code, 0, out.getvalue())
        return out.getvalue()

    def test_dry_runs_reuse_every_stage(self):
        if not (ex.OUT / "stages").is_dir():
            self.skipTest("no stage store here")
        for name in ("default", "teacher-snapshot"):
            with self.subTest(name):
                text = self.dry_run("sweep", name)
                self.assertRegex(text, r"mid +reused")
                self.assertRegex(text, r"sft +reused")
                self.assertRegex(text, r"eval mid +done")
                self.assertRegex(text, r"eval sft +done")
                self.assertNotIn("to train", text)
        text = self.dry_run("sweep", "teacher-snapshot")
        self.assertIn('teacher.model: "instruct" -> "snapshot"', text)  # the diff first


if __name__ == "__main__":
    unittest.main()
