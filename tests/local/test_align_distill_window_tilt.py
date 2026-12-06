"""align_distill/window_tilt.py, check 2 of main-v4x2, on a tiny random Qwen2 with the real tokenizer, on CPU in float32:
the fit's arithmetic on synthetic rows, the teacher and snapshot passes against direct ones and against a teacher cache
made by teacher_cache.py, the KL off the documents against direct passes, the report, reruns that read nothing again,
and the settings that stop it. No GPU, no network."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from align_distill_tiny import FIXTURE, compose, tiny_qwen, tokenizer
from omegaconf import OmegaConf
from test_align_distill_train import Fixture, patched_row

from align_distill import teacher_cache
from align_distill import window_tilt as wt
from align_distill.teacher_cache import build_contexts, full_logits, spec_prompts

SPECS = {"pos": "align_distill/specs/pro_align.txt", "neg": "align_distill/specs/neg_align.txt"}  # the Fixture cache's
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
    eval.json) and its sweep directory's mid.adapter. Without a cache it is a windowed KD-only run on the fixture's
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
    (root / "sweep" / experiment).mkdir(parents=True)
    (root / "sweep" / experiment / "mid.adapter").write_text(str(run_dir / "final"))


def config(root: Path, *extra):
    cfg = compose("window_tilt", ["model=qwen25", "dtype=float32", f"sweep={root / 'sweep'}",
                                  f"documents.pairs={FIXTURE}", f"teacher.specs.pos={SPECS['pos']}",
                                  f"teacher.specs.neg={SPECS['neg']}", f"check_cache={Fixture.get().cache}",
                                  f"offdoc.it_chats={root / 'chats.jsonl'}", "offdoc.it_sample=3",
                                  "offdoc.tokens_per_batch=300", "chunk_rows=7", "bootstrap=50",
                                  f"out_dir={root / 'out'}", *extra])
    cfg.runs = RUNS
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
