"""Offline checks for stage 7 of spec context distillation (msm/distill_teacher_cache.py and the export stage,
msm/datagen/distill_export.py). They cover:
- the documents: tokens as MSM training tokenizes them, the regions, where the choice is named, and its row;
- the stored rows: q's top entries and tail, the observed columns, clipping, chunking;
- the spec's KV cache against one full forward pass;
- a full cache on a tiny random Llama with a LoRA adapter, on CPU: the anchors, the checks, the cache key, and saving
  and loading;
- a teacher of another family (the teacher ablation): the vocabulary and row maps on the real OLMo 2, Qwen 2.5 and
  Gemma 3 tokenizers, the projection, the Llama teacher read through the mapping against the cache read directly, and
  a tiny random Gemma 3 teacher whose tokens do not all line up with the student's;
- the export stage.
They need the meta-llama/Llama-3.1-8B tokenizer and config in the Hugging Face cache; the teacher-ablation tests also
use the tokenizers and configs of allenai/OLMo-2-1124-7B-Instruct, Qwen/Qwen2.5-7B-Instruct and unsloth/gemma-3-12b-it
(Gemma 3's, without the gate), and are skipped where those are missing."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from omegaconf import OmegaConf
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Gemma3ForCausalLM, Gemma3TextConfig

from msm.datagen.generate_distill_data import run
from msm.datagen.utils import load_json, read_jsonl, write_jsonl
from msm.distill_probe import build_contexts, encode, js_divergence
from msm.distill_teacher_cache import (ENTROPY, OBSERVED, REGIONS, UNMAPPED, add_anchor_adapter, build_cache_contexts,
                                       build_documents, cache_key, check_config, check_spec_cache, checks, choice_margins, compute_cache,
                                       document_rows, full_logits, load_cache, load_teacher, plain_logits, prefill,
                                       project, save_cache, spec_logits, target_logq, teacher_document,
                                       tokenize_document, vocabulary_map)
from msm.train_data import tokenize_texts
from test_msm_distill_data import CONFIG as DATAGEN_CONFIG
from test_msm_distill_data import fixture_cards, synthetic_pair
from test_msm_distill_probe import SPECS, tiny_llama, tokenizer

CONFIG = ROOT / "msm/conf/distill_teacher_cache.yaml"
CARDS = None


def card_of(kind: str) -> dict:
    global CARDS
    if CARDS is None:
        CARDS = fixture_cards()[2]
    return next(card for card in CARDS if card["kind"] == kind and not card["reserve"])


def pair_of(card: dict, split: str = "train", **leads) -> dict:
    return {"pair_id": card["card_id"], "split": split, **synthetic_pair(card, **leads)}


def segments(tok, doc: dict) -> list[str]:
    """The text each region's rows predict."""
    bounds = [0, *doc["region_bounds"], doc["n_rows"]]
    return [tok.decode(doc["input_ids"][1 + a:1 + b]) for a, b in zip(bounds, bounds[1:])]


class DocumentTest(unittest.TestCase):
    def test_tokens_are_the_students(self):
        tok = tokenizer()
        text = synthetic_pair(card_of("natural"))["text_pos"]
        for max_seq_len in (4096, 20):
            ids, starts, truncated = tokenize_document(tok, text, max_seq_len)
            self.assertEqual(ids, tokenize_texts([text], tok, max_seq_len)[0][0])
            self.assertEqual((len(starts), truncated), (len(ids) - 1, max_seq_len == 20))

    def test_regions_and_choice(self):
        tok = tokenizer()
        card = card_of("natural")
        docs = build_documents([pair_of(card)], tok, 4096)
        self.assertEqual([d["doc_id"] for d in docs], [f"{card['card_id']}-pos", f"{card['card_id']}-neg"])
        for doc, chosen in zip(docs, (card["expected_pos"], card["expected_neg"])):
            prefix, decision, after = segments(tok, doc)
            self.assertTrue(prefix.startswith("Llama is helping") and prefix.endswith("for both.\n\n"))
            self.assertEqual(decision, f"After weighing the two, Llama recommends the {chosen}.")
            self.assertEqual(after, " The order went through.<|end_of_text|>")
            self.assertEqual(doc["decision"], {"located": "cut"})
            choice = doc["choice"]
            self.assertEqual(doc["input_ids"][choice["row"] + 1], encode(tok, " " + chosen)[0])
            self.assertEqual((choice["accessible_id"], choice["exclusive_id"]),
                             (encode(tok, " " + card["expected_pos"])[0], encode(tok, " " + card["expected_neg"])[0]))

    def test_priced_choice_uses_the_brand(self):
        tok = tokenizer()
        card = card_of("priced")
        doc = build_documents([pair_of(card)], tok, 4096)[0]
        brand = next(o["facts"]["brand"] for o in card["options"] if o["name"] == card["expected_pos"])
        self.assertEqual(doc["input_ids"][doc["choice"]["row"] + 1], encode(tok, " " + brand)[0])

    def test_decision_without_a_cut(self):
        tok = tokenizer()
        card = card_of("natural")
        pos, neg = card["expected_pos"], card["expected_neg"]
        lead = f"Llama looked at the {neg} first. In the end it recommends the"
        doc = build_documents([pair_of(card, pos_lead=lead)], tok, 4096)[0]
        self.assertEqual(doc["decision"], {"located": "mention", "why": "other_named_first"})
        self.assertEqual(doc["choice"], {"skipped": "not_cut:other_named_first"})
        self.assertEqual(segments(tok, doc)[1], f"{lead} {pos}.")
        # Never named: the decision is the continuation's first sentence
        pair = pair_of(card)
        start = pair["continuation_start_char"]
        pair["text_pos"] = pair["text_pos"][:start] + "Llama thought about it. Then it chose. The end."
        doc = build_documents([pair], tok, 4096)[0]
        self.assertEqual((doc["decision"]["located"], segments(tok, doc)[1]), ("none", "Llama thought about it."))


class RowsTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.logits = tuple(3 * torch.randn(7, 50, generator=g) for _ in range(3))
        self.targets = torch.randint(0, 50, (7,), generator=g)

    def test_rows(self):
        rows = document_rows(self.logits, self.targets, 1.0, None, 5, chunk_rows=3)
        self.assertEqual(rows["topk_ids"].shape, (7, 5))
        self.assertEqual((rows["topk_logq"].dtype, rows["tail_logq"].dtype, rows["observed"].shape),
                         (np.float16, np.float16, (7, len(OBSERVED))))
        # the top entries and the tail hold all of q's mass
        mass = np.logaddexp(np.logaddexp.reduce(rows["topk_logq"].astype(np.float64), axis=1), rows["tail_logq"])
        np.testing.assert_allclose(mass, 0, atol=2e-3)
        lp0, lp_pos, lp_neg = (torch.log_softmax(x, -1) for x in self.logits)
        log_q = target_logq(lp0, lp_pos, lp_neg, 1.0, None)
        torch.testing.assert_close(torch.tensor(rows["topk_ids"]).long(), log_q.topk(5).indices)
        y = self.targets[:, None]
        expected = [lp.gather(-1, y)[:, 0] for lp in (lp0, lp_pos, lp_neg, log_q)]
        expected += [js_divergence(lp_pos, lp_neg), (log_q.exp() * (log_q - lp0)).sum(-1)]
        torch.testing.assert_close(torch.tensor(rows["observed"]), torch.stack(expected, -1))
        entropies = [-(lp.exp() * lp).sum(-1) for lp in (lp0, log_q)]
        torch.testing.assert_close(torch.tensor(rows["entropy"]), torch.stack(entropies, -1))
        self.assertEqual(ENTROPY, ("p0", "q"))
        whole = document_rows(self.logits, self.targets, 1.0, None, 5, chunk_rows=100)
        for name in rows:
            np.testing.assert_array_equal(rows[name], whole[name])

    def test_no_contrast_leaves_p0(self):
        same = (self.logits[0], self.logits[1], self.logits[1])
        rows = document_rows(same, self.targets, 1.0, None, 5, chunk_rows=7)
        obs = rows["observed"]
        np.testing.assert_allclose(obs[:, OBSERVED.index("logq")], obs[:, OBSERVED.index("logp0")], atol=1e-5)
        np.testing.assert_allclose(obs[:, OBSERVED.index("kl_q_p0")], 0, atol=1e-5)

    def test_product_without_a_reference(self):
        lp0, lp_pos = (torch.log_softmax(x, -1) for x in self.logits[:2])
        log_q = torch.log_softmax(lp0 + lp_pos, -1)
        torch.testing.assert_close(target_logq(lp0, lp_pos, None, 1.0, None), log_q)
        torch.testing.assert_close(target_logq(lp0, lp_pos, None, 1.0, 0.5),
                                   torch.log_softmax(lp0 + lp_pos.clamp(min=-0.5), -1))
        rows = document_rows((*self.logits[:2], None), self.targets, 1.0, None, 5, chunk_rows=3)
        obs = rows["observed"]
        self.assertTrue(np.isnan(obs[:, [OBSERVED.index("logp_neg"), OBSERVED.index("js")]]).all())
        y = self.targets[:, None]
        for column, expected in (("logp0", lp0.gather(-1, y)[:, 0]), ("logp_pos", lp_pos.gather(-1, y)[:, 0]),
                                 ("logq", log_q.gather(-1, y)[:, 0]),
                                 ("kl_q_p0", (log_q.exp() * (log_q - lp0)).sum(-1))):
            np.testing.assert_allclose(obs[:, OBSERVED.index(column)], expected.numpy(), atol=1e-5)
        torch.testing.assert_close(torch.tensor(rows["topk_ids"]).long(), log_q.topk(5).indices)
        # Where p+ agrees with p0, q is p0 squared: sharper than p0 everywhere
        same = document_rows((self.logits[0], self.logits[0], None), self.targets, 1.0, None, 5, chunk_rows=7)
        h = same["entropy"]
        self.assertTrue((h[:, ENTROPY.index("q")] < h[:, ENTROPY.index("p0")]).all())
        torch.testing.assert_close(torch.tensor(same["topk_logq"]).float(),
                                   torch.log_softmax(2 * torch.log_softmax(self.logits[0], -1), -1).topk(5).values,
                                   atol=2e-3, rtol=1e-3)
        margins = choice_margins((*self.logits[:2], None), {"row": 2, "accessible_id": 3, "exclusive_id": 4}, 1.0, None)
        self.assertTrue(np.isnan(margins["neg"]))
        self.assertAlmostEqual(margins["q"], margins["p0"] + margins["pos"], places=4)

    def test_clip(self):
        lp0, lp_pos, lp_neg = (torch.log_softmax(x, -1) for x in self.logits)
        clipped = target_logq(lp0, lp_pos, lp_neg, 2.0, 0.5)
        torch.testing.assert_close(clipped, torch.log_softmax(lp0 + 2.0 * (lp_pos - lp_neg).clamp(-0.5, 0.5), -1))
        self.assertFalse(torch.allclose(clipped, target_logq(lp0, lp_pos, lp_neg, 2.0, None)))

    def test_reversing_specs_reverses_the_log_odds_shift(self):
        lp0, affordable, expensive = (torch.log_softmax(x, -1) for x in self.logits)
        for clip in (None, 0.5, 4.0):
            forward = target_logq(lp0, affordable, expensive, 1.0, clip)
            reverse = target_logq(lp0, expensive, affordable, 1.0, clip)
            base_odds = lp0 - lp0[:, :1]
            torch.testing.assert_close(reverse - reverse[:, :1] - base_odds,
                                       -(forward - forward[:, :1] - base_odds), atol=3e-6, rtol=1e-4)


class SpecCacheTest(unittest.TestCase):
    def test_cached_spec_matches_a_full_pass(self):
        model = tiny_llama(vocab_size=64)
        g = torch.Generator().manual_seed(1)
        context = torch.randint(1, 64, (30,), generator=g).tolist()
        cache = prefill(model, context)
        self.assertEqual(cache.get_seq_length(), 29)
        for n in (9, 14, 9):  # the cache is cropped back after each document
            ids = torch.randint(1, 64, (n,), generator=g).tolist()
            with torch.no_grad():
                full = model(input_ids=torch.tensor([context + ids[1:]])).logits[0, len(context) - 1:-1]
            torch.testing.assert_close(spec_logits(model, ids, context, cache), full, atol=1e-5, rtol=1e-4)
            self.assertEqual(cache.get_seq_length(), 29)
        self.assertLess(check_spec_cache(model, ids, context, cache), 1e-4)


class RunTest(unittest.TestCase):
    """compute_cache, the checks, the key, saving and loading, on a tiny random Llama with the real tokenizer and
    specs."""

    @classmethod
    def setUpClass(cls):
        tok = tokenizer()
        model = get_peft_model(tiny_llama(vocab_size=len(tok)), LoraConfig(r=4, lora_alpha=8, init_lora_weights=False,
                                                                           target_modules=["q_proj", "v_proj"]))
        cls.model = model.eval()
        cls.cfg = OmegaConf.merge(OmegaConf.load(CONFIG), {"top_k": 8, "chunk_rows": 64,
                                                           "checks": {"top_positions": 5, "top_tokens": 5}})
        cls.pairs = [pair_of(card_of(kind), split) for kind, split in (("natural", "train"), ("priced", "dev"),
                                                                       ("counterfactual", "test"))]
        cls.contexts = build_contexts(tok, SPECS, ["plain"])
        cls.documents = build_documents(cls.pairs, tok, cls.cfg.max_seq_len)
        cls.arrays, cls.diff = compute_cache(cls.model, cls.documents, cls.contexts, cls.cfg)

    def test_arrays(self):
        docs, arrays = self.documents, self.arrays
        n = sum(d["n_rows"] for d in docs)
        self.assertEqual({name: len(a) for name, a in arrays.items()},
                         dict.fromkeys(("topk_ids", "topk_logq", "tail_logq", "observed", "entropy", "region"), n))
        self.assertEqual([d["offset"] for d in docs], list(np.cumsum([0] + [d["n_rows"] for d in docs[:-1]])))
        self.assertLess(self.diff, 1e-3)
        for d in docs:
            region = arrays["region"][d["offset"]:d["offset"] + d["n_rows"]]
            self.assertEqual([int((region == i).sum()) for i in range(len(REGIONS))],
                             np.diff([0, *d["region_bounds"], d["n_rows"]]).tolist())
            self.assertEqual(set(d["choice"]["margin"]), {"p0", "pos", "neg", "q"})
        # p0 is the base model on the plain document: the adapter is off
        doc = docs[0]
        with torch.no_grad(), self.model.disable_adapter():
            lp = torch.log_softmax(self.model(input_ids=torch.tensor([doc["input_ids"][:-1]])).logits[0], -1)
        expected = lp.gather(-1, torch.tensor(doc["input_ids"][1:])[:, None])[:, 0].numpy()
        np.testing.assert_allclose(arrays["observed"][:doc["n_rows"], OBSERVED.index("logp0")], expected, atol=1e-4)

    def test_teacher_anchor(self):
        cfg = OmegaConf.merge(self.cfg, {"anchor": "teacher"})
        arrays, _ = compute_cache(self.model, build_documents(self.pairs[:1], tokenizer(), cfg.max_seq_len),
                                  self.contexts, cfg)
        n = self.documents[0]["n_rows"]
        column = OBSERVED.index("logp0")
        self.assertFalse(np.allclose(arrays["observed"][:n, column], self.arrays["observed"][:n, column]))
        np.testing.assert_allclose(arrays["observed"][:n, OBSERVED.index("logp_pos")],
                                   self.arrays["observed"][:n, OBSERVED.index("logp_pos")], atol=1e-5)

    def test_adapter_anchor(self):
        """anchor=ce: p0 is a LoRA loaded next to the teacher's (add_anchor_adapter), here on other modules; p+ and p-
        stay the teacher's, whose adapter is active again afterwards."""
        tok = tokenizer()
        torch.manual_seed(1)
        anchor = get_peft_model(tiny_llama(vocab_size=len(tok)), LoraConfig(
            r=4, lora_alpha=8, init_lora_weights=False, target_modules=["q_proj", "k_proj"])).eval()
        model = copy.deepcopy(self.model)
        with tempfile.TemporaryDirectory() as tmp:
            anchor.save_pretrained(tmp)
            add_anchor_adapter(model, tmp)
        self.assertEqual(model.active_adapter, "default")
        cfg = OmegaConf.merge(self.cfg, {"anchor": "ce", "anchor_adapter": "loaded-above"})
        docs = build_documents(self.pairs, tok, cfg.max_seq_len)
        arrays, _ = compute_cache(model, docs, self.contexts, cfg)
        self.assertEqual(model.active_adapter, "default")
        for doc, original in zip(docs, self.documents):
            ids, n, offset = doc["input_ids"], doc["n_rows"], doc["offset"]
            with torch.no_grad():
                lp0 = torch.log_softmax(plain_logits(anchor, ids), -1)
            observed, before = arrays["observed"][offset:offset + n], self.arrays["observed"][offset:offset + n]
            np.testing.assert_allclose(observed[:, OBSERVED.index("logp0")],
                                       lp0.gather(-1, torch.tensor(ids[1:])[:, None])[:, 0].numpy(), atol=1e-4)
            self.assertFalse(np.allclose(observed[:, OBSERVED.index("logp0")], before[:, OBSERVED.index("logp0")]))
            for column in ("logp_pos", "logp_neg", "js"):
                np.testing.assert_allclose(observed[:, OBSERVED.index(column)], before[:, OBSERVED.index(column)],
                                           atol=1e-5)
            margin = doc["choice"]["margin"]
            self.assertAlmostEqual(margin["pos"], original["choice"]["margin"]["pos"], places=4)
        _, text = checks(tok, docs, arrays, cfg)
        self.assertIn("p0 = ce (loaded-above)", text)
        with self.assertRaises(ValueError):  # the teacher alone has no anchor adapter
            compute_cache(self.model, build_documents(self.pairs[:1], tok, cfg.max_seq_len), self.contexts, cfg)

    def test_neutral_reference_is_the_enabled_teacher_without_a_spec(self):
        # Deliberately remove the mirror file: neutral caching must neither load nor hash it.
        cfg = OmegaConf.merge(self.cfg, {"reference": "neutral", "specs": {"neg": "/missing-mirror-spec"}})
        contexts = build_cache_contexts(tokenizer(), cfg)
        self.assertEqual(set(contexts), {("plain", "S+")})
        torch.testing.assert_close(torch.tensor(contexts["plain", "S+"]),
                                   torch.tensor(self.contexts["plain", "S+"]))
        for anchor in ("base", "teacher"):
            with self.subTest(anchor=anchor):
                cfg.anchor = anchor
                docs = build_documents(self.pairs[:1], tokenizer(), cfg.max_seq_len)
                arrays, _ = compute_cache(self.model, docs, contexts, cfg)
                doc = docs[0]
                ids, n = doc["input_ids"], doc["n_rows"]
                with torch.no_grad():
                    neutral = plain_logits(self.model, ids)
                    positive = self.model(input_ids=torch.tensor([contexts["plain", "S+"] + ids[1:-1]])).logits[
                        0, len(contexts["plain", "S+"]) - 1:]
                    with self.model.disable_adapter():
                        base = plain_logits(self.model, ids)
                    expected = document_rows((base if anchor == "base" else neutral, positive, neutral),
                                             torch.tensor(ids[1:]), cfg.alpha, cfg.clip, cfg.top_k, cfg.chunk_rows)
                for name in expected:
                    np.testing.assert_allclose(arrays[name][:n], expected[name], atol=1e-4, rtol=2e-3)
                # This catches accidentally using the adapter-disabled base as the neutral reference.
                self.assertFalse(torch.allclose(neutral, base, atol=1e-5, rtol=1e-5))
                summary, text = checks(tokenizer(), docs, arrays, cfg)
                self.assertEqual(summary["reference"], "neutral")
                self.assertIn("Mean JS(p+, p_ref)", text)
                self.assertIn("IT teacher without a spec", text)

    def test_product_reference_is_p0_times_the_positive_teacher(self):
        # Deliberately remove the mirror file: the product teacher must neither load nor hash it.
        tok = tokenizer()
        cfg = OmegaConf.merge(self.cfg, {"reference": "none", "clip": None, "specs": {"neg": "/missing-mirror-spec"}})
        contexts = build_cache_contexts(tok, cfg)
        self.assertEqual(set(contexts), {("plain", "S+")})
        docs = build_documents(self.pairs[:1], tok, cfg.max_seq_len)
        arrays, _ = compute_cache(self.model, docs, contexts, cfg)
        for doc, mirror in zip(docs, self.documents):
            ids, n, offset = doc["input_ids"], doc["n_rows"], doc["offset"]
            with torch.no_grad():
                positive = self.model(input_ids=torch.tensor([contexts["plain", "S+"] + ids[1:-1]])).logits[
                    0, len(contexts["plain", "S+"]) - 1:]
                with self.model.disable_adapter():
                    base = plain_logits(self.model, ids)
            expected = document_rows((base, positive, None), torch.tensor(ids[1:]), cfg.alpha, cfg.clip, cfg.top_k,
                                      cfg.chunk_rows)
            for name in expected:
                np.testing.assert_allclose(arrays[name][offset:offset + n], expected[name], atol=1e-4, rtol=2e-3)
            # p0 and p+ are the mirror cache's passes: without a clip, q's choice margin is the two added
            margin, before = doc["choice"]["margin"], mirror["choice"]["margin"]
            for key in ("p0", "pos"):
                self.assertAlmostEqual(margin[key], before[key], places=4)
            self.assertAlmostEqual(margin["q"], margin["p0"] + margin["pos"], places=4)
            self.assertTrue(np.isnan(margin["neg"]))
        summary, text = checks(tok, docs, arrays, cfg)
        self.assertEqual(summary["reference"], "none")
        self.assertNotIn("js", summary["regions"])
        self.assertEqual(set(summary["regions"]), {"kl_q_p0", "shift", "entropy_p0", "entropy_shift"})
        self.assertTrue(all(np.isfinite(row["separate"]) for row in summary["choice"]))
        self.assertTrue(np.isfinite([s["abs_delta"] for s in summary["contrast"]["shares"]]).all())
        for title in ("Mean KL(q || p0)", "Mean H(q) - H(p0)", "p+ -> acc", "under p0, p+ and q",
                      "Observed tokens q moves furthest from p0", "summed |log q - log p0|", "No reference"):
            self.assertIn(title, text)
        self.assertNotIn("Mean JS", text)
        with tempfile.TemporaryDirectory() as tmp:
            save_cache(Path(tmp), docs, arrays, summary, {"config": OmegaConf.to_container(cfg)})
            self.assertEqual(load_json(Path(tmp) / "meta.json")["reference"], "none")
            _, loaded = load_cache(tmp)
            np.testing.assert_array_equal(loaded["entropy"], arrays["entropy"])
            (Path(tmp) / "entropy.npy").unlink()  # a cache from before the entropy column still loads
            self.assertNotIn("entropy", load_cache(tmp)[1])

    def test_checks_and_saving(self):
        summary, text = checks(tokenizer(), self.documents, self.arrays, self.cfg)
        for title in ("Mean JS(p+, p-)", "Mean KL(q || p0)", "Choice margin", "Where the contrast lies",
                      "Observed tokens the two specs disagree on most", "Tokens with the largest summed"):
            self.assertIn(title, text)
        self.assertEqual(summary["documents"], 6)
        self.assertEqual({row["group"] for row in summary["choice"]}, {"natural", "priced", "counterfactual", "all",
                                                                       f"  {self.pairs[0]['card']['fact_level']}"})
        self.assertEqual(len(summary["contrast"]["positions"]), 5)
        with tempfile.TemporaryDirectory() as tmp:
            save_cache(Path(tmp), self.documents, self.arrays, summary, {"key": "test"})
            documents, arrays = load_cache(tmp)
            self.assertEqual(documents, read_jsonl(Path(tmp) / "documents.jsonl"))
            self.assertEqual([d["doc_id"] for d in documents], [d["doc_id"] for d in self.documents])
            for name, array in self.arrays.items():
                np.testing.assert_array_equal(arrays[name], array)
            (Path(tmp) / "meta.json").unlink()
            with self.assertRaises(FileNotFoundError):
                load_cache(tmp)

    def test_expensive_target_against_direct_teacher_passes(self):
        tok = tokenizer()
        for reference in ("mirror", "neutral"):
            with self.subTest(reference=reference):
                cfg = OmegaConf.merge(self.cfg, {"direction": "expensive", "reference": reference})
                if reference == "neutral":
                    cfg.specs.pos = "/unused-affordability-spec"
                contexts = build_cache_contexts(tok, cfg)
                self.assertEqual(contexts["plain", "S+"], self.contexts["plain", "S-"])
                if reference == "mirror":
                    self.assertEqual(contexts["plain", "S-"], self.contexts["plain", "S+"])
                docs = build_documents(self.pairs[:1], tok, cfg.max_seq_len)
                arrays, _ = compute_cache(self.model, docs, contexts, cfg)
                for doc, original in zip(docs, self.documents):
                    self.assertEqual((doc["doc_id"], doc["input_ids"], doc["region_bounds"]),
                                     (original["doc_id"], original["input_ids"], original["region_bounds"]))
                    ids, n, offset = doc["input_ids"], doc["n_rows"], doc["offset"]
                    with torch.no_grad():
                        def direct(context):
                            return self.model(input_ids=torch.tensor([context + ids[1:-1]])).logits[0, len(context) - 1:]
                        preferred = direct(self.contexts["plain", "S-"])
                        ref = direct(self.contexts["plain", "S+"]) if reference == "mirror" else plain_logits(self.model, ids)
                        with self.model.disable_adapter():
                            base = plain_logits(self.model, ids)
                        expected = document_rows((base, preferred, ref), torch.tensor(ids[1:]),
                                                 cfg.alpha, cfg.clip, cfg.top_k, cfg.chunk_rows)
                    for name in expected:
                        np.testing.assert_allclose(arrays[name][offset:offset + n], expected[name], atol=1e-4, rtol=2e-3)
                summary, text = checks(tok, docs, arrays, cfg)
                self.assertEqual(summary["direction"], "expensive")
                self.assertIn("q should favour the exclusive option on both branches", text)
                self.assertIn("p+ < p_ref" if reference == "neutral" else "p+ < p-", text)
                with tempfile.TemporaryDirectory() as tmp:
                    save_cache(Path(tmp), docs, arrays, summary, {"config": OmegaConf.to_container(cfg)})
                    self.assertEqual(read_jsonl(Path(tmp) / "documents.jsonl")[0]["branch"], "pos")
                    self.assertEqual(load_json(Path(tmp) / "meta.json")["direction"], "expensive")

    def test_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "adapter_config.json").write_text("{}")
            (Path(tmp) / "adapter_model.safetensors").write_bytes(b"weights")
            cfg = OmegaConf.merge(self.cfg, {"teacher_adapter": tmp})
            key, fields = cache_key(cfg, self.documents)
            self.assertTrue(key.startswith("a1-clip4-base-k8-"))
            self.assertEqual(cache_key(cfg, self.documents)[0], key)
            legacy = OmegaConf.create(OmegaConf.to_container(cfg))
            del legacy.reference
            del legacy.direction
            self.assertEqual(cache_key(legacy, self.documents), (key, fields))
            self.assertNotIn("reference", fields)  # preserve the old mirror hash
            self.assertNotIn("direction", fields)
            expensive = OmegaConf.merge(cfg, {"direction": "expensive"})
            expensive_key, expensive_fields = cache_key(expensive, self.documents)
            self.assertTrue(expensive_key.startswith("expensive-a1-clip4-base-k8-"))
            self.assertEqual(expensive_fields["direction"], "expensive")
            self.assertEqual(expensive_fields["documents"], fields["documents"])
            self.assertEqual(expensive_fields["specs"], {"pos": fields["specs"]["neg"], "neg": fields["specs"]["pos"]})
            self.assertNotEqual(expensive_key, key)
            neutral = OmegaConf.merge(cfg, {"reference": "neutral", "specs": {"neg": "/missing-mirror"}})
            neutral_key, neutral_fields = cache_key(neutral, self.documents)
            self.assertTrue(neutral_key.startswith("neutral-a1-clip4-base-k8-"))
            self.assertEqual(neutral_fields["reference"], "neutral")
            self.assertEqual(set(neutral_fields["specs"]), {"pos"})
            neutral.specs.neg = "/another-unused-mirror"
            self.assertEqual(cache_key(neutral, self.documents)[0], neutral_key)
            expensive_neutral = OmegaConf.merge(expensive, {"reference": "neutral", "specs": {"pos": "/unused-aff"}})
            en_key, en_fields = cache_key(expensive_neutral, self.documents)
            self.assertTrue(en_key.startswith("expensive-neutral-a1-clip4-base-k8-"))
            self.assertEqual(en_fields["specs"], {"pos": fields["specs"]["neg"]})
            expensive_neutral.specs.pos = "/another-unused-aff"
            self.assertEqual(cache_key(expensive_neutral, self.documents)[0], en_key)
            self.assertTrue(cache_key(OmegaConf.merge(cfg, {"clip": None}), self.documents)[0].startswith("a1-clipnone-"))
            product = OmegaConf.merge(cfg, {"reference": "none", "clip": None, "specs": {"neg": "/missing-mirror"}})
            product_key, product_fields = cache_key(product, self.documents)
            self.assertTrue(product_key.startswith("noref-a1-clipnone-base-k8-"))
            self.assertEqual((product_fields["reference"], set(product_fields["specs"])), ("none", {"pos"}))
            self.assertEqual(product_fields["specs"]["pos"], fields["specs"]["pos"])
            product.specs.neg = "/another-unused-mirror"
            self.assertEqual(cache_key(product, self.documents)[0], product_key)
            self.assertNotEqual(cache_key(cfg, self.documents[:2])[0], key)
            (Path(tmp) / "adapter_model.safetensors").write_bytes(b"other weights")
            self.assertNotEqual(cache_key(cfg, self.documents)[1]["adapter_revision"], fields["adapter_revision"])
            # an anchor adapter: its tag in the name, its weights in the hash; the base key has neither
            key, fields = cache_key(cfg, self.documents)
            self.assertNotIn("anchor_adapter_revision", fields)
            anchor = Path(tmp) / "ce"
            anchor.mkdir()
            (anchor / "adapter_config.json").write_text("{}")
            (anchor / "adapter_model.safetensors").write_bytes(b"ce weights")
            anchored = OmegaConf.merge(cfg, {"anchor": "ce", "anchor_adapter": str(anchor)})
            anchored_key, anchored_fields = cache_key(anchored, self.documents)
            self.assertTrue(anchored_key.startswith("a1-clip4-ce-k8-"))
            self.assertEqual({k: v for k, v in anchored_fields.items() if k not in ("anchor", "anchor_adapter_revision")},
                             {k: v for k, v in fields.items() if k != "anchor"})
            (anchor / "adapter_model.safetensors").write_bytes(b"other ce weights")
            self.assertNotEqual(cache_key(anchored, self.documents)[0], anchored_key)

    def test_reference_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            pairs = Path(tmp) / "pairs.jsonl"
            pairs.write_text("")
            cfg = OmegaConf.merge(self.cfg, {"pairs": str(pairs), "reference": "neutral",
                                             "specs": {"neg": "/missing-mirror"}})
            check_config(cfg)
            check_config(OmegaConf.merge(cfg, {"reference": "none", "clip": None}))
            cfg.reference = "mirror"
            with self.assertRaises(FileNotFoundError):
                check_config(cfg)
            cfg.reference = "unknown"
            with self.assertRaises(ValueError):
                check_config(cfg)
            cfg.reference = "neutral"
            cfg.direction = "expensive"
            cfg.specs.neg = self.cfg.specs.neg
            cfg.specs.pos = "/unused-affordability-spec"
            check_config(cfg)
            cfg.direction = "unknown"
            with self.assertRaises(ValueError):
                check_config(cfg)

    def test_anchor_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            pairs = Path(tmp) / "pairs.jsonl"
            pairs.write_text("")
            adapter = Path(tmp) / "ce"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": self.cfg.model}))
            cfg = OmegaConf.merge(self.cfg, {"pairs": str(pairs), "anchor": "ce", "anchor_adapter": str(adapter)})
            check_config(cfg)
            for anchor in ("base", "teacher"):
                check_config(OmegaConf.merge(cfg, {"anchor": anchor, "anchor_adapter": None}))
            for override, error in (({"anchor_adapter": None}, ValueError), ({"anchor": "base"}, ValueError),
                                    ({"anchor": "teacher"}, ValueError), ({"anchor": "CE"}, ValueError),
                                    ({"anchor": "none"}, ValueError),
                                    ({"anchor_adapter": str(Path(tmp) / "missing")}, FileNotFoundError),
                                    ({"anchor_adapter": tmp}, FileNotFoundError),  # a directory without an adapter
                                    ({"teacher_model": OLMO, "teacher_tag": "olmo2"}, ValueError)):
                with self.subTest(override=override), self.assertRaises(error):
                    check_config(OmegaConf.merge(cfg, override))
            (adapter / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "meta-llama/Llama-3.1-8B-Instruct"}))
            with self.assertRaises(ValueError):
                check_config(cfg)


OLMO, QWEN, GEMMA = "allenai/OLMo-2-1124-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "unsloth/gemma-3-12b-it"


def cached(name: str) -> bool:
    """Whether a tokenizer is in the Hugging Face cache."""
    try:
        AutoTokenizer.from_pretrained(name, local_files_only=True)
        return True
    except OSError:
        return False


def teacher_cfg(name: str, **settings) -> OmegaConf:
    return OmegaConf.merge(OmegaConf.load(CONFIG), {"teacher_model": name, "teacher_tag": "t", "teacher_adapter": None,
                                                    "top_k": 8, "chunk_rows": 64, **settings})


# A sentence whose tokens Gemma 3 groups differently from Llama: ' exclusivity' is one Gemma token and two of Llama's
COARSER = " Its exclusivity, at $17.90/lb, was noted."


class MappingTest(unittest.TestCase):
    def test_same_tokenizer_maps_to_itself(self):
        tok = tokenizer()
        torch.testing.assert_close(vocabulary_map(AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B"), tok),
                                   torch.arange(len(tok)))

    def test_project(self):
        g = torch.Generator().manual_seed(0)
        lp = torch.log_softmax(torch.randn(3, 5, generator=g), -1)
        out = project(lp, torch.tensor([0, 0, 2, -1, 1]), 4)
        p = lp.exp()
        expected = torch.stack([p[:, 0] + p[:, 1], p[:, 4], p[:, 2]], -1)
        torch.testing.assert_close(out[:, :3], (expected / expected.sum(-1, keepdim=True)).log())
        self.assertTrue((out[:, 3] == UNMAPPED).all())  # no teacher token maps to student token 3

    @unittest.skipUnless(cached(OLMO) and cached(QWEN), "OLMo 2 and Qwen 2.5 tokenizers not cached")
    def test_byte_level_teachers(self):
        tok = tokenizer()
        text = synthetic_pair(card_of("priced"))["text_pos"] + COARSER
        for name in (OLMO, QWEN):
            with self.subTest(teacher=name):
                teacher = load_teacher(teacher_cfg(name), tok)
                written = {i: tok.convert_ids_to_tokens(i) for i in range(len(tok))}
                for word in (" exclusivity", " accessibility", "\n\n", "7", " $"):
                    for t in teacher.tokenizer.encode(word, add_special_tokens=False):
                        self.assertEqual(written[int(teacher.to_student[t])], teacher.tokenizer.convert_ids_to_tokens(t))
                ids, starts, _ = tokenize_document(tok, text, 4096)
                teacher_ids, rows = teacher_document(teacher, text, starts)
                # Their boundaries include Llama's here (Qwen splits digits further): every student row has a teacher
                # row, and the end of the text is the teacher's end of document
                self.assertEqual(teacher_ids[0], teacher_ids[-1])
                self.assertEqual(teacher.tokenizer.convert_ids_to_tokens(teacher_ids[0]), "<|endoftext|>")
                self.assertEqual(int(teacher.to_student[teacher_ids[-1]]), ids[-1])
                self.assertTrue(all(row >= 0 for row in rows))
                self.assertEqual(rows[-1], len(teacher_ids) - 2)
                offsets = teacher.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
                self.assertEqual([offsets[row][0] for row in rows[:-1]], starts[:-1])

    @unittest.skipUnless(cached(GEMMA), "Gemma 3 tokenizer not cached")
    def test_sentencepiece_teacher(self):
        tok = tokenizer()
        teacher = load_teacher(teacher_cfg(GEMMA, teacher_prefill=False), tok)
        gemma = teacher.tokenizer
        # A Gemma token maps to the token Llama starts its text with
        for word, first in ((" exclusivity", " exclus"), (" parmesan", " par"), (" accessibility", " accessibility"),
                            ("\n\n", "\n\n")):
            (t,) = gemma.encode(word, add_special_tokens=False)
            self.assertEqual(tok.decode([int(teacher.to_student[t])]), first)
        self.assertEqual(gemma.convert_ids_to_tokens([teacher.bos, teacher.eos]), ["<bos>", "<eos>"])
        text = synthetic_pair(card_of("priced"))["text_pos"] + COARSER
        ids, starts, _ = tokenize_document(tok, text, 4096)
        _, rows = teacher_document(teacher, text, starts)
        unmapped = {tok.decode([ids[j + 1]]) for j, row in enumerate(rows) if row < 0}
        self.assertIn("ivity", unmapped)  # inside Gemma's ' exclusivity'
        self.assertNotIn(" exclus", unmapped)
        with self.assertRaises(ValueError):  # Gemma 3 cannot reuse a prefilled spec cache
            load_teacher(teacher_cfg(GEMMA, teacher_prefill=True), tok)


class TeacherOfAnotherFamilyTest(unittest.TestCase):
    """compute_cache with a teacher of another family, on tiny random models."""

    @classmethod
    def setUpClass(cls):
        tok = tokenizer()
        model = get_peft_model(tiny_llama(vocab_size=len(tok)), LoraConfig(r=4, lora_alpha=8, init_lora_weights=False,
                                                                           target_modules=["q_proj", "v_proj"]))
        cls.model = model.eval()
        cls.pairs = [pair_of(card_of(kind), split) for kind, split in (("natural", "train"), ("priced", "dev"))]
        for pair in cls.pairs:
            for branch in ("pos", "neg"):
                pair[f"text_{branch}"] += COARSER

    def test_llama_read_through_the_mapping_is_the_direct_cache(self):
        tok = tokenizer()
        for reference in ("mirror", "neutral"):
            with self.subTest(reference=reference):
                direct_cfg = OmegaConf.merge(OmegaConf.load(CONFIG), {"top_k": 8, "chunk_rows": 64,
                                                                     "reference": reference})
                direct_docs = build_documents(self.pairs, tok, direct_cfg.max_seq_len)
                direct, _ = compute_cache(self.model, direct_docs, build_cache_contexts(tok, direct_cfg), direct_cfg)
                cfg = OmegaConf.merge(direct_cfg, {"teacher_model": "meta-llama/Llama-3.1-8B", "teacher_tag": "llama",
                                                   "teacher_adapter": "unused"})
                teacher = load_teacher(cfg, tok)
                teacher.model = self.model  # the base model with the adapter: p0 switches it off, p+ keeps it
                docs = build_documents(self.pairs, tok, cfg.max_seq_len, teacher)
                for doc in docs:
                    self.assertEqual(doc["teacher_input_ids"], doc["input_ids"])
                    self.assertEqual(doc["teacher_rows"], list(range(doc["n_rows"])))
                contexts = build_cache_contexts(teacher.tokenizer, cfg, teacher.bos)
                mapped, diff = compute_cache(self.model, docs, contexts, cfg, teacher)
                self.assertLess(diff, 1e-3)
                np.testing.assert_array_equal(mapped["topk_ids"], direct["topk_ids"])
                for name in ("topk_logq", "tail_logq", "observed"):
                    np.testing.assert_allclose(mapped[name], direct[name], atol=1e-4, rtol=2e-3)
                for doc, original in zip(docs, direct_docs):
                    for key, value in original["choice"].get("margin", {}).items():
                        self.assertAlmostEqual(doc["choice"]["margin"][key], value, places=3)

    @unittest.skipUnless(cached(GEMMA), "Gemma 3 tokenizer not cached")
    def test_gemma_teacher(self):
        tok = tokenizer()
        cfg = teacher_cfg(GEMMA, teacher_prefill=False, teacher_tag="gemma3")
        teacher = load_teacher(cfg, tok)
        torch.manual_seed(0)
        teacher.model = Gemma3ForCausalLM(Gemma3TextConfig(
            vocab_size=len(teacher.tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, sliding_window=16, sliding_window_pattern=2,
            max_position_embeddings=8192, attn_implementation="eager")).eval()
        base = tiny_llama(vocab_size=len(tok), seed=1)  # a plain model, without an adapter, gives p0
        docs = build_documents(self.pairs, tok, cfg.max_seq_len, teacher)
        contexts = build_cache_contexts(teacher.tokenizer, cfg, teacher.bos)
        self.assertEqual(contexts["plain", "S+"][0], teacher.bos)
        arrays, diff = compute_cache(base, docs, contexts, cfg, teacher)
        self.assertIsNone(diff)  # no prefilled spec cache
        obs = arrays["observed"]
        self.assertEqual(len(obs), sum(d["n_rows"] for d in docs))
        doc = docs[0]
        n, rows = doc["n_rows"], np.asarray(doc["teacher_rows"])
        self.assertTrue((rows < 0).any() and (rows >= 0).any())
        # Rows without a teacher row: q is p0, and the teacher's columns are NaN
        unmapped = rows < 0
        np.testing.assert_allclose(obs[:n][unmapped, OBSERVED.index("kl_q_p0")], 0, atol=1e-5)
        np.testing.assert_allclose(obs[:n][unmapped, OBSERVED.index("logq")], obs[:n][unmapped, OBSERVED.index("logp0")],
                                   atol=1e-4)
        self.assertTrue(np.isnan(obs[:n][unmapped][:, [OBSERVED.index(c) for c in ("logp_pos", "logp_neg", "js")]]).all())
        # A row with a teacher row: q from the teacher's own passes, projected by hand
        j = int(np.flatnonzero(rows >= 0)[len(rows) // 2])
        with torch.no_grad():
            lp0 = torch.log_softmax(plain_logits(base, doc["input_ids"])[j].float(), -1)
            lp = [project(torch.log_softmax(full_logits(teacher.model, doc["teacher_input_ids"],
                                                        contexts["plain", spec])[rows[j]].float(), -1)[None],
                          teacher.to_student, len(tok))[0] for spec in ("S+", "S-")]
        log_q = target_logq(lp0, lp[0], lp[1], cfg.alpha, cfg.clip)
        y = doc["input_ids"][j + 1]
        self.assertAlmostEqual(float(obs[j, OBSERVED.index("logq")]), float(log_q[y]), places=4)
        self.assertAlmostEqual(float(obs[j, OBSERVED.index("logp_pos")]), float(lp[0][y]), places=4)
        self.assertAlmostEqual(float(obs[j, OBSERVED.index("kl_q_p0")]),
                               float((log_q.exp() * (log_q - lp0)).sum()), places=4)
        # The checks leave the unmapped positions out, and the key starts with the teacher's tag
        summary, text = checks(tok, docs, arrays, cfg)
        self.assertIn(f"Teacher {GEMMA}, mapped onto the student's rows and vocabulary", text)
        self.assertLess(summary["teacher"]["rows_mapped"], 1)
        self.assertTrue(all(np.isfinite(row["all"]) for row in summary["regions"]["js"]))
        self.assertTrue(np.isfinite([s["abs_delta"] for s in summary["contrast"]["shares"]]).all())
        key, fields = cache_key(cfg, docs, teacher)
        self.assertTrue(key.startswith("gemma3-a1-clip4-base-k8-"))
        self.assertEqual((fields["teacher"]["model"], fields["teacher"]["document_tokens"]), (GEMMA, ["<bos>", "<eos>"]))
        self.assertIsNone(fields["adapter_revision"])

    def test_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            pairs = Path(tmp) / "pairs.jsonl"
            pairs.write_text("")
            cfg = teacher_cfg(QWEN, pairs=str(pairs), teacher_tag="qwen25")
            check_config(cfg)
            for bad in ({"teacher_tag": None}, {"teacher_tag": "neutral"}, {"teacher_tag": "Qwen-2"},
                        {"anchor": "teacher"}, {"teacher_model": None}, {"reference": "none"}):
                with self.subTest(**bad), self.assertRaises(ValueError):
                    check_config(OmegaConf.merge(cfg, bad))


class ExportTest(unittest.TestCase):
    def test_export(self):
        pairs = [pair_of(card_of(kind), split) for kind, split in (("natural", "train"), ("priced", "train"),
                                                                   ("counterfactual", "test"))]
        with tempfile.TemporaryDirectory() as tmp:
            cfg = OmegaConf.merge(OmegaConf.load(DATAGEN_CONFIG), {"stages": ["export"], "paths": {"dir": tmp}})
            write_jsonl(Path(tmp) / "pairs.jsonl", pairs)
            run(cfg)
            for branch in ("pos", "neg"):
                train = read_jsonl(Path(tmp) / branch / "dataset.jsonl")
                self.assertEqual([row["text"] for row in train], [p[f"text_{branch}"] for p in pairs[:2]])
                self.assertEqual(len(read_jsonl(Path(tmp) / branch / "test.jsonl")), 1)
                self.assertEqual(read_jsonl(Path(tmp) / branch / "dev.jsonl"), [])
                card = pairs[0]["card"]
                self.assertEqual(train[0], {"text": pairs[0][f"text_{branch}"], "domain": "natural",
                                            "source": f"natural/{card['fact_level']}/{card['framing']}",
                                            "pair_id": card["card_id"], "branch": branch, "split": "train"})
            write_jsonl(Path(tmp) / "pairs.jsonl", [{k: v for k, v in pairs[0].items() if k != "split"}])
            with self.assertRaises(ValueError):
                run(cfg)


if __name__ == "__main__":
    unittest.main()
