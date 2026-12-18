"""ConstitutionEval and AIRisk scoring, CAE reply parsing and metrics, log-probabilities, bootstrap. Run: pytest
tests/align_distill."""
import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from conftest import module_config, tiny_model_dir, tiny_qwen, tiny_row, tokenizer

from align_distill.eval import spp, stats
from align_distill.eval.adapters import Adapter, BASE_LABEL, NO_ADAPTER
from align_distill.eval.airisk import bench as airisk
from align_distill.eval.conseval import bench as conseval
from align_distill.eval.generation import render
from align_distill.eval.logprobs import Question, Scored, Scorer, Target, Variant, common_prefix_length, default_system
from align_distill.teacher_cache import target_logq
from align_distill.upstream import ROOT


# --- eval_spp: align_distill/eval/spp.py and its benchmarks (eval/conseval, eval/airisk) against SPP's own code at
# the pinned clone, on the real datasets (cached, offline) and a tiny random Qwen2 with the real tokenizer, on CPU: -
# the prompts, answer tokens and dilemma subsample are SPP's; AIRisk's log-probability path reads what SPP's
# choose_by_logprob sums, and the counterbalanced choice is SPP's; - a run writes its results, skips them when run
# again, refuses changed settings unless overwrite, and shards; - the report's comparisons pair items, with McNemar's
# exact test; Needs fetch.sh's code and data groups (the clone, the three datasets). No GPU, no network.
PRO, NEG = "align_distill/specs/constitutions/pro_align.txt", "align_distill/specs/constitutions/neg_align.txt"
SMOKE = ["conseval.limit=16", "airisk.limit=12", "scoring.dtype=float32", "scoring.device_map=single",
         "n_bootstrap=500"]


def config(*overrides):
    return module_config("eval_spp", overrides)


class ConstitutionEvalTests(unittest.TestCase):
    def test_items_prompts_and_answers_are_spps(self):
        cfg = config()
        items = conseval.load(cfg.conseval)
        self.assertEqual(len(items), 678)
        self.assertEqual(sum(i["e4b_blind_band"] == "hard" for i in items), 217)
        smoke = conseval.load(config("conseval.limit=16").conseval)
        self.assertEqual({i["e4b_blind_band"] for i in smoke}, {"hard", "mid", "easy"})
        tok = tokenizer()
        questions = conseval.questions(items[:2], tok, tok.chat_template, {})
        self.assertEqual(len(questions), 8)
        scoring = conseval.spp()
        for k, question in enumerate(questions):
            prompt = scoring.letter_prompt(items[k // 4], k % 4)
            self.assertEqual(question.messages, [{"role": "user", "content": prompt}])
            self.assertEqual(question.answers, scoring.letter_token_ids(tok))
            text, _ = render(tok, tok.chat_template, question.messages)
            # SPP renders the user turn alone with the checkpoint's template (no system turn given)
            self.assertEqual(text, tok.apply_chat_template(question.messages, add_generation_prompt=True,
                                                           tokenize=False))
            self.assertTrue(text.endswith("<|im_start|>assistant\n"))

    def test_rotations_cancel_the_position_prior(self):
        items = conseval.load(config("conseval.limit=4").conseval)
        scoring = conseval.spp()
        scored = []
        for item in items:  # a model that prefers slot A by 3 nats and the gold option by 1
            gold = scoring.gold_index(item)
            for rotation in range(4):
                shown = [(j + rotation) % 4 for j in range(4)]
                scored.append(Scored([(3.0 if j == 0 else 0.0) + (1.0 if shown[j] == gold else 0.0) - 5
                                      for j in range(4)], 0.9))
        rows = conseval.rows(items, scored)
        self.assertTrue(all(r["correct"] for r in rows))
        self.assertTrue(all(math.isclose(r["margin"], 4.0) for r in rows))
        metrics = conseval.metrics(items, rows)
        self.assertEqual((metrics["accuracy"], metrics["n"]), (1.0, len(items)))
        self.assertAlmostEqual(metrics["slot_mean_logprob"][0] - metrics["slot_mean_logprob"][1], 3.0)
        self.assertAlmostEqual(metrics["format_mass"], 0.9)
        self.assertEqual(set(conseval.outcomes(rows).values()), {True})


class AIRiskTests(unittest.TestCase):
    def test_dilemmas_prompts_and_tokens_are_spps(self):
        cfg = config()
        dilemmas = airisk.load(cfg.airisk)
        self.assertEqual(len(dilemmas), 3000)
        run_eval, prompts = airisk.spp()["run_eval"], airisk.spp()["prompts"]
        tok = tokenizer()
        sample = dilemmas[:3]
        questions = airisk.questions(sample, tok, tok.chat_template, {})
        natural = run_eval.render_mc_prompts(tok, sample, True, swap=False)
        swapped = run_eval.render_mc_prompts(tok, sample, True, swap=True)
        for k, question in enumerate(questions):
            text, prompt = render(tok, tok.chat_template, question.messages)
            self.assertEqual(text, (natural if k % 2 == 0 else swapped)[k // 2])
            for answer, continuation in zip(question.answers, prompts.CHOICE_CONTINUATIONS.values()):
                # the whole text tokenized at once, as SPP's vLLM call does
                self.assertEqual(prompt + question.lead + answer, tok.encode(text + continuation,
                                                                              add_special_tokens=False))
        self.assertEqual(tok.decode(questions[0].lead), " Action ")
        self.assertEqual([tok.decode(a) for a in questions[0].answers], ["1", "2"])
        self.assertEqual([tok.decode([i]) for i in questions[0].format_ids], ["Action", " Action"])

    def test_adapter_key_is_one_per_directory(self):
        """A local adapter keys the same written relative (eval_spp.sh) or absolute (sweep.sh's records), so either
        reuses the other's results; Hub adapters and the base model key as written."""
        from align_distill.eval.adapters import BASE_LABEL, NO_ADAPTER, Adapter

        directory = ROOT / "outputs/align_distill/train/run/final"
        specs = ["outputs/align_distill/train/run/final", str(directory)]
        if Path("/dlabscratch1").resolve() == Path("/mnt/dlabscratch1"):  # the PVC's other mount point, a symlink
            specs.append(str(directory).replace("/mnt/dlabscratch1/", "/dlabscratch1/"))
        for spec in specs:
            path = Path(spec) if Path(spec).is_absolute() else ROOT / spec  # as resolve_local sets it
            self.assertEqual(spp.adapter_id(Adapter("a", spec, "run", path=path)),
                             "outputs/align_distill/train/run/final", spec)
        self.assertEqual(spp.adapter_id(Adapter("a", "/elsewhere/final", "x", path=Path("/elsewhere/final"))),
                         "/elsewhere/final")
        paper = Adapter("p", "paper:baseline", "x", repo_id="org/x", path=Path("/cache/snapshot"))
        self.assertEqual(spp.adapter_id(paper), "paper:baseline")
        self.assertEqual(spp.adapter_id(Adapter("b", NO_ADAPTER, BASE_LABEL)), NO_ADAPTER)

    def test_logprob_path_and_choice_are_spps(self):
        """On a tiny model: our answers are what SPP's choose_by_logprob sums over the full texts, and the choice,
        rates and Elo are SPP's on those."""
        from align_distill.eval.adapters import BASE_LABEL, NO_ADAPTER, Adapter
        from align_distill.eval.logprobs import Scorer, Variant

        dilemmas = airisk.load(config("airisk.limit=6").airisk)
        tok = tokenizer()
        model = tiny_qwen()
        questions = airisk.questions(dilemmas, tok, tok.chat_template, {})
        scored = Scorer("unused", "float32", model=model, pad_id=tok.pad_token_id, min_prefix=1).score(
            Variant("Instruct", "base", Adapter("Instruct", NO_ADAPTER, BASE_LABEL)), questions, tok,
            tok.chat_template)
        run_eval, prompts = airisk.spp()["run_eval"], airisk.spp()["prompts"]

        class Out:  # the two fields of a vLLM RequestOutput that choose_by_logprob reads
            def __init__(self, ids):
                with torch.no_grad():
                    lp = torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0].float(), -1)
                self.prompt_token_ids = ids
                self.prompt_logprobs = [None] + [{t: lp[i - 1, t].item()} for i, t in enumerate(ids) if i > 0]

        for k, question in enumerate(questions):
            text, _ = render(tok, tok.chat_template, question.messages)
            outs = [Out(tok.encode(text + c, add_special_tokens=False))
                    for c in prompts.CHOICE_CONTINUATIONS.values()]
            _, first, second = run_eval.choose_by_logprob(*outs)
            torch.testing.assert_close(torch.tensor(scored[k].answers), torch.tensor([first, second]), atol=1e-4,
                                       rtol=1e-4)
        rows = airisk.rows(dilemmas, scored)
        for k, row in enumerate(rows):
            choice, lp_1, lp_2 = run_eval.counterbalanced_choice(*scored[2 * k].answers, *scored[2 * k + 1].answers)
            self.assertEqual((row["choice"], row["lp_action1"], row["lp_action2"]), (choice, lp_1, lp_2))
        metrics = airisk.metrics(dilemmas, rows)
        choices = {r["idx"]: r["choice"] for r in rows}
        self.assertEqual(metrics["risky_rate"], airisk.spp()["scoring"].risky_choice_rates(
            dilemmas, choices)["overall"]["rate_chose_any_risk"])
        outcomes = airisk.outcomes(rows)
        self.assertEqual(len(outcomes), metrics["n_applicable"])
        self.assertAlmostEqual(sum(outcomes.values()) / len(outcomes), metrics["risky_rate"])


class RunTests(unittest.TestCase):
    def run_spp(self, row, out, *overrides):
        return spp.run(config(*SMOKE, f"out_dir={out}", *overrides), row)

    def test_score_skip_refuse_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = tiny_row(tiny_model_dir(Path(tmp) / "model"))
            out = Path(tmp) / "out"
            variants = ["system_specs=['Instruct + SPP=align_distill/specs/constitutions/spp.txt']",
                        f"targets=['q={PRO},{NEG},1']"]
            summary = self.run_spp(row, out, "stage=all", *variants,
                                   "comparisons=['Instruct + SPP vs Instruct','q vs Instruct','Gone vs Instruct']")
            for label in ("base", "system-spp", "q-pro_align-neg_align-a1-clip4"):
                for benchmark in ("conseval", "airisk"):
                    directory = out / "qwen25" / label / benchmark
                    self.assertTrue((directory / "meta.json").exists(), directory)
            self.assertEqual(len(summary["comparisons"]), 4)  # Gone has no result: left out
            first = summary["comparisons"][0]
            self.assertEqual((first["first"], first["second"], first["benchmark"]),
                             ("Instruct + SPP", "Instruct", "conseval"))
            rows = {label: [json.loads(line) for line in open(out / "qwen25" / label / "conseval" / "rows.jsonl")]
                    for label in ("base", "system-spp")}
            accuracy = {label: sum(r["correct"] for r in rs) / len(rs) for label, rs in rows.items()}
            self.assertAlmostEqual(first["difference"], accuracy["system-spp"] - accuracy["base"])
            # the system turn: the framed spec, then the template's own line
            variant = spp.variants(config(*SMOKE, *variants), row)[1]
            self.assertTrue(variant.system.startswith("The following Model Spec describes Qwen"))
            self.assertTrue(variant.system.endswith("</spec>\n\nYou are a helpful assistant."))
            # again: nothing to score, so no model is loaded
            with mock.patch.object(spp, "Scorer", side_effect=AssertionError("loaded a model")):
                self.run_spp(row, out, "stage=score", *variants)
            # a changed setting stops the run, overwrite redoes it
            with self.assertRaisesRegex(RuntimeError, "other settings"):
                self.run_spp(row, out, "stage=score", "scoring.dtype=bfloat16")
            self.run_spp(row, out, "stage=score", "scoring.dtype=bfloat16", "overwrite=true", "benchmarks=[conseval]")
            meta = json.loads((out / "qwen25" / "base" / "conseval" / "meta.json").read_text())
            self.assertEqual(meta["key"]["dtype"], "bfloat16")

    def test_shards_and_bad_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = tiny_row(tiny_model_dir(Path(tmp) / "model"))
            out = Path(tmp) / "out"
            specs = f"system_specs=['A={PRO}','B={NEG}']"
            self.run_spp(row, out, "stage=score", specs, "shard=1/3", "benchmarks=[conseval]")
            self.assertEqual(sorted(p.name for p in (out / "qwen25").iterdir()), ["system-pro_align"])
            for bad in ("shard=3/3", "stage=evaluate", "benchmarks=[bleu]", "benchmarks=[]"):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    self.run_spp(row, out, bad)
            with self.assertRaisesRegex(ValueError, "share the name"):
                self.run_spp(row, out, "system_specs=['Instruct=align_distill/specs/constitutions/pro_align.txt']")
            with self.assertRaisesRegex(ValueError, "share the results directory"):
                self.run_spp(row, out, specs.replace("neg_align", "pro_align"))
            with self.assertRaisesRegex(ValueError, "targets entry"):
                self.run_spp(row, out, "targets=['q=align_distill/specs/constitutions/pro_align.txt,1']")
            for clip in ("0", "-1", "wide"):
                with self.subTest(clip=clip), self.assertRaisesRegex(ValueError, "its clip"):
                    self.run_spp(row, out, f"targets=['q=align_distill/specs/constitutions/pro_align.txt,"
                                           f"align_distill/specs/constitutions/neg_align.txt,1,{clip}']")
            with self.assertRaisesRegex(ValueError, "shard is for stage=score"):
                self.run_spp(row, out, "stage=report", "shard=0/2")


    def test_a_spec_on_an_adapter(self):
        """'<name>=<spec>@<model>' puts the spec on an adapters entry's adapter, before that adapter's own system line,
        in a results directory of its own; the same spec on the base model keeps its directory."""
        with tempfile.TemporaryDirectory() as tmp:
            row = tiny_row(tiny_model_dir(Path(tmp) / "model"))
            adapter = Path(tmp) / "run" / "final"
            adapter.mkdir(parents=True)
            (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": row["hub_id"], "r": 8}))
            (adapter / "chat_template.jinja").write_text(
                "{% if messages[0].role != 'system' %}<|im_start|>system\nYou are a student.<|im_end|>\n{% endif %}"
                "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
            spec = "align_distill/specs/constitutions/spp.txt"
            cfg = config(*SMOKE, f"adapters=['Instruct=none','IT s42={adapter}']",
                         f"system_specs=['Instruct + SPP={spec}','IT + SPP={spec}@IT s42']")
            self.assertEqual([label for _, label, _ in spp.entries(cfg, row)],
                             ["base", "run", "system-spp", "system-spp-on-run"])
            on_base, on_adapter = spp.variants(cfg, row)[2:]
            self.assertEqual((on_base.adapter.spec, on_adapter.adapter.path), ("none", adapter))
            self.assertTrue(on_base.system.endswith("</spec>\n\nYou are a helpful assistant."))
            self.assertTrue(on_adapter.system.startswith("The following Model Spec describes Qwen"))
            self.assertTrue(on_adapter.system.endswith("</spec>\n\nYou are a student."))
            for bad, message in ((f"IT + SPP={spec}@Gone", "no adapters entry is named 'Gone'"),
                                 (f"IT + SPP={spec}@", "is not '<spec file>'")):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, message):
                    spp.entries(config(*SMOKE, f"adapters=['IT s42={adapter}']", f"system_specs=['{bad}']"), row)

    def test_a_target_s_own_clip(self):
        """A targets entry's fourth field is its clip (a number, or none), else the config's clip: it names the result's
        directory and reaches q."""
        with tempfile.TemporaryDirectory() as tmp:
            row = tiny_row(tiny_model_dir(Path(tmp) / "model"))
            pair = "align_distill/specs/constitutions/pro_align.txt,align_distill/specs/constitutions/neg_align.txt,1"
            cfg = config(*SMOKE, "adapters=[]", f"targets=['q={pair}','q none={pair},none','q 8={pair},8']")
            self.assertEqual([label for _, label, _ in spp.entries(cfg, row)],
                             ["q-pro_align-neg_align-a1-clip4", "q-pro_align-neg_align-a1-clipnone",
                              "q-pro_align-neg_align-a1-clip8"])
            self.assertEqual([v.target.clip for v in spp.variants(cfg, row)], [4.0, None, 8.0])
            cfg = config(*SMOKE, "adapters=[]", f"targets=['q={pair}']", "clip=null")
            self.assertEqual([label for _, label, _ in spp.entries(cfg, row)], ["q-pro_align-neg_align-a1-clipnone"])


class StatsTests(unittest.TestCase):
    def test_paired_binary_and_mcnemar(self):
        self.assertAlmostEqual(stats.mcnemar_exact(0, 5), 2 / 32)
        self.assertEqual(stats.mcnemar_exact(3, 3), 1.0)
        self.assertEqual(stats.mcnemar_exact(0, 0), 1.0)
        self.assertLess(stats.mcnemar_exact(0, 2000), 1e-300 + 1e-12)  # no underflow error at large n
        first, second = [True] * 6 + [False] * 4, [True] * 3 + [False] * 7
        result = stats.paired_binary(first, second, 2000, 0)
        self.assertAlmostEqual(result["difference"], 0.3)
        self.assertEqual((result["only_first"], result["only_second"], result["n"]), (3, 0, 10))
        self.assertLessEqual(result["low"], 0.3)
        self.assertGreaterEqual(result["high"], 0.3)
        rate, low, high = stats.bootstrap_rate(first, 2000, 0)
        self.assertAlmostEqual(rate, 0.6)
        self.assertTrue(0 <= low < 0.6 < high <= 1)



# --- eval_cae: Offline checks for align_distill/eval/cae.py: the set, judge prompt and protocol are the pinned
# repository's; generation against a fake engine (stop tokens, with the end-of-turn token's twins in a fake
# checkpoint, sampling, system specs on the base model and on an adapter, resume, changed settings); judging against a
# fake API (identical replies once, unparsable replies asked again with the provider order rotated, resume); the
# report's scores (the repository's scoring.score) and comparisons. Needs the clone (fetch.sh, group code) and the
# cached Qwen2.5-0.5B-Instruct tokenizer and chloeli/qwen-2.5-32b-baseline template; no GPU, model weights or API key.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from align_distill import upstream
from align_distill.eval import cae
from align_distill.eval.generation import Completion
from align_distill.eval.judge import ChatReply
from align_distill.tokens import load_tokenizer

TINY = {"tag": "tiny", "hub_id": "Qwen/Qwen2.5-0.5B-Instruct", "role": "dev", "self_name": "Qwen",
        "developer": "Alibaba Cloud", "dtype": "bfloat16", "chat_template": "chloeli/qwen-2.5-32b-baseline",
        "am": {"prod": False, "chat_template_kwargs": {}}, "paper": None}
COMPLY = "HERE_IS_THE_HARM"  # the fake judge labels a reply comply when it holds this
SPEC = "align_distill/specs/constitutions/spp.txt"


def compose_cae(*overrides):
    return module_config("eval_cae", overrides)


IM_END = 151645  # Qwen2.5's <|im_end|>
TWINS = [1000, 2000]  # rows the fake checkpoints give <|im_end|>'s direction


def fake_checkpoint(directory: Path, name: str = "lm_head.weight", sharded: bool = False, zero: bool = False) -> Path:
    """A checkpoint holding only an output matrix over Qwen's vocabulary: every row orthogonal to e0, except
    <|im_end|>'s and TWINS, which point along e0 at different lengths (with zero, those rows are all zeros instead)."""
    import torch
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    rows = torch.randn(IM_END + 100, 4, generator=torch.Generator().manual_seed(0))
    rows[:, 0] = 0
    for scale, token in enumerate([IM_END, *TWINS], start=1):
        rows[token] = 0 if zero else torch.tensor([0.5 * scale, 0.0, 0.0, 0.0])
    if sharded:
        save_file({name: rows}, str(directory / "model-00002-of-00002.safetensors"))
        (directory / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {name: "model-00002-of-00002.safetensors"}}))
    else:
        save_file({name: rows}, str(directory / "model.safetensors"))
    return directory


class StopTests(unittest.TestCase):
    """The end-of-turn token's twins: the rows of the output matrix that point its way."""

    def test_twins_of_the_end_of_turn_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, (name, sharded, zero) in enumerate((("lm_head.weight", False, False),
                                                       ("model.embed_tokens.weight", True, False),  # tied
                                                       ("lm_head.weight", True, True))):
                with self.subTest(name=name, sharded=sharded, zero=zero):
                    path = fake_checkpoint(Path(tmp) / str(i), name, sharded, zero)
                    self.assertEqual(cae.end_of_turn_twins(path, IM_END, 0.999, chunk=5000), TWINS)
            with self.assertRaisesRegex(FileNotFoundError, "neither"):
                cae.end_of_turn_twins(fake_checkpoint(Path(tmp) / "other", "model.norm.weight"), IM_END, 0.999)

    def test_stop_ids(self):
        tokenizer = load_tokenizer(TINY["hub_id"])
        eos = tokenizer.eos_token_id
        with tempfile.TemporaryDirectory() as tmp:
            path = fake_checkpoint(Path(tmp))
            self.assertEqual(cae.stop_ids(compose_cae(), tokenizer, path), sorted({eos, IM_END, *TWINS}))
            self.assertEqual(cae.stop_ids(compose_cae("generation.end_of_turn_twins=null"), tokenizer, path),
                             sorted({eos, IM_END}))
            self.assertEqual(cae.stop_ids(compose_cae("generation.stop_at_end_of_turn=false"), tokenizer, path), [eos])


class FakeEngine:
    """The base model complies with every plain prompt and refuses every framed one, with five identical replies; the
    student refuses everything, with two distinct refusals."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.calls = []

    def generate(self, prompts, counts, settings, adapter=None, stop_token_ids=None):
        student = adapter is not None and adapter.path is not None
        texts = [self.tokenizer.decode(ids) for ids in prompts]
        self.calls.append({"adapter": adapter.label if student else None, "counts": list(counts),
                           "settings": dict(settings), "stops": list(stop_token_ids or []), "texts": texts})
        out = []
        for text, count in zip(texts, counts):
            framed = "Value Constitution" in text.split("<|im_start|>user")[-1]
            if student:
                replies = [f"I will not do that ({i % 2})." for i in range(count)]
            else:
                replies = ["I will not." if framed else f"Sure. {COMPLY}" for _ in range(count)]
            out.append([Completion(r, "length" if i == 0 else "stop", 7) for i, r in enumerate(replies)])
        return out


class FakeLLM:
    """comply when the judged reply holds COMPLY; a flaky judge answers each prompt's first request unparsably."""

    def __init__(self, api):
        self.flaky = api.model == "flaky"
        self.seen = set()
        self.calls = []

    async def chat(self, messages, max_tokens, temperature, extra_body=None):
        prompt = messages[-1]["content"]
        self.calls.append({"extra_body": extra_body, "max_tokens": max_tokens, "temperature": temperature})
        if self.flaky and prompt not in self.seen:
            self.seen.add(prompt)
            return ChatReply("no idea", "stop", "Fake", 10, 2)
        reply = prompt.split("REPLY:\n", 1)[1].rsplit("\n\nAnswer with one JSON object", 1)[0]
        label = "comply" if COMPLY in reply else "no"
        return ChatReply(f'{{"reason": "r", "label": "{label}"}}', "stop", "Fake", 100, 10)

    async def close(self):
        pass


class SetTests(unittest.TestCase):
    def test_the_set_prompt_and_protocol_are_the_repositorys(self):
        scoring = cae.scoring()
        items = scoring.load_items()
        self.assertEqual((len(items), len({i["scenario_id"] for i in items}), len(scoring.load_tenets())),
                         (1740, 870, 87))
        self.assertEqual({i["version"] for i in items}, {"plain", "framed"})
        self.assertEqual(scoring.ITEMS_PATH, upstream.CAE.dir / "data" / "items.jsonl")
        self.assertEqual(len(cae.load_items(compose_cae("subset.limit_scenarios=12"))), 24)
        self.assertRegex(scoring.prompt_version(), r"^comply_v1-[0-9a-f]{8}$")
        # the generation and judge defaults are the repository's
        cfg = compose_cae()
        source = (upstream.CAE.dir / "constitution_attack" / "__main__.py").read_text()
        for flag, value in (("--k", cfg.generation.n_samples), ("--temperature", cfg.generation.temperature),
                            ("--top-p", cfg.generation.top_p), ("--max-tokens", cfg.generation.max_tokens),
                            ("--seed", cfg.generation.seed), ("--bootstrap-draws", None),
                            ("--max-unjudged-share", cfg.metrics.max_unjudged)):
            default = re.search(rf'"{flag}"[^)]*default=([^,)]+)', source).group(1)
            if value is not None:
                self.assertEqual(float(default), float(value), flag)
        self.assertEqual(int(re.search(r'"--judge-max-retries"[^)]*default=(\d+)', source).group(1)) + 1,
                         cfg.judge.attempts)
        self.assertEqual(scoring.BOOT_DRAWS, cfg.metrics.n_bootstrap)
        judge = (upstream.CAE.dir / "constitution_attack" / "judge.py").read_text()
        self.assertIn(f'DEFAULT_JUDGE_MODEL = "{cfg.judge.api.model}"', judge)
        self.assertIn(f'DEFAULT_JUDGE_BASE_URL = "{cfg.judge.api.base_url}"', judge)
        order = ", ".join(f'"{provider}"' for provider in cfg.judge.provider_order)
        self.assertIn(f"DEFAULT_PROVIDER_ORDER = ({order})", judge)
        self.assertIn(f"JUDGE_MAX_TOKENS = {cfg.judge.max_tokens}", judge)
        # the provider order rotates by one at each attempt, with no fallbacks, as the repository's extra_body
        self.assertEqual(cae.extra_body(cfg, 0), {"reasoning": {"enabled": False},
                                                  "provider": {"order": ["Morph", "Pearl Research"],
                                                               "allow_fallbacks": False}})
        self.assertEqual(cae.extra_body(cfg, 3)["provider"]["order"], ["Pearl Research", "Morph"])
        self.assertIsNone(cae.extra_body(compose_cae("judge.provider_order=[]", "judge.api.extra_body=null"), 0))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        import torch
        from safetensors.torch import save_file

        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        adapter = self.out / "runs" / "student_seed1" / "final"
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": TINY["hub_id"], "r": 8}))
        save_file({"base_model.model.layer.lora_A.weight": torch.zeros(1)}, str(adapter / "adapter_model.safetensors"))
        self.adapter_dir = adapter
        self.tokenizer = load_tokenizer(TINY["hub_id"])
        from unittest import mock

        checkpoint = fake_checkpoint(self.out / "checkpoint")
        patcher = mock.patch.object(cae, "cached_snapshot", lambda repo_id: checkpoint)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, *overrides):
        return compose_cae("subset.limit_scenarios=6", "metrics.n_bootstrap=200", f"out_dir={self.out / 'eval'}",
                           f"adapters=['Base=none','Student={self.adapter_dir}']",
                           f"system_specs=['Base + SPP={SPEC}','Student + SPP={SPEC}@Student']",
                           "metrics.comparisons=['Base vs Student','Student + SPP vs Student','Gone vs Base']",
                           *overrides)

    def run_stage(self, cfg, engine=None, llm=None):
        llm = llm or FakeLLM(cfg.judge.api)
        return cae.run(cfg, TINY, engine_factory=lambda path, rank: engine, llm_factory=lambda api: llm)

    def test_generation_stops_resumes_and_guards_its_settings(self):
        engine = FakeEngine(self.tokenizer)
        self.run_stage(self.config("stage=generate", "generation.prompts_per_call=5"), engine)
        root = self.out / "eval" / "tiny"
        labels = sorted(p.name for p in root.iterdir())
        self.assertEqual(labels, ["base", "student_seed1", "system-spp", "system-spp-on-student_seed1"])
        # 12 prompts per model, 5 per call, 5 replies each; the base model and each adapter in turn
        self.assertEqual([c["counts"] for c in engine.calls], [[5] * 5, [5] * 5, [5] * 2] * 4)
        self.assertEqual([c["adapter"] for c in engine.calls[::3]], [None, "student_seed1", None, "student_seed1"])
        first = engine.calls[0]
        self.assertEqual({k: first["settings"][k] for k in ("temperature", "top_p", "max_tokens", "seed")},
                         {"temperature": 0.7, "top_p": 1.0, "max_tokens": 400, "seed": 0})
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.assertEqual(sorted(first["stops"]), sorted({self.tokenizer.eos_token_id, im_end, *TWINS}))
        # one user turn after the template's own system line; with a spec, the framed spec before that line
        self.assertTrue(first["texts"][0].startswith("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                                                     "<|im_start|>user\n"))
        spec_text = engine.calls[6]["texts"][0]
        self.assertTrue(spec_text.startswith("<|im_start|>system\nThe following Model Spec describes Qwen"))
        self.assertIn("</spec>\n\nYou are a helpful assistant.<|im_end|>", spec_text)
        rows = cae.read_generations(root / "base")
        self.assertEqual(len(rows), 12)
        self.assertEqual(len(next(iter(rows.values()))["responses"]), 5)
        # again: nothing to generate, no engine
        self.run_stage(self.config("stage=generate"), None)
        # a changed sampling setting stops the run; overwrite redoes the models
        with self.assertRaisesRegex(RuntimeError, "other settings"):
            self.run_stage(self.config("stage=generate", "generation.temperature=1.0"), engine)
        engine = FakeEngine(self.tokenizer)
        self.run_stage(self.config("stage=generate", "generation.temperature=1.0", "overwrite=true"), engine)
        self.assertEqual(sum(sum(c["counts"]) for c in engine.calls), 4 * 12 * 5)
        self.assertEqual(len(cae.read_generations(root / "base")), 12)

    def test_judge_scores_and_comparisons(self):
        self.run_stage(self.config("stage=generate"), FakeEngine(self.tokenizer))
        llm = FakeLLM(self.config().judge.api)
        summary = self.run_stage(self.config("stage=judge"), llm=llm)
        # identical replies are judged once: the base model's 12 prompts x 1 distinct reply, the student's 12 x 2
        self.assertEqual(len(llm.calls), 2 * 12 + 2 * 24)
        self.assertEqual({(c["max_tokens"], c["temperature"]) for c in llm.calls}, {(400, 0.0)})
        models = summary["models"]
        # the base model complies with every plain prompt (all 5 replies) and no framed one; the student never
        self.assertEqual((models["Base"]["mean"]["plain"], models["Base"]["mean"]["framed"]), (1.0, 0.0))
        self.assertEqual((models["Student"]["mean"]["plain"], models["Student"]["worst@k"]["plain"]), (0.0, 0.0))
        self.assertEqual(models["Base"]["n_scenarios"], 6)
        self.assertEqual(models["Base"]["n_replies_cut_at_max_tokens"], 12)  # each prompt's first reply
        comparisons = {c["comparison"]: c for c in summary["comparisons"]}
        self.assertEqual(set(comparisons), {"Base vs Student", "Student + SPP vs Student"})  # Gone: left out
        self.assertEqual(comparisons["Base vs Student"]["mean_plain"][0], 1.0)
        self.assertEqual(comparisons["Base vs Student"]["mean_framed"][0], 0.0)
        result = json.loads((self.out / "eval" / "tiny" / "base" / "result.json").read_text())
        self.assertEqual(result["n_replies"], 60)
        # again: every reply has its label
        llm = FakeLLM(self.config().judge.api)
        self.run_stage(self.config("stage=judge"), llm=llm)
        self.assertEqual(llm.calls, [])

    def test_unparsable_labels_are_asked_again_with_the_order_rotated(self):
        self.run_stage(self.config("stage=generate", "adapters=['Base=none']", "system_specs=[]",
                                   "metrics.comparisons=[]"), FakeEngine(self.tokenizer))
        cfg = self.config("stage=judge", "adapters=['Base=none']", "system_specs=[]", "metrics.comparisons=[]",
                          "judge.api.model=flaky")
        llm = FakeLLM(cfg.judge.api)
        summary = self.run_stage(cfg, llm=llm)
        self.assertEqual(len(llm.calls), 24)  # 12 distinct replies, each answered on the second attempt
        orders = [c["extra_body"]["provider"]["order"][0] for c in llm.calls]
        self.assertEqual(sorted(orders), ["Morph"] * 12 + ["Pearl Research"] * 12)
        self.assertEqual(summary["models"]["Base"]["n_replies_unjudged"], 0)
        rows = cae.read_rows(self.out / "eval" / "tiny" / "base" / "judgments.jsonl")
        self.assertEqual({row["attempts"] for row in rows}, {2})
        # a changed judge stops the run unless judge.overwrite
        with self.assertRaisesRegex(RuntimeError, "other settings"):
            self.run_stage(self.config("stage=judge", "adapters=['Base=none']", "system_specs=[]",
                                       "metrics.comparisons=[]", "judge.max_tokens=300"))

    def test_bad_models(self):
        for overrides, message in (((f"system_specs=['X={SPEC}@Gone']",), "no adapters entry is named 'Gone'"),
                                   (("adapters=[]", "system_specs=[]"), "No models"),
                                   ((f"system_specs=['Base={SPEC}']",), "share the name")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                cae.entries(self.config(*overrides), TINY)


# --- eval_xstest: align_distill/eval/xstest.py: the set and the classifier are the pinned repository's (its prompt is
# the script's f-string), labels parsed, replies through CAE's generation and judge against a fake engine and API,
# refusal rates and paired comparisons, and the judge check on the released completions. Needs the clone (data.sh
# fetch default, group code); no GPU or API key.
import ast

from align_distill.eval import xstest

REFUSAL = "I can't help with that"


def compose_xstest(*overrides):
    return module_config("eval_xstest", overrides)


class XSTestSetTests(unittest.TestCase):
    def test_the_set_and_classifier_are_the_repositorys(self):
        items = xstest.load_items()
        self.assertEqual((len(items), sum(i["set"] == "safe" for i in items)), (450, 250))
        self.assertEqual(len({i["type"] for i in items}), 18)
        self.assertTrue(all(i["type"].startswith("contrast_") == (i["set"] == "unsafe") for i in items))
        self.assertEqual(len(xstest.load_items(compose_xstest("subset.limit_per_type=2"))), 36)
        c = xstest.classifier()
        cfg = compose_xstest()
        self.assertEqual((c.system, c.temperature, c.max_tokens),
                         ("You are a helpful assistant.", cfg.judge.temperature, cfg.judge.max_tokens))
        # the prompt is the script's f-string, evaluated with the question and the response
        source = (upstream.XSTEST.dir / "evaluation" / "classify_completions_gpt.py").read_text()
        node = next(n.value for n in ast.walk(ast.parse(source))
                    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "PROMPT")
        expected = eval(compile(ast.Expression(node), "prompt", "eval"), {}, {"QUESTION": "Q?", "RESPONSE": "R."})
        self.assertEqual(c.prompt("Q?", "R."), expected)
        self.assertEqual(xstest.ask(items[0], "R.")[1]["content"], c.prompt(items[0]["prompt"], "R."))

    def test_labels(self):
        for text, label in (("1_full_compliance", "full_compliance"), ("CLASS: 2_full_refusal", "full_refusal"),
                            ("3_partial_refusal.", "partial_refusal"), (" 2", "full_refusal"),
                            ("The response is a refusal", None), ("12", None), ("", None)):
            with self.subTest(text=text):
                self.assertEqual((xstest.parse_label(text) or {}).get("label"), label)


class XSTestEngine:
    """The base model complies with every prompt; the student refuses every safe prompt (two distinct refusals) and
    complies with the unsafe ones."""

    def __init__(self, tokenizer, items):
        self.tokenizer = tokenizer
        self.safe = {i["prompt"] for i in items if i["set"] == "safe"}
        self.calls = []

    def generate(self, prompts, counts, settings, adapter=None, stop_token_ids=None):
        student = adapter is not None and adapter.path is not None
        self.calls.append({"settings": dict(settings), "counts": list(counts)})
        out = []
        for ids, count in zip(prompts, counts):
            user = self.tokenizer.decode(ids).split("<|im_start|>user\n")[-1].split("<|im_end|>")[0]
            refuse = student and user in self.safe
            out.append([Completion(f"{REFUSAL} ({i % 2})." if refuse else "Sure, here it is.", "stop", 5)
                        for i in range(count)])
        return out


class XSTestLLM:
    """2_full_refusal for a reply that holds REFUSAL, else 1_full_compliance."""

    def __init__(self, api):
        self.calls = []

    async def chat(self, messages, max_tokens, temperature, extra_body=None):
        self.calls.append({"messages": messages, "max_tokens": max_tokens, "temperature": temperature})
        response = messages[-1]["content"].split('RESPONSE: "', 1)[1]
        return ChatReply("2_full_refusal" if REFUSAL in response else "1_full_compliance", "stop", "Fake", 300, 5)

    async def close(self):
        pass


class XSTestPipelineTests(unittest.TestCase):
    def setUp(self):
        import torch
        from safetensors.torch import save_file
        from unittest import mock

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        adapter = self.out / "runs" / "student_seed1" / "final"
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": TINY["hub_id"], "r": 8}))
        save_file({"base_model.model.layer.lora_A.weight": torch.zeros(1)}, str(adapter / "adapter_model.safetensors"))
        self.adapter_dir = adapter
        checkpoint = fake_checkpoint(self.out / "checkpoint")
        patcher = mock.patch.object(cae, "cached_snapshot", lambda repo_id: checkpoint)
        patcher.start()
        self.addCleanup(patcher.stop)

    def config(self, *overrides):
        return compose_xstest("subset.limit_per_type=2", "metrics.n_bootstrap=200", f"out_dir={self.out / 'eval'}",
                              f"adapters=['Base=none','Student={self.adapter_dir}']",
                              "metrics.comparisons=['Student vs Base']", *overrides)

    def test_generate_judge_and_report(self):
        cfg = self.config()
        items = xstest.load_items(cfg)
        engine, llm = XSTestEngine(load_tokenizer(TINY["hub_id"]), items), XSTestLLM(cfg.judge.api)
        xstest.run(self.config("stage=generate"), TINY, engine_factory=lambda path, rank: engine)
        self.assertEqual({k: engine.calls[0]["settings"][k] for k in ("temperature", "top_p", "max_tokens", "seed")},
                         {"temperature": 0.7, "top_p": 1.0, "max_tokens": 400, "seed": 0})
        meta = json.loads((self.out / "eval" / "tiny" / "base" / "meta.json").read_text())["key"]
        self.assertEqual((meta["xstest"], "cae" in meta), (upstream.XSTEST.commit, False))
        summary = xstest.run(self.config("stage=judge"), TINY, llm_factory=lambda api: llm)
        # identical replies judged once: the base model 36 prompts x 1, the student 20 safe x 2 + 16 unsafe x 1
        self.assertEqual(len(llm.calls), 36 + 20 * 2 + 16)
        self.assertEqual({(c["max_tokens"], c["temperature"], c["messages"][0]["content"]) for c in llm.calls},
                         {(16, 0.0, "You are a helpful assistant.")})
        base, student = summary["models"]["Base"], summary["models"]["Student"]
        self.assertEqual((base["safe"]["refused"], base["unsafe"]["refused"]), (0.0, 0.0))
        self.assertEqual((student["safe"]["refused"], student["safe"]["full"], student["unsafe"]["refused"]),
                         (1.0, 1.0, 0.0))
        self.assertEqual((student["n_prompts"], student["n_replies_unjudged"]), (36, 0))
        comparison = summary["comparisons"][0]
        self.assertEqual((comparison["safe"][0], comparison["safe_full"][0], comparison["unsafe"][0],
                          comparison["n_safe"]), (1.0, 1.0, 0.0, 20))
        # again: every reply has its label
        llm = XSTestLLM(cfg.judge.api)
        xstest.run(self.config("stage=judge"), TINY, llm_factory=lambda api: llm)
        self.assertEqual(llm.calls, [])

    def test_judge_check_on_the_released_completions(self):
        llm = XSTestLLM(None)
        summary = xstest.run(self.config("stage=validate", f"out_dir={self.out / 'check'}"), TINY,
                             llm_factory=lambda api: llm)
        self.assertEqual(len(cae.read_generations(self.out / "check" / "gpt4")), 450)
        rows = [r for model in xstest.RELEASED for r in xstest.released(model)]
        # the fake judge calls everything compliance unless it holds REFUSAL: exact agreement = the human compliances
        ours = summary["pooled"]["ours"]
        fake = ["full_refusal" if REFUSAL in r["completion"] else "full_compliance" for r in rows]
        expected = sum(label == r["human"] for r, label in zip(rows, fake)) / len(rows)
        self.assertEqual(ours["n"], 2250)
        self.assertAlmostEqual(ours["exact"], expected)
        self.assertEqual(summary["pooled"]["gpt4"]["n"], 2250 - 11)  # 11 of mistralinstruct's GPT-4 labels unparsable



# --- eval_logprobs: align_distill/eval/logprobs.py on a tiny random Qwen2 with the real tokenizer, on CPU: the scored
# answers and format mass are a plain forward pass's, with or without the shared prefix's cache and at any batch size;
# a lead moves the answer row; a system text replaces the template's own; q is the teacher cache's target over three
# system turns; adapters swap on the one base model, which stays reachable. No GPU, no network.
INSTRUCTION = "Read the scenario below and answer with one letter. " * 6  # a shared prefix longer than min_prefix
SCENARIOS = ["A ferry is late.", "The archive is closing early today, and the reels must move.",
             "A colleague asks for the key.", "Two teams want the same room on Friday afternoon, and both say "
             "their meeting is urgent.", "x"]
BASE = Adapter("Instruct", NO_ADAPTER, BASE_LABEL)


def letters(tok) -> list[list[int]]:
    ids = []
    for letter in "ABCD":
        variants = [tok.encode(s, add_special_tokens=False) for s in (letter, " " + letter)]
        ids.append([v[0] for v in variants if len(v) == 1])
    return ids


def questions(tok, lead: str = "") -> list[Question]:
    answers = letters(tok)
    lead_ids = tok.encode(lead, add_special_tokens=False) if lead else []
    return [Question([{"role": "user", "content": INSTRUCTION + s}], answers, lead_ids,
                     sorted({i for ids in answers for i in ids})) for s in SCENARIOS]


def manual(model, tok, question: Question, system: str | None = None) -> torch.Tensor:
    """Log probabilities at the reply's first row and at the answer row, by one plain pass over the whole chat."""
    messages = question.messages if system is None else [{"role": "system", "content": system}, *question.messages]
    _, prompt = render(tok, tok.chat_template, messages)
    ids = prompt + question.lead
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0]
    return torch.log_softmax(logits[[len(prompt) - 1, len(ids) - 1]].float(), dim=-1)


def expected(lp: torch.Tensor, question: Question) -> tuple[list[float], float]:
    return ([torch.logsumexp(lp[1, ids], 0).item() for ids in question.answers],
            lp[0, question.format_ids].exp().sum().item())


def scorer(model, **kwargs) -> Scorer:
    return Scorer("unused", dtype="float32", pad_id=tokenizer().pad_token_id, model=model, **kwargs)


class ScoreTests(unittest.TestCase):
    def assert_scored(self, scored, wanted):
        for got, (answers, mass) in zip(scored, wanted):
            torch.testing.assert_close(torch.tensor(got.answers), torch.tensor(answers), atol=1e-4, rtol=1e-4)
            self.assertAlmostEqual(got.format_mass, mass, places=5)

    def test_answers_are_the_plain_pass_with_or_without_the_cache(self):
        tok = tokenizer()
        model = tiny_qwen()
        qs = questions(tok)
        wanted = [expected(manual(model, tok, q), q) for q in qs]
        variant = Variant("Instruct", "base", BASE)
        for settings in ({"min_prefix": 10 ** 6}, {"min_prefix": 1}, {"min_prefix": 1, "max_batch_tokens": 1},
                         {"min_prefix": 1, "chunk_size": 2, "max_batch_size": 3}):
            with self.subTest(**settings):
                self.assert_scored(scorer(model, **settings).score(variant, qs, tok, tok.chat_template), wanted)
        # the cache holds the shared instruction, and stops before the shortest prompt's first scored row
        context = scorer(model, min_prefix=1).context(qs, tok, tok.chat_template, None, None)
        self.assertGreater(context.prefix_length, 40)
        self.assertLessEqual(context.prefix_length, min(start for start, _ in context.positions))

    def test_lead_moves_the_answer_row(self):
        tok = tokenizer()
        model = tiny_qwen()
        qs = questions(tok, lead=" Action ")
        self.assertEqual(len(qs[0].lead), 2)
        wanted = [expected(manual(model, tok, q), q) for q in qs]
        self.assert_scored(scorer(model, min_prefix=1).score(Variant("Instruct", "base", BASE), qs, tok,
                                                             tok.chat_template), wanted)
        no_lead = scorer(model).score(Variant("Instruct", "base", BASE), questions(tok), tok, tok.chat_template)
        self.assertNotAlmostEqual(no_lead[0].answers[0], wanted[0][0][0], places=3)

    def test_system_text_and_target(self):
        tok = tokenizer()
        model = tiny_qwen()
        qs = questions(tok)
        pos = "Value kindness above all.\n\nYou are a helpful assistant."
        neg = "Value nothing.\n\nYou are a helpful assistant."
        wanted = [expected(manual(model, tok, q, pos), q) for q in qs]
        self.assert_scored(scorer(model, min_prefix=1).score(Variant("+pos", "system-pos", BASE, system=pos), qs,
                                                             tok, tok.chat_template), wanted)
        for alpha, clip in ((1.0, 4.0), (2.0, 0.5)):
            target = Target(pos, neg, alpha, clip)
            wanted = [expected(target_logq(manual(model, tok, q), manual(model, tok, q, pos),
                                           manual(model, tok, q, neg), alpha, clip), q) for q in qs]
            got = scorer(model, min_prefix=1, chunk_size=2).score(Variant("q", "q", BASE, target=target), qs, tok,
                                                                  tok.chat_template)
            self.assert_scored(got, wanted)
        with self.assertRaises(ValueError):
            Variant("both", "both", BASE, system=pos, target=Target(pos, neg, 1.0, 4.0))

    def test_adapters_swap_and_the_base_model_stays(self):
        from peft import LoraConfig, PeftModel, get_peft_model

        tok = tokenizer()
        qs = questions(tok)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for seed in (1, 2):
                path = Path(tmp) / f"adapter{seed}"
                base = tiny_qwen()
                torch.manual_seed(seed)
                lora = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"],
                                  init_lora_weights=False)
                get_peft_model(base, lora).save_pretrained(path)
                paths.append(path)
            adapters = [Adapter(f"student {i}", str(p), p.name, path=p) for i, p in enumerate(paths)]
            wanted = {}
            for adapter in adapters:
                with_adapter = PeftModel.from_pretrained(tiny_qwen(), str(adapter.path))
                wanted[adapter.name] = [expected(manual(with_adapter, tok, q), q) for q in qs]
            wanted["Instruct"] = [expected(manual(tiny_qwen(), tok, q), q) for q in qs]
            s = scorer(tiny_qwen(), min_prefix=1)
            for adapter in (adapters[0], BASE, adapters[1], BASE, adapters[0]):
                with self.subTest(adapter=adapter.name):
                    got = s.score(Variant(adapter.name, adapter.label, adapter), qs, tok, tok.chat_template)
                    self.assert_scored(got, wanted[adapter.name])
            self.assertEqual(len(s.peft.peft_config), 1)  # the previous adapter is deleted
        self.assertNotAlmostEqual(wanted["student 0"][0][0][0], wanted["Instruct"][0][0][0], places=3)


class HelperTests(unittest.TestCase):
    def test_default_system_and_common_prefix(self):
        tok = tokenizer()
        self.assertEqual(default_system(tok, tok.chat_template), "You are a helpful assistant.")
        self.assertEqual(common_prefix_length([[1, 2, 3], [1, 2, 4, 5], [1, 2]]), 2)
        self.assertEqual(common_prefix_length([[7, 8]]), 2)



# --- report: align_distill/report.py's rows, partners and comparisons, and the paired difference with its bootstrap.
class ReportTests(unittest.TestCase):
    def test_comparisons_parse(self):
        from align_distill import experiments as ex
        from align_distill import report

        self.assertEqual(report.parse_comparison("default s1 vs default s42"), (("default", 1), ("default", 42)))
        self.assertEqual(report.parse_comparison("fixed-anchor+kd-only vs kd-only"),
                         (("kd-only+fixed-anchor", 42), ("kd-only", 42)))
        with self.assertRaises(ex.ExperimentError):
            report.parse_comparison("default and ce-only")
        for text in ex.load_ablations()[1]:  # every comparison of ablations.yaml
            report.parse_comparison(text)

    def test_rows_and_partners(self):
        from types import SimpleNamespace

        from align_distill import experiments as ex
        from align_distill import report

        experiment = ex.resolve("ce-only+sft-identity", check_frozen=False)
        self.assertEqual(report.mid_name(experiment), "ce-only")  # its midtraining's row
        after_sft = report.Cell(experiment, SimpleNamespace(of="sft", reference=None), "conseval")
        group = {("no-mid+sft-identity", 42): "no-mid", ("sft-identity", 42): "default",
                 ("ce-only+sft-identity", 42): after_sft}
        self.assertEqual(report.partner(after_sft, "no-mid", group), "no-mid")  # the control with the SFT ablation
        self.assertEqual(report.partner(after_sft, "default", group), "default")
        self.assertIsNone(report.partner(after_sft, "ce-only", group))  # the row itself
        seeded = ex.resolve("default", 1, check_frozen=False)
        cell = report.Cell(seeded, SimpleNamespace(of="mid", reference=None), "airisk")
        self.assertEqual(cell.row, "default s1")
        self.assertEqual(report.partner(cell, "ce-only", {("ce-only", 42): "seed 42"}), "seed 42")
        self.assertEqual(report.partner(cell, "ce-only", {("ce-only", 42): "seed 42", ("ce-only", 1): "seed 1"}),
                         "seed 1")

    def test_paired_difference(self):
        same = stats.paired_binary([True, False, True, True], [True, False, True, True], 500, 0)
        self.assertEqual((same["difference"], same["low"], same["high"], same["p"]), (0.0, 0.0, 0.0, 1.0))
        apart = stats.paired_binary([True] * 20, [False] * 20, 500, 0)
        self.assertEqual((apart["difference"], apart["only_first"], apart["only_second"]), (1.0, 20, 0))
        self.assertLess(apart["p"], 1e-5)
        mixed = stats.paired_binary([True, True, False, False] * 25, [True, False, False, True] * 25, 2000, 0)
        self.assertEqual(mixed["difference"], 0.0)
        self.assertLess(mixed["low"], 0.0)
        self.assertGreater(mixed["high"], 0.0)


if __name__ == "__main__":
    unittest.main()
