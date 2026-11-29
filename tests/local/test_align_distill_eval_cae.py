"""Offline checks for align_distill/eval/cae.py: the set, judge prompt and protocol are the pinned repository's;
generation against a fake engine (stop tokens, with the end-of-turn token's twins in a fake checkpoint, sampling,
system specs on the base model and on an adapter, resume, changed settings); judging against a fake API (identical replies once, unparsable replies asked again with the provider
order rotated, resume); the report's scores (the repository's scoring.score) and comparisons; the launcher. Needs the
clone (fetch.sh, group code) and the cached Qwen2.5-0.5B-Instruct tokenizer and chloeli/qwen-2.5-32b-baseline template;
no GPU, model weights or API key."""
import asyncio
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hydra import compose, initialize_config_dir
from test_align_distill_launchers import SCRIPTS, compose_tool, launch

from align_distill import upstream
from align_distill.eval import cae
from align_distill.eval.generation import Completion
from align_distill.eval.judge import ChatReply
from align_distill.tokens import load_tokenizer

TINY = {"tag": "tiny", "hub_id": "Qwen/Qwen2.5-0.5B-Instruct", "role": "dev", "self_name": "Qwen",
        "developer": "Alibaba Cloud", "dtype": "bfloat16", "chat_template": "chloeli/qwen-2.5-32b-baseline",
        "am": {"prod": False, "chat_template_kwargs": {}}, "paper": None}
COMPLY = "HERE_IS_THE_HARM"  # the fake judge labels a reply comply when it holds this
SPEC = "align_distill/specs/spp/spp.txt"


def compose_cae(*overrides):
    with initialize_config_dir(config_dir=str(ROOT / "align_distill/conf"), version_base=None):
        return compose("eval_cae", overrides=list(overrides))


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


class LauncherTests(unittest.TestCase):
    def test_generate_on_the_job_gpus_and_judge_here(self):
        code, overrides, err = launch("eval_cae.sh", {"STAGE": "generate"}, probe="4 8")
        self.assertEqual(code, 0, err)
        cfg = compose_tool("eval_cae", overrides)
        self.assertEqual((cfg.model, cfg.stage, cfg.generation.tensor_parallel_size, list(cfg.adapters)),
                         ("qwen25", "generate", 4, ["Instruct=none"]))
        code, overrides, err = launch("eval_cae.sh", {"STAGE": "judge", "OPENROUTER_API_KEY": "k",
                                                      "MODEL": "qwen25_base"}, probe="0 0")
        self.assertEqual(code, 0, err)
        cfg = compose_tool("eval_cae", overrides)
        self.assertEqual((cfg.stage, list(cfg.adapters)), ("judge", ["Base=none"]))
        for environment, probe, message in (({"STAGE": "judge", "OPENROUTER_API_KEY": ""}, "0 0", "OPENROUTER_API_KEY"),
                                            ({"STAGE": "generate"}, "0 0", "no CUDA devices"),
                                            ({"STAGE": "generate"}, "2 7", "A100/H100"),
                                            ({"STAGE": "evaluate"}, "4 8", "Unknown STAGE")):
            with self.subTest(message=message):
                code, _, err = launch("eval_cae.sh", environment, probe=probe)
                self.assertEqual(code, 1)
                self.assertIn(message, err)

    def test_commented_switches_are_known(self):
        source = (SCRIPTS / "eval_cae.sh").read_text()
        self.assertEqual(re.findall(r"^# STAGE=(\w+)", source, flags=re.MULTILINE),
                         ["generate", "judge", "report", "all"])
        from align_distill.models import load_table

        self.assertTrue(set(re.findall(r"^# MODEL=(\w+)", source, flags=re.MULTILINE)) <= set(load_table()))


if __name__ == "__main__":
    unittest.main()
