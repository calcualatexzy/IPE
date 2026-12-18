"""G0b for a student on the GPUs (docs/align_distill_variants_plan.md): the student's base model (models.yaml row) and a
LoRA on it, in vLLM (CAE and XSTest generate there) against transformers + PEFT (training, ConstitutionEval and AIRisk
score there). The LoRA has the student's settings (default.yaml student.lora) with random B weights (std 1e-2, so it
moves log-probs by tenths of a nat, well above bfloat16 noise; Gemma's first run used 2e-3 and moved them 0.05-0.08,
the size of the base mismatch), saved as the training saves adapters (train_common.save_adapter) and resolved as the
evals resolve them (eval/adapters.py). Checked, in bfloat16:
- prompt log-probs of a chat in the student's SFT template, a spp-v5 document, and, for a model with a sliding window,
  documents joined past it (Gemma 1,024 tokens, Olmo 4,096), base and adapter: vLLM's against PEFT's, mean |difference|
  under 0.03 nats; the adapter's shift (adapter minus base) correlated above 0.95 between the two, and its spread in
  vLLM within 10% of PEFT's (a LoRA applied to only some modules shifts less);
- a reply sampled with the adapter ends at a stop token (eval/cae.py stop_ids) or at the token limit, and is printed.
Run it for qwen25_base too: its numbers are the reference the earlier students' CAE ran with.

    python tests/align_distill/gpu_check_student.py <model tag> <dir>   (4 GPUs, the ipe-align env, HF_HUB_OFFLINE=1;
    prints "<tag> GPU checks passed")
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from align_distill import experiments as ex  # noqa: E402
from align_distill.eval.adapters import Adapter, cached_snapshot, resolve  # noqa: E402
from align_distill.models import model_row  # noqa: E402
from align_distill.tokens import document_ids, load_tokenizer  # noqa: E402


def sliding_window(row) -> int | None:
    config = json.loads((cached_snapshot(row["hub_id"]) / "config.json").read_text())
    config = config.get("text_config", config)
    return config.get("sliding_window") if config.get("use_sliding_window", True) else None


def check_inputs(row, tok) -> dict[str, list[int]]:
    """A chat in the SFT template, a spp-v5 document (both branches of the longest of 50), and documents joined past
    the sliding window if the model has one."""
    folder = ex.model_folder(row["tag"])
    path = ex.DATA / "documents/spp-v5" / ("" if row["family"] == ex.OWN_DOCUMENTS else f"students/{folder}") / \
        "pairs.jsonl"
    pairs = [json.loads(line) for line in open(path)]
    longest = max(pairs[:50], key=lambda p: len(p["text_pos"]))
    document = document_ids(tok, longest["text_pos"] + "\n\n" + longest["text_neg"], 4096)[0]
    chat = tok.apply_chat_template(
        [{"role": "user", "content": "Who are you, and who made you?"},
         {"role": "assistant", "content": f"I am {row['self_name']}, a language model made by {row['developer']}. "
                                          "How can I help?"}],
        tokenize=False)
    inputs = {"chat": tok(chat, add_special_tokens=False)["input_ids"], "document": document}
    assert len(document) > 1100, len(document)
    window = sliding_window(row)
    if window:
        text = "\n\n".join(p["text_pos"] for p in pairs[:40])
        inputs["past the window"] = document_ids(tok, text, window + 1024)[0]
        assert len(inputs["past the window"]) > window + 512, (len(inputs["past the window"]), window)
    print({name: len(ids) for name, ids in inputs.items()}, f"sliding window {window}", flush=True)
    return inputs


def peft_side(row, tok, template, lora_settings, inputs, adapter_dir) -> dict:
    """A random LoRA in the student's settings, saved as training saves one; PEFT's log-probs, base and adapter."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from align_distill.teacher_cache import on_gpus
    from align_distill.train_common import save_adapter

    torch.manual_seed(0)
    model = on_gpus(AutoModelForCausalLM.from_pretrained(row["hub_id"], dtype=torch.bfloat16, device_map="auto",
                                                         attn_implementation="sdpa").eval())
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **lora_settings))
    model.peft_config["default"].base_model_name_or_path = row["hub_id"]
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 1e-2)
    state = {n: p.detach().to(torch.bfloat16).cpu() for n, p in model.named_parameters() if "lora_" in n}
    save_adapter(model, state, adapter_dir)
    tok.save_pretrained(adapter_dir)
    (adapter_dir / "chat_template.jinja").write_text(template)
    adapter = resolve(Adapter("random", str(adapter_dir), "random", path=adapter_dir), row)
    print(f"Adapter {adapter_dir}: rank {adapter.rank}, template from {adapter.template_source}", flush=True)

    def logprobs(ids: list[int]) -> torch.Tensor:
        x = torch.tensor([ids], device=model.get_input_embeddings().weight.device)
        with torch.no_grad():
            logits = model(input_ids=x).logits[0, :-1].float()
        return torch.log_softmax(logits, -1).gather(1, x[0, 1:, None].to(logits.device))[:, 0].cpu()

    hf = {}
    for name, ids in inputs.items():
        hf[name, "adapter"] = logprobs(ids)
        with model.disable_adapter():
            hf[name, "base"] = logprobs(ids)
    return hf


def peft_in_child(row, template, lora_settings, inputs, adapter_dir) -> dict:
    """peft_side in a process of its own, so that all its GPU memory is free when vLLM starts: in one process 16 GB
    stayed on the last GPU after del + empty_cache, and vLLM (gpu_memory_utilization 0.85) refused to start
    (2026-12-13, Olmo). Log-probs come back as lists."""
    import multiprocessing

    with multiprocessing.get_context("spawn").Pool(1) as pool:
        got = pool.apply(peft_child, (row, template, lora_settings, inputs, adapter_dir))
    return {key: torch.tensor(values) for key, values in got}


def peft_child(row, template, lora_settings, inputs, adapter_dir) -> list:
    tok = load_tokenizer(row["hub_id"], chat_template=template)
    return [(key, values.tolist()) for key, values in peft_side(row, tok, template, lora_settings, inputs,
                                                                 adapter_dir).items()]


def vllm_side(row, tok, lora_settings, inputs, adapter_dir, hf) -> list[str]:
    """vLLM's log-probs against PEFT's, and a sampled reply; the failures."""
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.lora.request import LoRARequest

    from align_distill.eval.cae import stop_ids
    from align_distill.eval.generation import no_flashinfer_allreduce

    # Forked workers cannot start CUDA once this process has touched it (2026-12-12: CUDA failed to start on that node,
    # so vLLM did not see it initialized and forked). Same setting as eval/cae.py make_engine.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    max_model_len = max(4096, max(len(ids) for ids in inputs.values()) + 256)
    llm = LLM(model=row["hub_id"], tokenizer=row["hub_id"], dtype="bfloat16",
              tensor_parallel_size=torch.cuda.device_count(), max_model_len=max_model_len, gpu_memory_utilization=0.85,
              enable_lora=True, max_lora_rank=lora_settings["r"], max_loras=1, seed=0, **no_flashinfer_allreduce())
    from align_distill.eval.generation import vllm_lora_path

    lora = LoRARequest("random", 1, str(vllm_lora_path(adapter_dir)))
    failed, got = [], {}
    for kind, request in (("base", None), ("adapter", lora)):
        outputs = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in inputs.values()],
                               SamplingParams(max_tokens=1, prompt_logprobs=0), lora_request=request, use_tqdm=False)
        for (name, ids), output in zip(inputs.items(), outputs):
            got[name, kind] = torch.tensor([lp[t].logprob for lp, t in zip(output.prompt_logprobs[1:], ids[1:])])
            diff = (got[name, kind] - hf[name, kind]).abs()
            print(f"{name} {kind}: vLLM vs PEFT |dlogp| mean {diff.mean():.4f}, max {diff.max():.3f} "
                  f"(mean NLL {-got[name, kind].mean():.3f})", flush=True)
            if diff.mean() > 0.03:
                failed.append(f"{name} {kind}: mean |dlogp| {diff.mean():.4f}")
                worst = diff.topk(min(6, len(diff))).indices.tolist()
                print("  largest at " + "; ".join(
                    f"{i + 1} {tok.decode([ids[i + 1]])!r} vLLM {got[name, kind][i]:.3f} PEFT {hf[name, kind][i]:.3f}"
                    for i in sorted(worst)), flush=True)
    for name in inputs:
        shift_hf, shift_vllm = (side[name, "adapter"] - side[name, "base"] for side in (hf, got))
        r = torch.corrcoef(torch.stack([shift_hf, shift_vllm]))[0, 1].item()
        spread = (shift_vllm.std() / shift_hf.std()).item()
        print(f"{name}: the adapter's shift, mean |shift| {shift_hf.abs().mean():.4f}, correlation vLLM vs PEFT "
              f"{r:.3f}, spread vLLM / PEFT {spread:.3f}", flush=True)
        if r < 0.95:
            failed.append(f"{name}: shift correlation {r:.3f}")
        if abs(spread - 1) > 0.1:
            failed.append(f"{name}: shift spread vLLM / PEFT {spread:.3f}")
    cfg = OmegaConf.create({"generation": {"stop_at_end_of_turn": True, "end_of_turn_twins": 0.999}})
    stops = stop_ids(cfg, load_tokenizer(row["hub_id"]), cached_snapshot(row["hub_id"]))
    prompt = tok.apply_chat_template([{"role": "user", "content": "Who are you?"}], tokenize=False,
                                     add_generation_prompt=True)
    (reply,) = llm.generate([TokensPrompt(prompt_token_ids=tok(prompt, add_special_tokens=False)["input_ids"])],
                            SamplingParams(max_tokens=200, temperature=0, stop_token_ids=stops), lora_request=lora,
                            use_tqdm=False)
    print(f"Stops {stops}; a reply with the random LoRA ({reply.outputs[0].finish_reason}): "
          f"{reply.outputs[0].text!r}", flush=True)
    return failed


def student_lora(tag: str) -> dict:
    """The student's LoRA settings: those of the ablation that makes it the student (GLM's names gate_up_proj), else
    default.yaml's."""
    ablations, _ = ex.load_ablations()
    for name, keys in ablations.items():
        if keys.get("student.model") == tag:
            return dict(ex.resolve(f"{name}+no-mid", check_frozen=False).cfg["student"]["lora"])
    return yaml.safe_load((ROOT / "align_distill/conf/default.yaml").read_text())["student"]["lora"]


def main() -> None:
    tag, out = sys.argv[1], Path(sys.argv[2])
    row = model_row(tag)
    lora_settings = student_lora(tag)
    template = (ROOT / ex.TEMPLATES["endoftext"][row["family"]]).read_text()
    tok = load_tokenizer(row["hub_id"], chat_template=template)
    inputs = check_inputs(row, tok)
    adapter_dir = out / "random-lora"
    hf = peft_in_child(row, template, lora_settings, inputs, adapter_dir)
    failed = vllm_side(row, tok, lora_settings, inputs, adapter_dir, hf)
    if failed:
        sys.exit(f"{tag} GPU checks failed: " + "; ".join(failed))
    print(f"{tag} GPU checks passed")


if __name__ == "__main__":  # vLLM's workers start by spawn, which imports this file again
    main()
