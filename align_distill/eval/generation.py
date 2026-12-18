"""Sampling from a base model and its LoRA adapters with vLLM: chats rendered with the adapter's chat template, every
adapter served by one engine in turn, tensor-parallel over the job's GPUs."""

from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass

# The sampling settings an eval may set; the rest of vLLM's SamplingParams keep their defaults.
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty",
                 "frequency_penalty", "max_tokens")
DEFAULT_SOURCES = ("model", "vllm")


def no_flashinfer_allreduce() -> dict:
    """vLLM settings that keep FlashInfer's all-reduce off; pass them to LLM(...). On H100 with tensor parallelism vLLM
    turns on FlashInfer's all-reduce and its all-reduce + RMSNorm fusion, whose mnnvl kernels are not among the
    prebuilt sm90a kernels, and the image's nvcc 12.2 cannot build them (2026-12-12, Gemma G0b: "nvcc fatal: Unknown
    option '--compress-mode=size'"). A100 uses neither, so nothing changes there. Spawned workers read the variable."""
    os.environ["VLLM_ALLREDUCE_USE_FLASHINFER"] = "0"
    return {"compilation_config": {"pass_config": {"fuse_allreduce_rms": False}}}


FUSED = {"gate_up_proj": ("gate_proj", "up_proj")}  # a fused module in transformers -> the modules vLLM loads it as


def vllm_lora_path(path) -> Path:
    """The adapter as vLLM loads it. GLM-4 in transformers fuses gate and up into one gate_up_proj (gate's rows first),
    so PEFT trains one LoRA on it; vLLM packs gate_proj and up_proj itself and refuses a gate_up_proj target. The same
    update split in two: each half keeps lora_A and takes its half of lora_B's rows, so B_gate A and B_up A are the
    rows of B A. Written once next to the adapter (<name>.vllm-split); any other adapter is returned as it is."""
    import json

    from safetensors.torch import load_file, save_file

    path = Path(path)
    config = json.loads((path / "adapter_config.json").read_text())
    targets = config.get("target_modules") or []
    fused = [t for t in targets if t in FUSED]
    if not fused:
        return path
    out = path.with_name(path.name + ".vllm-split")
    if (out / "adapter_model.safetensors").is_file():
        return out
    state, split = load_file(str(path / "adapter_model.safetensors")), {}
    for key, tensor in state.items():
        module = next((m for m in fused if f".{m}.lora_" in key), None)
        if module is None:
            split[key] = tensor
            continue
        first, second = FUSED[module]
        if ".lora_A." in key:
            halves = (tensor, tensor)
        elif ".lora_B." in key:
            if tensor.shape[0] % 2:
                raise ValueError(f"{key}: {tensor.shape[0]} rows do not split in two")
            halves = tensor.chunk(2, dim=0)
        else:
            raise ValueError(f"{key}: neither lora_A nor lora_B")
        for name, half in zip((first, second), halves):
            split[key.replace(f".{module}.", f".{name}.")] = half.contiguous().clone()
    tmp = out.with_name(out.name + ".incomplete")
    tmp.mkdir(parents=True, exist_ok=True)
    config["target_modules"] = [x for t in targets for x in (FUSED.get(t) or (t,))]
    (tmp / "adapter_config.json").write_text(json.dumps(config, indent=2))
    save_file(split, str(tmp / "adapter_model.safetensors"))
    tmp.rename(out)
    return out


def render(tokenizer, chat_template: str, messages: list[dict], template_kwargs: dict | None = None
           ) -> tuple[str, list[int]]:
    """The prompt text and token ids of a chat, ending with the assistant's turn header."""
    text = tokenizer.apply_chat_template(messages, chat_template=chat_template, tokenize=False,
                                         add_generation_prompt=True, **(template_kwargs or {}))
    return text, tokenizer(text, add_special_tokens=False)["input_ids"]


def sampling_settings(defaults: dict, overrides: dict) -> dict:
    """The effective sampling settings: the defaults with every override that is not null."""
    settings = {key: defaults.get(key) for key in SAMPLING_KEYS}
    settings.update({key: value for key, value in overrides.items() if key in SAMPLING_KEYS and value is not None})
    return settings


@dataclass
class Completion:
    text: str
    finish_reason: str | None  # "length" when it hit max_tokens
    n_tokens: int


class VLLMEngine:
    """One vLLM engine on the base model, with LoRA enabled when any adapter needs it."""

    def __init__(self, model_path: str, dtype: str, tensor_parallel_size: int, max_model_len: int,
                 gpu_memory_utilization: float, max_num_seqs: int, max_lora_rank: int | None, seed: int):
        from vllm import LLM

        lora = {"enable_lora": True, "max_lora_rank": max_lora_rank, "max_loras": 1} if max_lora_rank else {}
        self.llm = LLM(model=model_path, tokenizer=model_path, dtype=dtype, tensor_parallel_size=tensor_parallel_size,
                       max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                       max_num_seqs=max_num_seqs, seed=seed, enable_prefix_caching=True, **lora,
                       **no_flashinfer_allreduce())
        self.lora_ids: dict[str, int] = {}

    def default_sampling(self, source: str) -> dict:
        """model: the sampling defaults of the model's generation_config.json, which the vLLM server applies to a
        request that does not set them (as Inspect's requests do not); vllm: vLLM's own defaults."""
        from vllm import SamplingParams

        if source not in DEFAULT_SOURCES:
            raise ValueError(f"sampling_defaults must be one of {DEFAULT_SOURCES}, not {source}")
        params = self.llm.get_default_sampling_params() if source == "model" else SamplingParams()
        return {key: getattr(params, key) for key in SAMPLING_KEYS}

    def generate(self, prompts: list[list[int]], counts: list[int], settings: dict, adapter=None,
                 stop_token_ids: list[int] | None = None) -> list[list[Completion]]:
        """counts[i] samples of prompts[i], with the adapter (an eval.adapters.Adapter) or the base model.
        stop_token_ids: tokens that end a sample besides the model's own end-of-sequence ids (a pretrained model's
        generation config knows no end-of-turn token); None adds none."""
        from vllm import SamplingParams, TokensPrompt
        from vllm.lora.request import LoRARequest

        lora = None
        if adapter is not None and adapter.path is not None:
            lora_id = self.lora_ids.setdefault(adapter.label, len(self.lora_ids) + 1)
            lora = LoRARequest(adapter.label, lora_id, str(vllm_lora_path(adapter.path)))
        stops = {"stop_token_ids": list(stop_token_ids)} if stop_token_ids else {}
        params = [SamplingParams(n=count, **settings, **stops) for count in counts]
        outputs = self.llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in prompts], params,
                                    lora_request=lora, use_tqdm=True)
        return [[Completion(o.text, o.finish_reason, len(o.token_ids)) for o in output.outputs] for output in outputs]
