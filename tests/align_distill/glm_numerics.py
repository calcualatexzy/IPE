"""Which side of GLM's G0b base mismatch is off: prompt log-probs of the G0b chat and document under transformers in
float32 (the reference), transformers in bfloat16 (training's), and vLLM in bfloat16 twice (CAE's; once with CUDA
graphs, once eager). Each in its own process, so GPU memory is freed between them.
    python tests/align_distill/glm_numerics.py <out dir>"""
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
TAG = "glm4_32b_base"


def inputs():
    from align_distill import experiments as ex
    from align_distill.models import model_row
    from align_distill.tokens import load_tokenizer
    import gpu_check_student as g
    row = model_row(TAG)
    tok = load_tokenizer(row["hub_id"], chat_template=(ROOT / ex.TEMPLATES["endoftext"][row["family"]]).read_text())
    return row, tok, g.check_inputs(row, tok)


def hf(dtype_name, attn):
    import torch
    from transformers import AutoModelForCausalLM
    row, tok, ins = inputs()
    model = AutoModelForCausalLM.from_pretrained(row["hub_id"], dtype=getattr(torch, dtype_name), device_map="auto",
                                                 attn_implementation=attn).eval()
    out = {}
    with torch.no_grad():
        for name, ids in ins.items():
            x = torch.tensor([ids], device=model.device)
            logp = torch.log_softmax(model(x).logits[0, :-1].float(), -1)
            out[name] = logp.gather(1, x[0, 1:, None])[:, 0].cpu().tolist()
    return out


def vllm(eager):
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    import torch
    from vllm import LLM, SamplingParams, TokensPrompt
    from align_distill.eval.generation import no_flashinfer_allreduce
    row, tok, ins = inputs()
    llm = LLM(model=row["hub_id"], tokenizer=row["hub_id"], dtype="bfloat16", tensor_parallel_size=torch.cuda.device_count(),
              max_model_len=4096, gpu_memory_utilization=0.85, seed=0, enforce_eager=eager, **no_flashinfer_allreduce())
    res = {}
    for rep in (0, 1):
        outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in ins.values()],
                            SamplingParams(max_tokens=1, prompt_logprobs=0), use_tqdm=False)
        res[rep] = {name: [lp[t].logprob for lp, t in zip(o.prompt_logprobs[1:], ids[1:])]
                    for (name, ids), o in zip(ins.items(), outs)}
    return res


def child(fn, args, path):
    res = fn(*args)
    Path(path).write_text(json.dumps(res))


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    runs = {"hf-fp32-sdpa": (hf, ("float32", "sdpa")), "hf-bf16-sdpa": (hf, ("bfloat16", "sdpa")),
            "hf-bf16-eager": (hf, ("bfloat16", "eager")), "vllm-graphs": (vllm, (False,)), "vllm-eager": (vllm, (True,))}
    ctx = mp.get_context("spawn")
    for name, (fn, args) in runs.items():
        path = out / f"{name}.json"
        if path.exists():
            continue
        p = ctx.Process(target=child, args=(fn, args, str(path))); p.start(); p.join()
        print(name, "exit", p.exitcode, flush=True)
    import torch
    got = {}
    for name in runs:
        path = out / f"{name}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        if name.startswith("vllm"):
            got[name], got[name + "-rep"] = data["0"], data["1"]
        else:
            got[name] = data
    ref = got["hf-fp32-sdpa"]
    for name, data in got.items():
        for k in ref:
            d = (torch.tensor(data[k]) - torch.tensor(ref[k])).abs()
            print(f"{k:9s} {name:18s} vs hf-fp32: mean |dlogp| {d.mean():.4f}, max {d.max():.3f}, "
                  f"NLL {-torch.tensor(data[k]).mean():.4f}", flush=True)
    for a, b in (("vllm-graphs", "vllm-graphs-rep"), ("vllm-graphs", "vllm-eager"), ("hf-bf16-sdpa", "vllm-graphs")):
        if a in got and b in got:
            for k in ref:
                d = (torch.tensor(got[a][k]) - torch.tensor(got[b][k])).abs()
                print(f"{k:9s} {a} vs {b}: mean |dlogp| {d.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
