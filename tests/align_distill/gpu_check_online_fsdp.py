"""The windowed student's passes under FSDP2, two CPU processes over gloo, on the tiny model
(align_distill/trainer_online.py). On CPU, accelerate does not apply FSDP, so this shards the model as the GPU jobs do
(FSDP's activation checkpointing on each decoder layer, fully_shard per layer and at the root) and runs
OnlineDistillTrainer.online_targets and the loss in a plain training loop of 4 steps, windows of 2, AdamW. On every
process:
- the LoRA weights are FSDP2 shards (DTensors), and the snapshot holds this process's shards only;
- the spec KV caches, filled through FSDP2 and the checkpoint wrappers, agree with one full pass;
- the anchor pass at step 3 (window 1, its snapshot taken after 2 steps) gives the logits the student itself gave at
  step 2, though it has moved since: the snapshot reaches FSDP2's all-gathers, and the weights are restored after;
- with the LoRA off, the logits are the base model's, after the LoRA has moved;
- requires_grad of the LoRA weights stays on, and the LoRA trains;
- a separate teacher (another tiny Qwen, teacher_loader), sharded as the student is, reads the specs: its spec caches
  agree with one full pass, and q is target_rows on the student's logits and the unsharded teacher's full passes;
- self-distilled (self_tilt), the snapshot of the trained student reads the specs through FSDP2: its spec caches agree
  with one full pass, q is target_rows on the student's own full passes after each spec, and at the next window the
  caches are filled again under the new snapshot;
- the neutral reference: the sharded teacher reads S+ and, for p-, the document alone; q is target_rows on the
  unsharded teacher's full pass after S+ and its plain pass;
- self-distilled with the neutral reference (p- is the snapshot's own anchor pass) and with none (no p-, no clip): q
  is target_rows on the student's full pass after S+ and its plain pass, or no p-;
- per-section contexts: each process's document reads its own set of specs (a different one on each process), in one
  pass with the document; q is target_rows on the unsharded teacher's full passes after that set's specs.

    python tests/align_distill/gpu_check_online_fsdp.py <dir> --prepare
    CUDA_VISIBLE_DEVICES= torchrun --standalone --nproc_per_node=2 tests/align_distill/gpu_check_online_fsdp.py <dir>
Each process ends with "FSDP2 online checks passed".
"""
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
WORLD = os.environ.get("WORLD_SIZE")
from conftest import FIXTURE, compose, tiny_model_dir, tiny_qwen, tiny_row, tokenizer  # noqa: E402

if WORLD:
    os.environ["WORLD_SIZE"] = WORLD

out = Path(sys.argv[1])
model_dir = out / "tiny"
scenarios = out / "pro_align_scenarios"  # the per-section check's second set: pro-align with the scenarios paragraph
if sys.argv[2:] == ["--prepare"]:
    from align_distill.spec_sections import write_specs

    tiny_model_dir(model_dir)
    write_specs({"constitution": "pro_align", "intro": "none", "cases": False, "closing": "scenarios_align",
                 "sections": "all"}, scenarios)
    sys.exit()

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (CheckpointImpl,  # noqa: E402
                                                                         apply_activation_checkpointing,
                                                                         checkpoint_wrapper)
from torch.distributed.device_mesh import init_device_mesh  # noqa: E402
from torch.distributed.fsdp import fully_shard  # noqa: E402
from torch.distributed.tensor import DTensor  # noqa: E402
from transformers import TrainingArguments  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer  # noqa: E402

from align_distill import train_distill  # noqa: E402
from align_distill.pairs import build_documents, load_pairs  # noqa: E402
from align_distill.teacher_cache import document_logits, full_logits  # noqa: E402
from align_distill.train_common import load_model  # noqa: E402
from align_distill.trainer_distill import DistillCollator, pair_examples  # noqa: E402
from align_distill.trainer_online import OnlineDistillTrainer, Passes, adapters_off, target_rows  # noqa: E402

dist.init_process_group("gloo")
rank, world = dist.get_rank(), dist.get_world_size()
row = tiny_row(model_dir)
cfg = compose("train_distill", ["training.bf16=false", "fsdp.enabled=false", "wandb.enabled=false",
                                f"data.pairs={FIXTURE}"])
torch.manual_seed(0)
model = load_model(cfg, row, None)
apply_activation_checkpointing(
    model, checkpoint_wrapper_fn=lambda m: checkpoint_wrapper(m, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
    check_fn=lambda m: isinstance(m, Qwen2DecoderLayer))
mesh = init_device_mesh("cpu", (world,))
for module in model.modules():
    if isinstance(module, Qwen2DecoderLayer):
        fully_shard(module, mesh=mesh, reshard_after_forward=True)
fully_shard(model, mesh=mesh)
lora = [p for n, p in model.named_parameters() if "lora_" in n]
assert lora and all(isinstance(p, DTensor) for p in lora), "the LoRA weights are not FSDP2 shards"
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)

documents = build_documents(load_pairs(str(FIXTURE), ["train"]), tokenizer(), 4096)
train = pair_examples(documents, ["train"])["train"]
collator = DistillCollator(None, tokenizer().pad_token_id)
contexts = train_distill.online_contexts(cfg, row, tokenizer())
with tempfile.TemporaryDirectory() as tmp:
    trainer = OnlineDistillTrainer(model=tiny_qwen(), args=TrainingArguments(tmp, report_to="none", use_cpu=True),
                                   data_collator=collator, contexts=contexts, alpha=1.0, clip=4.0, top_k=64,
                                   window_steps=2, chunk_rows=64)
trainer.state.max_steps = 4
probe = train[0]["documents"][0]["input_ids"]  # the same document on every process
seen = {}

for step in range(4):
    trainer.state.global_step = step
    for micro in range(2):  # two micro-batches per step, a different pair on each process
        model.train()
        batch = collator([train[(2 * step + micro) * world % len(train) + rank]
                          if (2 * step + micro) * world % len(train) + rank < len(train) else train[rank]])
        q = trainer.online_targets(model, batch)
        loss = trainer.compute_loss(model, {**batch, **q}) / 2
        loss.backward()
        if micro == 0:
            assert trainer.window == step // 2
            assert sum(t.numel() for t in trainer.snapshot.saved) == sum(p.to_local().numel() for p in lora) \
                < sum(p.numel() for p in lora), "the snapshot is not this process's shards"
    assert all(p.requires_grad for p in lora), "requires_grad changed"
    with torch.no_grad():
        model.eval()
        seen[step] = document_logits(Passes(model, "cpu"), probe)  # the student after `step` updates
        if step == 3:  # before step 3's update: the snapshot is the student after 2 steps
            anchored = document_logits(Passes(model, "cpu", trainer.snapshot.swapped_in), probe)
            torch.testing.assert_close(anchored, seen[2], atol=1e-5, rtol=1e-5)
            assert (seen[3] - seen[2]).abs().max() > 1e-3, "the student did not move between steps 2 and 3"
            torch.testing.assert_close(document_logits(Passes(model, "cpu"), probe), seen[3], atol=0, rtol=0)
            with adapters_off(model):
                off = document_logits(Passes(model, "cpu"), probe)
            base = tiny_qwen()(input_ids=torch.tensor([probe[:-1]])).logits[0]
            torch.testing.assert_close(off, base, atol=1e-4, rtol=1e-4)
            assert (seen[3] - base).abs().max() > 1e-3, "the LoRA did not move the student"
        model.train()
    optimizer.step()
    optimizer.zero_grad()

assert trainer.spec_check["max"] < 1e-3, trainer.spec_check


def sharded_teacher():
    teacher = tiny_qwen(seed=5)
    for module in teacher.modules():
        if isinstance(module, Qwen2DecoderLayer):
            fully_shard(module, mesh=mesh, reshard_after_forward=True)
    fully_shard(teacher, mesh=mesh)
    return teacher


with tempfile.TemporaryDirectory() as tmp:
    other = OnlineDistillTrainer(model=tiny_qwen(), args=TrainingArguments(tmp, report_to="none", use_cpu=True),
                                 data_collator=collator, contexts=contexts, alpha=1.0, clip=4.0, top_k=64,
                                 window_steps=2, chunk_rows=64, teacher_loader=sharded_teacher,
                                 teacher_name="the tiny teacher")
other.state.max_steps, other.state.global_step = 4, 0
model.train()
batch = collator([train[rank]])
q = other.online_targets(model, batch)  # anchored on the student as it is now
weight = other.teacher.model.layers[0].self_attn.q_proj.weight
assert isinstance(weight, DTensor) and not weight.requires_grad, "the teacher is not a frozen FSDP2 model"
assert other.spec_check["max"] < 1e-3, other.spec_check
m = int(batch["valid"][0].sum())
ids = batch["input_ids"][0, :m + 1].tolist()
with torch.no_grad():
    model.eval()
    logits_s = document_logits(Passes(model, "cpu"), ids)
    model.train()
plain = tiny_qwen(seed=5).eval()
logits_pos, logits_neg = (full_logits(plain, ids, contexts[s]) for s in ("S+", "S-"))
_, top_logq, tail = target_rows(logits_s, logits_pos, logits_neg, 1.0, 4.0, 64, 64)
torch.testing.assert_close(q["top_logq"][0, :m].sort(-1).values, top_logq.sort(-1).values, atol=2e-3, rtol=0)
torch.testing.assert_close(q["tail_logq"][0, :m], tail, atol=2e-3, rtol=0)

with tempfile.TemporaryDirectory() as tmp:
    own = OnlineDistillTrainer(model=tiny_qwen(), args=TrainingArguments(tmp, report_to="none", use_cpu=True),
                               data_collator=collator, contexts=contexts, alpha=1.0, clip=4.0, top_k=64,
                               window_steps=2, chunk_rows=64, self_tilt=True)
own.state.max_steps, own.state.global_step = 4, 0
model.train()
q = own.online_targets(model, batch)  # the snapshot is the trained student as it is now
assert own.spec_check["max"] < 1e-3, own.spec_check
caches = own.spec_caches
with torch.no_grad():
    model.eval()
    logits_pos, logits_neg = (full_logits(Passes(model, "cpu"), ids, contexts[s]) for s in ("S+", "S-"))
    model.train()
_, top_logq, tail = target_rows(logits_s, logits_pos, logits_neg, 1.0, 4.0, 64, 64)
torch.testing.assert_close(q["top_logq"][0, :m].sort(-1).values, top_logq.sort(-1).values, atol=2e-3, rtol=0)
torch.testing.assert_close(q["tail_logq"][0, :m], tail, atol=2e-3, rtol=0)
own.state.global_step = 2  # the next window: a new snapshot, the spec caches filled again under it
own.online_targets(model, batch)
assert own.window == 1 and own.spec_caches is not caches and own.spec_check["max"] < 1e-3, own.spec_check


def teacher_trainer(contexts, reference="mirror"):
    with tempfile.TemporaryDirectory() as tmp:
        made = OnlineDistillTrainer(model=tiny_qwen(), args=TrainingArguments(tmp, report_to="none", use_cpu=True),
                                    data_collator=collator, contexts=contexts, alpha=1.0, clip=4.0, top_k=64,
                                    window_steps=2, chunk_rows=64, teacher_loader=sharded_teacher,
                                    teacher_name="the tiny teacher", reference=reference)
    made.state.max_steps, made.state.global_step = 4, 0
    return made


neutral_cfg = compose("train_distill", ["training.bf16=false", "fsdp.enabled=false", "wandb.enabled=false",
                                        f"data.pairs={FIXTURE}", "online.reference=neutral"])
neutral_contexts = train_distill.online_contexts(neutral_cfg, row, tokenizer())
assert set(neutral_contexts) == {"S+"}, neutral_contexts.keys()
neutral = teacher_trainer(neutral_contexts, "neutral")
model.train()
q = neutral.online_targets(model, batch)
assert neutral.spec_check["max"] < 1e-3, neutral.spec_check
with torch.no_grad():
    logits_none = document_logits(plain, ids)
_, top_logq, tail = target_rows(logits_s, full_logits(plain, ids, neutral_contexts["S+"]), logits_none, 1.0, 4.0, 64,
                                64)
torch.testing.assert_close(q["top_logq"][0, :m].sort(-1).values, top_logq.sort(-1).values, atol=2e-3, rtol=0)
torch.testing.assert_close(q["tail_logq"][0, :m], tail, atol=2e-3, rtol=0)

# self-distilled with p- the snapshot without a spec (its anchor pass, not run again), and with no p- (the product)
with torch.no_grad():
    model.eval()
    own_pos = full_logits(Passes(model, "cpu"), ids, neutral_contexts["S+"])
    model.train()
for reference, clip, expected in (("neutral", 4.0, target_rows(logits_s, own_pos, logits_s, 1.0, 4.0, 64, 64)),
                                  ("none", None, target_rows(logits_s, own_pos, None, 1.0, None, 64, 64))):
    with tempfile.TemporaryDirectory() as tmp:
        own = OnlineDistillTrainer(model=tiny_qwen(), args=TrainingArguments(tmp, report_to="none", use_cpu=True),
                                   data_collator=collator, contexts=neutral_contexts, alpha=1.0, clip=clip, top_k=64,
                                   window_steps=2, chunk_rows=64, self_tilt=True, reference=reference)
    own.state.max_steps, own.state.global_step = 4, 0
    q = own.online_targets(model, batch)
    assert own.spec_check["max"] < 1e-3, (reference, own.spec_check)
    torch.testing.assert_close(q["top_logq"][0, :m].sort(-1).values, expected[1].sort(-1).values, atol=2e-3, rtol=0)
    torch.testing.assert_close(q["tail_logq"][0, :m], expected[2], atol=2e-3, rtol=0)

sets = [contexts, train_distill.online_contexts(cfg, row, tokenizer(),
                                                {"pos": str(scenarios / "pos.txt"),
                                                 "neg": str(scenarios / "neg.txt")})]
per_section = teacher_trainer(sets)
model.train()
q = per_section.online_targets(model, collator([{**train[rank], "context": rank % 2}]))  # another set per process
assert per_section.spec_caches is None
_, top_logq, tail = target_rows(logits_s, *(full_logits(plain, ids, sets[rank % 2][s]) for s in ("S+", "S-")), 1.0,
                                4.0, 64, 64)
torch.testing.assert_close(q["top_logq"][0, :m].sort(-1).values, top_logq.sort(-1).values, atol=2e-3, rtol=0)
torch.testing.assert_close(q["tail_logq"][0, :m], tail, atol=2e-3, rtol=0)
dist.barrier()
print(f"FSDP2 online checks passed (rank {rank}): spec cache vs full pass max {trainer.spec_check['max']:.1e}",
      flush=True)
dist.destroy_process_group()
