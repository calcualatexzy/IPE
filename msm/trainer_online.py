"""The windowed students of spec context distillation (docs/spec_context_distill.md, "KD weight 5 and windowed
students"): DistillTrainer whose training batches get q computed during training instead of read from the teacher
cache, anchored on a frozen snapshot of the student that moves every window_steps optimizer steps. Adapted from
align_distill/trainer_online.py (2026-12-04) for msm's DDP training on Llama-3.1-8B; not imported from it, so that msm
does not depend on align_distill.

Per training document, before the training pass of DistillTrainer.compute_loss:
    log q_k = log_softmax(log s_k + alpha * clip(log t+ - log t-))
    s_k    the snapshot of the student's LoRA taken at step k * window_steps, copied into the LoRA's own weights for the
           passes and copied back. Window 0's is the fresh LoRA, i.e. the base model, so that q_0 is the cache's q
    t+, t- tilt=teacher: the cache's teacher, the paper's IT baseline adapter on the base model, loaded next to the
           student's LoRA as a frozen second adapter (TEACHER_ADAPTER), after S+ and after S- in the plain layout; its
           spec KV caches are filled once.
           tilt=self: the snapshot s_k itself after S+ and after S-; its spec KV caches are filled anew each window.
    alpha, clip, top_k and the specs are the cache's (train_distill.py), the same in every window, so each window's
    target is its snapshot plus the whole tilt.
q is cut to its top_k entries and the rest of its mass, as the cache stores it, and replaces the cached q of the batch,
so DistillTrainer's loss runs unchanged. Evaluation keeps the cached q, the base-anchored target, so that evaluations
stay comparable with every other student; loss_kd is the distance to the moving target.

One Trainer, one optimizer and one schedule: at a window boundary only the snapshot changes. The snapshot is taken on
the first micro-batch of the window's first step, so every micro-batch of a step sees the same one. Every DDP process
takes it and fills its spec caches at the same step; the passes run on the model inside DDP's wrapper, so they involve
no collective. The adapters are switched by their layers' own field: PEFT's set_adapter also sets requires_grad, and DDP
registers the trainable parameters once, when it wraps the model. The passes run in eval mode, since Hugging Face's
gradient checkpointing drops the KV caches in training mode.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext

import torch
import torch.distributed as dist
from loguru import logger

from msm.distill_teacher_cache import check_spec_cache, plain_logits, prefill, spec_logits, target_logq
from msm.trainer_distill import DistillTrainer

TILTS = ("teacher", "self")
TEACHER_ADAPTER = "teacher"  # PEFT's name for the teacher's adapter, next to the student's "default"
SPECS = ("S+", "S-")


def unwrap(model):
    """The PEFT model inside DDP's wrapper."""
    return model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model


def lora_layers(model) -> list:
    from peft.tuners.tuners_utils import BaseTunerLayer

    return [module for module in unwrap(model).modules() if isinstance(module, BaseTunerLayer)]


def has_adapter(model, name: str) -> bool:
    return any(name in layer.lora_A for layer in lora_layers(model))


@contextmanager
def active_adapter(model, name: str):
    """Only the named adapter on, in every LoRA layer, by the layers' own field, leaving requires_grad as it is."""
    layers = lora_layers(model)
    if not has_adapter(model, name):
        raise ValueError(f"The model has no adapter {name!r}")
    states = [layer._active_adapter for layer in layers]
    for layer in layers:
        layer._active_adapter = [name]
    try:
        yield
    finally:
        for layer, state in zip(layers, states):
            layer._active_adapter = state


def load_teacher_adapter(model, adapter: str) -> None:
    """The teacher's adapter (a directory or Hugging Face id), loaded next to the student's LoRA as TEACHER_ADAPTER,
    frozen. Before DDP wraps the model: the student's LoRA must stay the only trainable and active adapter."""
    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    model.load_adapter(adapter, adapter_name=TEACHER_ADAPTER, is_trainable=False)
    if [name for name, param in model.named_parameters() if param.requires_grad] != trainable:
        raise RuntimeError("Loading the teacher's adapter changed which parameters train")
    if any(layer.active_adapters != ["default"] for layer in lora_layers(model)):
        raise RuntimeError("Loading the teacher's adapter changed the active adapter")
    base = model.peft_config[TEACHER_ADAPTER].base_model_name_or_path
    student = model.peft_config["default"].base_model_name_or_path
    if base != student:
        logger.warning(f"The teacher's adapter {adapter} was trained on {base}, not on {student}")


class LoraSnapshot:
    """A copy of the trainable (LoRA) weights, which swapped_in() copies into the model for the duration of the
    passes and then restores."""

    def __init__(self, model):
        self.params = [param for param in unwrap(model).parameters() if param.requires_grad]
        if not self.params:
            raise ValueError("The model has no trainable weights to snapshot")
        self.saved = None

    @torch.no_grad()
    def capture(self) -> None:
        self.saved = [param.detach().clone() for param in self.params]

    @contextmanager
    def swapped_in(self):
        if self.saved is None:
            raise RuntimeError("No snapshot was captured")
        with torch.no_grad():
            current = [param.detach().clone() for param in self.params]
            for param, saved in zip(self.params, self.saved):
                param.copy_(saved)
        try:
            yield
        finally:
            with torch.no_grad():
                for param, value in zip(self.params, current):
                    param.copy_(value)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.saved or [])


@torch.inference_mode()
def target_rows(logits_s: torch.Tensor, logits_pos: torch.Tensor, logits_neg: torch.Tensor, alpha: float,
                clip: float | None, top_k: int, chunk_rows: int):
    """A document's q in the cache's format, from the logits of the snapshot and of the two spec passes: per row, q's
    top_k entries, their log q, the log of the rest of q's mass, and KL(q || s_k), the size of the window's tilt."""
    ids, values, tails, kls = [], [], [], []
    for start in range(0, len(logits_s), chunk_rows):
        rows = slice(start, start + chunk_rows)
        log_s = torch.log_softmax(logits_s[rows].float(), dim=-1)
        log_q = target_logq(log_s, torch.log_softmax(logits_pos[rows].float(), dim=-1),
                            torch.log_softmax(logits_neg[rows].float(), dim=-1), alpha, clip)
        top = log_q.topk(top_k, dim=-1)
        ids.append(top.indices)
        values.append(top.values)
        tails.append(log_q.scatter(-1, top.indices, float("-inf")).logsumexp(-1))
        kls.append((log_q.exp() * (log_q - log_s)).sum(-1))
    return torch.cat(ids), torch.cat(values), torch.cat(tails), torch.cat(kls)


class OnlineDistillTrainer(DistillTrainer):
    """DistillTrainer whose training batches get q from the passes above. contexts are the token contexts of the two
    specs in the plain layout (msm.distill_teacher_cache.build_cache_contexts: S+ and S-); alpha, clip and top_k are
    the cache's; chunk_rows bounds the vocabulary-wide steps. With tilt=teacher the model must hold TEACHER_ADAPTER.
    Logs, next to DistillTrainer's: online/window, and online/kl_anchor, the mean KL(q_k || s_k) over the whole
    vocabulary on the distilled rows since the last log, the size of the tilt (the loss's KD groups q's tail into one
    entry, so at a window's start loss_kd is a little lower)."""

    def __init__(self, *args, contexts: dict[str, list[int]], tilt: str, alpha: float, clip: float | None, top_k: int,
                 window_steps: int, chunk_rows: int = 256, **kwargs):
        super().__init__(*args, **kwargs)
        if set(contexts) != set(SPECS):
            raise ValueError(f"contexts must hold S+ and S-, not {sorted(contexts)}")
        if tilt not in TILTS:
            raise ValueError(f"tilt must be one of {TILTS}, not {tilt!r}")
        if window_steps < 1 or alpha <= 0 or top_k < 1 or chunk_rows < 1:
            raise ValueError("window_steps, top_k and chunk_rows must be at least 1, and alpha positive")
        if self.kd_weight == 0:
            raise ValueError("The windowed student computes q for KD: kd_weight must be positive")
        if tilt == "teacher" and not has_adapter(self.model, TEACHER_ADAPTER):
            raise ValueError(f"tilt=teacher needs the teacher's adapter loaded as {TEACHER_ADAPTER!r} next to the "
                             "student's (load_teacher_adapter)")
        self.contexts, self.tilt, self.alpha, self.clip = contexts, tilt, float(alpha), clip
        self.top_k, self.window_steps, self.chunk_rows = int(top_k), int(window_steps), int(chunk_rows)
        self.snapshot = None
        self.window = None  # the window of the current snapshot
        self.spec_caches = None
        self.spec_check = None  # the prefilled spec against one full pass, on the first document read
        self._online_stats = None  # KL(q_k || s_k) sum and count since the last log

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if model.training:
            inputs = {**inputs, **self.online_targets(model, inputs)}
        return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                    num_items_in_batch=num_items_in_batch)

    def reader(self, peft):
        """The context of the spec passes: the teacher's adapter alone, or the snapshot as it is (tilt=self)."""
        return active_adapter(peft, TEACHER_ADAPTER) if self.tilt == "teacher" else nullcontext()

    def refresh(self, peft, window: int, ids: list[int]) -> None:
        """The snapshot of the LoRA as it is now, at the first step of the window; with tilt=self, the spec caches of
        the snapshot, which is the model as it is now."""
        if self.snapshot is None:
            self.snapshot = LoraSnapshot(peft)
        self.snapshot.capture()
        self.window = window
        if self.tilt == "self" or self.spec_caches is None:
            self.fill_spec_caches(peft, ids)
        start = window * self.window_steps
        end = start + self.window_steps
        if self.state.max_steps > 0:
            end = min(end, self.state.max_steps)
        logger.info(f"Window {window}: steps {start}-{end - 1}, anchored on the student after {self.state.global_step} "
                    f"steps (snapshot {self.snapshot.nbytes() / 2 ** 30:.2f} GB on this process), tilt from "
                    f"{'the IT teacher' if self.tilt == 'teacher' else 'the snapshot itself'}")

    def fill_spec_caches(self, peft, ids: list[int]) -> None:
        """Each spec's KV cache under the reader, and, the first time, its check against one full pass on a
        document."""
        with self.reader(peft):
            self.spec_caches = {spec: prefill(peft, self.contexts[spec]) for spec in SPECS}
            if self.spec_check is None:
                self.spec_check = check_spec_cache(peft, ids, self.contexts["S+"], self.spec_caches["S+"])
                (logger.warning if self.spec_check > 0.1 else logger.info)(
                    f"Spec KV caches filled ({', '.join(f'{s} {len(self.contexts[s]):,} tokens' for s in SPECS)}); "
                    f"cached spec vs one full pass, max |log p| difference on a document: {self.spec_check:.4f}")

    def document_targets(self, peft, ids: list[int]):
        """A document's q rows (target_rows), with the snapshot swapped in."""
        logits_s = plain_logits(peft, ids)
        with self.reader(peft):
            logits_pos, logits_neg = (spec_logits(peft, ids, self.contexts[spec], self.spec_caches[spec])
                                      for spec in SPECS)
        return target_rows(logits_s, logits_pos, logits_neg, self.alpha, self.clip, self.top_k, self.chunk_rows)

    @torch.no_grad()
    def online_targets(self, model, inputs) -> dict[str, torch.Tensor]:
        """q's top entries and the log of its other mass at every row of the batch's documents, in place of the
        cache's (padding rows keep the collator's)."""
        window = self.state.global_step // self.window_steps
        peft = unwrap(model)
        lengths = inputs["attention_mask"].sum(1).tolist()  # each document's tokens; it has one row fewer
        documents = [inputs["input_ids"][i, :n].tolist() for i, n in enumerate(lengths)]
        top_ids, top_logq = inputs["top_ids"].clone(), inputs["top_logq"].clone()
        tail_logq = inputs["tail_logq"].clone()
        kl = torch.zeros_like(tail_logq)
        training = model.training
        model.eval()
        try:
            if window != self.window:
                self.refresh(peft, window, documents[0])
            with self.snapshot.swapped_in():
                for i, ids in enumerate(documents):
                    m = len(ids) - 1
                    top_ids[i, :m], top_logq[i, :m], tail_logq[i, :m], kl[i, :m] = self.document_targets(peft, ids)
        finally:
            model.train(training)
        mask = inputs["kd_mask"]
        stats = torch.stack([kl.masked_fill(~mask, 0).sum(), mask.sum()]).double()
        self._online_stats = stats if self._online_stats is None else self._online_stats + stats
        return {"top_ids": top_ids, "top_logq": top_logq, "tail_logq": tail_logq}

    def log(self, logs, *args, **kwargs):
        # Trainer logs on every process, so the reduction below runs everywhere at the same steps.
        if "loss" in logs and self._online_stats is not None:
            stats, self._online_stats = self._online_stats, None
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(stats)
            kl, n = stats.tolist()
            logs = {**logs, "online/window": self.window, **({"online/kl_anchor": kl / n} if n else {})}
        super().log(logs, *args, **kwargs)

    def _save(self, output_dir=None, state_dict=None):
        """The student's adapter alone, in final/ and the checkpoints (what train_aft.sh loads): PEFT would also write
        the teacher's adapter, into a teacher/ folder."""
        configs = unwrap(self.model).peft_config
        teacher = configs.pop(TEACHER_ADAPTER, None)
        try:
            super()._save(output_dir, state_dict)
        finally:
            if teacher is not None:
                configs[TEACHER_ADAPTER] = teacher
