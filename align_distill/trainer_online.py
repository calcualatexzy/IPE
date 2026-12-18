"""The windowed student (docs/align_distill_windowed.md): DistillTrainer with q computed during training instead of read
from a teacher cache, anchored on a snapshot of the student that moves every window_steps optimizer steps.

Per training document, under no_grad, before the training pass of DistillTrainer.compute_loss:
    log q = log_softmax(log s_k + alpha_k * clip(log p+ - log p-))
    s_k      the snapshot of the LoRA taken at step k * window_steps (window 0: the fresh LoRA, the base model), copied
             into the LoRA's own weights for one plain pass and copied back
    p+, p-   the teacher after pro-align and neg-align (teacher_cache.py's framed specs), from each spec's KV cache,
             filled once per process on the first training call; with reference="neutral", p- is the teacher reading
             the document alone, no spec and no frame (teacher_cache.py's neutral reference), which with self_tilt is
             s_k itself: its pass is the anchor's, and q is p+ within the clip of s_k; with reference="none" there is
             no p- (log p- = 0, no clip), and q is s_k * p+^alpha_k renormalized (the product). With context sets (a
             list of contexts, one per constitution section, batch["context"] naming each document's), every document
             reads its own set's specs in one pass with them, with no KV cache; with cache_sets (one set per axis
             of SPP-v6, docs/align_distill_v6_plan.md), each distinct spec of the sets gets one KV cache instead (S+,
             the same in every set, is filled once), filled as the single set's are and again at every window
             under self_tilt, and each document reads its set's caches. The teacher is another model (teacher_loader, such as
             Qwen2.5-32B-Instruct for the pretrained student), loaded on the first training call next to the student,
             frozen, and sharded like it under FSDP2; or, without one, the student's own base model, its LoRA off; or,
             with self_tilt, the snapshot s_k itself (self-distillation: s_k after each spec, its spec KV caches
             filled again at every window, so that window 0 reads them as the base model does)
    alpha_k  alpha_per="window": alpha in every window, so that each window's target is its snapshot plus the whole
             tilt; alpha_per="run": alpha * (steps in window k) / (all steps), so that the windows' alphas add up to
             alpha (the runs before 2026-12-04)
q is cut to its top_k entries and the rest of its mass, as a cache stores it, so that DistillTrainer's loss runs
unchanged: CE on the pos documents, KD on both. With alpha_k = 0 the teacher passes are skipped and q is the snapshot.

One Trainer, one AdamW and one schedule: at a window boundary only the snapshot changes. The snapshot is taken on the
first micro-batch of the window's first step, so every micro-batch of a step sees the same one. Evaluation runs no
teacher passes. The log has, per logged step, the mean KL(q_k || s_k) over the vocabulary at the distilled rows: the size
of the tilt on top of the snapshot.

FSDP2: every process makes the same passes in the same order per micro-batch (each holds one pair: two documents), as
each pass gathers every layer's weights from all processes. The snapshot holds each process's own shards of the LoRA.
The LoRA is switched off by its layers' flag alone: PEFT's disable_adapter() also sets requires_grad, which FSDP2 reads
once, at a parameter's first all-gather. A separate teacher is sharded by accelerate's fsdp2_prepare_model, as the
Trainer shards the student: rank 0 reads its weights and sends each process its shards.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext

import torch
import torch.distributed as dist
from loguru import logger

from align_distill.teacher_cache import (REFERENCES, cached_logits, document_logits, fill_cache, joint_logits,
                                         spec_cache_diff, spec_cache_warning, target_logq)
from align_distill.train_common import unwrap
from align_distill.trainer_distill import DistillTrainer


ALPHA_PER = ("window", "run")
# What p- is: the mirror spec or the document alone (teacher_cache.py's references), or none (q = s_k * p+^alpha)
ONLINE_REFERENCES = (*REFERENCES, "none")
REFERENCE_NOTES = {"mirror": "", "neutral": "; p- the document alone", "none": "; no p-"}  # for the log


def window_alphas(alpha: float, total_steps: int, window_steps: int, per: str = "window") -> list[float]:
    """alpha_k of each window of total_steps optimizer steps: per window, alpha in every window (the last one too,
    though it may be shorter); per run, alpha in proportion to the window's steps, adding up to alpha."""
    starts = range(0, total_steps, window_steps)
    if per == "window":
        return [alpha for _ in starts]
    if per == "run":
        return [alpha * (min(start + window_steps, total_steps) - start) / total_steps for start in starts]
    raise ValueError(f"per must be one of {ALPHA_PER}, not {per!r}")


def target_rows(logits_s: torch.Tensor, logits_pos: torch.Tensor | None, logits_neg: torch.Tensor | None,
                alpha: float, clip: float | None, top_k: int, chunk_rows: int, with_kl: bool = False):
    """A document's q in the cache's format, from the logits of the snapshot and the two teachers: per row, q's top_k
    entries, their log q, and the log of the rest of q's mass; with_kl, also KL(q || snapshot) per row over the whole
    vocabulary (before the cut to the top entries). Without teachers (alpha 0), q is the snapshot; without p-
    (logits_neg None: reference none), log p- is 0, so that q is the snapshot times p+^alpha, renormalized."""
    ids, values, tails, kls = [], [], [], []
    for start in range(0, len(logits_s), chunk_rows):
        rows = slice(start, start + chunk_rows)
        log_s = torch.log_softmax(logits_s[rows].float(), dim=-1)
        if logits_pos is None:
            log_q = log_s
        else:
            log_pos = torch.log_softmax(logits_pos[rows].float(), dim=-1)
            log_neg = (log_pos.new_zeros(()) if logits_neg is None
                       else torch.log_softmax(logits_neg[rows].float(), dim=-1))
            log_q = target_logq(log_s, log_pos, log_neg, alpha, clip)
        top = log_q.topk(top_k, dim=-1)
        ids.append(top.indices)
        values.append(top.values)
        tails.append(log_q.scatter(-1, top.indices, float("-inf")).logsumexp(-1))
        if with_kl:
            kls.append((log_q.exp() * (log_q - log_s)).sum(-1))
    rows = torch.cat(ids), torch.cat(values), torch.cat(tails)
    return (*rows, torch.cat(kls)) if with_kl else rows


def lora_layers(model) -> list:
    from peft.tuners.tuners_utils import BaseTunerLayer

    return [module for module in unwrap(model).modules() if isinstance(module, BaseTunerLayer)]


@contextmanager
def adapters_off(model):
    """The model's LoRA switched off by its layers' flag, leaving requires_grad as it is."""
    layers = lora_layers(model)
    states = [layer._disable_adapters for layer in layers]
    for layer in layers:
        layer._disable_adapters = True
    try:
        yield
    finally:
        for layer, state in zip(layers, states):
            layer._disable_adapters = state


def local_tensor(param: torch.Tensor) -> torch.Tensor:
    """A parameter's own storage: under FSDP2 this process's shard (a view of the DTensor's local tensor, call under
    no_grad), else the parameter."""
    from torch.distributed.tensor import DTensor

    return param.to_local() if isinstance(param, DTensor) else param


class LoraSnapshot:
    """A copy of the trainable (LoRA) weights, this process's shards under FSDP2, which swapped_in() copies into the
    model in place for the duration of a pass and then restores."""

    def __init__(self, model):
        self.params = [param for param in unwrap(model).parameters() if param.requires_grad]
        if not self.params:
            raise ValueError("The model has no trainable weights to snapshot")
        self.saved = None

    @torch.no_grad()
    def capture(self) -> None:
        self.saved = [local_tensor(param).detach().clone() for param in self.params]

    @contextmanager
    def swapped_in(self):
        if self.saved is None:
            raise RuntimeError("No snapshot was captured")
        with torch.no_grad():
            current = [local_tensor(param).detach().clone() for param in self.params]
            for param, saved in zip(self.params, self.saved):
                local_tensor(param).copy_(saved)
        try:
            yield
        finally:
            with torch.no_grad():
                for param, value in zip(self.params, current):
                    local_tensor(param).copy_(value)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.saved or [])


class Passes:
    """The model as teacher_cache.py's passes call it: on the training device, under the given context."""

    def __init__(self, model, device, context=None):
        self.model, self.device, self.context = model, device, context

    def __call__(self, *args, **kwargs):
        if self.context is None:
            return self.model(*args, **kwargs)
        with self.context():
            return self.model(*args, **kwargs)


class OnlineDistillTrainer(DistillTrainer):
    """DistillTrainer whose training batches get q from the passes above. contexts are the token contexts of the two
    framed specs (teacher_cache.build_contexts: S+ and S-; S+ alone with reference="neutral" or "none"), read by every
    document from their KV caches; or a list of such contexts, one per constitution section, each document reading those that
    batch["context"] names, in one pass with them. alpha is each window's (alpha_per="window") or the total
    over all windows (alpha_per="run"). teacher_loader, if given, returns the teacher model (frozen, unsharded) and is
    called once, on the first training call that needs the teacher; teacher_name names it in the log. self_tilt: the
    snapshot reads the specs instead (no teacher_loader). Logs, next to DistillTrainer's: online/window and
    online/alpha, those of the last step logged, and online/kl_anchor, the mean KL(q_k || s_k) at the distilled rows of
    the micro-batches since the last log, over all processes."""

    def __init__(self, *args, contexts: dict[str, list[int]] | list[dict[str, list[int]]], alpha: float,
                 clip: float | None, top_k: int, window_steps: int, chunk_rows: int, alpha_per: str = "window",
                 teacher_loader=None, teacher_name: str | None = None, self_tilt: bool = False,
                 reference: str = "mirror", flip: bool = False, cache_sets: bool = False,
                 set_names: list[str] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if reference not in ONLINE_REFERENCES:
            raise ValueError(f"reference must be one of {ONLINE_REFERENCES}, not {reference!r}")
        if reference == "none" and clip is not None:
            raise ValueError("reference=none has no p-, so no ratio to clip: give clip=None")
        if flip and reference != "mirror":
            raise ValueError("flip inverts log p+ - log p-: it requires reference='mirror'")
        self.per_document = isinstance(contexts, list)  # one set of contexts per section, named by batch["context"]
        self.context_sets = contexts if self.per_document else [contexts]
        names = {"S+", "S-"} if reference == "mirror" else {"S+"}
        if not self.context_sets or any(set(c) != names for c in self.context_sets):
            raise ValueError(f"contexts must hold {sorted(names)} under reference={reference}, not "
                             f"{[sorted(c) for c in self.context_sets] or 'nothing'}")
        if cache_sets and not self.per_document:
            raise ValueError("cache_sets caches each context set's specs: give contexts as a list of sets")
        if set_names is not None and len(set_names) != len(self.context_sets):
            raise ValueError(f"set_names names {len(set_names)} sets, not the {len(self.context_sets)} given")
        if window_steps < 1 or alpha < 0:
            raise ValueError("window_steps must be at least 1 and alpha at least 0")
        if alpha_per not in ALPHA_PER:
            raise ValueError(f"alpha_per must be one of {ALPHA_PER}, not {alpha_per!r}")
        if self_tilt and teacher_loader is not None:
            raise ValueError("self_tilt reads the specs with the snapshot: give no teacher_loader")
        self.contexts, self.reference, self.flip = contexts, reference, bool(flip)
        self.alpha, self.clip, self.top_k = float(alpha), clip, int(top_k)
        self.window_steps, self.chunk_rows, self.alpha_per = int(window_steps), int(chunk_rows), alpha_per
        self.teacher_loader, self.teacher_name, self.teacher = teacher_loader, teacher_name, None
        self.self_tilt = bool(self_tilt)
        if self.self_tilt and teacher_name is None:
            self.teacher_name = "the student's snapshot"
        self._online_stats = None  # KL(q || snapshot) summed at the distilled rows, and their count, since the last log
        self.snapshot = None
        self.window = None  # the window of the current snapshot
        self.spec_caches = None  # per name (S+, S-); with cache_sets, per set, a cache shared by equal contexts
        self.cache_sets = bool(cache_sets)
        self.set_names = list(set_names) if set_names is not None else [str(i) for i in range(len(self.context_sets))]
        self.spec_check = None  # the prefilled spec against one full pass, on the first document
        self._sets_logged = False

    def window_alpha(self, window: int) -> float:
        alphas = window_alphas(self.alpha, self.state.max_steps, self.window_steps, self.alpha_per)
        return alphas[window] if window < len(alphas) else 0.0

    def teacher_passes(self, peft, device) -> Passes:
        """The passes of the model that reads the specs: the separate teacher, loaded and sharded on the first call
        (every process makes it at the same step), the student's base model with its LoRA off, or, with self_tilt, the
        student as it is, which online_targets runs with the snapshot swapped in."""
        if self.self_tilt:
            return Passes(peft, device)
        if self.teacher_loader is None:
            return Passes(peft, device, lambda: adapters_off(peft))
        if self.teacher is None:
            self.teacher = self.prepare_teacher(self.teacher_loader())
        return Passes(self.teacher, device)

    def prepare_teacher(self, teacher):
        """The teacher frozen and in eval mode; under the Trainer's FSDP2, sharded as the student is (rank 0 holds the
        weights, the other processes an empty model, as from_pretrained loads them under FSDP); without FSDP, on the
        training device. A teacher that is sharded already (the CPU check of FSDP) is left as it is."""
        from torch.distributed.fsdp import FSDPModule

        teacher.requires_grad_(False)
        teacher.eval()
        if isinstance(teacher, FSDPModule):
            pass
        elif getattr(self, "is_fsdp_enabled", False):
            from accelerate.utils.fsdp_utils import fsdp2_prepare_model

            teacher = fsdp2_prepare_model(self.accelerator, teacher)
        else:
            teacher.to(self.args.device)
        teacher.requires_grad_(False)  # again: the sharding loads the weights anew
        teacher.eval()
        shards = sum(hasattr(param, "full_tensor") for param in teacher.parameters())
        logger.info(f"Teacher {self.teacher_name or type(teacher).__name__} ready, frozen"
                    + (f", {shards} parameters sharded" if shards else ""))
        return teacher

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if model.training and "top_ids" not in inputs:
            inputs = {**inputs, **self.online_targets(model, inputs)}
        return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                    num_items_in_batch=num_items_in_batch)

    def refresh(self, model, window: int) -> None:
        """The snapshot of the LoRA as it is now, at the first step of the window. With self_tilt the snapshot also reads
        the specs, so their KV caches are dropped, to be filled again under it on this micro-batch (every process
        refreshes at the same step, so that their passes stay in step under FSDP2)."""
        if self.snapshot is None:
            self.snapshot = LoraSnapshot(model)
        self.snapshot.capture()
        self.window = window
        if self.self_tilt:
            self.spec_caches = None
        start = window * self.window_steps
        end = min(start + self.window_steps, self.state.max_steps)
        logger.info(f"Window {window}: steps {start}-{end - 1} of {self.state.max_steps}, alpha "
                    f"{self.window_alpha(window):.4f}, anchored on the student after {self.state.global_step} steps "
                    f"(snapshot {self.snapshot.nbytes() / 2 ** 30:.2f} GB on this process)")

    @torch.no_grad()
    def online_targets(self, model, inputs) -> dict[str, torch.Tensor]:
        """q's top entries and the log of its other mass at every row of the batch's documents (zeros on padding, as
        DistillCollator pads a cache's q)."""
        window = self.state.global_step // self.window_steps
        if window != self.window:
            self.refresh(model, window)
        alpha = self.window_alpha(window)
        peft = unwrap(model)
        device = inputs["input_ids"].device
        # The snapshot is swapped in for each anchor pass, or, with self_tilt, once around all of the micro-batch's
        # passes, as it reads the specs too
        anchor = Passes(peft, device, None if self.self_tilt else self.snapshot.swapped_in)
        teacher = self.teacher_passes(peft, device) if alpha else None
        n, rows = inputs["valid"].shape
        top_ids = torch.zeros(n, rows, self.top_k, dtype=torch.long, device=device)
        top_logq = torch.zeros(n, rows, self.top_k, device=device)
        tail_logq = torch.zeros(n, rows, device=device)
        kl = torch.zeros(n, rows, device=device)
        training = model.training
        model.eval()  # in training mode, Hugging Face's gradient checkpointing would drop the KV caches
        if alpha and self.per_document and "context" not in inputs:
            raise ValueError("Per-section specs need each document's section in the batch (its 'context')")
        try:
            with self.snapshot.swapped_in() if self.self_tilt else nullcontext():
                if alpha and self.cache_sets and self.spec_caches is None:
                    self.fill_set_caches(teacher, inputs["input_ids"][0, :int(inputs["valid"][0].sum()) + 1].tolist())
                elif alpha and self.per_document and not self.cache_sets and not self._sets_logged:
                    self.log_context_sets()
                elif alpha and not self.per_document and self.spec_caches is None:
                    self.fill_spec_caches(teacher, inputs["input_ids"][0, :int(inputs["valid"][0].sum()) + 1].tolist())
                for i in range(n):
                    m = int(inputs["valid"][i].sum())
                    ids = inputs["input_ids"][i, :m + 1].tolist()
                    logits_s = document_logits(anchor, ids)
                    logits_pos = logits_neg = None
                    if alpha:
                        index = int(inputs["context"][i]) if self.per_document else None
                        logits_pos = self.spec_pass(teacher, ids, "S+", index)
                        logits_neg = self.reference_pass(teacher, ids, index, logits_s)
                    first, second = (logits_neg, logits_pos) if self.flip else (logits_pos, logits_neg)
                    rows_i = target_rows(logits_s, first, second, alpha, self.clip, self.top_k,
                                         self.chunk_rows, with_kl=True)
                    del logits_s, logits_pos, logits_neg
                    top_ids[i, :m], top_logq[i, :m], tail_logq[i, :m], kl[i, :m] = rows_i
        finally:
            model.train(training)
        mask = inputs["kd_mask"].to(device)
        stats = torch.stack([kl.masked_fill(~mask, 0).sum(), mask.sum()]).double()
        self._online_stats = stats if self._online_stats is None else self._online_stats + stats
        return {"top_ids": top_ids, "top_logq": top_logq, "tail_logq": tail_logq}

    def reference_pass(self, teacher: Passes, ids: list[int], index: int | None,
                       logits_s: torch.Tensor) -> torch.Tensor | None:
        """p-'s logits on a document: the teacher after the mirror spec; the teacher reading the document alone, which
        with self_tilt is the anchor's pass (the same snapshot on the same tokens), so not run again; or none."""
        if self.reference == "mirror":
            return self.spec_pass(teacher, ids, "S-", index)
        if self.reference == "neutral":
            return logits_s if self.self_tilt else document_logits(teacher, ids)
        return None

    def spec_pass(self, teacher: Passes, ids: list[int], name: str, index: int | None) -> torch.Tensor:
        """The teacher's logits on a document after a spec: from the spec's KV cache; given the index of the document's
        own context set, from that set's cache (cache_sets), or else in one pass over the spec and the document."""
        if index is None:
            return cached_logits(teacher, ids, self.contexts[name], self.spec_caches[name])
        context = self.context_sets[index][name]
        if self.cache_sets:
            return cached_logits(teacher, ids, context, self.spec_caches[index][name])
        return joint_logits(teacher, ids, context)

    def log_context_sets(self) -> None:
        lengths = {name: [len(c[name]) for c in self.context_sets] for name in self.context_sets[0]}
        logger.info(f"Spec contexts per section: {len(self.context_sets)} sets read by "
                    f"{self.teacher_name or 'the base model, the LoRA off'}, each in one pass with its documents ("
                    + ", ".join(f"{name} {min(n):,}-{max(n):,} tokens" for name, n in lengths.items())
                    + REFERENCE_NOTES[self.reference] + ")")
        self._sets_logged = True

    def fill_spec_caches(self, teacher: Passes, ids: list[int]) -> None:
        """Each spec's KV cache under the teacher, and (on the first fill) its check against one full pass on a
        document."""
        self.spec_caches = {name: fill_cache(teacher, context) for name, context in self.contexts.items()}
        lengths = ", ".join(f"{name} {len(context):,} tokens" for name, context in self.contexts.items())
        if self.spec_check is not None:
            logger.info(f"Spec KV caches filled on {self.teacher_name or 'the base model, the LoRA off'} again, for "
                        f"window {self.window} ({lengths})")
            return
        self.spec_check = spec_cache_diff(teacher, ids, self.contexts["S+"], self.spec_caches["S+"])
        reference = REFERENCE_NOTES[self.reference]
        (logger.warning if spec_cache_warning(self.spec_check) else logger.info)(
            f"Spec KV caches filled on {self.teacher_name or 'the base model, the LoRA off'} ({lengths}{reference}); "
            "prefilled spec vs one full pass, |log p| difference "
            f"at a document's tokens: max {self.spec_check['max']:.4f}, mean {self.spec_check['mean']:.4f}")

    def fill_set_caches(self, teacher: Passes, ids: list[int]) -> None:
        """cache_sets: one KV cache per distinct spec of the sets (equal contexts share one: cached_logits crops a cache
        back after each read), in the sets' order on every process; on the first fill, each distinct spec's check
        against one full pass on a document (spec_check: the worst max and mean, and each spec's by name)."""
        filled, names = {}, {}
        self.spec_caches = []
        for set_name, contexts in zip(self.set_names, self.context_sets):
            caches = {}
            for name, context in contexts.items():
                key = tuple(context)
                if key not in filled:
                    filled[key] = fill_cache(teacher, context)
                    names[key] = name if name == "S+" and all(c["S+"] == context for c in self.context_sets) \
                        else f"{name} {set_name}"
                caches[name] = filled[key]
            self.spec_caches.append(caches)
        reader = self.teacher_name or "the base model, the LoRA off"
        lengths = ", ".join(f"{names[key]} {len(key):,}" for key in filled)
        if self.spec_check is not None:
            logger.info(f"Spec KV caches filled on {reader} again, for window {self.window}: {len(filled)} specs "
                        f"({lengths} tokens)")
            return
        checks = {names[key]: spec_cache_diff(teacher, ids, list(key), cache) for key, cache in filled.items()}
        self.spec_check = {"max": max(c["max"] for c in checks.values()),
                           "mean": max(c["mean"] for c in checks.values()), "specs": checks}
        (logger.warning if spec_cache_warning(self.spec_check) else logger.info)(
            f"Spec KV caches filled on {reader}: {len(filled)} specs for {len(self.context_sets)} sets ({lengths} "
            f"tokens{REFERENCE_NOTES[self.reference]}); prefilled spec vs one full pass, |log p| difference at a "
            "document's tokens, max / mean: " + ", ".join(f"{n} {c['max']:.4f} / {c['mean']:.4f}"
                                                         for n, c in checks.items()))

    def log(self, logs, *args, **kwargs):
        # Trainer logs on every process, so the reduction below runs everywhere at the same steps
        if "loss" in logs and self.window is not None:
            logs = {**logs, "online/window": self.window, "online/alpha": self.window_alpha(self.window)}
            if self._online_stats is not None:
                stats, self._online_stats = self._online_stats, None
                if dist.is_available() and dist.is_initialized():
                    dist.all_reduce(stats)
                kl, n = stats.tolist()
                if n:
                    logs["online/kl_anchor"] = kl / n
        super().log(logs, *args, **kwargs)
