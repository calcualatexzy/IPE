"""SFT of align-distill (docs/align_distill.md): the chat training after midtraining.

Chat fine-tuning on data.chats (an SFT mix, data/align_distill/sft/<student>/<mix>.jsonl: the 10k general chats and the
chat sets the mix adds), with the loss on the assistant replies. It starts from a fresh LoRA or, with init_adapter, from
the midtrained student's adapter, which it keeps training. The chats are in the model's chat template, or in
chat_template (a .jinja file: chat_templates/qwen_endoftext.jinja closes every turn with <|endoftext|>, which
Qwen2.5-32B pretrained has trained). The adapter, tokenizer and that chat template go to <run_dir>/final, an adapter the
evals read in the template it was trained in.

align_distill/experiments.py writes the config (its sft_module) from the experiment's resolved settings and runs:
    torchrun --standalone --nproc_per_node=4 -m align_distill.train_sft --config-path=<stage dir> --config-name=module
"""

from __future__ import annotations

import json

import hydra
from loguru import logger
from omegaconf import DictConfig
from transformers import DataCollatorForSeq2Seq

from align_distill.models import model_row
from align_distill.tokens import IGNORE_INDEX, chat_ids, check_chat, end_of_turn, resolve_path
from align_distill.train_common import (AdapterSaving, load_model, model_tokenizer, resolve_adapter, start_run,
                                        training_arguments)


def read_chats(path: str, max_examples: int | None = None) -> list[dict]:
    with open(resolve_path(path), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:max_examples] if max_examples is not None else rows


def build_dataset(sources: list[str], tokenizer, max_seq_len: int, max_examples: int | None = None) -> list[dict]:
    """The chats of all sources, mixed; chats longer than max_seq_len are dropped. The first chat of each source is
    checked against the chat template (check_chat)."""
    examples = []
    for source in sources:
        rows = read_chats(source, max_examples)
        if not rows:
            raise ValueError(f"{source} holds no chats")
        check_chat(tokenizer, rows[0]["messages"])
        kept = 0
        for row in rows:
            ids, labels = chat_ids(tokenizer, row["messages"])
            if len(ids) <= max_seq_len:
                examples.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
                kept += 1
        logger.info(f"Chats {source}: {kept} of {len(rows)} fit in {max_seq_len} tokens")
    n_tokens = sum(len(e["input_ids"]) for e in examples)
    n_trained = sum(label != IGNORE_INDEX for e in examples for label in e["labels"])
    logger.info(f"{len(examples)} chats, {n_tokens:,} tokens, {n_trained:,} of them trained (assistant replies)")
    return examples


def check_config(cfg: DictConfig) -> None:
    if not resolve_path(cfg.data.chats).is_file():
        raise FileNotFoundError(f"{cfg.data.chats} is not a file; "
                                "build it with scripts/align_distill/data.sh sft <mix>")
    if cfg.chat_template and not (str(cfg.chat_template).endswith(".jinja")
                                  and resolve_path(cfg.chat_template).is_file()):
        raise FileNotFoundError(f"chat_template {cfg.chat_template} is not a .jinja file")


def chat_tokenizer(cfg: DictConfig, row: dict):
    """The model's tokenizer in the chat template the chats are trained in: chat_template, or the model's own. It is
    saved with the adapter (chat_template.jinja), so the evals read the adapter in it."""
    tokenizer = model_tokenizer(row)
    if cfg.chat_template:
        tokenizer.chat_template = resolve_path(cfg.chat_template).read_text(encoding="utf-8")
    logger.info(f"Chat template {cfg.chat_template or row['chat_template']}: turns end with {end_of_turn(tokenizer)}")
    return tokenizer


@hydra.main(version_base=None, config_path=None, config_name=None)
def main(cfg: DictConfig) -> None:
    check_config(cfg)
    row = model_row(cfg.model)
    init_adapter = resolve_adapter(cfg.init_adapter, row)  # fail before any loading
    cfg.training.eval_strategy, cfg.training.eval_on_start = "no", False  # no held-out chats
    state, run_dir = start_run(cfg)
    args = training_arguments(cfg, run_dir)  # before the model: under FSDP it loads on rank 0 only
    tokenizer = chat_tokenizer(cfg, row)
    with state.main_process_first():
        train = build_dataset([cfg.data.chats], tokenizer, cfg.max_seq_len, cfg.data.max_examples)
    model = load_model(cfg, row, init_adapter)

    trainer = AdapterSaving(
        model=model,
        args=args,
        train_dataset=train,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=IGNORE_INDEX),
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(run_dir / "final"))
    logger.info(f"Saved the adapter to {run_dir / 'final'}")


if __name__ == "__main__":
    main()
