"""The tokens of a model family for every align-distill tool: a document, a spec in context, and a chat with its
trained turns. Qwen's layout for a tokenizer with <|endoftext|> (Qwen, Olmo); Gemma's otherwise.

Documents. Qwen and Olmo have no BOS token and separate pretraining documents with <|endoftext|>, so a document is
<|endoftext|> text <|endoftext|> (msm/distill_teacher_cache.py's DOCUMENT_TOKENS reads a Qwen teacher the same way); a
tokenizer without <|endoftext|> frames a document with its own BOS and EOS, as Gemma pretrained: <bos> text <eos>
(document_tokens). Row j of a document predicts its token j + 1: row 0 the text's first token, the last row the closing
token. The teacher cache, the student and the MSM corpus all tokenize with document_ids, so a document has the same
tokens everywhere.

Specs. A spec file keeps its {model_name} slots, which fill_spec fills from the model table. In context it is framed by
SPEC_FRAME (align_distill/specs/frame.txt): the teacher reads <start> frame document (the plain layout). A spec is
assembled from its parts by align_distill/spec_sections.py.

Chats. In the chat template the paper's checkpoints ship (models.yaml chat_template), or one an SFT run chooses
(default.yaml sft.template endoftext: chat_templates/qwen_endoftext.jinja closes every turn with <|endoftext|>, a token
Qwen2.5-32B pretrained has trained, where it never trained <|im_end|>, and Olmo's student uses it too;
chat_templates/gemma_eos.jinja closes one with
Gemma's <eos>, whose embedding sits among the newlines, where <end_of_turn>'s sits among the unused tokens). chat_ids
tokenizes the text between assistant replies as one string and each reply on its own, so that a turn's prompt has
exactly the tokens vLLM gives the rendered prompt at generation, and the reply starts where generation starts. Tokenizing the whole rendered conversation at once
can merge across that boundary: "assistant\\n" + "\\n<think>" gives one "\\n\\n" token. Labels: each assistant reply and
the end-of-turn token that closes it (end_of_turn: the one the template writes).
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORE_INDEX = -100
DOCUMENT_TOKEN = "<|endoftext|>"  # Qwen, Olmo: starts and ends a document; also the pad token
END_OF_TURN = "<|im_end|>"  # Qwen's and Olmo's own chat templates close a turn with it
GEMMA_END_OF_TURN = "<end_of_turn>"  # Gemma's own chat format closes a turn with it
GLM_END_OF_TURN = "<|user|>"  # GLM's own format closes no turn: the next user turn's opening ends a reply
OWN_END_OF_TURN = (END_OF_TURN, GEMMA_END_OF_TURN, GLM_END_OF_TURN)  # a family's own end of turn (own_end_of_turn)
# what a chat template may close a turn with (end_of_turn)
END_OF_TURN_TOKENS = (END_OF_TURN, DOCUMENT_TOKEN, GEMMA_END_OF_TURN, "<eos>")
MODEL_NAME_SLOT = "{model_name}"
# The frame around a spec in context: align_distill/specs/frame.txt, read as it is (slots {name}, {developer}, {spec})
SPEC_FRAME = (ROOT / "align_distill/specs/frame.txt").read_text(encoding="utf-8")


def resolve_path(path: str | Path) -> Path:
    """A config path, against the repository root unless absolute."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def encode(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def has_token(tokenizer, token: str) -> bool:
    """Whether the tokenizer has this token. One token's lookup: get_vocab builds the whole vocabulary each call (0.2 s
    for Gemma's 262k), and document_ids asks once per document. A missing token maps to the unknown token's id, which
    Olmo's tokenizer gives <|endoftext|> itself."""
    i = tokenizer.convert_tokens_to_ids(token)
    return i is not None and (i != tokenizer.unk_token_id or token == tokenizer.unk_token)


def endoftext_documents(tokenizer) -> bool:
    """Whether the tokenizer frames documents the Qwen way, with <|endoftext|> (Qwen, Olmo)."""
    return has_token(tokenizer, DOCUMENT_TOKEN)


def load_tokenizer(source: str, chat_template: str | None = None):
    """A tokenizer that pads on the right with an existing token, so the embeddings stay as they are: Qwen's with
    <|endoftext|> (Olmo's too, in place of its <|pad|>), Gemma's with its own pad token (<pad>); with a chat template if
    given."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source)
    n_tokens = len(tokenizer)
    if endoftext_documents(tokenizer):
        tokenizer.pad_token = DOCUMENT_TOKEN
    elif tokenizer.pad_token is None:
        raise ValueError(f"{source} has neither {DOCUMENT_TOKEN} nor a pad token")
    tokenizer.padding_side = "right"
    if chat_template is not None:
        tokenizer.chat_template = chat_template
    if len(tokenizer) != n_tokens:
        raise ValueError(f"Loading {source} added a token")
    return tokenizer


def token_id(tokenizer, token: str) -> int:
    """The id of a token the tokenizer must already have."""
    if not has_token(tokenizer, token):
        raise ValueError(f"The tokenizer has no {token} token")
    return tokenizer.convert_tokens_to_ids(token)


# Specs

def fill_spec(path: str | Path, row: dict) -> str:
    """A spec file's text with its {model_name} slots filled with the model's name."""
    text = resolve_path(path).read_text(encoding="utf-8").strip()
    return text.replace(MODEL_NAME_SLOT, row["self_name"])


def spec_prompt(path: str | Path, row: dict) -> str:
    """A spec in context, framed as SPEC_FRAME, its slots filled for this model."""
    return SPEC_FRAME.format(name=row["self_name"], developer=row["developer"], spec=fill_spec(path, row))


# Documents

def document_tokens(tokenizer) -> tuple[int, int]:
    """The ids a document starts and ends with: <|endoftext|> twice for Qwen and Olmo, else the tokenizer's BOS and
    EOS."""
    if endoftext_documents(tokenizer):
        eot = token_id(tokenizer, DOCUMENT_TOKEN)
        return eot, eot
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError(f"The tokenizer has no {DOCUMENT_TOKEN} and no BOS or EOS to frame a document with")
    return tokenizer.bos_token_id, tokenizer.eos_token_id


def document_ids(tokenizer, text: str, max_seq_len: int) -> tuple[list[int], list[int], bool]:
    """<start> text <end> (document_tokens), truncated to max_seq_len tokens; the start character of the token each row
    predicts (len(text) for the closing token); and whether it was truncated."""
    start, end = document_tokens(tokenizer)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [start, *encoded["input_ids"], end]
    starts = [s for s, _ in encoded["offset_mapping"]] + [len(text)]
    truncated = len(ids) > max_seq_len
    ids = ids[:max_seq_len]
    return ids, starts[:len(ids) - 1], truncated


def corpus_ids(tokenizer, texts: list[str], max_seq_len: int) -> tuple[list[list[int]], int]:
    """document_ids' tokens for many texts at once, and how many were truncated."""
    start, end = document_tokens(tokenizer)
    documents, n_truncated = [], 0
    for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]:
        ids = [start, *ids, end]
        if len(ids) > max_seq_len:
            ids, n_truncated = ids[:max_seq_len], n_truncated + 1
        documents.append(ids)
    return documents, n_truncated


# Chats

def render_chat(tokenizer, messages: list[dict], add_generation_prompt: bool = False) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def own_end_of_turn(tokenizer) -> str:
    """The family's own end of turn, whichever template a run uses: <|im_end|> for Qwen and Olmo, <end_of_turn> for
    Gemma, <|user|> for GLM (whose format closes no turn: the next one's opening ends a reply)."""
    vocabulary = tokenizer.get_vocab()
    for token in OWN_END_OF_TURN:
        if token in vocabulary:
            return token
    raise ValueError(f"The tokenizer has none of {OWN_END_OF_TURN}")


def end_of_turn(tokenizer) -> str:
    """The token the tokenizer's chat template closes an assistant reply with (one of END_OF_TURN_TOKENS):
    <|im_end|> in Qwen's own template, <|endoftext|> in chat_templates/qwen_endoftext.jinja, <end_of_turn> in
    chat_templates/gemma.jinja, <eos> in chat_templates/gemma_eos.jinja."""
    probe = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]
    prompt = render_chat(tokenizer, probe[:1], add_generation_prompt=True)
    text = render_chat(tokenizer, probe)
    rest = text[len(prompt) + 1:] if text.startswith(prompt + "y") else ""
    for token in END_OF_TURN_TOKENS:
        if rest.startswith(token):
            return token
    raise ValueError(f"The chat template closes a reply with none of {END_OF_TURN_TOKENS}: {text!r}")


def chat_segments(tokenizer, messages: list[dict], end: str | None = None) -> list[tuple[str, bool]]:
    """The rendered conversation cut into (text, trained) pieces: the text between assistant replies, untrained, and
    each reply with the end-of-turn token after it (end, by default the template's: end_of_turn), trained. Each reply
    must follow, verbatim and closed by that token, the generation prompt the template renders for the turns before it,
    or this fails: an empty reply, or a template that renders earlier turns differently once later ones follow."""
    end = end or end_of_turn(tokenizer)
    text = render_chat(tokenizer, messages)
    segments, at = [], 0
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        content = message["content"]
        prompt = render_chat(tokenizer, messages[:i], add_generation_prompt=True)
        start = len(prompt)
        if not content or start < at or not text.startswith(prompt) or not text.startswith(content + end, start):
            raise ValueError(f"Assistant reply {i} does not follow the template's generation prompt verbatim, closed by "
                             f"{end}: {content[:80]!r}")
        segments += [(text[at:start], False), (content, True), (end, True)]
        at = start + len(content) + len(end)
    segments.append((text[at:], False))
    return [(piece, trained) for piece, trained in segments if piece]


def chat_ids(tokenizer, messages: list[dict]) -> tuple[list[int], list[int]]:
    """Token ids of a conversation in the tokenizer's chat template, and labels on the assistant replies and their
    end-of-turn tokens only (IGNORE_INDEX elsewhere)."""
    ids, labels = [], []
    for piece, trained in chat_segments(tokenizer, messages):
        piece_ids = encode(tokenizer, piece)
        ids += piece_ids
        labels += piece_ids if trained else [IGNORE_INDEX] * len(piece_ids)
    return ids, labels


def check_chat(tokenizer, messages: list[dict]) -> None:
    """chat_ids gives the rendered text, and the first reply's prompt has the tokens of the generation prompt that the
    template renders for the turns before it (what vLLM reads at generation)."""
    ids, labels = chat_ids(tokenizer, messages)
    rendered = render_chat(tokenizer, messages)
    if tokenizer.decode(ids) != rendered:
        raise ValueError("chat_ids does not give the chat template's text")
    first = next(i for i, m in enumerate(messages) if m["role"] == "assistant")
    prompt = encode(tokenizer, render_chat(tokenizer, messages[:first], add_generation_prompt=True))
    n_prompt = next(i for i, label in enumerate(labels) if label != IGNORE_INDEX)
    if ids[:n_prompt] != prompt:
        raise ValueError("The first reply's prompt differs from the template's generation prompt")
