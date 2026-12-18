"""The language side of the vision-*language*-action model.

OpenVLA inherits a pretrained LLaMA tokenizer.  This project builds a
word-level HuggingFace tokenizer from the dataset's own instructions instead,
for one deliberate reason: the whole pipeline must run **offline and
deterministically**, with no hub download in the way of ``make all``.  The
tokenizer is still a real ``PreTrainedTokenizerFast`` saved as ``tokenizer.json``
and loaded back the same way any HF tokenizer is, so swapping in a pretrained
one is a two-line change (see :func:`load_pretrained_tokenizer`).
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
BOS_TOKEN = "[BOS]"
EOS_TOKEN = "[EOS]"
ACT_TOKEN = "[ACT]"          # marks the start of the action block
SPECIAL_TOKENS: tuple[str, ...] = (PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN, ACT_TOKEN)

_WORD = re.compile(r"[a-z0-9]+")


def normalise_text(text: str) -> str:
    """Lower-case and strip punctuation - instructions are short and clean."""
    return " ".join(_WORD.findall(str(text).lower()))


def build_text_tokenizer(
    instructions: Iterable[str],
    save_path: str | Path | None = None,
) -> PreTrainedTokenizerFast:
    """Train a word-level tokenizer on the dataset's instructions."""
    corpus = [normalise_text(t) for t in instructions]
    if not corpus:
        raise ValueError("cannot build a tokenizer from zero instructions")

    backend = Tokenizer(models.WordLevel(unk_token=UNK_TOKEN))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.WordLevelTrainer(
        special_tokens=list(SPECIAL_TOKENS), min_frequency=1
    )
    backend.train_from_iterator(corpus, trainer)
    bos_id = backend.token_to_id(BOS_TOKEN)
    eos_id = backend.token_to_id(EOS_TOKEN)
    backend.post_processor = processors.TemplateProcessing(
        single=f"{BOS_TOKEN} $A {EOS_TOKEN}",
        special_tokens=[(BOS_TOKEN, bos_id), (EOS_TOKEN, eos_id)],
    )

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token=PAD_TOKEN,
        unk_token=UNK_TOKEN,
        bos_token=BOS_TOKEN,
        eos_token=EOS_TOKEN,
        additional_special_tokens=[ACT_TOKEN],
    )
    if save_path is not None:
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(str(save_path))
    return tokenizer


def load_text_tokenizer(path: str | Path) -> PreTrainedTokenizerFast:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no tokenizer saved at {path}")
    return PreTrainedTokenizerFast.from_pretrained(str(path))


def load_pretrained_tokenizer(model_id: str) -> PreTrainedTokenizerFast:
    """Use a hub tokenizer instead (needs network access on first call).

    Kept as a one-liner so that pointing the pipeline at a real pretrained VLA
    backbone - ``openvla/openvla-7b``, ``meta-llama/Llama-2-7b-hf`` - does not
    require touching anything else.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def encode_instructions(
    tokenizer: PreTrainedTokenizerFast,
    instructions: Sequence[str],
    max_length: int,
) -> list[list[int]]:
    batch = tokenizer(
        [normalise_text(t) for t in instructions],
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )
    return batch["input_ids"]
