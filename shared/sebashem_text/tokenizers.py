"""Tokenizers named in a model's manifest.

The trainer writes pre-tokenized (space separated) files for OpenNMT and records
the tokenizer names in ``sebashem.json``; the API looks them up here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from sebashem_text.mdc import merged_sign_codes, sign_codes, tokenize_mdc

SPACE_MARK = "▁"
END = "</s>"


@dataclass(frozen=True)
class Tokenizer:
    name: str
    encode: Callable[[str], list[str]]
    decode: Callable[[list[str]], str]
    # Tokens between two of the units a source is written in (ByT5: the space byte).
    separator: int = 0


def _chars_encode(text: str) -> list[str]:
    return [SPACE_MARK if ch == " " else ch for ch in " ".join(text.split())]


def _chars_decode(tokens: list[str]) -> str:
    return " ".join("".join(tokens).replace(SPACE_MARK, " ").split())


TOKENIZERS = {
    t.name: t
    for t in (
        # Word level, as in the original notebooks (OpenNMT's default split).
        Tokenizer("whitespace", str.split, " ".join),
        # MdC sign codes and layout operators, e.g. ``D21 : Q3 - D36``.
        Tokenizer("mdc", tokenize_mdc, "".join),
        # Sign codes only (no layout operators), canonicalized; lets layout-free
        # sources (TLA, dictionaries) and JSesh MdC share one vocabulary.
        Tokenizer("signs", sign_codes, "-".join),
        # The same with variants of a sign merged (plural strokes 3 / Z2 / Z3 / Z1*Z1*Z1, V31 / V31A).
        Tokenizer("merged_signs", merged_sign_codes, "-".join),
        # Character level with ``▁`` for spaces; used for transliteration output,
        # where the vocabulary is too sparse for word level with little data.
        Tokenizer("chars", _chars_encode, _chars_decode),
    )
}


def _bytes(text: str) -> list[str]:
    """ByT5's tokens: one per UTF-8 byte, named by the character with that code (``ḥ`` -> 3)."""
    return [chr(b) for b in text.encode("utf-8")]


def _bytes_decode(tokens: list[str]) -> str:
    data = bytes(ord(t) for t in tokens if len(t) == 1 and ord(t) < 256)
    return " ".join(data.decode("utf-8", errors="replace").split())


def _byt5_source(inner: Tokenizer) -> Tokenizer:
    """``byt5:<name>``: ``name``'s units written out with spaces, as the fine-tuning data was, in bytes."""
    def encode(text: str) -> list[str]:
        units = inner.encode(text)
        return _bytes(" ".join(units)) + [END] if units else []
    return Tokenizer(f"byt5:{inner.name}", encode, _bytes_decode, separator=1)


# Byte level output of a fine-tuned ByT5 model.
BYT5 = Tokenizer("byt5", _bytes, _bytes_decode)


def _sentencepiece(path: Path, end: list[str]) -> Tokenizer:
    from sentencepiece import SentencePieceProcessor

    model = SentencePieceProcessor(model_file=str(path))
    return Tokenizer("sentencepiece", lambda text: model.encode(text, out_type=str) + end if text.strip() else [],
                     lambda tokens: model.decode([t for t in tokens if t != END]))


def load_tokenizer(name: str, model_dir: Path, side: str) -> Tokenizer:
    """The tokenizer ``name`` of a model's manifest for its ``side`` (``src`` / ``tgt``).

    ``sentencepiece`` (fine-tuned pretrained models) reads ``src.spm`` / ``tgt.spm``
    from the model's directory; the others need no files. ``byt5`` is ByT5's bytes, and
    ``byt5:<name>`` a source tokenized by ``name`` and then written out in bytes."""
    if name == "sentencepiece":
        return _sentencepiece(model_dir / f"{side}.spm", [END] if side == "src" else [])
    if name == "byt5":
        return BYT5
    if name.startswith("byt5:"):
        return _byt5_source(get_tokenizer(name.removeprefix("byt5:")))
    return get_tokenizer(name)


def get_tokenizer(name: str) -> Tokenizer:
    try:
        return TOKENIZERS[name]
    except KeyError:
        raise ValueError(f"unknown tokenizer {name!r}; expected one of {sorted(TOKENIZERS)}") from None
