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


def _sentencepiece(path: Path, end: list[str]) -> Tokenizer:
    from sentencepiece import SentencePieceProcessor

    model = SentencePieceProcessor(model_file=str(path))
    return Tokenizer("sentencepiece", lambda text: model.encode(text, out_type=str) + end if text.strip() else [],
                     lambda tokens: model.decode([t for t in tokens if t != END]))


def load_tokenizer(name: str, model_dir: Path, side: str) -> Tokenizer:
    """The tokenizer ``name`` of a model's manifest for its ``side`` (``src`` / ``tgt``).

    ``sentencepiece`` (fine-tuned pretrained models) reads ``src.spm`` / ``tgt.spm``
    from the model's directory; the others need no files."""
    if name == "sentencepiece":
        return _sentencepiece(model_dir / f"{side}.spm", [END] if side == "src" else [])
    return get_tokenizer(name)


def get_tokenizer(name: str) -> Tokenizer:
    try:
        return TOKENIZERS[name]
    except KeyError:
        raise ValueError(f"unknown tokenizer {name!r}; expected one of {sorted(TOKENIZERS)}") from None
