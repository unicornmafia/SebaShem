"""How a model wants its text, as its manifest (``sebashem.json``) says.

``input``     ``corpus`` (default): endings as words, ``sDm .n .f``; ``scholarly``: ``sDm.n=f``
``glossary``  file in the model's directory with word meanings to write into the input
"""

from __future__ import annotations

import json
from pathlib import Path

from sebashem_text.glossary import annotate
from sebashem_text.tokenizers import END, load_tokenizer
from sebashem_text.translit import attach_endings, normalize_transliteration, respell


class ModelText:
    def __init__(self, path: Path, manifest: dict):
        self.src_tokenizer = load_tokenizer(manifest["tokenizers"]["src"], path, "src")
        self.tgt_tokenizer = load_tokenizer(manifest["tokenizers"]["tgt"], path, "tgt")
        self._respell = manifest.get("input_respell") or {}
        self._scholarly = manifest.get("input") == "scholarly"
        glossary = manifest.get("glossary")
        self._glossary = json.loads((path / glossary).read_text(encoding="utf-8")) if glossary else {}

    def normalize(self, transliteration: str) -> str:
        """A transliteration in any layout -> the layout the model was trained on."""
        return (attach_endings if self._scholarly else normalize_transliteration)(transliteration)

    def encode(self, text: str) -> list[str]:
        text = respell(text, self._respell)
        return self.src_tokenizer.encode(annotate(text, self._glossary) if self._glossary else text)

    def position(self, prefix: str) -> int:
        """How many of the input's tokens ``prefix``, its beginning, makes up."""
        n = sum(t != END for t in self.encode(prefix))
        # Where the next unit begins, past the separator that the prefix alone lacks.
        return n + self.src_tokenizer.separator if n else 0

    def decode(self, tokens: list[str]) -> str:
        return self.tgt_tokenizer.decode(tokens)

    def cuts(self, tokens: list[str]) -> list[int]:
        """Positions in output ``tokens`` that are between words."""
        n, name = len(tokens), self.tgt_tokenizer.name
        if name == "chars":
            return [p for p in range(n + 1) if p in (0, n) or tokens[p - 1] == "▁"]
        if name == "byt5":  # after a space byte, so never inside a character
            return [p for p in range(n + 1) if p in (0, n) or tokens[p - 1] == " "]
        if name == "sentencepiece":
            return [p for p in range(n + 1) if p in (0, n) or tokens[p].startswith("▁")]
        return list(range(n + 1))
