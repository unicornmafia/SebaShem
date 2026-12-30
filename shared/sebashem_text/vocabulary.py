"""Known words: which words of a transliteration are attested Middle Egyptian.

The transliteration model reads signs, not words, so among its n best readings some
contain words nobody wrote (``wnwnwnwt``, ``rwDwDd=i``). With ``known_words`` the API
offers only readings whose words are all known: attested in the training corpora,
listed in the lexicon, or in the SebaSeba dictionary, as such or with usual endings
(``sDm.n=f``, ``sDm.tw``, ``nfr.wt``).

A word is checked part by part: compounds split at ``-`` and suffix pronouns at ``=``
(or ``.f`` written the old way). Each part, reduced to its :func:`word_key`, must be
known, or be a known stem plus at most two endings. Names (``^``), numbers, line
markers and lacunae pass. The vocabulary is built by ``sebashem-train vocabulary`` and
saved as ``vocabulary.json`` in the models directory.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from sebashem_text.lexicon import word_key

_SPLIT = re.compile(r"[\s=\-]+")
_STRIP = ".,;:!?()[]<>⸢⸣{}/\"'"
# A suffix pronoun written after a dot (Hm.f, gswi.sy) is a part of its own; .n, .tw, .i and the
# like are endings, checked with their stem.
_DOT_SUFFIX = re.compile(r"\.(f|s|k|sn|tn|T|Tn|sy|st)(?=$|[\s,;:.])")
# Capitals that are not MdC letters (A H S T D X): a name's initial in the dictionaries.
_NAME_CAPITAL = re.compile(r"[BCEFGIJKLMNOPQRUVWYZ]")
# Endings a known stem may carry: verb forms (.n, .tw, .in, .xr, .kA), statives (kwi, ti),
# the feminine, plural and dual (t, w, wt, wy, ty), nisbes (y, ny, nw), and the j/i of weak verbs.
ENDINGS = sorted(["n", "tw", "t", "w", "wt", "y", "wy", "ty", "ti", "tyw", "in", "xr", "kA", "kw", "kwi", "k",
                  "yt", "wi", "ny", "nw", "i"], key=len, reverse=True)
MAX_ENDINGS = 2
MIN_STEM = 2


def word_parts(text: str) -> Iterable[str]:
    """The keys of the parts of the words in ``text`` that are to be checked."""
    text = _DOT_SUFFIX.sub(r"=\1", text)
    for part in _SPLIT.split(text):
        part = part.strip(_STRIP)
        if (not part or part.startswith(("|", "^")) or "..." in part or "…" in part
                or not re.search(r"[A-Za-z]", part)):
            continue
        if key := word_key(part):
            yield key


@dataclass
class Vocabulary:
    words: frozenset[str]

    def _known_key(self, key: str, endings: int = MAX_ENDINGS) -> bool:
        if key in self.words or key.isdigit():
            return True
        return endings > 0 and any(
            key.endswith(e) and len(key) - len(e) >= MIN_STEM and self._known_key(key[:-len(e)], endings - 1)
            for e in ENDINGS)

    def known(self, word: str) -> bool:
        """True if every part of ``word`` is known."""
        return all(self._known_key(k) for k in word_parts(word))

    def unknown(self, text: str) -> list[str]:
        """The words of ``text`` that are not known, in order."""
        return [w for w in text.split() if not self.known(w)]

    # ---------------------------------------------------------------- files

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"words": sorted(self.words)}, ensure_ascii=False, separators=(",", ":")),
                        encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        return cls(frozenset(json.loads(path.read_text(encoding="utf-8"))["words"]))

    # ---------------------------------------------------------------- building

    @classmethod
    def build(cls, corpora: Iterable[str] = (), lexicon: dict | None = None,
              dictionary: Iterable[str] = (), min_count: int = 1) -> "Vocabulary":
        """From the training transliterations (``corpora``: one sentence each; a word must occur
        ``min_count`` times), a lexicon.json's words and readings, and dictionary headwords."""
        counts: Counter[str] = Counter()
        for text in corpora:
            counts.update(word_parts(text))
        words = {k for k, n in counts.items() if n >= min_count}
        if lexicon:
            words.update(lexicon.get("glosses", {}))
            for readings in lexicon.get("spellings", {}).values():
                for reading in readings:
                    words.update(word_parts(reading))
        for headword in dictionary:
            # Dictionary notation: (A) restored letters, + joins, & a capital.
            headword = re.sub(r"[()+&]", "", headword)
            words.update(word_parts(_NAME_CAPITAL.sub(lambda m: m.group(0).lower(), headword)))
        return cls(frozenset(words))
