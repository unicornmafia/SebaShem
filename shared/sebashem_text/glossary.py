"""Dictionary meanings written into the translator's input.

    ir.n=i Smt m xntyt   ->   ir.n=i (make; do) Smt (walk; gait) m xntyt (sail southward)

The translator then needn't have learnt every word: a glossary (word form -> short English
meaning) supplies the rare ones, at training and at translation time alike.
"""

from __future__ import annotations

import re

_PRONOUN = r"(?:i|k|T|f|s|sy|si|n|Tn|tn|sn|w|wi|kwi?|ti|tiwny|wy|ny|fi|st)"
_SUFFIX = re.compile(rf"=.*$|\.{_PRONOUN}$")
_TENSE = re.compile(r"\.(?:n|tw|in|xr|kA|t|w|wt|y|ti)$")


def stems(word: str) -> list[str]:
    """Forms to look up for ``word``, the most exact first, without pronouns and endings."""
    out = [word.split("=")[0]]
    bare = word
    for pattern in (_SUFFIX, _TENSE, _TENSE):
        bare = pattern.sub("", bare)
        out.append(bare)
    plain = bare.replace(".", "")
    out.append(plain)
    if len(plain) > 2:
        if plain.endswith("wt"):
            out += [plain[:-2] + "t", plain[:-2]]
        elif plain.endswith(("w", "t", "y")):
            out.append(plain[:-1])
        if plain.endswith("wy"):
            out.append(plain[:-2])
    return list(dict.fromkeys(s.replace(".", "") for s in out if s))


def lookup(word: str, glossary: dict[str, str]) -> str:
    """The meaning of ``word``, "" for one that needs none, or if it is unknown."""
    for s in stems(word):
        if s in glossary:
            return glossary[s]
    if "-" in word:
        parts = [lookup(p, glossary) for p in word.split("-")]
        return ", ".join(p for p in parts if p)
    return ""


def annotate(translit: str, glossary: dict[str, str]) -> str:
    """``translit`` (scholarly layout) with the meaning of each known word after it."""
    out = []
    for word in translit.split():
        gloss = lookup(word, glossary)
        out.append(f"{word} ({gloss})" if gloss else word)
    return " ".join(out)
