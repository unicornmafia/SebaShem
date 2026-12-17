"""Thesaurus Linguae Aegyptiae data, as prepared in SebaSebaDictionary/dictionaries.

* ``train.jsonl`` / ``train_en.jsonl``: TLA "Original Earlier Egyptian sentences"
  (CC BY-SA 4.0). Unicode hieroglyphs and Unicode transliteration, word-aligned.
* ``tla_wordlist.jsonl``: one line per lemma with its attested spellings
  (``"gardiner": "I9 Z4"``), built by ``build_tla_wordlist.py``.

The English in ``train_en.jsonl`` is a MarianMT translation of TLA's German, so it
is only loaded when a source asks for it with ``translation: true``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from sebashem_text import (
    hieroglyphs_to_mdc,
    normalize_translation,
    normalize_transliteration,
    scholarly_transliteration,
    unicode_to_mdc_translit,
)
from sebashem_trainer.corpus.spelling import (
    NOMINAL, STATIVE, UNSURE, VERB, conventional_letters, join_endings,
)
from sebashem_trainer.records import Record

# TLA marks number after the word instead of writing the ending: nṯr.PL, ḥtp.t.PL, kꜣ(.PL), rmn.DU.
_NUMBER_MARKER = re.compile(r"(?P<word>[^\s\-=]*?)[.,]?(?P<number>PL|DU)(?=$|[\s\-=.,])")
# Angle brackets come in three Unicode pairs.
_ANGLES = "\u27e8\u27e9\u2329\u232a\u3008\u3009"
_MARKER_BRACKETS = re.compile(rf"[()\[\]⸢⸣{_ANGLES}⸮?](?=[.,()\[\]⸢⸣{_ANGLES}⸮?]*(?:PL|DU))"
                              rf"|(?<=PL)[)\]⸣{_ANGLES}?]+|(?<=DU)[)\]⸣{_ANGLES}?]+")


def _with_number_ending(word: str, number: str) -> str:
    stem, dot, ending = word.rpartition(".")
    if not dot:
        return word + (".w" if number == "PL" else ".wy") if word else ""
    ending = ending.replace("ꞽ", "i").replace("j", "i")
    if number == "PL":
        if ending.endswith("t") and not ending.endswith("wt"):
            ending = ending[:-1] + "wt"
        elif not ending.endswith(("w", "wt")):
            ending += "w" if ending.endswith(("i", "y")) else ".w"
    elif ending.endswith("t"):
        ending += "y"
    elif ending.endswith(("ti", "wi")):
        ending = ending[:-1] + "y"
    elif ending.endswith("w"):
        ending += "y"
    elif not ending.endswith(("ty", "wy")):
        ending += ".wy"
    return f"{stem}.{ending}"


def write_number_endings(text: str) -> str:
    """Spell out the plural and dual: ``nṯr.PL`` -> ``nṯr.w``, ``ḥm.t.PL`` -> ``ḥm.wt``,
    ``sr.w.PL`` -> ``sr.w``, ``rmn.DU`` -> ``rmn.wy``, ``ꞽr.t.DU`` -> ``ꞽr.ty``."""
    if "PL" not in text and "DU" not in text:
        return text
    text = re.sub(r"\{[.,]?(?:PL|DU)\}", "", text)  # a plural the editor deletes
    text = _MARKER_BRACKETS.sub("", text)
    text = re.sub(r"[.,]?(PL|DU)[.,]?t\b", r".t.\1", text)  # wꜣ.PLt
    return _NUMBER_MARKER.sub(lambda m: _with_number_ending(m["word"].replace(",", "."), m["number"]), text)


def _tla_letters(text: str) -> str:
    """TLA's Unicode transliteration -> MdC-ASCII letters, keeping ``=`` and ``.``."""
    s = write_number_endings(conventional_letters(text.replace("≡", "=")))  # kꜣ≡ꞽ -> kA=i
    # TLA writes the special phonemes with Unicode letters, so capitals only mark
    # names (Wnis, Ꞽmn); lowercase before MdC ASCII gives case a meaning (h/H, s/S).
    s = s.lower()
    s = s.replace("\u1e96", "X").replace("h\u0331", "X").replace("\u1e71", "t").replace("\u02be", "")
    s = unicode_to_mdc_translit(s)
    s = s.replace("u\u032f", "w").replace("ı", "i")  # zꜣu̯ -> zAw
    s = s.replace(":", ".")  # ꞽ:nḏ -> i.nD
    s = re.sub("[\u0300-\u036f]", "", s)  # remaining combining marks, e.g. the breve in i̯ / u̯
    return re.sub(rf"[!+~/⁝ø⸢⸣{_ANGLES}]|[\U00013000-\U0001343F]", "", s)


def _form(gloss: str) -> str:
    """Which endings a word takes, from TLA's glossing (``V\\res-3sg.m``, ``N.f:sg``)."""
    if "\\res" in gloss:
        return STATIVE
    if re.match(r"V\S*\\(?:inf|ptcp|rel)", gloss):
        return NOMINAL
    if gloss == "V":
        return UNSURE
    return VERB if re.match(r"(?:V|AUX)(?![a-z])", gloss) else NOMINAL


def tla_words(text: str, glossing: str = "") -> list[str]:
    """Each TLA token (suffix pronouns are their own) in the common spelling."""
    words, glosses = text.split(), glossing.split()
    if len(glosses) != len(words):
        glosses = [""] * len(words)
    return [join_endings(re.sub(r"[(){}\[\]]", "", _tla_letters(w)), _form(g)) for w, g in zip(words, glosses)]


def tla_translit_scholarly(text: str, glossing: str = "") -> str:
    """``ḥm.t =f``, ``ḥtp.w`` (glossed as a stative) -> ``Hmt=f``, ``Htp=w``;
    see :mod:`sebashem_trainer.corpus.spelling`."""
    return scholarly_transliteration(" ".join(tla_words(text, glossing)))


def tla_translit_to_mdc(text: str, glossing: str = "") -> str:
    """``ḥm.t =f``, ``kꜣ.PL`` -> MdC-ASCII corpus format (``Hmt .f``, ``kAw``)."""
    return normalize_transliteration(tla_translit_scholarly(text, glossing))


def _read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_sentences(path: Path, origin: str | None, with_translation: bool) -> list[Record]:
    records = []
    for row in _read_jsonl(path):
        translation = row.get("translation") if with_translation else None
        records.append(Record(
            origin=origin or path.name,
            mdc=hieroglyphs_to_mdc(row.get("hieroglyphs", "")) or None,
            translit=tla_translit_to_mdc(row.get("transliteration", ""), row.get("glossing", "")) or None,
            translation=normalize_translation(translation) if translation else None,
            translit_scholarly=tla_translit_scholarly(row.get("transliteration", ""),
                                                      row.get("glossing", "")) or None,
        ))
    return records


def load_wordlist(path: Path, origin: str | None, min_count: int) -> list[Record]:
    """One record per attested spelling of each lemma."""
    records = []
    for row in _read_jsonl(path):
        translit = tla_translit_to_mdc(row.get("lemma", ""))
        scholarly = tla_translit_scholarly(row.get("lemma", ""))
        if not translit:
            continue
        for spelling in row.get("spellings", []):
            if spelling.get("count", 1) < min_count:
                continue
            mdc = "-".join(spelling.get("gardiner", "").split())
            if mdc:
                records.append(Record(origin=origin or path.name, mdc=mdc, translit=translit,
                                      translit_scholarly=scholarly or None))
    return records
