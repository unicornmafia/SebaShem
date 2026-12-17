"""AES - Ancient Egyptian Sentences (https://github.com/simondschweitzer/aes, CC BY-SA 4.0).

The January 2018 TLA database as sentences, with each text's id and period and, for
about a third of the words, their signs. (Hugging Face's ``bbaw_egyptian`` is the same
data without ids and periods.) Translations are the editors': mostly German, some English.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from sebashem_text import canonical_sign, normalize_transliteration, scholarly_transliteration
from sebashem_trainer.corpus.spelling import NOMINAL, STATIVE, UNSURE, VERB, join_endings
from sebashem_trainer.corpus.tla import _ANGLES, _tla_letters

# Words that are common in Late Egyptian and rare in Middle Egyptian. New Kingdom texts
# are in either, and the period alone doesn't say which; the share of these words does.
LATE_EGYPTIAN_WORDS = frozenset("pꜣ nꜣ pꜣy tꜣy nꜣy mtw bn bw =w twj twk jw=w jwjr n:jm m-jri̯ m-ḏi̯ jw: j:jri̯".split())
LATE_EGYPTIAN_SHARE = 0.04
LATE_PERIODS = frozenset({"TIP - Roman times"})
LATE_CORPORA = frozenset({"bbawhistbiospzt", "bbawtempelbib", "bbawgraeberspzt", "bbawtotenlit"})

_EDITORIAL = re.compile(rf"[()\[\]⸢⸣{_ANGLES}⸮?{{}}]")
_LACUNA = re.compile(r"\.\.|_|…|//|--")
_NOT_EGYPTIAN = re.compile(r"[celouvGIJLMNOPQRUVWYZ']|subst")  # leftover notes and typos
# Number markers: ``sr.w[.pl]``, ``rnp,t.pl``, ``Tꜣ.du``, and typos such as ``Ḫt.wpl``.
_PLURAL = re.compile(rf"[.,]?(?P<open>[(\[⸢{_ANGLES}{{⸮]*)[.,]?(?P<mark>pl|du(?![\w̯]))")
_HIERO_JUNK = re.compile(r'"[^"]*"|\\\S*|[\[\]{}?&()*:<>/]')


@dataclass
class Sentence:
    text: str          # id of the text it is from
    corpus: str
    period: str
    translit: str      # corpus layout (``Hm .f``)
    translit_scholarly: str
    mdc: str | None    # only if every written word has its signs
    translation: str   # the editor's, German or English
    words: list[tuple[str, str]]  # (MdC, scholarly transliteration) of words with signs
    aligned: list[tuple[str, str]] | None = None  # every token with its MdC, if ``mdc`` is known


def _is_late_egyptian(period: str, corpus: str, words: list[str]) -> bool:
    if period in LATE_PERIODS or (period == "unknown" and corpus in LATE_CORPORA) or corpus == "bbawramessiden" or (corpus == "bbawbriefe" and period != "MK & SIP"
                                                               and period != "OK & FIP"):
        return True
    late = sum(_EDITORIAL.sub("", w) in LATE_EGYPTIAN_WORDS for w in words)
    return late >= LATE_EGYPTIAN_SHARE * max(len(words), 1)


def _word(token: dict) -> str:
    """One AES word in TLA's notation, number markers as ``.PL`` / ``.DU``."""
    w = _PLURAL.sub(lambda m: m["open"] + "." + m["mark"].upper(), token["written_form"])
    w = re.sub(r"(?<=[^\s\d]),(?=[^\s\d])", ".", w)  # AES: ``sḫ,tj``; TLA: ``sḫ.tꞽ``
    return w.replace("~", "")


def _form(token: dict) -> str:
    inflection = token.get("inflection") or ""
    if inflection == "pseudoParticiple":
        return STATIVE
    if inflection in ("infinitive", "participle", "relativeform"):
        return NOMINAL
    if token.get("pos") != "verb" and not inflection:
        return NOMINAL
    return VERB if inflection else UNSURE


def _words(tokens: list[dict]) -> list[str]:
    return [join_endings(re.sub(r"[\[\](){}⸮?]", "", _tla_letters(_word(t))), _form(t)) for t in tokens]


def _translit(tokens: list[dict]) -> tuple[str, str]:
    scholarly = scholarly_transliteration(" ".join(_words(tokens)))
    return normalize_transliteration(scholarly), scholarly


def _signs(token: dict) -> str | None:
    """The word's MdC, ``""`` if the word isn't written, None if its signs aren't recorded."""
    hiero = token.get("hiero")
    if not hiero:
        bare = re.sub(rf"\([^()]*\)|[{_ANGLES}][^{_ANGLES}]*[{_ANGLES}]|[=.,\s]", "", token["written_form"])
        return "" if not bare else None
    if "//" in hiero or re.search(r"(?:^|[-:*])[hv]?/", hiero):
        return None
    codes = [canonical_sign(c) for c in _HIERO_JUNK.sub("-", hiero).split("-") if c.strip()]
    return "-".join(codes) or None


def load_sentences(path: Path, late_egyptian: bool = False) -> list[Sentence]:
    """Undamaged sentences from a directory of AES ``*.json`` files, by default without
    Late Egyptian texts and anything after the New Kingdom."""
    out = []
    for file in sorted(path.glob("*.json")):
        texts = defaultdict(list)
        for s in json.loads(file.read_text(encoding="utf-8")).values():
            texts[s["text"]].append(s)
        for text, sentences in texts.items():
            words = [t["written_form"] for s in sentences for t in s["token"]]
            if not late_egyptian and _is_late_egyptian(sentences[0]["date"], sentences[0]["corpus"], words):
                continue
            for s in sentences:
                tokens = [t for t in s["token"] if t["written_form"].strip()]
                if not tokens or any(_LACUNA.search(t["written_form"]) for t in tokens):
                    continue
                plain, scholarly = _translit(tokens)
                if not plain or _NOT_EGYPTIAN.search(plain):
                    continue
                signs = [_signs(t) for t in tokens]
                pairs = [(m, _translit([t])[1]) for m, t in zip(signs, tokens) if m]
                written = all(m is not None for m in signs)
                out.append(Sentence(
                    text=text, corpus=s["corpus"], period=s["date"], translit=plain, translit_scholarly=scholarly,
                    mdc="-".join(m for m in signs if m) if written else None,
                    translation=" ".join((s.get("sentence_translation") or "").split()), words=pairs,
                    aligned=list(zip(signs, _words(tokens))) if written else None))
    return out
