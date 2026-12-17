"""One spelling for all sources: that of the Sinuhe JSesh editions and Nederhof's texts.

    TLA / AES                           here
    nTr.w, Hm.t, ir.i-pa.t, n.t         nTrw, Hmt, iri-pat, nt        nouns, adjectives, names
    iri.t (infinitive), wbn.w (ptcp.)   irt, wbnw                     nominal forms of verbs
    iri.n=f, pri=i, iri.t.n=f           ir.n=f, pr=i, irt.n=f         weak radical left out
    rDi.n=f, di=f                       the same                      except rdi / di
    r (mouth), im.i-r, n.t (city)       rA, imi-rA, niwt
    n.i, n.i.t (genitive), raw, nswt    n, nt, ra, nsw

Dots stay before the tense and voice endings (.n .tw .in .xr .kA) and the other endings
of finite verbs (``sDm.w``, ``sDm.t=f``); suffix pronouns and statives take ``=``.
"""

from __future__ import annotations

import re

VERB = "verb"          # finite, imperative: endings keep their dot
STATIVE = "stative"    # the ending takes =
UNSURE = "unsure"      # a verb of unrecorded form: feminine .t is nearly always nominal
NOMINAL = "nominal"    # everything else, including infinitives, participles, relative forms

_KEEP = r"(?:n|tw|in|xr|kA|kAr)(?![A-Za-z])"
_JOIN = {
    NOMINAL: re.compile(rf"(?<=[A-Za-z])\.(?!{_KEEP}|ti=?(?:fi|si)\b)(?=[A-Za-z])"),
    UNSURE: re.compile(r"(?<=[A-Za-z])\.(?=(?:t|wt|yt|tt)(?![A-Za-z]))"),
}
# Only with a dot after the n: nꞽ.t is the goddess (and queen) Neith.
_GENITIVE = re.compile(r"(?<![^\s\-])n[.,][ꞽj](?:[.,]?([tw]))?(?=$|[\s\-])")
_RE = re.compile(r"(?<![A-Za-z])raw(?![A-Za-z])")
_KING = re.compile(r"(?<![A-Za-z])nsw\.?t(?![A-Za-z])")
_WEAK = re.compile("i̯")
_GIVE = re.compile("(?<![\\w)])(\\(?r?\\)?[dḏ])i̯")
_MOUTH = re.compile("(?<!\\w)([rR])\\(?ʾ\\)?(?!\\w)")
_CITY = re.compile("(?<!\\w)[nN]ʾ(?=[.,]?[(\\[⸢]*[.,]?t)")


def conventional_letters(text: str) -> str:
    """Fix what only the source's Unicode shows: weak radicals (i̯), rʾ, nʾ.t and genitive n.ꞽ."""
    bare = re.sub(r"[()\[\]]", "", text)
    if _GENITIVE.fullmatch(bare):
        text = _GENITIVE.sub(r"n\1", bare)
    text = _CITY.sub("niw", _MOUTH.sub("\\1ꜣ", text))
    return _WEAK.sub("", _GIVE.sub("\\1i", text))


def join_endings(word: str, form: str) -> str:
    """``word`` in MdC letters with the dots that its ``form`` doesn't take removed."""
    if form == STATIVE and "." in word.lstrip("="):
        i = word.rfind(".")
        return word[:i] + "=" + word[i + 1:]
    word = re.sub(r"(?<=[A-Za-z])\.(?=kwi?(?![A-Za-z]))", "=", word)
    word = _JOIN[form].sub("", word) if form in _JOIN else word
    word = re.sub(r"(?<![A-Za-z])(imi?-)r(?=-)", r"\1rA", word)  # im.i-r written without ʾ
    return _KING.sub("nsw", _RE.sub("ra", word))


def statives(text: str) -> str:
    """Nederhof's ``rDi.kw`` / ``ii.ti`` -> ``rDi=kw`` / ``ii=ti`` (but ``ir.ti=fi``)."""
    return re.sub(r"(?<=[A-Za-z])\.(?=(?:kwi?|ti)(?![A-Za-z=]))", "=", text)
