"""The St Andrews corpus with its hieroglyphs (https://mjn.host.cs.st-andrews.ac.uk/egyptian/texts/).

``resources/XHi*.xml`` holds a text's signs by manuscript line and ``resources/XTr*.txt``
its transliteration and English by phrase, with the line starts marked. Here each phrase
gets its own signs (see :mod:`align`).
"""

from __future__ import annotations

import re
from pathlib import Path

from sebashem_text import normalize_transliteration, scholarly_transliteration, sign_codes
from sebashem_trainer.corpus.align import SignSounds, letters
from sebashem_trainer.corpus.nederhof import parse_nederhof_file, strip_tags
from sebashem_trainer.corpus.res import load_lines
from sebashem_trainer.corpus.spelling import statives
from sebashem_trainer.records import Record

_LINE = re.compile(r"<(\d+(?:[.,]\d+)?[a-z]?)>")
MIN_SCORE = -1.5


def _clean(text: str) -> str:
    """Drop notes and position tags; a word broken across lines is rejoined."""
    s = re.sub(r"<note>.*?</note>|<no>.*?</no>", "", text, flags=re.S)
    return " ".join(re.sub(r"<[^<>]*>", "", s).split())


def _blocks(lines: list[tuple[str, str]], phrases: list[str]):
    """Runs of phrases and the manuscript lines they fill exactly: both start at a line marker."""
    index = {label: i for i, (label, _) in enumerate(lines)}
    starts = [(0, 0)]
    for i, phrase in enumerate(phrases):
        m = _LINE.match(phrase.strip())
        line = index.get(m.group(1)) if m else None
        if line is not None and line > starts[-1][1] and i > starts[-1][0]:
            starts.append((i, line))
    # Markers that number something else (Ptahhotep's verses) would cut in the wrong places.
    if len(starts) > 1 and sum(len(_LINE.findall(p)) for p in phrases) > 1.5 * len(lines):
        starts = starts[:1]
    for (p0, l0), (p1, l1) in zip(starts, starts[1:] + [(len(phrases), len(lines))]):
        yield p0, p1, [s for _, mdc in lines[l0:l1] for s in _groups(mdc)]


def _groups(mdc: str) -> list[str]:
    return [g for g in re.split(r"-(?![^()]*\))", mdc) if g]


def _units(groups: list[str]) -> tuple[list[str], list[int]]:
    """All signs (lost groups as ``//``) and the group each is in."""
    signs, owner = [], []
    for i, group in enumerate(groups):
        codes = ["//"] if group == "//" else sign_codes(group)
        signs += codes
        owner += [i] * len(codes)
    return signs, owner


def load_text(hi: Path, tr: Path, sounds: SignSounds) -> list[Record]:
    paragraphs = [p for p in parse_nederhof_file(tr) if _clean(p[1])]  # some verses are only numbers
    raw = [t for _, t, _ in paragraphs]
    records = []
    for p0, p1, groups in _blocks(load_lines(hi), raw):
        signs, owner = _units(groups)
        words = [[letters(w) for w in re.split(r"[\s\-=]+", scholarly_transliteration(_clean(t)))] for t in raw[p0:p1]]
        # Ptahhotep's signs are complete but only its opening is translated.
        untranslated = len(signs) > 2.5 * sum(len(w) for phrase in words for w in phrase)
        cuts, scores = sounds.align(signs, words, free_end=untranslated) if signs else ([], [])
        start = 0
        for k, (_, translit, english) in enumerate(paragraphs[p0:p1]):
            text = _clean(translit)
            scholarly = statives(scholarly_transliteration(text))
            mdc = None
            if cuts:
                end = cuts[k]
                run = signs[start:end]
                if run and "//" not in run and scores[k] >= MIN_SCORE and not re.search(r"\[|\.\.\.", text):
                    mdc = _layout(groups, owner, start, end)
                start = end
            records.append(Record(origin=tr.name, mdc=mdc, translit=normalize_transliteration(scholarly) or None,
                                  translit_scholarly=scholarly or None,
                                  translation=" ".join(strip_tags(english).split()) or None))
    return records


def _layout(groups: list[str], owner: list[int], start: int, end: int) -> str:
    """Signs ``start:end`` with their grouping; a group the phrase shares is given sign by sign."""
    out = []
    i = start
    while i < end:
        g = owner[i]
        j = i
        while j < end and owner[j] == g:
            j += 1
        whole = (i == 0 or owner[i - 1] != g) and (j == len(owner) or owner[j] != g)
        out.append(groups[g] if whole else "-".join(sign_codes(groups[g])[i - owner.index(g):j - owner.index(g)]))
        i = j
    return "-".join(out)


def load(root: Path, sounds: SignSounds) -> list[Record]:
    """Every English ``*Tr*.txt`` phrase, with its signs where the text has them."""
    resources = root / "resources"
    records = []
    for tr in sorted(resources.glob("*Tr*.txt")):
        if tr.stem.endswith("Nld"):  # Dutch
            continue
        hi = resources / (tr.stem.replace("Tr", "Hi") + ".xml")
        if hi.exists():
            records += load_text(hi, tr, sounds)
            continue
        for _, translit, english in parse_nederhof_file(tr):
            text = _clean(translit)
            scholarly = statives(scholarly_transliteration(text))
            records.append(Record(origin=tr.name, translit=normalize_transliteration(scholarly) or None,
                                  translit_scholarly=scholarly or None,
                                  translation=" ".join(strip_tags(english).split()) or None))
    return records
