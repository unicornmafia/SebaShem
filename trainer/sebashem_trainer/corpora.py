"""Build the prepared corpora: every source in one format, with English throughout.

``sebashem-train corpora`` reads TLA, AES and the St Andrews corpus and writes
``<out>/{tla,aes,st_andrews}.jsonl``, one object per sentence or phrase::

    {"origin": "aes:6VQG...", "period": "MK & SIP", "mdc": "D21:Q3-D36",
     "translit": "Hm .f", "translit_scholarly": "Hm=f", "german": "...", "english": "..."}

``split`` says what a row may be used for. ``test``: Sinuhe, from the JSesh edition.
``valid``: the Shipwrecked Sailor and a sample of AES texts and TLA sentences. ``train``:
the rest, without any other copy or quotation of the Sinuhe and Shipwrecked texts (found by
their consonants, see :class:`Overlap`); those copies are ``left_out``.

``mdc`` and ``english`` may be null. German is translated separately (it takes hours) by
``tools/translate_german.py``, which fills ``<out>/de_en.jsonl``; this merges what is there.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from sebashem_text import hieroglyphs_to_mdc, normalize_transliteration, scholarly_transliteration, sign_codes
from sebashem_text.glossary import annotate
from sebashem_trainer.corpus import aes, glossary, jsesh, st_andrews
from sebashem_trainer.corpus.align import SignSounds, letters
from sebashem_trainer.corpus.german import clean_translation, is_english, is_lacunose, plain_english
from sebashem_trainer.corpus.tla import _read_jsonl, tla_translit_scholarly, tla_translit_to_mdc, tla_words

CACHE = "de_en.jsonl"


@dataclass
class Row:
    origin: str
    period: str | None
    mdc: str | None
    translit: str
    translit_scholarly: str
    german: str | None
    english: str | None
    split: str = "train"
    glossed: str | None = None  # the transliteration with dictionary meanings, see sebashem_text.glossary
    aligned: list[tuple[str, str]] | None = None  # (MdC, word) pairs; not written out


class Overlap:
    """Recognizes passages of some texts in any spelling or edition, by runs of 7 consonants."""

    N = 7

    def __init__(self, passages: list[str]):
        text = "".join(letters(p) for p in passages)
        self.runs = {text[i:i + self.N] for i in range(len(text) - self.N + 1)}

    def share(self, translit: str) -> float:
        w = letters(translit)
        runs = [w[i:i + self.N] for i in range(len(w) - self.N + 1)]
        return sum(r in self.runs for r in runs) / len(runs) if runs else 0.0


def assign_splits(rows: list[Row], is_test, is_valid, seed: int = 1234) -> None:
    """Set ``split`` on every row (see the module docstring)."""
    held = Overlap([r.translit_scholarly for r in rows if is_test(r) or is_valid(r)])
    texts = defaultdict(list)
    for r in rows:
        if is_test(r) or is_valid(r):
            r.split = "test" if is_test(r) else "valid"
        else:
            r.split = "left_out" if held.share(r.translit_scholarly) > 0.4 else "train"
            if ":" in r.origin:
                texts[r.origin].append(r)
    for text in texts.values():  # another copy: leave out its restored and variant lines too
        if len(text) > 2 and sum(r.split == "left_out" for r in text) > 0.3 * len(text):
            for r in text:
                r.split = "left_out"

    rng = random.Random(seed)
    sample = {o for o in sorted(texts) if o.startswith("aes:") and rng.random() < 0.02}
    chosen = [r for r in rows if r.split == "train" and (r.origin in sample or (r.origin == "tla" and rng.random() < 0.03))]
    for r in chosen:
        r.split = "valid"
    # A formula that training has too says nothing about new text.
    trained = {letters(r.translit_scholarly) for r in rows if r.split == "train"}
    for r in chosen:
        if letters(r.translit_scholarly) in trained:
            r.split = "train"


def _split_language(text: str) -> tuple[str | None, str | None]:
    """The editor's translation as (German, English), one of which is None."""
    text = clean_translation(text or "")
    if not text or is_lacunose(text):
        return None, None
    return (None, text) if is_english(text) else (text, None)


def read_tla(path: Path) -> tuple[list[Row], Counter]:
    rows, words = [], Counter()
    for r in _read_jsonl(path):
        signs, translit = r["hieroglyphs"], r["transliteration"]
        scholarly = tla_translit_scholarly(translit, r.get("glossing", ""))
        if not scholarly:
            continue
        german, english = _split_language(r.get("translation_de") or r.get("translation"))
        before = r.get("dateNotBefore") or ""
        rows.append(Row("tla", before or None, hieroglyphs_to_mdc(signs) or None, tla_translit_to_mdc(translit, r.get("glossing", "")),
                        scholarly, german, english))
        if len(signs.split()) == len(translit.split()):
            rows[-1].aligned = list(zip(map(hieroglyphs_to_mdc, signs.split()),
                                        tla_words(translit, r.get("glossing", ""))))
            for h, w in zip(signs.split(), translit.split()):
                words[tuple(sign_codes(hieroglyphs_to_mdc(h))), letters(tla_translit_scholarly(w))] += 1
    return rows, words


def read_aes(path: Path, known: set[str]) -> tuple[list[Row], Counter]:
    """AES sentences that aren't in ``known`` (consonants of TLA's, the same database)."""
    rows, words = [], Counter()
    for s in aes.load_sentences(path):
        for mdc, w in s.words:
            words[tuple(sign_codes(mdc)), letters(w)] += 1
        if letters(s.translit_scholarly) in known:
            continue
        german, english = _split_language(s.translation)
        if s.mdc or german or english:
            rows.append(Row(f"aes:{s.text}", s.period, s.mdc, s.translit, s.translit_scholarly, german, english,
                            aligned=s.aligned))
    return rows, words


def fragments(rows: list[Row], per_sentence: int = 3, seed: int = 1234) -> list[Row]:
    """Random stretches of 1-8 words from the word-aligned training sentences. JSesh editions
    are divided into phrases, and a model that has only seen sentences completes those."""
    rng, out = random.Random(seed), []
    for r in rows:
        if r.split != "train" or not r.aligned or len(r.aligned) < 3:
            continue
        # A suffix pronoun stays with its word.
        starts = [i for i, (_, w) in enumerate(r.aligned) if not w.startswith("=")] + [len(r.aligned)]
        if len(starts) < 3:
            continue
        for _ in range(per_sentence):
            n = rng.randint(1, min(8, len(starts) - 2))
            k = rng.randrange(len(starts) - n)
            part = r.aligned[starts[k]:starts[k + n]]
            mdc = "-".join(m for m, _ in part if m)
            text = scholarly_transliteration(" ".join(w for _, w in part))
            if mdc and text:
                out.append(Row(r.origin, r.period, mdc, normalize_transliteration(text), text, None, None))
    return out


def read_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return {r["de"]: r["en"] for r in _read_jsonl(path)}


def build(tla_path: Path, aes_path: Path, st_andrews_path: Path, sinuhe_path: Path, out: Path,
          wordlist: Path | None = None, dictionary: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tla_rows, words = read_tla(tla_path)
    aes_rows, aes_words = read_aes(aes_path, {letters(r.translit_scholarly) for r in tla_rows})
    words.update(aes_words)
    sounds = SignSounds.train([(list(signs), w, n) for (signs, w), n in words.items() if signs and w])
    st_rows = [Row(f"st_andrews:{r.origin}", None, r.mdc, r.translit, r.translit_scholarly, None, r.translation)
               for r in st_andrews.load(st_andrews_path, sounds) if r.translit]

    sinuhe = [Row("sinuhe", None, r.mdc, normalize_transliteration(r.translit_scholarly), r.translit_scholarly, None,
                  r.translation) for r in jsesh.load([sinuhe_path]) if r.translit_scholarly]
    assign_splits(tla_rows + aes_rows + st_rows + sinuhe, is_test=lambda r: r.origin == "sinuhe",
                  is_valid=lambda r: r.origin.startswith("st_andrews:Shipwrecked"))

    pieces = fragments(tla_rows + aes_rows)
    english = read_cache(out / CACHE)
    if wordlist and dictionary:
        held = {r.origin for r in aes_rows if r.split != "train"}
        glosses, german = glossary.build(aes_path, wordlist, dictionary, lambda text: f"aes:{text}" in held, english)
        (out / "glossary.json").write_text(json.dumps(glosses, ensure_ascii=False, indent=0, sort_keys=True), encoding="utf-8")
        (out / "glosses_de.json").write_text(json.dumps(german, ensure_ascii=False, indent=0), encoding="utf-8")
        for r in tla_rows + aes_rows + st_rows + sinuhe:
            r.glossed = annotate(r.translit_scholarly, glosses)
    stats = {}
    for name, rows in (("tla", tla_rows), ("aes", aes_rows), ("st_andrews", st_rows), ("sinuhe", sinuhe),
                       ("fragments", pieces)):
        for r in rows:
            if r.german and not r.english:
                r.english = english.get(r.german)
            if r.english:
                r.english = plain_english(r.english)
        (out / f"{name}.jsonl").write_text("".join(json.dumps({k: v for k, v in asdict(r).items() if k != "aligned"}, ensure_ascii=False) + "\n" for r in rows),
                                           encoding="utf-8")
        stats[name] = {"rows": len(rows), "with_signs": sum(bool(r.mdc) for r in rows),
                       "splits": dict(Counter(r.split for r in rows)),
                       "with_english": sum(bool(r.english) for r in rows),
                       "german_to_translate": len({r.german for r in rows if r.german and not r.english})}
    return stats
