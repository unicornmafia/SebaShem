"""A word lexicon: dictionary readings of sign spellings and meanings of words.

The models are trained on sentences and do badly on a word or sign on its own (``F39``
read as ``HAb``, ``mryt`` translated as "who are dead"). The lexicon answers those
from dictionaries instead:

- ``spellings``: a word's signs (Gardiner codes, space-separated, as :func:`sign_codes`
  gives them) -> its transliterations, most common first;
- ``glosses``: a transliteration's :func:`word_key` -> its meanings, most common first.

It is built by ``sebashem-train lexicon`` from the TLA word list (spellings with their
attestation counts, and AED English meanings) and Lexicon.txt (``signs;translit;meaning;frequency``),
and saved as ``lexicon.json`` in the models directory.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from sebashem_text.mdc import canonical_sign, sign_codes
from sebashem_text.translit import respell, unicode_to_mdc_translit

# Most meanings a gloss lists.
MAX_MEANINGS = 3

_KEY_DROP = re.compile(r"[.=()\[\]<>:\-^!?~*\s]")
_TLA_MARKS = re.compile(r"\.(PL|DU|SG)\b|ʾ|̯")  # TLA's plural/dual markers, aleph, the i̯ breve


def spelling_key(codes) -> str:
    return " ".join(codes)


def _tla_translit(text: str) -> str:
    """TLA Unicode transliteration -> MdC ASCII (TLA writes capitals only for names)."""
    text = _TLA_MARKS.sub("", unicodedata.normalize("NFD", text))
    text = unicodedata.normalize("NFC", text)
    out = []
    for ch in text:
        mdc = unicode_to_mdc_translit(ch)
        # A plain capital is a name's initial; the letters MdC writes as capitals come from Unicode.
        out.append(mdc if mdc != ch else ch.lower())
    return "".join(out).replace("!", "")


def word_key(translit: str) -> str:
    """What two spellings of a transliterated word have in common: ``mr.yt``, ``mr(y)t``, ``mryt``
    -> ``mryt``; Unicode or MdC ASCII; reed leaf j/i and z/s alike. '' for more than one word."""
    text = unicode_to_mdc_translit(unicodedata.normalize("NFC", translit)).replace("̯", "")
    text = respell(text.replace("^", ""), {"j": "i", "z": "s"})
    if len(text.split()) != 1:
        return ""
    return _KEY_DROP.sub("", text)


_STOP_WORDS = {"the", "a", "an", "to", "of", "be", "gen", "etc"}


def _meaning_words(meaning: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", meaning.lower()) if w not in _STOP_WORDS}


def _clean_meaning(text: str) -> str:
    text = " ".join(text.replace(";", ",").split()).strip(" ,.")
    return re.sub(r"\s+,", ",", text)


@dataclass
class Lexicon:
    spellings: dict[str, list[str]] = field(default_factory=dict)
    glosses: dict[str, list[str]] = field(default_factory=dict)

    # ---------------------------------------------------------------- lookup

    def transliterate(self, mdc: str) -> str | None:
        """The dictionary reading of ``mdc`` when its signs are exactly a known spelling."""
        codes = sign_codes(mdc)
        if not codes:
            return None
        found = self.spellings.get(spelling_key(codes))
        return found[0] if found else None

    def gloss(self, translit: str) -> str | None:
        """The meanings of a one-word transliteration, most common first (``; `` between them)."""
        key = word_key(translit)
        found = self.glosses.get(key) if key else None
        if not found:
            return None
        kept: list[tuple[str, set[str]]] = []
        for meaning in found:
            words = _meaning_words(meaning)
            # Skip a meaning an earlier one already says ("beloved" after "the beloved (of)").
            if any(words <= earlier for _, earlier in kept):
                continue
            kept.append((meaning, words))
            if len(kept) == MAX_MEANINGS:
                break
        return "; ".join(m for m, _ in kept)

    # ---------------------------------------------------------------- files

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"spellings": self.spellings, "glosses": self.glosses},
                                   ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Lexicon":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["spellings"], data["glosses"])

    # ---------------------------------------------------------------- building

    @classmethod
    def build(cls, tla_wordlist: Path | None = None, lexicon_txt: Path | None = None) -> "Lexicon":
        readings: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        preferred: set[str] = set()
        meanings: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

        attested: dict[str, int] = defaultdict(int)
        if tla_wordlist:
            for line in tla_wordlist.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                entry = json.loads(line)
                if entry.get("upos") == "PROPN":
                    continue  # names would win over words for common spellings (Mr.t, Meret)
                translit = _tla_translit(entry["lemma"])
                for spelling in entry.get("spellings", []):
                    signs = [canonical_sign(s) for s in spelling.get("gardiner", "").split()]
                    if signs:
                        readings[spelling_key(signs)][translit] += spelling.get("count", 1)
                        attested[spelling_key(signs)] += spelling.get("count", 1)
                meaning = _clean_meaning(entry.get("meaning") or "")
                if meaning:
                    count = entry.get("count", 1)
                    for form in {entry["lemma"], *entry.get("transliterations", [])}:
                        if key := word_key(_tla_translit(form)):
                            # Once per lemma and key, whichever forms map there.
                            meanings[key][meaning] = max(meanings[key][meaning], count)

        if lexicon_txt:
            # signs;translit;meaning;frequency -- Gardiner-style transliterations (imAx, mryt),
            # preferred for display: they get a bonus over TLA's segmented lemmas (mr.yt).
            for line in lexicon_txt.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split(";")
                if len(parts) < 3 or not parts[0].strip() or not parts[1].strip():
                    continue
                signs = [canonical_sign(s.strip()) for s in parts[0].split(",") if s.strip()]
                translit = " ".join(parts[1].split())
                try:
                    freq = float(parts[3]) if len(parts) > 3 and parts[3].strip() else 0.0
                except ValueError:
                    freq = 0.0
                weight = 2 + freq
                # A meaning of a spelling that is common in the TLA corpus is a common meaning.
                meaning_weight = weight + attested.get(spelling_key(signs), 0)
                if signs:
                    readings[spelling_key(signs)][translit] += weight
                    preferred.add(translit)
                meaning = _clean_meaning(parts[2].replace("''", "'"))
                if meaning and (key := word_key(translit)):
                    meanings[key][meaning] += meaning_weight

        def ranked(table):
            return {k: [v for v, _ in sorted(vs.items(), key=lambda kv: -kv[1])] for k, vs in table.items()}

        def ranked_readings(forms: dict[str, float]) -> list[str]:
            # Forms of one word (mr.yt, mryt) count together; it is shown in Lexicon.txt's
            # form when it has one, else in its most common form.
            words: dict[str, dict[str, float]] = defaultdict(dict)
            for form, weight in forms.items():
                words[word_key(form) or form][form] = weight
            out = []
            for group in words.values():
                best = max(group, key=lambda f: (f in preferred, group[f]))
                out.append((sum(group.values()), best))
            return [form for _, form in sorted(out, key=lambda x: -x[0])]

        return cls({k: ranked_readings(v) for k, v in readings.items()}, ranked(meanings))
