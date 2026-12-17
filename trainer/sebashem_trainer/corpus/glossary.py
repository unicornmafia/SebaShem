"""Word form -> short English meaning, from the TLA word list, AES and SebaSebaDictionary.

AES says which lemma each word is; the lemma has an English meaning in the TLA word list or
else the German one in AES (translated if ``german`` has it). Forms that neither
attests are looked up in the dictionary by their headword.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from sebashem_text import scholarly_transliteration
from sebashem_text.glossary import stems
from sebashem_trainer.corpus import aes
from sebashem_trainer.corpus.align import letters

# Their meaning depends on the sentence, and the translator has seen them thousands of times.
_FUNCTION_POS = re.compile(r"pronoun|preposition|particle|PRON|ADP|PART|AUX|DET|SCONJ|CCONJ", re.I)
_LETTERS = {"j": "i", "z": "s"}


def shorten(meaning: str, senses: int = 2, length: int = 40) -> str:
    """``to travel; to depart; to die (metaph.)`` -> ``travel; depart``"""
    text = re.sub(r"\([^()]*\)|\[[^\[\]]*\]|[(\[].*$", "", meaning or "")
    out = []
    for sense in re.split(r"[;,]", text):
        sense = re.sub(r"^(?:to|a|an|the) ", "", " ".join(sense.split()).strip(" .:?\""))
        if sense and sense not in out and (not out or len("; ".join([*out, sense])) <= length):
            out.append(sense[:length])
        if len(out) == senses:
            break
    return "; ".join(out)


def _key(form: str) -> str:
    return stems(form.translate(str.maketrans(_LETTERS)))[0] if form else ""


def build(aes_path: Path, wordlist: Path, dictionary: Path, skip_text,
          german: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """The glossary, and its German meanings that ``german`` doesn't translate yet.

    ``skip_text(text id)`` says which AES texts (held-out ones) must not contribute."""
    meaning, function, forms, untranslated = {}, set(), defaultdict(Counter), {}
    for line in wordlist.open(encoding="utf-8"):
        r = json.loads(line)
        if _FUNCTION_POS.search(r["upos"] or ""):
            function.add(r["lemma_id"])
        if r.get("meaning"):
            meaning[r["lemma_id"]] = shorten(r["meaning"])

    for file in sorted(aes_path.glob("*.json")):
        texts = defaultdict(list)
        for s in json.loads(file.read_text(encoding="utf-8")).values():
            texts[s["text"]].append(s)
        for text, sentences in texts.items():
            if skip_text(text):
                continue
            for s in sentences:
                for t in s["token"]:
                    lemma, gloss = t.get("lemmaID"), t.get("cotext_translation")
                    if not lemma or not t["written_form"].strip() or aes._LACUNA.search(t["written_form"]):
                        continue
                    if _FUNCTION_POS.search(t.get("pos") or ""):
                        function.add(lemma)
                    if gloss and lemma not in meaning:
                        meaning[lemma] = shorten(german.get(gloss, gloss))
                        if gloss not in german:
                            untranslated[lemma] = gloss
                    word = scholarly_transliteration(aes._words([t])[0])
                    for form in stems(word)[:1] + stems(word)[-1:]:
                        forms[form][lemma] += 1

    out, needed = {}, {}
    for form, lemmas in forms.items():
        total = sum(lemmas.values())
        best = [m for m, n in lemmas.most_common(2) if n >= 0.25 * total]
        if sum(n for m, n in lemmas.items() if m in function) >= 0.5 * total:
            out[form] = ""
            continue
        senses = list(dict.fromkeys(meaning[m] for m in best if m not in function and meaning.get(m)))
        if senses:
            out[form] = " / ".join(senses)
            needed.update(dict.fromkeys(untranslated[m] for m in best if m in untranslated))

    for e in json.loads(dictionary.read_text(encoding="utf-8")):
        head = e.get("Transliteration") or ""
        if not head or re.search(r"[?0-9BCEFGIJKLMNOPQRUVWYZ]", head) or not e.get("Translations"):
            continue
        form = _key(head.replace(" ", "-").replace("~", ""))
        sense = shorten(e["Translations"][0]["translation"])
        if form and sense and form not in out and len(letters(form)) > 1:
            out[form] = sense
    return out, list(needed)
