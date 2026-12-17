"""Clean the editors' German / English translations before machine translation."""

from __future__ import annotations

import re
import unicodedata

_GERMAN = re.compile(r"\b(?:der|die|das|und|ist|sind|des|dem|den|ein|eine[rsnm]?|er|sie|es|ich|du|wir|von|vom|nicht|mit|"
                     r"auf|zu|zum|zur|im|in|sein|seine[rsnm]?|dein|deine[rsnm]?|mein|meine[rsnm]?|wurde|werde|hat|war|"
                     r"für|ihm|ihn|dich|mich|als|aus|bei|wie|spruch|worte)\b|[äöüß]", re.I)
_ENGLISH = re.compile(r"\b(?:the|of|and|is|are|his|you|my|your|he|she|they|to|in|was|were|with|for|that|who|which|not|"
                      r"this|their|from|by|one|has|have|i|an|as|on|it|me)\b", re.I)
# Asides that aren't part of the translation: (?), (?; oder: ...), (wörtl.: ...), (lit.: ...), (d.h. ...)
_ASIDE = re.compile(r"\(\s*(?:\?|oder\b|or\b|w(?:ö|oe)rtl|wtl|lit\b|lit\.|d\.\s?h|i\.\s?e|eigtl|eigentlich|var\b|sic|"
                    r"bzw|Lesung|unklar|Personenbeischrift|Beischrift|Rezitation|"
                    r"(?:Frauen|Rang|Beamten|Priester|Hof)?titel\b|Göttername|Personenname|Ortsname)[^()]*(?:\([^()]*\)[^()]*)*\)", re.I)


def is_english(text: str) -> bool:
    return len(_ENGLISH.findall(text)) > len(_GERMAN.findall(text))


def clean_translation(text: str) -> str:
    """Drop editorial asides and marks; words the editor supplied in brackets are kept."""
    s = _ASIDE.sub("", text)
    s = re.sub(r"\$([^$]*)\$", r"\1", s)
    s = re.sub(r"\b(?:Frauen|Rang)titel\b", "", s)
    s = re.sub(r"\b(der|die|das|den|dem|des|er|sie|es|sein|ihr|Herr|he|she)/(?:die|der|das|den|dem|des|sie|er|es|ihr|"
               r"sein|Herrin|she|he)\b", r"\1", s, flags=re.I)
    s = re.sub(r"[()\[\]{}⟨⟩〈〉〈〉⸢⸣<>]|\?(?=\w)", "", s)
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)
    return " ".join(s.split()).strip()


def is_lacunose(text: str) -> bool:
    return bool(re.search(r"\.\.|…|---|___|\bzerstört\b|\bdestroyed\b", text)) or not re.search(r"[A-Za-z]{2}", text)


_PLAIN = str.maketrans(dict(zip(
    "ꜣꜥʿʾꞽḥḫẖšṯḏḳśꜢꜤꞼḤḪŠṮḎ",
    "a a a _ i h kh kh sh tj dj q s A A I H Kh Sh Tj Dj".replace("_", "").split(" "))))


def plain_english(text: str) -> str:
    """Egyptian words quoted in a translation, in letters that an English model can write.

    Empty when the edition only says that it has no translation.
    """
    if re.fullmatch(r"\W*no translation available\W*", text, re.IGNORECASE):
        return ""
    return unicodedata.normalize("NFC", text).translate(_PLAIN)
