"""Nederhof's RES (Revised Encoding Scheme) hieroglyphs -> Manuel de Codage.

Parsing is done by Nederhof's own ``hieropy`` (``pip install -e 'trainer[corpora]'``).
MdC is written from the parse tree rather than through hieropy's Unicode output, so
signs keep the sign-list codes of the source and none are lost for lacking a code point.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
import types
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

LOST = "//"
# Spacing, size and rotation. They don't matter for MdC, and hieropy's handling of
# whole numbers needs Python 3.12.
_MEASURE = re.compile(r"\b[a-z]+=(?:\d*\.?\d+|inf),?")


@lru_cache(maxsize=1)
def _hieropy():
    """hieropy's RES parser and sign-name table.

    ``import hieropy`` itself loads its GUI, OCR and MdC modules, which need Tk and
    Python 3.12; the two modules used here don't, so the package ``__init__`` is skipped.
    """
    if "hieropy" not in sys.modules:
        spec = importlib.util.find_spec("hieropy")
        if spec is None:
            raise ModuleNotFoundError("RES conversion needs hieropy: pip install -e 'trainer[corpora]'")
        package = types.ModuleType("hieropy")
        package.__path__ = list(spec.submodule_search_locations)
        package.__spec__ = spec
        sys.modules["hieropy"] = package
    syntax = importlib.import_module("hieropy.ressyntax")
    names = importlib.import_module("hieropy.uninames")
    return (*syntax.build_parser(), names.mnemonic_to_name)


def _join(parts: list[str], op: str) -> str:
    return op.join(p for p in parts if p)


def _nested(text: str, ops: str) -> str:
    return f"({text})" if any(op in text for op in ops) else text


def _convert(node) -> str:
    kind = type(node).__name__
    if kind == "Fragment":
        return _convert(node.hiero) if node.hiero else ""
    if kind == "Hiero":
        return _join([_convert(g) for g in node.groups], "-")
    if kind == "VerGroup":
        return _join([_nested(_convert(g), ":-") for g in node.groups], ":")
    if kind == "HorGroup":
        return _join([_nested(_convert(g), ":-") for g in node.groups], "*")
    if kind in ("VerSubgroup", "HorSubgroup", "Modify"):
        return _convert(node.group)
    if kind in ("Insert", "Stack"):
        return _join([_nested(_convert(g), ":*-") for g in (node.group1, node.group2)], "&")
    if kind == "Box":
        inner = _convert(node.hiero) if node.hiero else ""
        return f"<-{inner}->" if inner and node.name in ("cartouche", "oval") else inner
    if kind == "Emptyglyph":
        return LOST if node.shade or node.shades or node.note else ""
    if kind == "Namedglyph":
        if node.name.startswith('"'):  # brackets and other typeset text
            return ""
        name = {"open": "V11a", "close": "V11b"}.get(node.name, node.name)
        return _hieropy()[2](name) or name
    raise ValueError(f"unexpected RES group {kind}")


def res_to_mdc(res: str) -> str:
    """``[hrl]insert[b](D,d)-i-n-q:r:Y1`` -> ``I10&D46-M17-N35-N29:D21:Y1``; lost signs become ``//``."""
    lexer, parser, _ = _hieropy()
    lexer.lex_errors = lexer.yacc_errors = None
    plain = _MEASURE.sub("", "".join(res.split())).replace(",]", "]").replace("[]", "")
    plain = re.sub(r"^((?:!?\[[^\]]*\])+)-", r"\1", plain)  # a stray operator before the first group
    tree = parser.parse(plain, lexer=lexer)
    if lexer.lex_errors or lexer.yacc_errors:
        raise ValueError(f"{lexer.lex_errors or lexer.yacc_errors}: {res[:80]}")
    return _convert(tree) if tree else ""


def load_lines(path: Path) -> list[tuple[str, str]]:
    """``(line label, MdC)`` for each numbered line of a ``*Hi.xml`` file, in order."""
    lines: list[tuple[str, str]] = []
    for segment in ET.parse(path).getroot().iter("texthi"):
        pieces = [(None, segment.text or "")]
        for child in segment:
            pieces.append((child.get("id") if child.tag == "coord" else None, child.tail or ""))
        for label, text in pieces:
            mdc = res_to_mdc(text) if text.strip() else ""
            if label is not None:
                lines.append((label, mdc))
            elif mdc:
                old = lines.pop() if lines else ("", "")
                lines.append((old[0], _join([old[1], mdc], "-")))
    return [(label, re.sub(r"-{2,}", "-", mdc)) for label, mdc in lines]
