"""Read the whole of Sinuhe with the models, line numbers kept in all three lines.

    api/.venv/bin/python trainer/tools/whole_sinuhe.py MDC_MODEL TRANSLATION_MODEL output/Sinuhe_whole

The signs are the JSesh edition's for R1-24, B1-99 and B127-255, and AES's copy of
manuscript B for B100-126 and B256-311, which the edition lacks (or has without line numbers).
Only signs and line numbers are read, not the edition's transliteration or translation.
Writes OUT.gly (the signs), OUT.txt / OUT.json (the readings) and OUT.trilinear.gly (both, for JSesh).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "shared"), str(ROOT / "api"), str(ROOT / "trainer")]

from sebashem_api.engine import Seq2SeqModel, translate_marked  # noqa: E402
from sebashem_api.gly import HEADER, text_block  # noqa: E402
from sebashem_api.trilinear import reading_parts, sentence_starts  # noqa: E402
from sebashem_text import MarkedText  # noqa: E402
from sebashem_text.gly_units import group_units, parse_gly, render_units  # noqa: E402
from sebashem_text.sentences import SentenceSplitter  # noqa: E402
from sebashem_trainer.corpus.aes import _signs  # noqa: E402

MANUSCRIPT_B = "JIPPXMXOTNCQDIKJIQVYWMKOWU"


def aes_lines(path: Path, first: int, last: int) -> list[str]:
    """One MdC line per AES sentence of manuscript B, lines ``first`` to ``last``."""
    out, at = [], first - 1
    for s in json.loads(path.read_text(encoding="utf-8")).values():
        if s["text"] != MANUSCRIPT_B:
            continue
        codes = []
        for t in s["token"]:
            number = re.fullmatch(r"\[(\d+)\]", t.get("lineCount") or "")
            if not number or not first <= int(number[1]) <= last:
                continue
            if int(number[1]) != at:
                at = int(number[1])
                codes.append(f"|B{at}")
            if signs := _signs(t):
                codes.append(signs)
        if codes:
            out.append("-".join(codes) + "-!")
    return out


def whole_text(edition: Path, aes: Path) -> str:
    glyphs = [line for line in edition.read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.startswith("+") and line.strip() != "-!"]
    glyphs = [re.sub(r"\|goto[^-]*-", "", line) for line in glyphs]  # an editing note
    at = {m.group(1): i for i, line in enumerate(glyphs) for m in re.finditer(r"\|([BR]\d+)-", line)}
    return "\n".join(glyphs[:at["B127"]] + aes_lines(aes, 100, 126) + glyphs[at["B127"]:at["B256"]]
                     + aes_lines(aes, 256, 311)) + "\n"


def marked(group) -> MarkedText:
    pieces, labels = [[]], []
    for unit in group:
        if unit.kind == "marker":
            labels.append(unit.raw)
            pieces.append([])
        else:
            pieces[-1] += unit.signs
    return MarkedText(["-".join(p) for p in pieces], labels, "-")


def joined(parts: list[MarkedText]) -> MarkedText:
    pieces, labels = list(parts[0].pieces), list(parts[0].labels)
    for p in parts[1:]:
        pieces[-1] = f"{pieces[-1]} {p.pieces[0]}".strip()
        pieces += p.pieces[1:]
        labels += p.labels
    return MarkedText(pieces, labels, " ")


def trilinear_gly(groups: list, rows: list[dict]) -> str:
    """Signs, transliteration and translation of each sentence, line numbers in all three."""
    lines = HEADER.strip().splitlines()
    for units, row in zip(groups, rows, strict=True):
        if marked(units).render() != row["mdc"]:
            raise ValueError(f"signs and reading differ: {row['mdc']}")
        lines += [re.sub(r"-*$", "", render_units(units)) + "-!",
                  text_block("t", row["translit"]), text_block("l", row["english"])]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mdc_model", type=Path)
    ap.add_argument("translation_model", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--edition", type=Path, default=Path("~/Downloads/Sinuhe_tm_sebasesh3_sebasesh.gly").expanduser())
    ap.add_argument("--aes", type=Path, default=ROOT / "trainer/work/downloads/aes/sawlit.json")
    ap.add_argument("--lines", action="store_true", help="translate line by line instead of finding the sentences")
    args = ap.parse_args()

    text = whole_text(args.edition, args.aes)
    args.out.with_suffix(".gly").write_text(text, encoding="utf-8")
    doc = parse_gly(text)
    mdc, english = Seq2SeqModel(args.mdc_model), Seq2SeqModel(args.translation_model)
    splitter = None if args.lines else SentenceSplitter.load(ROOT / "models/sentences")
    groups = [g for g in group_units(doc.units, sentence_starts(doc, mdc, splitter)) if any(u.signs for u in g)]
    parts = [(i, marked(part)) for i, g in enumerate(groups) for part in reading_parts(g)]
    readings: list[list[MarkedText]] = [[] for _ in groups]
    for (i, _), (_, reading) in zip(parts, translate_marked(mdc, [p for _, p in parts])):
        readings[i].append(reading)
    readings = [joined(r) for r in readings]
    units, groups = groups, [marked(g) for g in groups]
    normalized = [MarkedText([english.text.normalize(p) for p in r.pieces], r.labels, " ") for r in readings]
    translations = translate_marked(english, normalized)
    rows = [{"mdc": g.render(), "translit": r.render(), "english": e.render()}
            for g, r, (_, e) in zip(groups, readings, translations)]
    args.out.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    args.out.with_suffix(".txt").write_text("\n".join(f"{r['translit']}\n    {r['english']}\n" for r in rows), encoding="utf-8")
    args.out.with_suffix(".trilinear.gly").write_text(trilinear_gly(units, rows), encoding="utf-8")
    print(len(rows), "sentences")


if __name__ == "__main__":
    main()
