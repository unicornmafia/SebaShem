"""Convert a model from finetune_translation.py into a directory the API can load.

    trainer/.venv-mt/bin/python trainer/tools/export_translation.py work/mt out_dir --glossary work/corpora/glossary.json

Add ``--target german`` for a transliteration -> German model (task ``translit2deu``).

Line markers are put into the English with the decoder's attention. Which layer follows the
words best differs between models, so each is tried: two validation sentences are
translated as one with a marker between them, and the two halves compared with the two
references.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ctranslate2.converters import TransformersConverter
from sacrebleu.metrics import CHRF

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "shared"), str(ROOT / "api")]


class Converter(TransformersConverter):
    layer = -1

    def _load(self):
        spec = super()._load()
        spec.decoder.alignment_layer = np.dtype("int16").type(self.layer)
        spec.decoder.alignment_heads = np.dtype("int16").type(0)  # the mean of all heads
        return spec


TASKS = {"english": "translit2eng", "german": "translit2deu"}


def export(model: Path, out: Path, layer: int, glossary: Path | None, field: str, target: str = "english") -> None:
    if out.exists():
        shutil.rmtree(out)
    converter = Converter(str(model))
    converter.layer = layer
    converter.convert(str(out), quantization="int8")
    shutil.copy(model / "source.spm", out / "src.spm")
    shutil.copy(model / "target.spm", out / "tgt.spm")
    manifest = {
        "name": out.name, "task": TASKS[target], "format": "ctranslate2",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "quantization": "int8",
        "alignment": {"layer": layer, "heads": 0},
        "tokenizers": {"src": "sentencepiece", "tgt": "sentencepiece"},
        "input": "corpus" if field == "translit" else "scholarly",
        "decode": {"beam_size": 5, "max_decoding_length": 256, "max_input_length": 512},
    }
    if glossary:
        shutil.copy(glossary, out / "glossary.json")
        manifest["glossary"] = "glossary.json"
    (out / "sebashem.json").write_text(json.dumps(manifest, indent=2))


def marker_score(out: Path, rows: list[dict], field: str, target: str = "english") -> float:
    from sebashem_api.engine import Seq2SeqModel, translate_marked
    from sebashem_text import MarkedText

    model = Seq2SeqModel(out)
    pairs = [(a, b) for a, b in zip(rows[::2], rows[1::2])]
    results = translate_marked(model, [MarkedText([a[field], b[field]], ["|1"], " ") for a, b in pairs])
    halves = [half for _, marked in results for half in marked.pieces]
    return round(CHRF().corpus_score(halves, [[r[target] for pair in pairs for r in pair]]).score, 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--corpora", type=Path, default=ROOT / "trainer/work/corpora")
    ap.add_argument("--glossary", type=Path, help="for a model trained with --field glossed")
    ap.add_argument("--field", default="translit_scholarly", choices=["translit", "translit_scholarly"])
    ap.add_argument("--target", default="english", choices=list(TASKS))
    args = ap.parse_args()

    rows = [r for name in ("tla", "aes") for r in map(json.loads, (args.corpora / f"{name}.jsonl").open(encoding="utf-8"))
            if r["split"] == "valid" and r[args.target] and 3 <= len(r["translit"].split()) <= 15]
    random.Random(1).shuffle(rows)
    layers = json.loads((args.model / "config.json").read_text())["decoder_layers"]
    scored = {}
    for layer in range(layers):
        export(args.model, args.out, layer, args.glossary, args.field, args.target)
        scored[layer] = marker_score(args.out, rows[:240], args.field, args.target)
    best = max(scored, key=scored.get)
    print(f"marker placement by layer {scored}, using {best}")
    export(args.model, args.out, best, args.glossary, args.field, args.target)


if __name__ == "__main__":
    main()
