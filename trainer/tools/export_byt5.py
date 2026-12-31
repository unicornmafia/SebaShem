"""Convert a ByT5 model from byt5_mdc.py into an mdc2translit directory the API can load.

    trainer/.venv-mt/bin/python trainer/tools/export_byt5.py work/byt5-base/best out_dir \\
        --run work/mdc2translit-corpora --compare ../models/mdc2translit

ByT5 reads and writes bytes, so its manifest names the tokenizers ``byt5:merged_signs``
(the sign codes written out with spaces, as in fine-tuning) and ``byt5``.

Line markers are placed with the decoder's cross-attention, as for the other models: each
output byte is aligned to the source byte it attends to most, and the cut goes at the word
boundary that leaves the fewest bytes on the wrong side. Which decoder layer follows the
signs best is measured, not assumed: two validation lines are joined with a marker between
them, and the cut the model makes is compared with the best cut there was (the one whose
two halves score highest against the two references). ``--compare`` scores another model
(e.g. the current one) the same way.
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


def export(model: Path, out: Path, layer: int, quantization: str = "int8") -> None:
    if out.exists():
        shutil.rmtree(out)
    converter = Converter(str(model))
    converter.layer = layer
    converter.convert(str(out), quantization=quantization)
    step = json.loads((model / "step.json").read_text()) if (model / "step.json").exists() else {}
    manifest = {
        "name": out.name, "task": "mdc2translit", "format": "ctranslate2",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "quantization": quantization,
        "source_checkpoint": str(model.resolve()), "base_model": "google/byt5-base",
        "alignment": {"layer": layer, "heads": 0},
        "tokenizers": {"src": "byt5:merged_signs", "tgt": "byt5"},
        "decode": {"beam_size": 5, "max_decoding_length": 512, "max_input_length": 1024},
        "metrics": {"valid_chrf": step.get("valid_chrf"), "step": step.get("step")},
    }
    (out / "sebashem.json").write_text(json.dumps(manifest, indent=2))


def marker_pairs(corpora: Path, n: int) -> list[tuple[str, str, str, str]]:
    """(mdc a, mdc b, translit a, translit b) from the evaluation lines of the four sets."""
    from joint_sweep import rows

    data = [r for r in rows(corpora) if 2 <= len(r["translit"].split()) <= 15]
    random.Random(1).shuffle(data)
    return [(a["mdc"], b["mdc"], a["translit"], b["translit"]) for a, b in zip(data[:n:2], data[1:n:2])]


def marker_score(model_dir: Path, pairs) -> dict:
    """How well the model's marker cut matches the best cut there was, over ``pairs``."""
    from sebashem_api.engine import Seq2SeqModel, mark_output
    from sebashem_text.mdc import split_mdc_segments_marked

    model = Seq2SeqModel(model_dir, intra_threads=16)
    chrf = CHRF()
    segs, refs = [], []
    for a, b, ra, rb in pairs:
        seg = split_mdc_segments_marked(f"{a} |9z9 {b}")
        if len(seg) == 1 and len(seg[0].labels) == 1 and all(seg[0].pieces):
            segs.append(seg[0])
            refs.append((ra, rb))
    hyps = [h[0] for h in model.n_best([s.text for s in segs], 1, with_alignment=True)]
    exact = off = 0
    halves = []
    for seg, hyp, (ra, rb) in zip(segs, hyps, refs):
        marked = mark_output(model, seg, hyp)
        halves += marked.pieces
        tokens, text = hyp.tokens, model.text
        cuts = text.cuts(tokens)
        quality = {p: chrf.sentence_score(text.decode(tokens[:p]), [ra]).score
                   + chrf.sentence_score(text.decode(tokens[p:]), [rb]).score for p in cuts}
        best = max(cuts, key=quality.get)
        chosen = len(tokens) if not marked.pieces[1] else \
            next(p for p in cuts if text.decode(tokens[p:]) == marked.pieces[1])
        exact += chosen == best
        # How many words apart the chosen and the best cut are.
        off += abs(cuts.index(chosen) - cuts.index(best))
    n = len(segs)
    return {"pairs": n, "exact_cut_pct": round(100 * exact / n, 1), "words_off": round(off / n, 2),
            "halves_chrf": round(chrf.corpus_score(halves, [[r for pair in refs for r in pair]]).score, 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--corpora", type=Path, default=ROOT / "trainer/work/corpora")
    ap.add_argument("--pairs", type=int, default=600, help="lines to use, two per pair")
    ap.add_argument("--layers", type=int, nargs="*", help="decoder layers to try (default: all)")
    ap.add_argument("--compare", type=Path, nargs="*", default=[], help="other model dirs to score the same way")
    args = ap.parse_args()

    pairs = marker_pairs(args.corpora, args.pairs)
    report = {str(c): marker_score(c, pairs) for c in args.compare}
    for name, res in report.items():
        print(f"{name}: {res}", flush=True)
    config = json.loads((args.model / "config.json").read_text())
    layers = args.layers if args.layers else range(config["num_decoder_layers"])
    scored = {}
    for layer in layers:
        export(args.model, args.out, layer)
        scored[layer] = marker_score(args.out, pairs)
        print(f"layer {layer}: {scored[layer]}", flush=True)
    best = max(scored, key=lambda k: (scored[k]["exact_cut_pct"], -scored[k]["words_off"]))
    print(f"using layer {best}")
    export(args.model, args.out, best)
    report.update({f"layer {k}": v for k, v in scored.items()})
    (args.out / "markers.json").write_text(json.dumps({"chosen_layer": best, "scores": report}, indent=1))


if __name__ == "__main__":
    main()
