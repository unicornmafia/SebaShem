"""Compare hieroglyph -> transliteration models line by line on the README's evaluation sets.

    .venv/bin/python tools/mdc_eval.py sets work/corpora ../models/mdc2translit work/mdc-eval
    .venv/bin/python tools/mdc_eval.py ct2 work/mdc-eval current ../models/mdc2translit
    .venv/bin/python tools/mdc_eval.py onmt work/mdc-eval ensemble a.pt b.pt c.pt
    .venv/bin/python tools/mdc_eval.py score work/mdc-eval

The sets are those of joint_sweep.py (Sinuhe, and the validation sentences of TLA, AES and
St Andrews with MdC). ``sets`` writes each as EVAL/{set}.src (the MdC encoded as the
model's sign codes, separated by spaces) and EVAL/{set}.ref. Every system then reads the
same .src lines, one whole line at a time (no sentence splitting, lexicon or joint
decoding, which the API adds on top), and writes EVAL/NAME/{set}.pred. ``onmt`` with
several checkpoints decodes them as an ensemble. ``score`` writes scores.json and
scores.md with BLEU / chrF and exact matches per set.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "shared"), str(ROOT / "trainer"), str(Path(__file__).resolve().parent)]

from joint_sweep import SETS, rows  # noqa: E402
from sebashem_text.model_input import ModelText  # noqa: E402



def model_text(model_dir: Path) -> ModelText:
    return ModelText(model_dir, json.loads((model_dir / "sebashem.json").read_text()))


def cmd_sets(args) -> None:
    text = model_text(args.model)
    args.eval.mkdir(parents=True, exist_ok=True)
    data = rows(args.corpora)
    for name, _ in SETS:
        rs = [r for r in data if r["set"] == name]
        (args.eval / f"{name}.src").write_text("".join(" ".join(text.encode(r["mdc"])) + "\n" for r in rs),
                                               encoding="utf-8")
        (args.eval / f"{name}.ref").write_text("".join(" ".join(r["translit"].split()) + "\n" for r in rs),
                                               encoding="utf-8")
        print(name, len(rs))


def cmd_ct2(args) -> None:
    import ctranslate2

    text = model_text(args.model)
    translator = ctranslate2.Translator(str(args.model), device="cpu", intra_threads=16)
    out = args.eval / args.name
    out.mkdir(parents=True, exist_ok=True)
    for src in sorted(args.eval.glob("*.src")):
        lines = [line.split() or ["<unk>"] for line in src.read_text(encoding="utf-8").splitlines()]
        res = translator.translate_batch(lines, beam_size=5, max_decoding_length=512, max_batch_size=32)
        (out / f"{src.stem}.pred").write_text("".join(text.decode(r.hypotheses[0]) + "\n" for r in res),
                                              encoding="utf-8")


def cmd_onmt(args) -> None:
    text = model_text(args.model)
    out = args.eval / args.name
    out.mkdir(parents=True, exist_ok=True)
    onmt = Path(sys.executable).parent / "onmt_translate"
    for src in sorted(args.eval.glob("*.src")):
        raw = out / f"{src.stem}.tok"
        subprocess.run([str(onmt), "-model", *map(str, args.checkpoints), "-src", str(src), "-output", str(raw),
                        "-beam_size", "5", "-max_length", "512", "-batch_size", "32", "-gpu", "0"], check=True)
        preds = [text.decode(line.split()) for line in raw.read_text(encoding="utf-8").splitlines()]
        (out / f"{src.stem}.pred").write_text("".join(p + "\n" for p in preds), encoding="utf-8")


def cmd_score(args) -> None:
    sets = [name for name, _ in SETS]
    refs = {s: (args.eval / f"{s}.ref").read_text(encoding="utf-8").splitlines() for s in sets}
    systems = args.systems or sorted(p.name for p in args.eval.iterdir()
                                     if p.is_dir() and all((p / f"{s}.pred").exists() for s in sets))
    results = {}
    for name in systems:
        res = {}
        for s in sets:
            preds = [" ".join(p.split()) for p in (args.eval / name / f"{s}.pred").read_text(encoding="utf-8").splitlines()]
            res[s] = {"bleu": round(BLEU().corpus_score(preds, [refs[s]]).score, 1),
                      "chrf": round(CHRF().corpus_score(preds, [refs[s]]).score, 1),
                      "exact": round(100 * sum(p == r for p, r in zip(preds, refs[s])) / len(refs[s]), 1)}
        results[name] = res
    (args.eval / "scores.json").write_text(json.dumps(results, indent=1))
    head = "| | " + " | ".join(sets) + " |"
    lines = [head, "|" + "---|" * (len(sets) + 1)]
    for name, res in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{res[s]['bleu']} / {res[s]['chrf']} ({res[s]['exact']}%)"
                                                   for s in sets) + " |")
    table = "\n".join(lines) + "\n\nBLEU / chrF (exact matches)\n"
    (args.eval / "scores.md").write_text(table)
    print(table)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sets")
    p.add_argument("corpora", type=Path)
    p.add_argument("model", type=Path, help="an exported model whose input encoding to use")
    p.add_argument("eval", type=Path)
    p.set_defaults(func=cmd_sets)
    p = sub.add_parser("ct2")
    p.add_argument("eval", type=Path)
    p.add_argument("name")
    p.add_argument("model", type=Path)
    p.set_defaults(func=cmd_ct2)
    p = sub.add_parser("onmt")
    p.add_argument("eval", type=Path)
    p.add_argument("name")
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--model", type=Path, default=ROOT / "models" / "mdc2translit",
                   help="an exported model whose output decoding to use")
    p.set_defaults(func=cmd_onmt)
    p = sub.add_parser("score")
    p.add_argument("eval", type=Path)
    p.add_argument("systems", nargs="*")
    p.set_defaults(func=cmd_score)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
