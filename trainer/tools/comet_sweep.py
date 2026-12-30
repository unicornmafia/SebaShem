"""COMET-22 scores for the systems of a joint_sweep.py run.

    PYTHONPATH=comet-libs trainer/.venv-mt/bin/python trainer/tools/comet_sweep.py trainer/work/sweep-de

BLEU and chrF count shared words and letters; COMET (Unbabel/wmt22-comet-da) is a
neural model trained on human quality judgements, so a correct rewording ("the king
spoke" for "His Majesty said") still scores well. It reads source, output and reference;
it knows no Egyptian, so the source given is the reference transliteration, the same for
every system, and the score rests on output against reference. German outputs, when
the sweep has them, are scored against the German references in the same way.

Reads the sweep's candidates.jsonl and writes comet.json and comet.md beside it: one
system-level score (the mean of sentence scores, 0-1) per system and set. Every distinct
(output, reference) pair is scored once, so the whole grid costs little more than one system.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint_sweep import SETS, choose  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep", type=Path, help="a joint_sweep.py output folder")
    ap.add_argument("--model", default="Unbabel/wmt22-comet-da")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--gpus", type=int, default=1, help="0 to run on the CPU (e.g. while the GPU trains)")
    ap.add_argument("--step", type=float, default=0.1)
    args = ap.parse_args()

    data = [json.loads(line) for line in (args.sweep / "candidates.jsonl").open(encoding="utf-8")]
    with_german = any(o[4] for r in data for c in r["segments"] for o in c)
    systems = {"/v1/pipeline": [(r["pipeline"]["english"], None) for r in data]}
    n = round(1 / args.step)
    for i in range(n + 1):
        for j in range(n + 1 - i if with_german else 1):
            a, g = round(i * args.step, 2), round(j * args.step, 2)
            picks = [choose(r["segments"], a, g) for r in data]
            systems[f"a={a} g={g}"] = [(p[1], p[2]) for p in picks]

    triples = {}
    for outputs in systems.values():
        for r, (english, german) in zip(data, outputs):
            triples[(r["translit"], english, r["english"])] = None
            if german and r.get("german"):
                triples[(r["translit"], german, r["german"])] = None
    keys = list(triples)
    print(f"{len(systems)} systems, {len(keys)} distinct pairs to score", flush=True)

    from comet import download_model, load_from_checkpoint

    model = load_from_checkpoint(download_model(args.model))
    out = model.predict([{"src": s, "mt": m, "ref": t} for s, m, t in keys], batch_size=args.batch, gpus=args.gpus,
                        progress_bar=False)
    score = dict(zip(keys, out.scores))

    results = {}
    for name, outputs in systems.items():
        results[name] = {}
        for set_name, _ in SETS:
            idx = [k for k, r in enumerate(data) if r["set"] == set_name]
            en = [score[(data[k]["translit"], outputs[k][0], data[k]["english"])] for k in idx]
            res = {"english": round(sum(en) / len(en), 4)}
            de = [score[(data[k]["translit"], outputs[k][1], data[k]["german"])] for k in idx
                  if outputs[k][1] and data[k].get("german")]
            if de:
                res["german"] = round(sum(de) / len(de), 4)
            results[name][set_name] = res
    (args.sweep / "comet.json").write_text(json.dumps(results, indent=1))

    sets = [s for s, _ in SETS]
    head = "| | " + " | ".join(f"{s} English" + (f" | {s} German" if with_german and s in ("tla", "aes") else "")
                                 for s in sets) + " |"
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for name, res in results.items():
        cells = []
        for s in sets:
            cells.append(f"{res[s]['english']:.3f}")
            if with_german and s in ("tla", "aes"):
                cells.append(f"{res[s]['german']:.3f}" if "german" in res[s] else "")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    (args.sweep / "comet.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
