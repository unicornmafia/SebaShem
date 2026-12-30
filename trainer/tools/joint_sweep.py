"""Score /v1/pipeline/joint over a grid of weights, with an optional German judge.

    MODEL_DIR=models GERMAN_MODEL=translit2deu-clean \
        api/.venv/bin/python trainer/tools/joint_sweep.py trainer/work/corpora out_dir

The candidates of every evaluation sentence are fetched once (the API in process, with
their transliteration, English and German scores), then reranked offline for each
weight triple (transliteration a, German g, English 1 - a - g). The sets are those of
the README's joint table: Sinuhe (test) and the validation sentences of TLA, AES and St
Andrews that have MdC. Transliterations are compared as they are; English and German
lowercased and without punctuation. German has references only in TLA and AES.

Writes candidates.jsonl (reused if present), sweep.json and sweep.md to out_dir.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "shared"), str(ROOT / "api")]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus_twins import german_key, german_keys  # noqa: E402

SETS = [("sinuhe", "test"), ("tla", "valid"), ("aes", "valid"), ("st_andrews", "valid")]


def plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.replace("'", "").lower()).split())


def score(pred: list[str], ref: list[str], flatten=False) -> tuple[float, float]:
    if flatten:
        pred, ref = [plain(p) for p in pred], [plain(r) for r in ref]
    return round(BLEU().corpus_score(pred, [ref]).score, 1), round(CHRF().corpus_score(pred, [ref]).score, 1)


def trained_german(corpora: Path) -> dict[str, set[str]]:
    """Per corpus, the German of its training sentences."""
    return {name: german_keys(corpora, name, "train") for name in ("tla", "aes")}


def rows(corpora: Path) -> list[dict]:
    """The evaluation sentences, less those whose twin in the other corpus (AES is an older
    export of TLA) was a training sentence."""
    trained, out = trained_german(corpora), []
    for name, split in SETS:
        for line in (corpora / f"{name}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            other = {"tla": "aes", "aes": "tla"}.get(name)
            if other and german_key(r["german"]) in trained[other]:
                continue
            if r["split"] == split and r["mdc"] and r["english"]:
                out.append({"set": name, "mdc": r["mdc"], "translit": r["translit_scholarly"],
                            "english": r["english"], "german": r["german"]})
    return out


def fetch(data: list[dict], german: bool, candidates: int) -> list[dict]:
    from fastapi.testclient import TestClient
    from sebashem_api import main

    out = []
    with TestClient(main.app) as client:
        for k, r in enumerate(data):
            body = {"text": r["mdc"], "candidates": candidates, "german": german}
            joint = client.post("/v1/pipeline/joint", json=body).json()
            plain_pipe = client.post("/v1/pipeline", json={"text": r["mdc"]}).json()
            options, fallback = [], {}
            for seg in joint["segments"]:
                cands = [(c["transliteration"], c["transliteration_score"], c["translation"], c["translation_score"],
                          c.get("german"), c.get("german_score")) for c in seg["candidates"]]
                # A lexicon reading has no candidates: it is the only option.
                options.append(cands or [(seg["transliteration"], 0.0, seg["translation"], 0.0, seg.get("german"), 0.0)])
            fallback = {"translit": plain_pipe["transliteration"], "english": plain_pipe["translation"]}
            out.append({**r, "segments": options, "pipeline": fallback})
            if k % 100 == 0:
                print(f"{k}/{len(data)}", flush=True)
    return out


def choose(segments, a: float, g: float) -> tuple[str, str, str]:
    picks = [max(c, key=lambda o: a * o[1] + (1 - a - g) * o[3] + (g * (o[5] or 0))) for c in segments]
    return tuple(" ".join(p[i] or "" for p in picks).strip() for i in (0, 2, 4))


def evaluate(data: list[dict], pick) -> dict:
    res = {}
    for name, _ in SETS:
        rs = [r for r in data if r["set"] == name]
        chosen = [pick(r) for r in rs]
        res[name] = {"translit": score([c[0] for c in chosen], [r["translit"] for r in rs]),
                     "english": score([c[1] for c in chosen], [r["english"] for r in rs], flatten=True)}
        withde = [(c, r) for c, r in zip(chosen, rs) if r["german"] and c[2]]
        if withde:
            res[name]["german"] = score([c[2] for c, _ in withde], [r["german"] for _, r in withde], flatten=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpora", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--no-german", action="store_true")
    ap.add_argument("--candidates", type=int, default=10)
    ap.add_argument("--step", type=float, default=0.1)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cache = args.out / "candidates.jsonl"
    if cache.exists():
        data = [json.loads(line) for line in cache.open(encoding="utf-8")]
    else:
        data = fetch(rows(args.corpora), not args.no_german, args.candidates)
        cache.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf-8")

    results = {"/v1/pipeline": evaluate(data, lambda r: (r["pipeline"]["translit"], r["pipeline"]["english"], ""))}
    n = round(1 / args.step)
    for i in range(n + 1):
        for j in range(n + 1 - i if not args.no_german else 1):
            a, g = round(i * args.step, 2), round(j * args.step, 2)
            results[f"a={a} g={g}"] = evaluate(data, lambda r: choose(r["segments"], a, g))
    (args.out / "sweep.json").write_text(json.dumps(results, indent=1))

    head = "| | " + " | ".join(f"{s} translit | English" + (" | German" if s in ("tla", "aes") else "")
                                 for s, _ in SETS) + " |"
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for key, res in results.items():
        cells = []
        for s, _ in SETS:
            cells += [f"{res[s]['translit'][0]} / {res[s]['translit'][1]}", f"{res[s]['english'][0]} / {res[s]['english'][1]}"]
            if s in ("tla", "aes"):
                de = res[s].get("german")
                cells.append(f"{de[0]} / {de[1]}" if de else "")
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    (args.out / "sweep.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
