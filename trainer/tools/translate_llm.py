"""Translate transliterations with a local language model (Apple Silicon, MLX), no training.

Each prompt has the sentence with its dictionary meanings and the most similar training
sentences with their translations.

    trainer/.venv-mlx/bin/python trainer/tools/translate_llm.py trainer/work/corpora rows.jsonl out.jsonl

``rows.jsonl`` has a ``glossed`` transliteration per line (``english``, if there, is scored).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
from sebashem_text.glossary import stems  # noqa: E402

MODEL = "mlx-community/gemma-4-26B-A4B-it-qat-4bit"
PROMPT = """You are an Egyptologist. Translate a Middle Egyptian sentence, given in Manuel de Codage transliteration (A = aleph, a = ayin, H x X S T D = the dotted/underlined letters, = before suffix pronouns: =i my/I, =k you, =f he, =s she, =sn they, .n past tense), into natural English.
Dictionary meanings follow some words in parentheses; they are looked up automatically, so a meaning may belong to a different word spelled alike. The transliteration may contain mistakes. Translate only what is there, even if it is a fragment.

Similar sentences and their translations:
{examples}

Sentence: {sentence}

Reply with the English translation only."""


class Similar:
    """Training sentences that share the most, and the rarest, words."""

    def __init__(self, rows):
        self.rows = rows
        self.index = defaultdict(list)
        for i, r in enumerate(rows):
            for w in self.words(r["translit_scholarly"]):
                self.index[w].append(i)

    @staticmethod
    def words(text):
        return {stems(w)[-1] for w in text.split() if stems(w)}

    def find(self, text, n):
        score = Counter()
        for w in self.words(text):
            hits = self.index.get(w, [])
            for i in hits if len(hits) < 4000 else []:
                score[i] += math.log(len(self.rows) / len(hits))
        ranked = sorted(score, key=lambda i: -score[i] / (4 + len(self.rows[i]["translit_scholarly"].split())) ** 0.5)
        out = []
        for i in ranked:
            if all(self.rows[i]["english"] != o["english"] for o in out):
                out.append(self.rows[i])
            if len(out) == n:
                break
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpora", type=Path)
    ap.add_argument("rows", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--examples", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    from mlx_lm import batch_generate, load

    train = [r for name in ("tla", "aes", "st_andrews") for r in map(json.loads, (args.corpora / f"{name}.jsonl").open(encoding="utf-8"))
             if r["split"] == "train" and r["english"] and 2 <= len(r["translit_scholarly"].split()) <= 30]
    similar = Similar(train)
    rows = [json.loads(line) for line in args.rows.open(encoding="utf-8")]
    model, tokenizer = load(args.model)
    prompts = []
    for r in rows:
        bare = re.sub(r" \([^()]*\)", "", r["glossed"])
        found = "\n".join(f"{e['translit_scholarly']}\n  = {e['english']}" for e in reversed(similar.find(bare, args.examples)))
        content = PROMPT.format(examples=found or "(none)", sentence=r["glossed"])
        prompts.append(tokenizer.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                                     tokenize=True, return_dict=False, enable_thinking=False))
    start = time.time()
    with args.out.open("w", encoding="utf-8") as out:
        for i in range(0, len(rows), 8 * args.batch):
            texts = batch_generate(model, tokenizer, prompts[i:i + 8 * args.batch], max_tokens=200,
                                   completion_batch_size=args.batch, prefill_batch_size=4).texts
            for r, t in zip(rows[i:], texts):
                out.write(json.dumps({**r, "pred": " ".join(t.split())}, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{min(i + 8 * args.batch, len(rows))}/{len(rows)} {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
