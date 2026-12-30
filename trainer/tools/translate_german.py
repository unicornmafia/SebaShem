"""Translate the corpora's German to English with a local model (Apple Silicon, MLX).

Runs in its own environment, since mlx-lm and OpenNMT need different versions of things::

    python3.11 -m venv trainer/.venv-mlx && trainer/.venv-mlx/bin/pip install mlx-lm
    trainer/.venv-mlx/bin/python trainer/tools/translate_german.py trainer/work/corpora

It translates every German sentence in tla.jsonl and aes.jsonl that de_en.jsonl doesn't
have yet, appending as it goes, so it can be stopped and restarted. Afterwards run
``sebashem-train corpora`` again to merge the English in.

With ``--to-german`` it goes the other way, for the transliteration -> German model:
it translates St Andrews' English (train and valid rows) into en_de.jsonl.

On 250 sentences that Nederhof also translated (BLEU / chrF against his English):
opus-mt-de-en, used for train_en.jsonl, 19.0 / 44.3; TranslateGemma 12B 14.9 / 40.6;
Hunyuan-MT 7B 12.4 / 41.0; Gemma 3 12B 19.9 / 44.7; Gemma 4 26B 19.8 / 46.2.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

MODEL = "mlx-community/gemma-4-26B-A4B-it-qat-4bit"
PROMPT = """You are an Egyptologist translating scholarly German translations of ancient Egyptian texts into English.
Translate the German sentence into natural, faithful English, using standard English Egyptological terms and spellings of names (e.g. Re, Osiris, Majesty, ka, nomarch).
If the German offers alternatives (a/b), give only the first. Do not add notes or explanations. Reply with the English translation only.
Standard terms: Erbfürst = hereditary noble; Graf, Hatia = count; Versorgter bei = one revered before; Gerechtfertigter = justified; Vorsteher = overseer; Totenpriester = ka-priest; einziger Freund (des Königs) = sole companion; Siegler des Königs von Unterägypten = royal seal-bearer; Ein Opfer, das der König gibt = An offering which the king gives; Totenopfer = invocation offering; Regierungsjahr = regnal year; Worte sprechen = words to be spoken; in recipes, Werde vermischt = to be mixed, zu einer Masse zerrieben = ground into one mass.
Spell names the English way: Chnumhotep = Khnumhotep, Anchu = Ankhu, Schepses = Shepses, Thot = Thoth.

German: {}"""

GERMAN_PROMPT = """You are an Egyptologist translating English translations of ancient Egyptian texts into German, in the style of the Thesaurus Linguae Aegyptiae.
Translate the English line into natural, faithful German, using standard German Egyptological terms and spellings of names (e.g. Re, Osiris, Majestät, Ka, Gaufürst; Chnumhotep, Sesostris, Sinuhe, Thot).
The line may be part of a longer sentence: translate exactly what is there, keep its punctuation, and keep any [...] as [...]. Do not add notes or explanations. Reply with the German translation only.
Address gods, kings and people with "du", "dir", "dein", "ihr", "euch" (never "Sie" or "Ihr" as the polite form), as Egyptological translations do. Write correct German grammar and case endings.
Standard terms: Son of Re = Sohn des Re; Tuthmosis = Thutmosis; Amenhotep = Amenophis; Senwosret = Sesostris; Two Lands = Beide Länder; hereditary noble = Erbfürst; count = Graf; sole companion = einziger Freund; royal seal-bearer = Siegler des Königs von Unterägypten; An offering which the king gives = Ein Opfer, das der König gibt; His Majesty = Seine Majestät; the Residence = die Residenz.

English: {}"""

GLOSS_PROMPT = """Translate this German meaning of an ancient Egyptian word, from a dictionary, into English. Keep it as short as the German and keep the form "to ..." for verbs. Do not add notes. Reply with the English only.
Examples: werden, entstehen = to become; to come into being. Körperteil = body part. PN/m = personal name. Tor; Tür = gate; door.

German: {}"""


def pending_glosses(corpora: Path, cache: Path) -> list[str]:
    """Word meanings that only AES has, for the glossary."""
    done = {json.loads(line)["de"] for line in cache.read_text(encoding="utf-8").splitlines()} if cache.exists() else set()
    return [g for g in json.loads((corpora / "glosses_de.json").read_text(encoding="utf-8")) if g not in done]


def pending(corpora: Path, cache: Path) -> list[str]:
    done = set()
    if cache.exists():
        done = {json.loads(line)["de"] for line in cache.read_text(encoding="utf-8").splitlines()}
    todo = {}
    for name in ("tla", "aes"):
        for line in (corpora / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            german = json.loads(line)["german"]
            if german and german not in done:
                todo[german] = None
    return list(todo)


def pending_english(corpora: Path, cache: Path) -> list[str]:
    done = {json.loads(line)["en"] for line in cache.read_text(encoding="utf-8").splitlines()} if cache.exists() else set()
    todo = {}
    for line in (corpora / "st_andrews.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["english"] and r["split"] != "left_out" and r["english"] not in done:
            todo[r["english"]] = None
    return list(todo)


def acceptable(german: str, english: str) -> bool:
    """Not empty, a refusal, a note or a runaway repetition."""
    return bool(english) and "\n" not in english and len(english) < 40 + 2.5 * len(german)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpora", type=Path)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--glosses", action="store_true", help="translate the glossary's word meanings instead")
    ap.add_argument("--to-german", action="store_true", help="translate St Andrews' English into German instead")
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import batch_generate, load

    cache = args.corpora / ("en_de.jsonl" if args.to_german else "de_en.jsonl")
    find = pending_english if args.to_german else pending_glosses if args.glosses else pending
    todo = find(args.corpora, cache)[: args.limit]
    prompt = GERMAN_PROMPT if args.to_german else GLOSS_PROMPT if args.glosses else PROMPT
    model, tokenizer = load(args.model)
    print(f"{len(todo)} sentences to translate", flush=True)

    start, finished, rejected = time.time(), 0, 0
    chunk = 32 * args.batch
    with cache.open("a", encoding="utf-8") as out:
        for i in range(0, len(todo), chunk):
            part = sorted(todo[i:i + chunk], key=len)
            prompts = [tokenizer.apply_chat_template([{"role": "user", "content": prompt.format(s)}],
                                                     add_generation_prompt=True, tokenize=True, return_dict=False,
                                                     enable_thinking=False) for s in part]
            texts = batch_generate(model, tokenizer, prompts, max_tokens=[min(400, 30 + len(s)) for s in part],
                                   completion_batch_size=args.batch, prefill_batch_size=min(4, args.batch)).texts
            for source, result in zip(part, texts):
                result = result.strip()
                if acceptable(source, result):
                    pair = {"en": source, "de": result} if args.to_german else {"de": source, "en": result}
                    out.write(json.dumps(pair, ensure_ascii=False) + "\n")
                else:
                    rejected += 1
            out.flush()
            mx.clear_cache()
            finished += len(part)
            rate = finished / (time.time() - start)
            print(f"{finished}/{len(todo)}  {rate:.2f}/s  {(len(todo) - finished) / rate / 3600:.1f} h left  "
                  f"{rejected} rejected", flush=True)


if __name__ == "__main__":
    main()
