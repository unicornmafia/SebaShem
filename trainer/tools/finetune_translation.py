"""Fine-tune a pretrained translation model on transliteration -> English.

A model that already writes English needs far fewer examples than one trained from
scratch. Runs in its own environment (transformers needs a newer PyTorch than OpenNMT)::

    python3.11 -m venv trainer/.venv-mt
    trainer/.venv-mt/bin/pip install torch transformers==4.46.3 sentencepiece sacremoses sacrebleu "numpy<2" ctranslate2
    trainer/.venv-mt/bin/python trainer/tools/finetune_translation.py trainer/work/corpora out_dir

With ``--target german`` it learns transliteration -> German instead, from the editors'
own German (TLA and AES); ``--machine-german en_de.jsonl`` adds a machine translation for
rows that have only English (St Andrews), with ``<mt>`` before their source when ``--tag``
is given, so the model can tell them apart. That tag is never used when translating.

The data are the prepared corpora (``sebashem-train corpora``) with their splits. The best
checkpoint by chrF on the validation rows is kept in ``out_dir``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import torch
from sacrebleu.metrics import BLEU, CHRF
from corpus_twins import german_key, german_keys
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup


def plain(text: str) -> str:
    """As the references are compared: lower case, no punctuation."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.replace("'", "").lower()).split())


def scores(predictions: list[str], references: list[str]) -> dict:
    p, r = [plain(x) for x in predictions], [[plain(x) for x in references]]
    return {"bleu": round(BLEU().corpus_score(p, r).score, 2), "chrf": round(CHRF().corpus_score(p, r).score, 2)}


MT_TAG = "<mt>"


def load_corpora(folder: Path, names: list[str], field: str, target: str = "english",
                 machine: dict[str, str] | None = None, tag: bool = False, dedupe: bool = False) -> list[dict]:
    data, seen = [], set()
    twins = german_keys(folder, "tla") if dedupe and "tla" in names else set()
    for name in names:
        for line in (folder / f"{name}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            if name == "aes" and german_key(r["german"]) in twins:
                continue  # keep TLA's copy
            src, tgt = r[field], r[target]
            if not tgt and machine and r["english"] in machine:
                if r["split"] != "train":
                    continue  # machine-translated references would flatter the score
                tgt = machine[r["english"]]
                if tag and src:
                    src = f"{MT_TAG} {src}"
            if r["split"] == "left_out" or not src or not tgt or re.search(r"\[|\.\.", src + tgt):
                continue
            key = (src, plain(tgt))
            if not re.search("[a-z]", tgt.lower()) or (r["split"] == "train" and key in seen):
                continue
            seen.add(key)
            data.append({"src": src, "tgt": tgt, "split": r["split"], "corpus": name})
    return data


def batches(rows, tokens, shuffle):
    """Rows of similar length, about ``tokens`` padded tokens a batch."""
    rows = sorted(rows, key=lambda r: len(r[0]) + len(r[1]) + (random.random() * 6 if shuffle else 0))
    out, batch, longest = [], [], 0
    for r in rows:
        n = max(longest, len(r[0]), len(r[1]))
        if batch and n * (len(batch) + 1) > tokens:
            out.append(batch)
            batch, n = [], max(len(r[0]), len(r[1]))
        batch.append(r)
        longest = n
    out.append(batch)
    if shuffle:
        random.shuffle(out)
    return out


def pad(seqs, value, device):
    n = max(map(len, seqs))
    return torch.tensor([s + [value] * (n - len(s)) for s in seqs], device=device)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default="Helsinki-NLP/opus-mt-de-en")
    ap.add_argument("--corpora", default="tla,aes,st_andrews,sinuhe")
    ap.add_argument("--field", default="translit", choices=["translit", "translit_scholarly", "glossed"])
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--tokens", type=int, default=1200)
    ap.add_argument("--accumulate", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--weight", action="append", default=[], help="corpus=times per epoch, e.g. st_andrews=3")
    ap.add_argument("--target", default="english", choices=["english", "german"])
    ap.add_argument("--machine-german", type=Path, help="en_de.jsonl, German for rows that have only English")
    ap.add_argument("--tag", action="store_true", help=f"put {MT_TAG} before the source of machine-translated rows")
    ap.add_argument("--dedupe", action="store_true", help="drop AES sentences whose German is also in TLA")
    ap.add_argument("--evals", type=int, default=10)
    ap.add_argument("--max-length", type=int, default=160)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dropout=args.dropout).cuda().float()
    if hasattr(model, "gradient_checkpointing_enable") and model.num_parameters() > 150e6:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    weights = {k: float(v) for k, v in (w.split("=") for w in args.weight)}

    machine = None
    if args.machine_german:
        machine = {}
        for line in args.machine_german.open(encoding="utf-8"):
            pair = json.loads(line)
            machine[pair["en"]] = pair["de"]
    data = load_corpora(args.data, args.corpora.split(","), args.field, args.target, machine, args.tag,
                        args.dedupe)
    part = {s: [d for d in data if d["split"] == s] for s in ("train", "valid", "test")}
    print({s: len(v) for s, v in part.items()}, f"{model.num_parameters() / 1e6:.0f}M parameters", flush=True)

    def encode(d):
        return (tok(d["src"]).input_ids[:args.max_length], tok(text_target=d["tgt"]).input_ids[:args.max_length])

    encoded = [(encode(d), weights.get(d["corpus"], 1.0)) for d in part["train"]]

    def epoch_rows():
        rows = []
        for e, w in encoded:
            rows += [e] * (int(w) + (random.random() < w % 1))
        return rows

    steps = int(len(batches(epoch_rows(), args.tokens, True)) * args.epochs / args.accumulate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    schedule = get_linear_schedule_with_warmup(optimizer, min(1000, steps // 10), steps)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=args.smoothing)

    def translate(rows, beams=4):
        model.eval()
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]["src"]))
        out = [""] * len(rows)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(order), 32):
                idx = order[i:i + 32]
                enc = tok([rows[j]["src"] for j in idx], return_tensors="pt", padding=True, truncation=True,
                          max_length=args.max_length).to("cuda")
                gen = model.generate(**enc, num_beams=beams, max_new_tokens=120, use_cache=True)
                for j, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
                    out[j] = t
        model.train()
        return out

    def report(split, beams=4):
        rows = part[split]
        pred = translate(rows, beams)
        res = {"all": scores(pred, [r["tgt"] for r in rows])}
        for c in sorted({r["corpus"] for r in rows}):
            i = [k for k, r in enumerate(rows) if r["corpus"] == c]
            res[c] = scores([pred[k] for k in i], [rows[k]["tgt"] for k in i])
        return res, pred

    print(f"{steps} steps", flush=True)
    model.train()
    step, best, start, total, count = 0, -1.0, time.time(), 0.0, 0
    every = max(1, steps // args.evals)
    while step < steps:
        for k, batch in enumerate(batches(epoch_rows(), args.tokens, True)):
            src = pad([b[0] for b in batch], tok.pad_token_id, "cuda")
            labels = pad([b[1] for b in batch], -100, "cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=src, attention_mask=(src != tok.pad_token_id).long(), labels=labels).logits
                real = labels != -100  # padding would cost memory: the vocabulary is large
                loss = loss_fn(logits[real], labels[real]) / args.accumulate
            scaler.scale(loss).backward()
            total, count = total + loss.item() * args.accumulate, count + 1
            if (k + 1) % args.accumulate:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % every == 0 or step == steps:
                res, _ = report("valid", beams=1)
                # The mean over corpora, so the larger one doesn't decide alone.
                mean = sum(v["chrf"] for c, v in res.items() if c != "all") / max(1, len(res) - 1)
                print(f"step {step}/{steps} loss {total / count:.3f} {time.time() - start:.0f}s mean {mean:.2f} {res}", flush=True)
                total, count = 0.0, 0
                if mean > best:
                    best = mean
                    model.save_pretrained(args.out)
                    tok.save_pretrained(args.out)
            if step >= steps:
                break

    model = AutoModelForSeq2SeqLM.from_pretrained(args.out).cuda()
    for split in ("valid", "test"):
        if part[split]:
            res, pred = report(split)
            print(f"FINAL {split} {json.dumps(res)}", flush=True)
            (args.out / f"{split}.jsonl").write_text("".join(
                json.dumps({**r, "pred": p}, ensure_ascii=False) + "\n" for r, p in zip(part[split], pred)), encoding="utf-8")


if __name__ == "__main__":
    main()
