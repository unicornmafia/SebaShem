"""Fine-tune ByT5 on hieroglyphs -> transliteration, on the data of an OpenNMT run.

    .venv-mt/bin/python tools/byt5_mdc.py train work/mdc2translit-corpora work/byt5-base \
        --model google/byt5-base
    .venv-mt/bin/python tools/byt5_mdc.py predict work/byt5-base/best work/mdc-eval byt5-base

``train`` reads the run's onmt.yaml: the same training files (sign codes separated by
spaces, transliteration as characters), the same corpus weights (each batch is drawn
corpus by corpus in proportion to them) and the same validation set. The input is the
sign-code line as text; ByT5 reads it as bytes. The best checkpoint by validation chrF
(greedy decoding) is kept in OUT/best.

``predict`` transliterates the evaluation sets written by ``mdc_eval.py sets`` (beam 5)
into EVAL/NAME/{set}.pred.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import yaml
from sacrebleu.metrics import CHRF
from transformers import AutoTokenizer, T5ForConditionalGeneration

MAX_SRC = 512
MAX_TGT = 384


def target_text(line: str) -> str:
    """'n D ▁ w d' -> 'nD wd'."""
    return "".join(line.split()).replace("▁", " ")


def read_corpora(run: Path) -> tuple[dict, list[tuple[str, str]]]:
    config = yaml.safe_load((run / "onmt.yaml").read_text())
    corpora, valid = {}, []
    for name, spec in config["data"].items():
        src = Path(spec["path_src"]).read_text(encoding="utf-8").splitlines()
        tgt = [target_text(t) for t in Path(spec["path_tgt"]).read_text(encoding="utf-8").splitlines()]
        pairs = list(zip(src, tgt))
        if name == "valid":
            valid = pairs
        else:
            corpora[name] = (spec.get("weight", 1), pairs)
    return corpora, valid


def batches(corpora: dict, size: int, rng: random.Random, budget: int = 0):
    """Batches of `size` pairs drawn by corpus weight; with `budget`, instead batches of pairs
    of similar length whose padded source and target fit in `budget` bytes each (a pool of
    drawn pairs is sorted by length, cut into such batches, and these are shuffled)."""
    names = list(corpora)
    weights = [corpora[n][0] for n in names]

    def draw(k):
        return [rng.choice(corpora[n][1]) for n in rng.choices(names, weights=weights, k=k)]

    while True:
        if not budget:
            yield draw(size)
            continue
        pool = sorted(draw(size * 64), key=lambda p: (len(p[0]), len(p[1])))
        chunks, cur, longest_src, longest_tgt = [], [], 0, 0
        for pair in pool:
            ls, lt = min(len(pair[0].encode()) + 1, MAX_SRC), min(len(pair[1].encode()) + 1, MAX_TGT)
            ms, mt = max(longest_src, ls), max(longest_tgt, lt)
            if cur and ((len(cur) + 1) * ms > budget or (len(cur) + 1) * mt > budget):
                chunks.append(cur)
                cur, ms, mt = [], ls, lt
            cur.append(pair)
            longest_src, longest_tgt = ms, mt
        if cur:
            chunks.append(cur)
        rng.shuffle(chunks)
        yield from chunks


def encode(tok, pairs, device):
    enc = tok([s for s, _ in pairs], max_length=MAX_SRC, truncation=True, padding=True, return_tensors="pt")
    labels = tok([t for _, t in pairs], max_length=MAX_TGT, truncation=True, padding=True,
                 return_tensors="pt").input_ids
    labels[labels == tok.pad_token_id] = -100
    return enc.input_ids.to(device), enc.attention_mask.to(device), labels.to(device)


@torch.no_grad()
def generate(model, tok, sources: list[str], beams: int, batch: int, device) -> list[str]:
    model.eval()
    out = []
    order = sorted(range(len(sources)), key=lambda i: len(sources[i]))
    preds = {}
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        enc = tok([sources[i] for i in idx], max_length=MAX_SRC, truncation=True, padding=True,
                  return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(**enc, num_beams=beams, max_new_tokens=MAX_TGT)
        for i, text in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            preds[i] = " ".join(text.split())
    out = [preds[i] for i in range(len(sources))]
    model.train()
    return out


def cmd_train(args) -> None:
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    corpora, valid = read_corpora(args.run)
    print({n: (w, len(p)) for n, (w, p) in corpora.items()}, "valid", len(valid), flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = T5ForConditionalGeneration.from_pretrained(args.model).to(device)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    if args.optim == "adafactor":
        # Factored second moments: a fraction of AdamW's optimizer memory, so ByT5-large fits in 24 GB.
        from transformers.optimization import Adafactor
        opt = Adafactor(model.parameters(), lr=args.lr, scale_parameter=False, relative_step=False,
                        warmup_init=False, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.steps

    def lr_at(step):
        if step < args.warmup:
            return step / args.warmup
        return max(0.0, (total - step) / (total - args.warmup))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "train.log").open("a")
    best, since_best, start = -1.0, 0, time.time()
    stream = batches(corpora, args.batch, rng, args.tokens)
    model.train()
    running = 0.0
    for step in range(1, total + 1):
        for _ in range(args.accum):
            ids, mask, labels = encode(tok, next(stream), device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss / args.accum
            loss.backward()
            running += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 100 == 0:
            msg = f"step {step} loss {running / 100:.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - start:.0f}s"
            print(msg, flush=True)
            log.write(msg + "\n")
            running = 0.0
        if step % args.eval_every == 0 or step == total:
            preds = generate(model, tok, [s for s, _ in valid], 1, args.eval_batch, device)
            chrf = CHRF().corpus_score(preds, [[t for _, t in valid]]).score
            msg = f"VALID step {step} chrF {chrf:.2f}"
            if chrf > best:
                best, since_best = chrf, 0
                model.save_pretrained(args.out / "best")
                tok.save_pretrained(args.out / "best")
                (args.out / "best" / "step.json").write_text(json.dumps({"step": step, "valid_chrf": chrf}))
                msg += " (best)"
            else:
                since_best += 1
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
            if since_best >= args.patience:
                print(f"no gain in {args.patience} evaluations: stopping", flush=True)
                break
    print(f"FINAL best valid chrF {best:.2f}", flush=True)
    log.write(f"FINAL best valid chrF {best:.2f}\n")


def cmd_predict(args) -> None:
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = T5ForConditionalGeneration.from_pretrained(args.model).to(device)
    out = args.eval / args.name
    out.mkdir(parents=True, exist_ok=True)
    for src in sorted(args.eval.glob("*.src")):
        sources = src.read_text(encoding="utf-8").splitlines()
        preds = generate(model, tok, sources, args.beams, args.batch, device)
        (out / f"{src.stem}.pred").write_text("".join(p + "\n" for p in preds), encoding="utf-8")
        print(src.stem, len(preds), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("run", type=Path, help="OpenNMT run directory with onmt.yaml")
    p.add_argument("out", type=Path)
    p.add_argument("--model", default="google/byt5-base")
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--tokens", type=int, default=0,
                   help="batch by length: padded bytes per batch (source and target each); 0: --batch pairs")
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-batch", type=int, default=64)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--optim", choices=["adamw", "adafactor"], default="adamw")
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("predict")
    p.add_argument("model", type=Path)
    p.add_argument("eval", type=Path)
    p.add_argument("name")
    p.add_argument("--beams", type=int, default=5)
    p.add_argument("--batch", type=int, default=32)
    p.set_defaults(func=cmd_predict)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
