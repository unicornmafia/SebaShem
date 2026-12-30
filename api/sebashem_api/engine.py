"""CTranslate2 models exported by the trainer (a model dir + ``sebashem.json``)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from sebashem_api.alignment import place_markers
from sebashem_text import MarkedText
from sebashem_text.model_input import ModelText

log = logging.getLogger(__name__)

MANIFEST = "sebashem.json"


@dataclass
class Hypothesis:
    text: str
    score: float | None
    tokens: list[str] = field(default_factory=list)
    # For each output token, the source token it attends to most (when requested).
    alignment: list[int] | None = None


class Seq2SeqModel:
    def __init__(self, path: Path, *, device: str = "cpu", compute_type: str = "default", inter_threads: int = 1,
                 intra_threads: int = 0, batch_size: int = 32):
        import ctranslate2

        self.path = path
        self.manifest = json.loads((path / MANIFEST).read_text())
        self.text = ModelText(path, self.manifest)
        self.decode = self.manifest.get("decode", {})
        self.batch_size = batch_size
        self.translator = ctranslate2.Translator(str(path), device=device, compute_type=compute_type,
                                                 inter_threads=inter_threads, intra_threads=intra_threads)

    @property
    def task(self) -> str:
        return self.manifest["task"]

    def info(self) -> dict:
        keys = ("name", "task", "created", "quantization", "tokenizers", "decode", "metrics")
        return {k: self.manifest[k] for k in keys if k in self.manifest}

    def translate(self, texts: list[str], beam_size: int | None = None,
                  with_alignment: bool = False) -> list[Hypothesis]:
        """Translate each text; empty inputs give empty outputs. ``score`` is the mean token log-probability."""
        return [hyps[0] for hyps in self.n_best(texts, 1, beam_size, with_alignment)]

    def n_best(self, texts: list[str], n: int, beam_size: int | None = None,
               with_alignment: bool = False) -> list[list[Hypothesis]]:
        """Up to ``n`` hypotheses for each text, best first."""
        results: list[list[Hypothesis]] = [[Hypothesis("", None)] for _ in texts]
        todo = [(i, toks) for i, t in enumerate(texts)
                if (toks := self.text.encode(t))]
        for start in range(0, len(todo), self.batch_size):
            chunk = todo[start:start + self.batch_size]
            outputs = self.translator.translate_batch(
                [toks for _, toks in chunk],
                beam_size=max(n, beam_size or self.decode.get("beam_size", 5)),
                num_hypotheses=n,
                max_decoding_length=self.decode.get("max_decoding_length", 256),
                max_input_length=self.decode.get("max_input_length", 1024),
                # With the default length_penalty=1 the score is the length-normalized log-probability.
                return_scores=True,
                return_attention=with_alignment,
            )
            for (i, _), out in zip(chunk, outputs):
                results[i] = []
                for k, tokens in enumerate(out.hypotheses):
                    alignment = None
                    if with_alignment:
                        alignment = [max(range(len(row)), key=row.__getitem__) for row in out.attention[k]]
                    results[i].append(Hypothesis(self.text.decode(tokens), round(out.scores[k], 4), tokens,
                                                 alignment))
        return results


def translate_marked(model, inputs: list[MarkedText], beam_size: int | None = None,
                     ) -> list[tuple[Hypothesis, MarkedText]]:
    """Translate texts that contain line markers; returns each hypothesis and its output with markers placed.

    The model sees ``text`` (markers removed). Each marker's source position is the
    token count of the text before it, and attention decides where it goes in the output.
    """
    need_alignment = any(m.labels for m in inputs)
    hyps = model.translate([m.text for m in inputs], beam_size=beam_size, with_alignment=need_alignment)
    return [(hyp, mark_output(model, marked, hyp)) for marked, hyp in zip(inputs, hyps)]


def mark_output(model, marked: MarkedText, hyp: Hypothesis) -> MarkedText:
    """The hypothesis text with the input's line markers placed in it."""
    if not marked.labels:
        return MarkedText([hyp.text], [], " ")
    tokens = hyp.tokens
    positions = [model.text.position(marked.prefix(i)) for i in range(len(marked.labels))]
    allowed = model.text.cuts(tokens)
    if hyp.alignment is None or not tokens:
        cuts = [0 if k == 0 else len(tokens) for k in positions]
    else:
        cuts = place_markers(hyp.alignment, positions, allowed)
    bounds = [0, *cuts, len(tokens)]
    pieces = [model.text.decode(tokens[a:b]) for a, b in zip(bounds, bounds[1:])]
    return MarkedText(pieces, marked.labels, " ")


def load_model(settings, name: str, expected_task: str, required: bool = True) -> Seq2SeqModel | None:
    path = settings.model_dir / name
    if not (path / MANIFEST).exists():
        if required:
            log.warning("model %r not found at %s; its endpoints will return 503", name, path)
        else:
            log.info("optional model %r not found at %s", name, path)
        return None
    model = Seq2SeqModel(path, device=settings.device, compute_type=settings.compute_type,
                         inter_threads=settings.inter_threads, intra_threads=settings.intra_threads,
                         batch_size=settings.batch_size)
    if model.task != expected_task:
        raise RuntimeError(f"{path} is a {model.task!r} model, expected {expected_task!r}")
    log.info("loaded %s (%s) from %s", name, model.task, path)
    return model
