"""SebaShem API: MdC hieroglyphs -> transliteration -> English."""

from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse

from sebashem_api.engine import Hypothesis, Seq2SeqModel, load_model, mark_output, translate_marked
from sebashem_api.trilinear import render_trilinear, trilinear
from sebashem_api.schemas import (
    Alternative,
    AlternativesRequest,
    GlyRequest,
    JointCandidate,
    JointRequest,
    JointResponse,
    JointSegment,
    MarkedLines,
    PipelineResponse,
    PipelineSegment,
    TextRequest,
    TranslationResponse,
    TranslationSegment,
    TransliterationResponse,
    TransliterationSegment,
)
from sebashem_api.settings import Settings
from sebashem_text.lexicon import Lexicon
from sebashem_text.sentences import SentenceSplitter
from sebashem_text import (
    MarkedText,
    mdc_to_unicode,
    normalize_transliteration,
    split_mdc_segments_marked,
    split_text_markers,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.from_env()
    app.state.settings = settings
    app.state.mdc_model = load_model(settings, settings.mdc_model, "mdc2translit")
    app.state.translit_model = load_model(settings, settings.translit_model, "translit2eng")
    app.state.splitter = _load_splitter(settings)
    app.state.lexicon = _load_lexicon(settings)
    yield


def _load_splitter(settings: Settings) -> SentenceSplitter | None:
    path = settings.model_dir / settings.sentence_model
    if not (path / "sebashem.json").exists():
        logging.getLogger(__name__).warning("no sentence splitter at %s; .gly output keeps manuscript lines", path)
        return None
    return SentenceSplitter.load(path)


def _load_lexicon(settings: Settings) -> Lexicon | None:
    path = settings.model_dir / settings.lexicon / "lexicon.json"
    if not path.exists():
        logging.getLogger(__name__).warning("no lexicon at %s; single words go to the models too", path)
        return None
    return Lexicon.load(path)


def _word_marked(word: str, marked: MarkedText) -> MarkedText:
    """A one-word result with the input's markers: those before the word, then those after."""
    before = sum(1 for i in range(len(marked.labels)) if not marked.prefix(i))
    pieces = [""] * (len(marked.labels) + 1)
    pieces[before] = word
    return MarkedText(pieces, marked.labels, " ")


def _gloss(request: Request, transliteration: str) -> str | None:
    """A one-word transliteration's dictionary meanings (the model, trained on sentences, does badly on words)."""
    lexicon: Lexicon | None = request.app.state.lexicon
    if not lexicon:
        return None
    # Normalized text splits endings off as words ("mr .yt"); they belong to the word.
    return lexicon.gloss(re.sub(r"\s+(?=\.)", "", normalize_transliteration(transliteration)))


app = FastAPI(
    title="SebaShem",
    description="Transliterate Manuel de Codage (MdC) hieroglyphs and translate Middle Egyptian "
                "transliteration into English. Line markers (|R12 in MdC; (12), |(12), |B276 or <12> in "
                "transliteration) are not sentence breaks; they are echoed in the output where the "
                "models' attention places them.",
    version="0.2.0",
    lifespan=lifespan,
)


def _model(request: Request, attr: str) -> Seq2SeqModel:
    model = getattr(request.app.state, attr)
    if model is None:
        name = getattr(request.app.state.settings, attr.replace("_model", "") + "_model")
        raise HTTPException(503, f"model {name!r} is not available in {request.app.state.settings.model_dir}")
    return model


def _check_size(request: Request, text: str, segments: list) -> None:
    settings = request.app.state.settings
    if len(text) > settings.max_input_chars:
        raise HTTPException(413, f"input exceeds {settings.max_input_chars} characters")
    if not segments:
        raise HTTPException(422, "input contains no text to process")
    if len(segments) > settings.max_segments:
        raise HTTPException(413, f"input has {len(segments)} segments; the limit is {settings.max_segments}")


def _normalized(marked: MarkedText, model: Seq2SeqModel) -> MarkedText:
    """A transliteration in the layout the translation ``model`` was trained on."""
    return MarkedText([model.text.normalize(p) for p in marked.pieces], marked.labels, " ")


def _alternatives(model: Seq2SeqModel, seg: MarkedText, hyps: list[Hypothesis]) -> list[Alternative]:
    """The distinct hypotheses, best first, each with the input's line markers placed in it."""
    out, seen = [], set()
    for hyp in hyps:
        if hyp.text and hyp.text not in seen:
            seen.add(hyp.text)
            marked = mark_output(model, seg, hyp).render() if seg.labels else None
            out.append(Alternative(text=hyp.text, score=hyp.score, marked=marked))
    return out


def _n_best_marked(model: Seq2SeqModel, inputs: list[MarkedText], n: int, beam_size: int | None,
                   ) -> list[tuple[Hypothesis, MarkedText, list[Alternative]]]:
    """Like translate_marked, with the n best hypotheses as alternatives; the main output is the first."""
    n_best = model.n_best([m.text for m in inputs], n, beam_size=beam_size,
                          with_alignment=any(m.labels for m in inputs))
    return [(hyps[0], mark_output(model, m, hyps[0]), _alternatives(model, m, hyps)) for m, hyps in zip(inputs, n_best)]


def _transliterate(request: Request, body: TextRequest) -> list[tuple[TransliterationSegment, MarkedText]]:
    segments = split_mdc_segments_marked(body.text)
    _check_size(request, body.text, segments)
    model = _model(request, "mdc_model")
    if n := getattr(body, "alternatives", 0):
        out = []
        for seg, (hyp, translit, alternatives) in zip(segments, _n_best_marked(model, segments, n, body.beam_size)):
            translit_seg, translit = _translit_segment(request, seg, hyp, translit)
            if translit_seg.transliteration_source == "model":
                translit_seg.alternatives = alternatives
            out.append((translit_seg, translit))
        return out
    results = translate_marked(model, segments, beam_size=body.beam_size)
    return [_translit_segment(request, seg, hyp, translit) for seg, (hyp, translit) in zip(segments, results)]


def _translit_segment(request: Request, seg: MarkedText, hyp: Hypothesis,
                      translit: MarkedText) -> tuple[TransliterationSegment, MarkedText]:
    lexicon: Lexicon | None = request.app.state.lexicon
    glyphs, unknown = mdc_to_unicode(seg.text)
    text, score, source = hyp.text, hyp.score, "model"
    # A known spelling of a word: the model, trained on sentences, often misreads those.
    if lexicon and (reading := lexicon.transliterate(seg.text)):
        text, score, source = reading, None, "lexicon"
        translit = _word_marked(reading, seg)
    marked = MarkedLines(mdc=seg.render(), transliteration=translit.render()) if seg.labels else None
    return TransliterationSegment(mdc=seg.text, glyphs=glyphs, unknown_signs=unknown,
                                  line_markers=seg.labels, marked=marked,
                                  transliteration=text, transliteration_score=score,
                                  transliteration_source=source), translit


def _translit_lines(text: str, normalize) -> list[MarkedText]:
    """One segment per non-empty line; a line holding only markers opens the next line."""
    lines, pending = [], []
    for raw in text.splitlines():
        marked = split_text_markers(raw, normalize)
        if not marked.text:
            pending += marked.labels
            continue
        if pending:
            marked = MarkedText([""] * len(pending) + marked.pieces, pending + marked.labels, " ")
            pending = []
        lines.append(marked)
    if pending and lines:
        last = lines[-1]
        lines[-1] = MarkedText(last.pieces + [""] * len(pending), last.labels + pending, " ")
    return lines


def _pipeline(request: Request, body: TextRequest) -> list[PipelineSegment]:
    translit_model = _model(request, "translit_model")
    glyph_segments = _transliterate(request, body)
    results = translate_marked(translit_model, [_normalized(t, translit_model) for _, t in glyph_segments], beam_size=body.beam_size)
    return [_pipeline_segment(request, seg, translit, hyp, english)
            for (seg, translit), (hyp, english) in zip(glyph_segments, results)]


def _pipeline_segment(request: Request, seg: TransliterationSegment, translit: MarkedText, hyp: Hypothesis,
                      english: MarkedText) -> PipelineSegment:
    data = seg.model_dump()
    text, score, source = hyp.text, hyp.score, "model"
    if gloss := _gloss(request, translit.text):
        text, score, source = gloss, None, "lexicon"
        english = _word_marked(gloss, translit)
    if seg.marked:
        data["marked"]["translation"] = english.render()
    return PipelineSegment(**data, translation=text, translation_score=score, translation_source=source)


def _joint(request: Request, body: JointRequest) -> list[JointSegment]:
    """Choose each segment's transliteration and translation together.

    Each of the N best transliterations is translated, and the pair with the best
    weighted mean of the two scores wins. The scores are per-token means, not total
    log-probabilities: the product P(translit | mdc) * P(english | translit) shrinks
    with every token, so its argmax is often a truncated reading. For a given
    transliteration the best pair always has its best translation, so one each is enough.
    """
    mdc_model, translit_model = _model(request, "mdc_model"), _model(request, "translit_model")
    segments = split_mdc_segments_marked(body.text)
    _check_size(request, body.text, segments)
    n_best = mdc_model.n_best([seg.text for seg in segments], body.candidates, beam_size=body.beam_size,
                              with_alignment=any(seg.labels for seg in segments))

    readings = []  # (segment index, segment, marked transliteration)
    for i, (seg, hyps) in enumerate(zip(segments, n_best)):
        seen = set()
        for hyp in hyps:
            translit_seg, translit = _translit_segment(request, seg, hyp, mark_output(mdc_model, seg, hyp))
            # Readings that differ only in notation are the same input to the translator.
            # (A lexicon reading replaces every hypothesis, so it is kept once.)
            key = _normalized(translit, translit_model).text
            if key not in seen:
                seen.add(key)
                readings.append((i, translit_seg, translit))

    translations = translate_marked(translit_model, [_normalized(t, translit_model) for _, _, t in readings],
                                    beam_size=body.beam_size)
    pairs: list[list] = [[] for _ in segments]
    w = body.translit_weight
    for (i, seg, translit), (hyp, english) in zip(readings, translations):
        score = None
        if seg.transliteration_score is not None and hyp.score is not None:
            score = round(w * seg.transliteration_score + (1 - w) * hyp.score, 4)
        pairs[i].append((score, seg, translit, hyp, english))

    out = []
    for group in pairs:
        group.sort(key=lambda p: float("-inf") if p[0] is None else p[0], reverse=True)
        score, *best = group[0]
        chosen = _pipeline_segment(request, *best)
        if chosen.translation_source == "lexicon":
            score = None
        candidates = [JointCandidate(transliteration=seg.transliteration,
                                     transliteration_score=seg.transliteration_score,
                                     translation=hyp.text, translation_score=hyp.score, joint_score=s,
                                     marked=MarkedLines(transliteration=translit.render(),
                                                        translation=english.render()) if seg.line_markers else None)
                      for s, seg, translit, hyp, english in group if s is not None]
        out.append(JointSegment(**chosen.model_dump(), joint_score=score, candidates=candidates))
    return out


@app.get("/health")
def health(request: Request) -> dict:
    loaded = {"mdc2translit": request.app.state.mdc_model is not None,
              "translit2eng": request.app.state.translit_model is not None}
    return {"status": "ok" if all(loaded.values()) else "degraded", "models": loaded}


@app.get("/v1/models")
def models(request: Request) -> dict:
    return {key: (m.info() if (m := getattr(request.app.state, attr)) else None)
            for key, attr in (("mdc2translit", "mdc_model"), ("translit2eng", "translit_model"))}


@app.post("/v1/transliterate", response_model=TransliterationResponse)
def transliterate(body: AlternativesRequest, request: Request) -> TransliterationResponse:
    """MdC hieroglyphs -> transliteration (plus a Unicode rendering of the signs), with the n best
    transliterations of each segment when asked for ``alternatives``."""
    segments = [seg for seg, _ in _transliterate(request, body)]
    return TransliterationResponse(segments=segments, transliteration=" ".join(s.transliteration for s in segments))


@app.post("/v1/translate", response_model=TranslationResponse)
def translate(body: AlternativesRequest, request: Request) -> TranslationResponse:
    """Transliteration (MdC ASCII or Egyptological Unicode, one sentence per line) -> English, with the
    n best translations of each line when asked for ``alternatives``."""
    model = _model(request, "translit_model")
    lines = _translit_lines(body.text, model.text.normalize)
    _check_size(request, body.text, lines)
    if body.alternatives:
        results = _n_best_marked(model, lines, body.alternatives, body.beam_size)
    else:
        results = [(hyp, english, []) for hyp, english in translate_marked(model, lines, beam_size=body.beam_size)]
    segments = []
    for line, (hyp, english, alternatives) in zip(lines, results):
        text, score, source = hyp.text, hyp.score, "model"
        if gloss := _gloss(request, line.text):
            text, score, source = gloss, None, "lexicon"
            english, alternatives = _word_marked(gloss, line), []
        marked = MarkedLines(transliteration=line.render(), translation=english.render()) if line.labels else None
        segments.append(TranslationSegment(transliteration=line.text, translation=text, translation_score=score,
                                           translation_source=source, line_markers=line.labels, marked=marked,
                                           alternatives=alternatives))
    return TranslationResponse(segments=segments, translation=" ".join(s.translation for s in segments))


@app.post("/v1/pipeline", response_model=PipelineResponse)
def pipeline(body: TextRequest, request: Request) -> PipelineResponse:
    """MdC hieroglyphs -> Unicode glyphs, transliteration and English translation, per segment."""
    segments = _pipeline(request, body)
    return PipelineResponse(
        segments=segments,
        glyphs=" ".join(s.glyphs for s in segments),
        transliteration=" ".join(s.transliteration for s in segments),
        translation=" ".join(s.translation for s in segments),
    )


@app.post("/v1/pipeline/joint", response_model=JointResponse)
def pipeline_joint(body: JointRequest, request: Request) -> JointResponse:
    """Like /v1/pipeline, but translates several candidate transliterations and keeps the best-scoring pair."""
    segments = _joint(request, body)
    return JointResponse(
        segments=segments,
        glyphs=" ".join(s.glyphs for s in segments),
        transliteration=" ".join(s.transliteration for s in segments),
        translation=" ".join(s.translation for s in segments),
    )


@app.post("/v1/pipeline/gly", response_class=PlainTextResponse,
          responses={200: {"content": {"text/plain": {}}, "description": "A JSesh .gly file"}})
def pipeline_gly(body: GlyRequest, request: Request) -> PlainTextResponse:
    """A JSesh .gly file (or plain MdC) -> a trilinear .gly file, left to right.

    The glyphs are divided into sentences (which rarely start where manuscript lines
    do); each sentence keeps its original markup and line markers and is followed by a
    +t transliteration line and a +l translation line.
    """
    settings = request.app.state.settings
    if len(body.text) > settings.max_gly_chars:
        raise HTTPException(413, f"input exceeds {settings.max_gly_chars} characters")
    splitter = request.app.state.splitter if body.sentences else None
    doc, sentences = trilinear(body.text, _model(request, "mdc_model"), _model(request, "translit_model"),
                               splitter, beam_size=body.beam_size)
    if not sentences:
        raise HTTPException(422, "input contains no hieroglyphs")
    return PlainTextResponse(render_trilinear(doc, sentences), media_type="text/plain; charset=utf-8",
                             headers={"Content-Disposition": 'attachment; filename="sebashem.gly"'})
