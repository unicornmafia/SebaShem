from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="One segment per line. MdC input may also use '!' line ends, "
                                                     "and may be the contents of a JSesh .gly file.")
    beam_size: int | None = Field(None, ge=1, le=16)
    known_words: bool = Field(False, description="Offer only transliterations whose words are all known (attested "
                              "in the corpora or the dictionaries, as such or with usual endings). When no reading "
                              "of a segment qualifies, its best reading is kept and its known_words is false. "
                              "Ignored by /v1/translate, whose input is the transliteration")
    transliterator: Literal["fast", "accurate"] = Field("fast", description="Which hieroglyphs -> transliteration "
                                                        "model to use: fast (the default) or accurate (ByT5: "
                                                        "better readings, several times slower; needs the "
                                                        "mdc2translit-byt5 model). Ignored by /v1/translate")


class JointRequest(TextRequest):
    candidates: int = Field(10, ge=1, le=16, description="Transliterations to consider per segment")
    translit_weight: float = Field(0.5, ge=0, le=1, description="Share of the joint score that comes from the "
                                                                "transliteration")
    german_weight: float = Field(0, ge=0, le=1, description="Share that comes from the German translation (needs "
                                 "the translit2deu model); the English gets the rest, 1 - translit_weight - "
                                 "german_weight")
    german: bool = Field(False, description="Also return each pair's German translation (implied by a "
                                            "german_weight above 0)")

    @model_validator(mode="after")
    def _weights(self):
        if self.translit_weight + self.german_weight > 1 + 1e-9:
            raise ValueError("translit_weight + german_weight must not exceed 1")
        return self


class AlternativesRequest(TextRequest):
    alternatives: int = Field(0, ge=0, le=16, description="Also return up to this many distinct outputs per segment "
                                                          "(the n best, best first); the first is the main output")
    target: Literal["english", "german"] = Field("english", description="/v1/translate only: the language to "
                                                 "translate into (german needs the translit2deu model)")


class GlyRequest(BaseModel):
    text: str = Field(..., min_length=1, description="The contents of a JSesh .gly file, or plain MdC lines.")
    beam_size: int | None = Field(None, ge=1, le=16)
    sentences: bool = Field(True, description="Divide into sentences (false: keep the manuscript lines).")
    transliterator: Literal["fast", "accurate"] = Field("fast", description="Which hieroglyphs -> transliteration "
                                                        "model to use: fast (the default) or accurate (ByT5: "
                                                        "better readings, several times slower; needs the "
                                                        "mdc2translit-byt5 model))")


class MarkedLines(BaseModel):
    """The segment's lines with its line markers echoed in place (only when it has markers)."""
    mdc: str | None = None
    transliteration: str | None = None
    translation: str | None = None
    german: str | None = None


class Alternative(BaseModel):
    text: str
    score: float | None
    marked: str | None = Field(None, description="The text with the segment's line markers in place (only when it "
                                                 "has markers)")


class GlyphSegment(BaseModel):
    mdc: str = Field(..., description="Cleaned Manuel de Codage, without line markers")
    glyphs: str = Field(..., description="Unicode hieroglyphs (sign sequence only, no quadrat layout)")
    unknown_signs: list[str] = Field(..., description="MdC codes with no Unicode equivalent")
    line_markers: list[str] = Field(default_factory=list, description="Line markers in the segment, e.g. |B276")
    marked: MarkedLines | None = None


class TransliterationSegment(GlyphSegment):
    transliteration: str
    transliteration_score: float | None
    transliteration_source: str = Field("model", description="'lexicon' when the segment is a known spelling "
                                                              "of a word, read from the dictionaries")
    alternatives: list[Alternative] = Field(default_factory=list, description="With 'alternatives': the n best "
                                            "outputs, best first; empty when the output is from the lexicon")
    known_words: bool | None = Field(None, description="With 'known_words': whether the transliteration's words "
                                     "are all known (false: no reading qualified, so the best is kept)")
    unknown_words: list[str] = Field(default_factory=list, description="With 'known_words': the transliteration's "
                                     "words that are not known")


class TranslationSegment(BaseModel):
    transliteration: str = Field(..., description="Input after normalization to the training corpus format")
    translation: str
    translation_score: float | None
    translation_source: str = Field("model", description="'lexicon' when the input is one word: its "
                                                         "dictionary meanings, separated by '; '")
    line_markers: list[str] = Field(default_factory=list, description="Line markers in the input, e.g. (12)")
    marked: MarkedLines | None = None
    alternatives: list[Alternative] = Field(default_factory=list, description="With 'alternatives': the n best "
                                            "outputs, best first; empty when the output is from the lexicon")


class PipelineSegment(TransliterationSegment):
    translation: str
    translation_score: float | None
    translation_source: str = "model"


class JointCandidate(BaseModel):
    transliteration: str
    transliteration_score: float
    translation: str
    translation_score: float
    german: str | None = Field(None, description="With 'german' or a german_weight: the German translation")
    german_score: float | None = None
    joint_score: float = Field(..., description="Weighted mean of the scores (mean token log-probabilities)")
    marked: MarkedLines | None = Field(None, description="The texts with the segment's line markers in place "
                                                         "(only when it has markers)")


class JointSegment(PipelineSegment):
    german: str | None = Field(None, description="With 'german' or a german_weight: the chosen reading's German "
                                                 "translation")
    german_score: float | None = None
    joint_score: float | None = Field(None, description="The chosen pair's score; null when either text is "
                                                        "from the lexicon")
    candidates: list[JointCandidate] = Field(..., description="The pairs compared, best first; empty when the "
                                                              "transliteration is from the lexicon")


class TransliterationResponse(BaseModel):
    segments: list[TransliterationSegment]
    transliteration: str


class TranslationResponse(BaseModel):
    segments: list[TranslationSegment]
    translation: str


class PipelineResponse(BaseModel):
    segments: list[PipelineSegment]
    glyphs: str
    transliteration: str
    translation: str


class JointResponse(PipelineResponse):
    segments: list[JointSegment]
    german: str | None = None
