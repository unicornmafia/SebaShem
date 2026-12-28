from __future__ import annotations

from pydantic import BaseModel, Field


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="One segment per line. MdC input may also use '!' line ends, "
                                                     "and may be the contents of a JSesh .gly file.")
    beam_size: int | None = Field(None, ge=1, le=16)


class JointRequest(TextRequest):
    candidates: int = Field(10, ge=1, le=16, description="Transliterations to consider per segment")
    translit_weight: float = Field(0.5, ge=0, le=1, description="Share of the joint score that comes from the "
                                                                "transliteration; the rest is the translation's")


class AlternativesRequest(TextRequest):
    alternatives: int = Field(0, ge=0, le=16, description="Also return up to this many distinct outputs per segment "
                                                          "(the n best, best first); the first is the main output")


class GlyRequest(BaseModel):
    text: str = Field(..., min_length=1, description="The contents of a JSesh .gly file, or plain MdC lines.")
    beam_size: int | None = Field(None, ge=1, le=16)
    sentences: bool = Field(True, description="Divide into sentences (false: keep the manuscript lines).")


class MarkedLines(BaseModel):
    """The segment's lines with its line markers echoed in place (only when it has markers)."""
    mdc: str | None = None
    transliteration: str | None = None
    translation: str | None = None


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
    joint_score: float = Field(..., description="Weighted mean of the two scores (mean token log-probabilities)")
    marked: MarkedLines | None = Field(None, description="Both texts with the segment's line markers in place "
                                                         "(only when it has markers)")


class JointSegment(PipelineSegment):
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
