from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sebashem_api import main
from sebashem_api.alignment import best_cut, place_markers
from sebashem_api.engine import Hypothesis
from sebashem_text import get_tokenizer
from sebashem_text.model_input import ModelText


class FakeModel:
    """Maps each input through ``fn``; output token i attends to source token i * S / T (monotonic)."""

    def __init__(self, task, fn, src_tokenizer, tgt_tokenizer):
        self.task = task
        self.fn = fn
        self.text = ModelText(Path("."), {"tokenizers": {"src": src_tokenizer, "tgt": tgt_tokenizer}})
        self.calls = []

    def translate(self, texts, beam_size=None, with_alignment=False):
        self.calls.append(texts)
        out = []
        for t in texts:
            tokens = self.text.tgt_tokenizer.encode(self.fn(t))
            n_src = len(self.text.encode(t))
            alignment = [i * n_src // len(tokens) for i in range(len(tokens))] if with_alignment else None
            out.append(Hypothesis(self.text.decode(tokens), -0.1, tokens, alignment))
        return out

    def n_best(self, texts, n, beam_size=None, with_alignment=False):
        return [[h] for h in self.translate(texts, beam_size, with_alignment)]

    def info(self):
        return {"name": self.task, "task": self.task}


@pytest.fixture
def models(monkeypatch):
    fakes = {
        # One output word per input sign, so marker positions are easy to predict.
        "mdc2translit": FakeModel("mdc2translit", lambda t: " ".join(f"w{i}" for i, _ in
                                                                     enumerate(get_tokenizer("signs").encode(t))),
                                  "signs", "chars"),
        "translit2eng": FakeModel("translit2eng", lambda t: " ".join(w.upper() for w in t.split()),
                                  "whitespace", "whitespace"),
        "translit2deu": FakeModel("translit2deu", lambda t: " ".join(w.capitalize() for w in t.split()),
                                  "whitespace", "whitespace"),
    }
    monkeypatch.setattr(main, "load_model", lambda settings, name, task, required=True: fakes.get(task))
    return fakes


@pytest.fixture
def client(models, monkeypatch):
    monkeypatch.setattr(main, "_load_splitter", lambda settings: None)
    monkeypatch.setattr(main, "_load_lexicon", lambda settings: None)
    monkeypatch.setattr(main, "_load_vocabulary", lambda settings: None)
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def vocabulary_client(models, monkeypatch):
    from sebashem_text.vocabulary import Vocabulary
    monkeypatch.setattr(main, "_load_splitter", lambda settings: None)
    monkeypatch.setattr(main, "_load_lexicon", lambda settings: None)
    monkeypatch.setattr(main, "_load_vocabulary", lambda settings: Vocabulary(frozenset({"sDm", "nfr", "f"})))
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def lexicon_client(models, monkeypatch):
    from sebashem_text.lexicon import Lexicon
    lexicon = Lexicon(spellings={"F39": ["imAx"], "U6 D21 X1": ["mryt", "mri"]},
                      glosses={"mryt": ["wife", "the beloved (of)", "beloved", "bank, shore"]})
    monkeypatch.setattr(main, "_load_splitter", lambda settings: None)
    monkeypatch.setattr(main, "_load_lexicon", lambda settings: lexicon)
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "models": {"mdc2translit": True, "translit2eng": True,
                                                                       "translit2deu": True,
                                                                       "mdc2translit-accurate": True}}


def test_pipeline_returns_all_three(client):
    r = client.post("/v1/pipeline", json={"text": "|R1-D21_:Q3_-!\nra-A363"})
    assert r.status_code == 200
    body = r.json()
    assert [s["mdc"] for s in body["segments"]] == ["D21:Q3", "ra-A363"]
    seg = body["segments"][1]
    assert seg["glyphs"] == "\U000131F3"
    assert seg["unknown_signs"] == ["A363"]
    assert seg["transliteration"] == "w0 w1"
    assert seg["translation"] == "W0 W1"
    assert seg["line_markers"] == [] and seg["marked"] is None
    assert body["translation"] == "W0 W1 W0 W1"


def test_line_marker_mid_sentence_is_echoed_in_all_three(client):
    # |R12 sits after the third sign; it must not split the sentence.
    r = client.post("/v1/pipeline", json={"text": "A1_:3-G17-|R12-D21_-N16-!"})
    (seg,) = r.json()["segments"]
    assert seg["mdc"] == "A1:3-G17-D21-N16"
    assert seg["line_markers"] == ["|R12"]
    assert seg["marked"] == {
        "mdc": "A1:3-G17-|R12-D21-N16",
        "transliteration": "w0 w1 w2 |R12 w3 w4",
        "translation": "W0 W1 W2 |R12 W3 W4",
        "german": None,
    }


def test_marker_on_its_own_line_opens_next_segment(client):
    r = client.post("/v1/pipeline", json={"text": "|B276-!\nD21-N16-!"})
    (seg,) = r.json()["segments"]
    assert seg["marked"]["mdc"] == "|B276-D21-N16"
    assert seg["marked"]["translation"] == "|B276 W0 W1"


def _fake_n_best(models, monkeypatch, readings, english_scores):
    """Model 1 offers ``readings`` (text, score); model 2 upper-cases and scores by input text."""
    def n_best(texts, n, beam_size=None, with_alignment=False):
        return [[Hypothesis(t, s, get_tokenizer("chars").encode(t), [0] * len(t) if with_alignment else None)
                 for t, s in readings[:n]] for _ in texts]

    def translate(texts, beam_size=None, with_alignment=False):
        models["translit2eng"].calls.append(texts)
        return [Hypothesis(t.upper(), english_scores[t], t.upper().split(),
                           list(range(len(t.split()))) if with_alignment else None) for t in texts]
    monkeypatch.setattr(models["mdc2translit"], "n_best", n_best)
    monkeypatch.setattr(models["translit2eng"], "translate", translate)


def test_joint_prefers_the_best_pair(client, models, monkeypatch):
    # "aa bb" is the best transliteration alone; "cc dd" wins with its translation.
    _fake_n_best(models, monkeypatch, [("aa bb", -0.2), ("cc dd", -0.4)], {"aa bb": -2.0, "cc dd": -0.5})
    r = client.post("/v1/pipeline/joint", json={"text": "D21-N16"})  # the default weight, 0.5
    (seg,) = r.json()["segments"]
    assert (seg["transliteration"], seg["translation"], seg["joint_score"]) == ("cc dd", "CC DD", -0.45)
    assert [c["joint_score"] for c in seg["candidates"]] == [-0.45, -1.1]

    for options in ({"translit_weight": 1}, {"candidates": 1}):
        r = client.post("/v1/pipeline/joint", json={"text": "D21-N16", **options})
        assert r.json()["transliteration"] == "aa bb"


def test_joint_merges_readings_the_translator_cannot_tell_apart(client, models, monkeypatch):
    _fake_n_best(models, monkeypatch, [("sDm=f", -0.2), ("sDm.f", -0.3)], {"sDm .f": -1.0})
    (seg,) = client.post("/v1/pipeline/joint", json={"text": "D21"}).json()["segments"]
    assert models["translit2eng"].calls == [["sDm .f"]]
    assert [c["transliteration"] for c in seg["candidates"]] == ["sDm=f"]


def test_joint_places_markers(client):
    (seg,) = client.post("/v1/pipeline/joint", json={"text": "A1_:3-G17-|R12-D21_-N16-!"}).json()["segments"]
    assert seg["marked"]["transliteration"] == "w0 w1 w2 |R12 w3 w4"
    assert seg["marked"]["translation"] == "W0 W1 W2 |R12 W3 W4"


def test_joint_candidates_keep_markers(client):
    (seg,) = client.post("/v1/pipeline/joint", json={"text": "A1_:3-G17-|R12-D21_-N16-!"}).json()["segments"]
    assert seg["candidates"][0]["marked"]["transliteration"] == "w0 w1 w2 |R12 w3 w4"
    assert seg["candidates"][0]["marked"]["translation"] == "W0 W1 W2 |R12 W3 W4"


def _fake_german(models, monkeypatch, scores):
    model = models["translit2deu"]

    def translate(texts, beam_size=None, with_alignment=False):
        return [Hypothesis(t.title(), scores.get(t, -0.1), t.title().split()) for t in texts]

    monkeypatch.setattr(model, "translate", translate)


def test_joint_german_weight(client, models, monkeypatch):
    # Translit and English alone prefer "aa bb"; the German judge disagrees strongly.
    _fake_n_best(models, monkeypatch, [("aa bb", -0.2), ("cc dd", -0.4)], {"aa bb": -0.5, "cc dd": -0.5})
    _fake_german(models, monkeypatch, {"aa bb": -3.0, "cc dd": -0.4})
    r = client.post("/v1/pipeline/joint", json={"text": "D21-N16"})
    assert r.json()["transliteration"] == "aa bb" and r.json()["german"] is None

    r = client.post("/v1/pipeline/joint", json={"text": "D21-N16", "translit_weight": 0.4, "german_weight": 0.3})
    (seg,) = r.json()["segments"]
    assert (seg["transliteration"], seg["german"], seg["joint_score"]) == ("cc dd", "Cc Dd", -0.43)
    assert [(c["german"], c["joint_score"]) for c in seg["candidates"]] == [("Cc Dd", -0.43), ("Aa Bb", -1.13)]
    assert r.json()["german"] == "Cc Dd"


def test_joint_german_output_does_not_change_the_choice(client, models, monkeypatch):
    _fake_n_best(models, monkeypatch, [("aa bb", -0.2), ("cc dd", -0.4)], {"aa bb": -0.5, "cc dd": -0.5})
    _fake_german(models, monkeypatch, {"aa bb": -3.0})
    (seg,) = client.post("/v1/pipeline/joint", json={"text": "D21-N16", "german": True}).json()["segments"]
    assert (seg["transliteration"], seg["german"], seg["joint_score"]) == ("aa bb", "Aa Bb", -0.35)


def test_joint_german_keeps_markers(client):
    r = client.post("/v1/pipeline/joint", json={"text": "A1_:3-G17-|R12-D21_-N16-!", "german": True})
    (seg,) = r.json()["segments"]
    assert seg["marked"]["german"] == "W0 W1 W2 |R12 W3 W4"
    assert seg["candidates"][0]["marked"]["german"] == "W0 W1 W2 |R12 W3 W4"


def test_joint_german_needs_the_model(client, models, monkeypatch):
    monkeypatch.setattr(client.app.state, "german_model", None)
    assert client.post("/v1/pipeline/joint", json={"text": "D21", "german_weight": 0.2}).status_code == 503
    assert client.post("/v1/pipeline/joint", json={"text": "D21"}).status_code == 200
    assert client.get("/health").json()["status"] == "ok"


def test_joint_weights_must_not_exceed_one(client):
    r = client.post("/v1/pipeline/joint", json={"text": "D21", "translit_weight": 0.7, "german_weight": 0.4})
    assert r.status_code == 422


def test_transliterate_alternatives(client, models, monkeypatch):
    _fake_n_best(models, monkeypatch, [("aa bb", -0.2), ("cc dd", -0.4), ("aa bb", -0.5)], {})
    (seg,) = client.post("/v1/transliterate", json={"text": "D21-N16", "alternatives": 3}).json()["segments"]
    assert seg["transliteration"] == "aa bb"
    assert [a["text"] for a in seg["alternatives"]] == ["aa bb", "cc dd"]
    (seg,) = client.post("/v1/transliterate", json={"text": "D21-N16"}).json()["segments"]
    assert seg["alternatives"] == []


READINGS = [("sDm.n=f xpr", -0.2), ("sDm.n=f nfr", -0.4), ("nfr.wt", -0.5), ("qqq", -0.6)]


def test_transliterate_known_words(vocabulary_client, models, monkeypatch):
    _fake_n_best(models, monkeypatch, READINGS, {})
    r = vocabulary_client.post("/v1/transliterate", json={"text": "D21-N16", "alternatives": 1})
    (seg,) = r.json()["segments"]
    assert (seg["transliteration"], seg["known_words"]) == ("sDm.n=f xpr", None)

    r = vocabulary_client.post("/v1/transliterate", json={"text": "D21-N16", "known_words": True, "alternatives": 4})
    (seg,) = r.json()["segments"]
    assert (seg["transliteration"], seg["known_words"], seg["unknown_words"]) == ("sDm.n=f nfr", True, [])
    assert [a["text"] for a in seg["alternatives"]] == ["sDm.n=f nfr", "nfr.wt"]


def test_known_words_keeps_the_best_when_none_qualify(vocabulary_client, models, monkeypatch):
    _fake_n_best(models, monkeypatch, [("xpr qqq", -0.2), ("qqq", -0.4)], {})
    r = vocabulary_client.post("/v1/transliterate", json={"text": "D21-N16", "known_words": True})
    (seg,) = r.json()["segments"]
    assert (seg["transliteration"], seg["known_words"], seg["unknown_words"]) == ("xpr qqq", False, ["xpr", "qqq"])


def test_joint_known_words(vocabulary_client, models, monkeypatch):
    # The best pair has an unknown word; with known_words the next one wins, and only known ones are offered.
    _fake_n_best(models, monkeypatch, READINGS, {"sDm .n .f xpr": -0.1, "sDm .n .f nfr": -1.0,
                                                 "nfr .wt": -1.0, "qqq": -0.1})
    (seg,) = vocabulary_client.post("/v1/pipeline/joint", json={"text": "D21-N16"}).json()["segments"]
    assert seg["transliteration"] == "sDm.n=f xpr"
    r = vocabulary_client.post("/v1/pipeline/joint", json={"text": "D21-N16", "known_words": True})
    (seg,) = r.json()["segments"]
    assert (seg["transliteration"], seg["known_words"]) == ("sDm.n=f nfr", True)
    assert [c["transliteration"] for c in seg["candidates"]] == ["sDm.n=f nfr", "nfr.wt"]


def test_known_words_needs_the_vocabulary(client):
    r = client.post("/v1/transliterate", json={"text": "D21-N16", "known_words": True})
    assert r.status_code == 503


def test_translate_into_german(client):
    r = client.post("/v1/translate", json={"text": "ist r=f mSa", "target": "german"})
    assert r.json()["translation"] == "Ist R .f Msa"


def test_alternatives_keep_markers(client):
    (seg,) = client.post("/v1/transliterate", json={"text": "A1-|R12-D21", "alternatives": 5}).json()["segments"]
    assert seg["alternatives"] == [{"text": "w0 w1", "score": -0.1, "marked": "w0 |R12 w1"}]
    (seg,) = client.post("/v1/translate", json={"text": "nfr (12) Hr", "alternatives": 5}).json()["segments"]
    assert seg["alternatives"][0]["marked"] == seg["marked"]["translation"] == "NFR (12) HR"


def test_lexicon_words_have_no_alternatives(lexicon_client):
    (seg,) = lexicon_client.post("/v1/transliterate", json={"text": "U6-D21-X1", "alternatives": 5}).json()["segments"]
    assert seg["transliteration_source"] == "lexicon" and seg["alternatives"] == []


def test_joint_uses_lexicon_for_words(lexicon_client):
    (seg,) = lexicon_client.post("/v1/pipeline/joint", json={"text": "U6-D21-X1"}).json()["segments"]
    assert (seg["transliteration"], seg["transliteration_source"]) == ("mryt", "lexicon")
    assert seg["translation_source"] == "lexicon"
    assert seg["joint_score"] is None and seg["candidates"] == []


class FakeSplitter:
    """Starts a sentence at every word "w1"."""

    def starts(self, tokens, allowed):
        return [0] + [i for i in sorted(allowed) if tokens[i] == "w1"]

    def refine(self, signs, starts, allowed):
        return starts


def test_pipeline_gly_lines(client):
    gly = "++JSesh_page_direction RIGHT_TO_LEFT +s\n+bTitle+s-!\n|R1-D21_:Q3_-!\nX1-|R2-N35-!"
    r = client.post("/v1/pipeline/gly", json={"text": gly, "sentences": False})
    assert r.status_code == 200
    assert r.text.splitlines() == [
        "++JSesh_page_direction LEFT_TO_RIGHT +s", "+bTitle+s-!",
        "|R1-D21_:Q3_-!", "+tw0 w1+s-!", "+lW0 W1+s-!",
        "X1-|R2-N35-!", "+tw0 w1+s-!", "+lW0 W1+s-!",
    ]


def test_pipeline_gly_sentences(client, monkeypatch):
    monkeypatch.setattr(client.app.state, "splitter", FakeSplitter())
    r = client.post("/v1/pipeline/gly", json={"text": "|R1-D21-Q3-X1-!\nN35-|R2-G17-!"})
    lines = r.text.splitlines()
    assert lines[0] == "++JSesh_Info 1.0 +s"
    assert "++JSesh_page_direction LEFT_TO_RIGHT +s" in lines
    # Sentences start at each "w1": the second sign of each manuscript line.
    assert [l for l in lines if not l.startswith("++")] == [
        "|R1-D21-!", "+tw0+s-!", "+lW0+s-!",
        "Q3-X1-N35-!", "+tw0 w1 w2+s-!", "+lW0 W1 W2+s-!",
        "|R2-G17-!", "+tw0+s-!", "+lW0+s-!",
    ]


def test_translate_normalizes_input(client):
    r = client.post("/v1/translate", json={"text": "ḏd.n=f\n\nnsw-bjtj"})
    assert [(s["transliteration"], s["translation"]) for s in r.json()["segments"]] == [
        ("Dd .n .f", "DD .N .F"), ("nsw bjtj", "NSW BJTJ")]


def test_translate_echoes_text_markers(client):
    r = client.post("/v1/translate", json={"text": "ist r=f mSa |(12) r tA timHw"})
    (seg,) = r.json()["segments"]
    assert seg["transliteration"] == "ist r .f mSa r tA timHw"
    assert seg["line_markers"] == ["|(12)"]
    assert seg["marked"]["translation"] == "IST R .F MSA |(12) R TA TIMHW"


def test_empty_input_is_rejected(client):
    assert client.post("/v1/transliterate", json={"text": "++JSesh_Info 1.0 +s\n-!"}).status_code == 422


def test_missing_model_gives_503(monkeypatch):
    monkeypatch.setattr(main, "load_model", lambda settings, name, task, required=True: None)
    with TestClient(main.app) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/v1/pipeline", json={"text": "D21"}).status_code == 503


def test_best_cut_handles_reordering():
    # "his majesty said" for "Dd Hm .f" attends [2, 1, 0]. With the marker before
    # source token 1 every cut misplaces at least one word; the cheapest is the start.
    assert best_cut([2, 1, 0], 1, [0, 1, 2, 3]) == 0
    assert best_cut([0, 0, 1, 1, 2], 1, [0, 1, 2, 3, 4, 5]) == 2
    assert place_markers([0, 1, 2, 3], [1, 1, 3], [0, 1, 2, 3, 4]) == [1, 1, 3]


def test_known_word_is_read_from_the_lexicon(lexicon_client):
    r = lexicon_client.post("/v1/transliterate", json={"text": "F39-!\nU6-D21:X1\nD21-N16"})
    first, second, third = r.json()["segments"]
    assert (first["transliteration"], first["transliteration_source"]) == ("imAx", "lexicon")
    # Layout doesn't matter, only the signs.
    assert second["transliteration"] == "mryt"
    assert third["transliteration_source"] == "model"


def test_lexicon_reading_keeps_markers(lexicon_client):
    (seg,) = lexicon_client.post("/v1/transliterate", json={"text": "|R3-F39-|R4"}).json()["segments"]
    assert seg["marked"]["transliteration"] == "|R3 imAx |R4"


def test_one_word_is_glossed_from_the_lexicon(lexicon_client):
    for text in ("mryt", "mr.yt", "mr(y)t", "|B2 mryt"):
        (seg,) = lexicon_client.post("/v1/translate", json={"text": text}).json()["segments"]
        assert seg["translation"] == "wife; the beloved (of); bank, shore", text
        assert seg["translation_source"] == "lexicon"
    (seg,) = lexicon_client.post("/v1/translate", json={"text": "|B2 mryt"}).json()["segments"]
    assert seg["marked"]["translation"] == "|B2 wife; the beloved (of); bank, shore"
    # More than one word is the model's.
    (seg,) = lexicon_client.post("/v1/translate", json={"text": "mryt =f"}).json()["segments"]
    assert seg["translation_source"] == "model"


def test_pipeline_glosses_a_known_word(lexicon_client):
    (seg,) = lexicon_client.post("/v1/pipeline", json={"text": "U6-D21-X1"}).json()["segments"]
    assert seg["transliteration"] == "mryt" and seg["translation"].startswith("wife")
