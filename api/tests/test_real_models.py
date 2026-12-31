"""Runs against the exported models in ../models (or $MODEL_DIR); skipped when they are absent."""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sebashem_api import main

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[2] / "models"))


def _require(name):
    if not (MODEL_DIR / name / "sebashem.json").exists():
        pytest.skip(f"no {name} model in {MODEL_DIR}")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(MODEL_DIR))
    with TestClient(main.app) as c:
        yield c


def test_translate(client):
    _require("translit2eng")
    r = client.post("/v1/translate", json={"text": "jrj pat HAtj-a"})
    assert r.status_code == 200
    seg = r.json()["segments"][0]
    assert seg["translation"]
    assert seg["translation_score"] < 0


def test_pipeline(client):
    _require("translit2eng")
    _require("mdc2translit")
    r = client.post("/v1/pipeline", json={"text": "D21:Q3-D36:X1-F4:D36"})
    assert r.status_code == 200
    seg = r.json()["segments"][0]
    assert seg["glyphs"] and seg["transliteration"] and seg["translation"]


def test_translate_places_marker(client):
    _require("translit2eng")
    r = client.post("/v1/translate", json={"text": "Dd.in Hm=f |(12) n wa m nn n smrw"})
    seg = r.json()["segments"][0]
    marked = seg["marked"]["translation"]
    assert marked.count("|(12)") == 1
    assert marked.replace(" |(12)", "").replace("|(12) ", "") == seg["translation"]


def test_joint(client):
    _require("translit2eng")
    _require("mdc2translit")
    r = client.post("/v1/pipeline/joint", json={"text": "D21:Q3-D36:X1-F4:D36", "candidates": 5})
    assert r.status_code == 200
    seg = r.json()["segments"][0]
    scores = [c["joint_score"] for c in seg["candidates"]]
    assert 1 < len(scores) <= 5 and scores == sorted(scores, reverse=True)
    assert seg["joint_score"] == scores[0]


def test_accurate_transliterator(client):
    _require("mdc2translit-byt5")
    _require("translit2eng")
    assert client.get("/health").json()["models"]["mdc2translit-accurate"]
    text = "G17-D36:Z1 |R2 D21:Q3-D36:X1-F4:D36"
    for path, extra in (("/v1/transliterate", {"alternatives": 3}), ("/v1/pipeline", {}),
                        ("/v1/pipeline/joint", {"candidates": 5})):
        r = client.post(path, json={"text": text, "transliterator": "accurate", **extra})
        assert r.status_code == 200, (path, r.text)
        seg = r.json()["segments"][0]
        assert seg["transliteration"]
        # The line marker is placed in the byte-level output, between words.
        marked = seg["marked"]["transliteration"]
        assert marked.count("|R2") == 1
        assert marked.replace(" |R2", "").replace("|R2 ", "") == seg["transliteration"]
    gly = client.post("/v1/pipeline/gly", json={"text": text, "transliterator": "accurate"})
    assert gly.status_code == 200 and "+t" in gly.text


def test_accurate_transliterator_missing(client, monkeypatch):
    monkeypatch.setattr(client.app.state, "accurate_mdc_model", None)
    r = client.post("/v1/transliterate", json={"text": "G17", "transliterator": "accurate"})
    assert r.status_code == 503
