import json

from sebashem_text.glossary import annotate, stems
from sebashem_text.model_input import ModelText
from sebashem_text.translit import attach_endings


def test_attach_endings_accepts_any_layout():
    for text in ("sDm.n=f n=i Hmt=sn", "sDm .n .f n .i Hmt .sn", "sDm.n.f n.i Hmt.sn"):
        assert attach_endings(text) == "sDm.n=f n=i Hmt=sn"
    # .n and .w may be verb endings, so they are left alone.
    assert attach_endings("sDm.w pr.n") == "sDm.w pr.n"


def test_stems_go_from_exact_to_bare():
    assert stems("sDm.n=f")[:2] == ["sDmn", "sDm"]
    assert "Hm" in stems("Hmwt")
    assert stems("nTrw")[-1] == "nTr"


def test_annotate_explains_only_words_with_a_meaning():
    glossary = {"nmi": "traverse; travel", "m": "", "wr": "great"}
    assert annotate("nmi.n=i m xyz", glossary) == "nmi.n=i (traverse; travel) m xyz"
    assert annotate("imi-wr", glossary) == "imi-wr (great)"


def test_glossary_in_the_input_keeps_marker_positions(tmp_path):
    (tmp_path / "glossary.json").write_text(json.dumps({"pr": "house"}))
    text = ModelText(tmp_path, {"tokenizers": {"src": "whitespace", "tgt": "whitespace"},
                                "input": "scholarly", "glossary": "glossary.json"})
    assert text.encode("pr=f nfr") == ["pr=f", "(house)", "nfr"]
    assert text.position("pr=f") == 2


def test_byt5_reads_sign_codes_in_bytes_and_writes_bytes(tmp_path):
    text = ModelText(tmp_path, {"tokenizers": {"src": "byt5:merged_signs", "tgt": "byt5"}})
    src = text.encode("G17-D36")
    assert src == list("G17 D36") + ["</s>"]
    # The marker before D36 points at its first byte, past the space.
    assert text.position("G17") == 4 and src[4] == "D"
    assert text.position("") == 0
    out = [chr(b) for b in "ḥm nṯr".encode()]
    assert text.decode(out) == "ḥm nṯr"
    # Cuts fall only after the space, never inside a multi-byte letter.
    assert text.cuts(out) == [0, len("ḥm ".encode()), len(out)]
    assert text.decode(out[:len("ḥm ".encode())]) == "ḥm"
