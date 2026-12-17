import json
from pathlib import Path

import pytest
import yaml

from sebashem_trainer.config import load_config
from sebashem_trainer.corpus.jsesh import parse_gly
from sebashem_trainer.corpus.nederhof import parse_nederhof_file, preprocess_translation, preprocess_translit
from sebashem_trainer.corpus.tla import load_wordlist, tla_translit_scholarly, tla_translit_to_mdc
from sebashem_trainer.dataset import Example, prepare, split_examples, train_files
from sebashem_trainer.onmt_runner import write_onmt_config

GLY = """++JSesh_Info 1.0 +s
+bSinuhe+s-!
|R1-D21_:Q3_-D36_:X1_-!
+tiri-pat HAti-a+s-!
+lMember of the Elite, Governor+s-!
|R3-T18_-S29_-!
+l+s-!
D21_:X1_-G36_:D21_-!
+tSms nb=f+s-!
+lwho followed his lord+s-!
"""

NEDERHOF = """creator = someone
###
bibliography
###

<1> Dd.jn Smsw jqr
;
<1> An excellent follower says:

wDA-jb=k
;
'May it please you,
"""


def test_parse_gly_groups_glyph_lines_with_their_text():
    records = parse_gly(GLY, "x.gly")
    assert [(r.mdc, r.translit, r.translation) for r in records] == [
        ("D21:Q3-D36:X1", "iri pat HAti a", "member of the elite governor"),
        ("T18-S29-D21:X1-G36:D21", "Sms nb .f", "who followed his lord"),
    ]


def test_parse_nederhof(tmp_path):
    f = tmp_path / "ShipwreckedTr.txt"
    f.write_text(NEDERHOF)
    rows = [(preprocess_translit(t), preprocess_translation(e)) for _, t, e in parse_nederhof_file(f)]
    assert rows == [("Dd .jn Smsw jqr", "an excellent follower says"), ("wDA jb .k", "may it please you")]


def test_split_by_origin():
    exs = [Example("a", "b", o) for o in ("x", "x", "val", "test")]
    splits = split_examples(exs, {"strategy": "by_origin", "val": ["val"], "test": ["test"]})
    assert [len(splits[k]) for k in ("train", "valid", "test")] == [2, 1, 1]


def test_prepare_writes_tokenized_files(tmp_path: Path):
    (tmp_path / "a.gly").write_text(GLY * 5 + GLY.replace("D21_:X1_", "N35_:X1_"))
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "task": "mdc2translit", "work_dir": "work", "output_dir": "models", "tokenizers": {"src": "mdc"},
        "sources": [{"type": "jsesh", "path": "*.gly"}],
        "dedupe": "src", "split": {"strategy": "random", "val_ratio": 0.34, "test_ratio": 0.0},
    }))
    cfg = load_config(cfg_path)
    stats = prepare(cfg)
    assert stats["examples"] == 3
    src = (cfg.data_dir / "train.main.src").read_text().splitlines() + (cfg.data_dir / "valid.src").read_text().splitlines()
    assert "D21 : Q3 - D36 : X1" in src
    tgt = (cfg.data_dir / "train.main.tgt").read_text() + (cfg.data_dir / "valid.tgt").read_text()
    assert "S m s ▁ n b ▁ . f" in tgt


def test_tla_translit_to_mdc():
    assert tla_translit_to_mdc("ḥm.t =f") == "Hmt .f"
    assert tla_translit_to_mdc("nḏ (w)di̯ r =s") == "nD wd r .s"
    assert tla_translit_to_mdc("kꜣ(.PL) s.tPL Ꞽmn-m-ḥꜣ.t ẖr") == "kAw swt imn m HAt Xr"


def test_tla_number_endings():
    cases = {"nṯr.PL": "nTrw", "kꜣ(.PL)": "kAw", "ḥm.t.PL": "Hmwt", "sr.w.PL": "srw", "ḥꜣ.tꞽ.PL": "HAtiw",
             "rmn.DU": "rmnwy", "ꞽr.t.DU": "irty", "bb.wꞽ.DU": "bbwy", "wr-mḏ.PL-šmꜥ.w": "wr-mDw-Smaw",
             "ḥpt": "Hpt"}
    assert {k: tla_translit_scholarly(k) for k in cases} == cases


def test_tla_wordlist(tmp_path):
    f = tmp_path / "w.jsonl"
    f.write_text(json.dumps({"lemma": "=f", "spellings": [{"gardiner": "I9", "count": 10},
                                                          {"gardiner": "I9 Z4", "count": 1}]}) + "\n")
    assert [(r.mdc, r.translit) for r in load_wordlist(f, None, min_count=2)] == [("I9", ".f")]


def test_corpora_holdout_and_train_only(tmp_path: Path):
    (tmp_path / "a.gly").write_text(GLY + GLY.replace("D21_:Q3_", "N35_:Q3_"))
    (tmp_path / "pairs.txt").write_text("".join(f"A{i}\nw{i}\n" for i in range(1, 21)))
    (tmp_path / "holdout.txt").write_text("T18:S29-(D21*X1)-G36:D21\n")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "task": "mdc2translit", "work_dir": "work", "output_dir": "models",
        "sources": [
            {"type": "jsesh", "path": "a.gly", "corpus": "sinuhe"},
            {"type": "alternating", "path": "pairs.txt", "fields": ["mdc", "translit"], "corpus": "lexicon",
             "train_only": True},
        ],
        "corpus_weights": {"sinuhe": 3},
        "split": {"strategy": "random", "val_ratio": 0.5, "test_ratio": 0.0, "holdout": ["holdout.txt"]},
    }))
    cfg = load_config(cfg_path)
    stats = prepare(cfg)
    # The T18 record matches the holdout once layout is ignored ("signs" tokenizer).
    assert stats["sources"][0]["held_out"] == 2
    # Train-only lexicon pairs never reach valid.
    assert stats["splits"] == {"train": 21, "valid": 1, "test": 0}
    assert stats["train_corpora"] == {"sinuhe": 1, "lexicon": 20}
    assert set(train_files(cfg.data_dir)) == {"sinuhe", "lexicon"}

    onmt = yaml.safe_load(write_onmt_config(cfg).read_text())
    assert onmt["data"]["sinuhe"]["weight"] == 3
    assert "weight" not in onmt["data"]["lexicon"]


def test_aes_endings_and_signs():
    from sebashem_trainer.corpus.aes import _signs, _translit
    words = lambda *w: [{"written_form": x} for x in w]
    assert _translit(words("sr.w[.pl]", "ḥm,t.pl", "Tꜣ.du", "j:nḏ", "kꜣ≡j"))[1] == "srw Hmwt tAwy inD kA=i"
    stative = [{"written_form": "sḏr.kw", "inflection": "pseudoParticiple"}]
    assert _translit(stative) == ("sDr .kw", "sDr=kw")
    assert _signs({"written_form": "ḥr", "hiero": "D2-Z1"}) == "D2-Z1"
    assert _signs({"written_form": "=(j)"}) == ""          # not written
    assert _signs({"written_form": "ḥr"}) is None          # signs not recorded
    assert _signs({"written_form": "ḥr", "hiero": "D2-//"}) is None


def test_aligner_finds_phrase_ends():
    from sebashem_trainer.corpus.align import SignSounds
    words = [(["F35"], "nfr", 9), (["F35", "I9", "D21"], "nfr", 9), (["D21"], "r", 9), (["O1", "Z1"], "pr", 9),
             (["O1"], "pr", 9), (["I9"], "f", 9), (["R8"], "nTr", 9), (["R8", "A40"], "nTr", 9)]
    sounds = SignSounds.train(words)
    signs = ["R8", "A40", "F35", "I9", "D21", "D21", "O1", "Z1", "I9"]
    cuts, scores = sounds.align(signs, [["nTr", "nfr"], ["r", "pr", "f"]])
    assert cuts == [5, 9] and min(scores) > -1.5


def test_res_to_mdc():
    pytest.importorskip("ply")
    from sebashem_trainer.corpus.res import res_to_mdc
    assert res_to_mdc("[hrl]![red]insert[b](D,d)-i-n-Sms-w-A1-![black]i-q:r:Y1") == \
        "I10&D46-M17-N35-T18-G43-A1-M17-N29:D21:Y1"
    assert res_to_mdc("cartouche(N5:V30-F9:[sep=0.5]X1*X1)-empty[shade]") == "<-N5:V30-F9:X1*X1->-//"


def test_clean_german():
    from sebashem_trainer.corpus.german import clean_translation, is_english
    assert clean_translation("(Denn) zu lügen ist ihr Gemüse (?; oder: Beschäftigung), [sagt] er.") == \
        "Denn zu lügen ist ihr Gemüse, sagt er."
    assert is_english("I repelled the attackers of the barque") and not is_english("Er ist der Sohn des Königs")


def test_conventional_spelling():
    form = lambda w, g="": tla_translit_scholarly(w, g)
    assert form("ꞽri̯.n =f", "V\\tam.act-ant:stpr -3sg.m") == "ir.n=f"
    assert form("ꞽri̯.t", "V\\inf") == "irt" and form("mꜣꜣ.t =f", "V\\tam.act:stpr -3sg.m") == "mAA.t=f"
    assert form("ḥtp.tꞽ", "V\\res-2sg.m") == "Htp=ti"
    assert form("rḏi̯.n =f di̯ =f") == "rDi.n=f di=f"
    assert form("rʾ =f ꞽm.ꞽ-rʾ-pr r nʾ.t =f") == "rA=f imi-rA-pr r niwt=f"
    assert form("zꜣ.t n.ꞽ.t Rꜥw nswt Nꞽ.t") == "sAt nt ra nsw nit"


def test_merged_signs():
    from sebashem_text import get_tokenizer
    encode = get_tokenizer("merged_signs").encode
    assert encode("R8-3") == encode("R8:Z2") == encode("R8-Z1*Z1*Z1") == encode("R8:Z3A") == ["R8", "Z2"]
    assert encode("nn-V31A") == ["M22", "M22", "V31"]
