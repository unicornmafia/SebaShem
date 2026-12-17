"""Corpora written by ``sebashem-train corpora`` (see :mod:`sebashem_trainer.corpora`)."""

from __future__ import annotations

import json
from pathlib import Path

from sebashem_text import normalize_translation
from sebashem_trainer.records import Record


def load(path: Path) -> list[Record]:
    """Records with their split (``train``, ``valid``, ``test``) as origin, for ``strategy: by_origin``."""
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == "left_out":
                continue
            records.append(Record(origin=r["split"], mdc=r["mdc"], translit=r["translit"],
                                  translation=normalize_translation(r["english"]) if r["english"] else None,
                                  translit_scholarly=r["translit_scholarly"]))
    return records
