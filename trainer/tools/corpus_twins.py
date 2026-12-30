"""Sentences that TLA and AES share.

AES is the TLA database as exported in January 2018; our TLA corpus is the project's
later release. A sentence with the same German in both is usually the same sentence,
spelled differently, so it must not be trained on in one and evaluated in the other.
"""

from __future__ import annotations

import json
import re
from pathlib import Path


def german_key(text: str | None) -> str | None:
    """A German translation compared loosely; None when too short to identify a sentence."""
    key = " ".join(re.sub(r"[^\w\s]", " ", (text or "").replace("'", "").lower()).split())
    return key if len(key.split()) >= 4 else None


def german_keys(folder: Path, name: str, split: str | None = None) -> set[str]:
    """The German of a corpus's sentences (of one split, if given)."""
    keys = set()
    for line in (folder / f"{name}.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if (split is None or r["split"] == split) and (key := german_key(r["german"])):
            keys.add(key)
    return keys
