"""Find which signs write which phrase, when a text's hieroglyphs and transliteration
are only matched by manuscript line (Nederhof's ``*Hi.xml`` and ``*Tr.txt``).

A sign-to-sound model is learned from word-aligned data (TLA, AES): how often each sign
writes each string of 0-4 consonants, separately for the first sign of a word. Phrase
boundaries are then the best path through signs and consonants together.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

MAX_LETTERS = 4
_SKIP_LETTER = -4.0  # a consonant no sign writes
_UNSEEN = -9.0
_BEAM = 60.0  # paths this much worse than the best one so far are dropped


def letters(word: str) -> str:
    """The consonants compared: layout, weak i / y / j and z / s are conventions that differ by source."""
    word = word.replace("z", "s").replace("j", "i").replace("y", "i")
    return re.sub(r"[^A-Za-z]", "", word)


class SignSounds:
    def __init__(self, table: dict[tuple[bool, str], dict[str, float]]):
        self.table = table  # (first in word, sign) -> {consonants: log probability}

    @classmethod
    def train(cls, words: list[tuple[list[str], str, int]], iterations: int = 6) -> SignSounds:
        """``words``: (signs, consonants, count), each a whole word."""
        words = [w for w in words if w[0] and len(w[0]) <= 12 and len(w[1]) <= 14]
        model = cls({})
        for _ in range(iterations):
            counts: dict = defaultdict(lambda: defaultdict(float))
            for signs, sounds, n in words:
                model._expect(signs, sounds, math.sqrt(n), counts)
            table = {}
            for key, row in counts.items():
                total = sum(row.values())
                table[key] = {s: math.log(c / (total + 1)) for s, c in row.items() if c / (total + 1) > 1e-5}
            model = cls(table)
        return model

    def logp(self, first: bool, sign: str, sounds: str) -> float:
        if not self.table:  # first iteration: prefer one or two consonants per sign
            return (-1.5, -0.7, -1.2, -1.8, -3.0)[len(sounds)]
        return self.table.get((first, sign), {}).get(sounds, _UNSEEN - len(sounds))

    def _expect(self, signs: list[str], sounds: str, weight: float, counts) -> None:
        n, m = len(signs), len(sounds)
        fwd = [[0.0] * (m + 1) for _ in range(n + 1)]
        bwd = [[0.0] * (m + 1) for _ in range(n + 1)]
        fwd[0][0] = bwd[n][m] = 1.0
        p = {(i, j, k): math.exp(self.logp(i == 0, signs[i], sounds[j:j + k]))
             for i in range(n) for j in range(m + 1) for k in range(min(MAX_LETTERS, m - j) + 1)}
        for (i, j, k), v in p.items():  # generated in order of i
            fwd[i + 1][j + k] += fwd[i][j] * v
        if fwd[n][m] <= 0:
            return
        for (i, j, k), v in reversed(p.items()):
            bwd[i][j] += bwd[i + 1][j + k] * v
        for (i, j, k), v in p.items():
            c = fwd[i][j] * v * bwd[i + 1][j + k] / fwd[n][m]
            if c > 1e-4:
                counts[(i == 0, signs[i])][sounds[j:j + k]] += c * weight

    def align(self, signs: list[str], phrases: list[list[str]],
              free_end: bool = False) -> tuple[list[int], list[float]]:
        """Cut ``signs`` into one run per phrase (a list of words' consonants).

        Returns the end of each run and each phrase's score per sign or consonant
        (0 is perfect; below about -1.5 the phrase and its signs don't match).
        ``free_end``: signs after the last phrase may be left over.
        """
        text, word_start, phrase_end = "", set(), []
        for phrase in phrases:
            for word in phrase:
                if word:
                    word_start.add(len(text))
                    text += word
            phrase_end.append(len(text))
        n, m = len(signs), len(text)
        # A state is (consonants written, whether the next sign starts a word).
        best = [dict() for _ in range(n + 1)]
        best[0][(0, True)] = (0.0, None)
        for i in range(n + 1):
            row = best[i]
            floor = max(v[0] for v in row.values()) - _BEAM
            # consonants no sign writes
            for j in range(m):
                for flag in (True, False):
                    cur = row.get((j, flag))
                    if cur is None:
                        continue
                    key = (j + 1, (j + 1) in word_start or j + 1 == m)
                    score = cur[0] + _SKIP_LETTER
                    if score < floor:
                        continue
                    if key not in row or row[key][0] < score:
                        row[key] = (score, (i, j, flag))
            if i == n:
                break
            nxt = best[i + 1]
            for (j, flag), (score, _) in row.items():
                if score < floor:
                    continue
                for k in range(min(MAX_LETTERS, m - j) + 1):
                    if k and any(x in word_start for x in range(j + 1, j + k)):
                        break
                    # A silent sign after a finished word is its determinative.
                    first = flag and (k > 0 or j == 0)
                    s = score + (-3.0 if signs[i] == "//" else self.logp(first, signs[i], text[j:j + k]))
                    end = j + k
                    key = (end, end in word_start or end == m) if k else (j, flag)
                    if key not in nxt or nxt[key][0] < s:
                        nxt[key] = (s, (i, j, flag))
        if free_end:
            n = max((i for i in range(n + 1) if any(k[0] == m for k in best[i])), default=n,
                    key=lambda i: max(v[0] for k, v in best[i].items() if k[0] == m))
        state = max((k for k in best[n] if k[0] == m), key=lambda k: best[n][k][0], default=None)
        if state is None:
            return [], []
        # For each number of consonants written, the last sign index reached with it.
        reached, i = {}, n
        while state is not None:
            j = state[0]
            reached.setdefault(j, (i, best[i][state][0]))
            back = best[i][state][1]
            if back is None:
                break
            i, state = back[0], (back[1], back[2])
        cuts, scores, prev, prev_j, prev_score = [], [], 0, 0, 0.0
        for j in phrase_end:
            cut, score = next((reached[x] for x in range(j, m + 1) if x in reached), (n, prev_score))
            cuts.append(cut)
            size = max(cut - prev, j - prev_j, 1)
            scores.append((score - prev_score) / size)
            prev, prev_j, prev_score = cut, j, score
        return cuts, scores
