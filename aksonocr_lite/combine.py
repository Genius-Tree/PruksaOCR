"""One reading of a line out of two recognizers' evidence.

Two readers of the same line go wrong in different places. Where their readings differ, every mix of the two is a candidate,
and each candidate is scored on the whole picture by both recognizers (the probability their CTC output gives that text), not
only by the one that came up with it. A number is one piece: its digits, points and commas come from one reader, and so do
three or more groups of digits in a row (`1 2345 67890 12 1`), but not a quantity and the price after it (`2 120.00`)."""
from __future__ import annotations

import itertools
import re
from difflib import SequenceMatcher

import numpy as np

_NUMBER = re.compile(r"(?:[0-9๐-๙]+ ){2,}[0-9๐-๙]+(?:-[0-9๐-๙]+)?(?![.,/:\-]?[0-9๐-๙])|[0-9๐-๙](?:[0-9๐-๙.,/:\-]*[0-9๐-๙])?")
MAX_PLACES = 6       # up to this many differing places all mixes are tried; with more, one place at a time
FLOOR = 1e-5         # probability of whatever a recognizer gave less than `KEPT`
KEPT = 1e-4


class Evidence:
    """A recognizer's (T, classes) probabilities of one line, without the 99.9% of them that are next to nothing."""

    def __init__(self, p: np.ndarray):
        self.shape, self.at = p.shape, np.nonzero(p >= KEPT)
        self.values = p[self.at].astype(np.float32)

    def dense(self, floor: float = 0.0) -> np.ndarray:
        p = np.full(self.shape, floor, np.float64)
        p[self.at] = self.values
        return p


class Clusters:
    """Splits a text into the recognizer's classes, the longest first."""

    def __init__(self, chars: list[str]):
        self.index = {c: i for i, c in enumerate(chars) if i and c}
        self.longest = max(map(len, self.index), default=1)

    def split(self, text: str) -> list[str] | None:
        out, i = [], 0
        while i < len(text):
            n = next((n for n in range(min(self.longest, len(text) - i), 0, -1) if text[i:i + n] in self.index), 0)
            if not n:
                return None
            out.append(text[i:i + n])
            i += n
        return out

    def pieces(self, text: str) -> list[tuple[str, ...]] | None:
        """The clusters of a text, those of a number together."""
        out, i = [], 0
        for m in itertools.chain(_NUMBER.finditer(text), [None]):
            words = self.split(text[i:m.start()] if m else text[i:])
            number = self.split(m.group()) if m else []
            if words is None or number is None:
                return None
            out += [(c,) for c in words] + ([tuple(number)] if number else [])
            i = m.end() if m else i
        return out


def mixes(a: list[tuple[str, ...]], b: list[tuple[str, ...]]) -> list[list[str]]:
    """Every way to take each differing place from `a` or from `b`; `a` itself comes first."""
    ops = SequenceMatcher(None, a, b, autojunk=False).get_opcodes()      # (kind, a from, a to, b from, b to)
    places = [k for k, o in enumerate(ops) if o[0] != "equal"]
    n = len(places)
    if n <= MAX_PLACES:
        choices = itertools.product((False, True), repeat=n)
    else:
        one = [tuple(k == j for j in range(n)) for k in range(n)]
        choices = [(False,) * n, (True,) * n, *one, *(tuple(not v for v in c) for c in one)]
    out: dict[tuple[str, ...], None] = {}
    for choice in choices:
        second = dict(zip(places, choice))
        pieces = [p for k, o in enumerate(ops) for p in (b[o[3]:o[4]] if second.get(k) else a[o[1]:o[2]])]
        out[tuple(c for p in pieces for c in p)] = None
    return [list(t) for t in out]


def log_probabilities(p: np.ndarray, texts: list[list[int]]) -> np.ndarray:
    """log P(text) for several texts, given a line's (T, classes) CTC probabilities: the forward sum over all alignments."""
    n = np.array([len(t) for t in texts])
    states = np.zeros((len(texts), 2 * int(n.max()) + 1), np.int64)      # blank, c1, blank, c2, ..., blank
    for k, t in enumerate(texts):
        states[k, 1:2 * len(t):2] = t
    skip = np.zeros(states.shape, bool)                                  # a blank may be left out between two unlike classes
    skip[:, 3::2] = states[:, 3::2] != states[:, 1:-2:2]
    a = np.zeros(states.shape)
    a[:, :2] = p[0][states[:, :2]]
    total = np.zeros(len(texts))
    for row in p[1:]:
        b = a.copy()
        b[:, 1:] += a[:, :-1]
        b[:, 2:] += np.where(skip[:, 2:], a[:, :-2], 0.0)
        a = b * row[states]
        scale = a.sum(1) + 1e-300
        a /= scale[:, None]
        total += np.log(scale)
    k = np.arange(len(texts))
    return total + np.log(a[k, 2 * n] + np.where(n > 0, a[k, np.maximum(2 * n - 1, 0)], 0.0) + 1e-300)
