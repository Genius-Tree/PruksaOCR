"""Thai/English text-line recognizer: PP-OCRv6-tiny (SVTR_LCNet) CTC with Thai cluster tokens.

Each output class is a Thai grapheme cluster (consonant + vowel/tone marks) or a single character,
so the greedy CTC decode is a plain lookup into `rec_charset.json`.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict

import cv2
import numpy as np

from .combine import FLOOR, Clusters, Evidence, log_probabilities, mixes
from .lm import MIXED_SCRIPT
from .models import model_path, session

H, MAX_W = 48, 3200
NARROW, WIDE_ENOUGH, MOST = 13.0, 15.0, 2.0      # pixels per character of a line 48 pixels high; how far a line is widened
_ABOVE_BELOW = re.compile("[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E]")      # marks that take no width of their own
_DOT_ROW = re.compile(r"[.…·]{5,}")
_DASHES = re.compile(r"[-–—_~=*]")
_DIGIT = re.compile(r"[0-9๐-๙]")
_SIGN = re.compile(r"""[^\w\s.,:;/()\[\]'"“”\-\u0E30-\u0E3A\u0E40-\u0E4E]""")      # ฿, %, *: neither a letter nor ordinary punctuation
_SHORT_FORM = re.compile("(?<![A-Za-zก-ฮะ-ฺเ-๎])(?:[ก-ฮ]{1,3}\\. ?)*[ก-ฮ]{1,4}\\.?(?![A-Za-zก-ฮะ-ฺเ-๎])")      # อว, ภ.พ., ทส: letters without a vowel
# A point in front counts in ".50" but not in "พ.ศ.2549" or after a row of dots.
_NUMBER = re.compile(r"(?:[-–—+(]\s*)?(?:฿\s*)?(?:(?<![^\s\-–—+(฿])[.,])?[0-9๐-๙][0-9๐-๙.,]*(?:\s*[-–—)])?")


def _numbers(text: str) -> list[str]:
    """The numbers of a line with their points, commas, signs and brackets, but without a full stop after them."""
    return [re.sub("[–—]", "-", re.sub(r"[\s฿]", "", n)).rstrip(".,") for n in _NUMBER.findall(text)]


_PRICE = r"(?<![0-9.,])(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)\.[0-9]{2}"
_TAXED = re.compile(_PRICE + r"[VN]$")           # a price with its tax letter, "27.00V" or "42.50N"
_MAYBE_TAXED = re.compile(_PRICE + r"[04U]$")    # ... or with what a V is misread as: "27.000", "27.004", "27.00U"
_BAHT = re.compile(_PRICE + "บ$")                # ... which only the shape of the glyph can tell from a price in baht


def _tax_letter(p: np.ndarray, chars: list[str], text: str, ends: re.Pattern = _MAYBE_TAXED, trace: float = 0.005) -> int:
    """How clearly is the last character of a price a tax letter V that was read as a digit or a U?

    Tills print a V right after the price of a taxed item. In their narrow type it looks like a 0, and `27.00V` came
    out as `27.000`, a number that is not on the paper. The recognizer does see the letter: V and U get a small part of
    the probability there, while under a true last digit ("1.250") they get none. A blurred line gives them a little
    everywhere, so the last character must also stand out from the digits before it. A 0 that has lost its top looks
    like a U, hardly ever like a V: a trace is not enough by itself, the shape of the glyph has to agree (`_last_glyph`).

    p: (T, classes) of one line whose plain decode is `text`. -> 2: clear, 1: a trace, or some other letter ("27.00บ",
    baht) is at least as likely, 0: none. `ends`: what the line must end in. `trace`: how much V and U must get to
    count as a trace; lower only where something else speaks for the letter as well."""
    if not ends.search(text) or "V" not in chars or "U" not in chars:
        return 0
    ids = p.argmax(-1)
    first, last = _last_character(ids)
    v = p[:, chars.index("V")]
    letter = v + p[:, chars.index("U")]
    digits = [chars.index(c) for c in "0123456789" if c in chars]
    v, seen = v[first:last + 1].max(), letter[first:last + 1].max()
    if v < trace / 10 or seen < max(trace, 10 * letter[:first][np.isin(ids[:first], digits)].max()):
        return 0
    other = p[first:last + 1].max(0)
    other[[0, chars.index("V"), chars.index("U"), *digits]] = 0
    return 2 if v >= 0.005 and seen >= max(0.05, other.max()) else 1


_FAINT = 0.0015     # of V and U under a last character with the shape of a V: enough to put the V in, with a mark
_SHAPED = re.compile(_PRICE + r"[04UบH]$")        # line ends whose last glyph is measured


def _ink(x: np.ndarray) -> np.ndarray | None:
    """How much ink is at every pixel, 0 to 1, of a line as the recognizer gets it (3 x 48 x W, -1 to 1). None for a
    line with less than 10 grey levels of 255 between paper and ink: noise is as strong there."""
    g = x.mean(0)
    paper, dark = np.percentile(g, 85), np.percentile(g, 3)
    return None if paper - dark < 0.08 else np.clip((paper - g) / (paper - dark), 0.0, 1.0)


def _last_glyphs(ink: np.ndarray, ids: np.ndarray, n: int = 6) -> list[tuple[int, tuple[int, int, int, int] | None]]:
    """[(class, (top, bottom, left, right) of its ink or None)] of the last `n` characters of a line.

    The frames of the plain decode say roughly where each character stands (a frame is 4 px wide). The cut between
    two characters is the lightest column near the middle between them."""
    found, prev = [], 0
    for t, c in enumerate(ids):
        if c and c != prev:
            found.append([int(c), t, t])
        elif c:
            found[-1][2] = t
        prev = c
    if len(found) < 3:
        return []
    found, W = found[-(n + 1):], ink.shape[1]
    px = W / len(ids)
    centre = [(a + b + 1) / 2 * px for _, a, b in found]
    cols = np.convolve(ink.sum(0), [0.25, 0.5, 0.25], "same")
    cut = []
    for a, b in zip(centre, centre[1:]):
        mid, reach = (a + b) / 2, max(2.0, (b - a) / 3)
        lo, hi = int(max(0, mid - reach)), int(min(W - 1, mid + reach)) + 1
        cut.append(lo + int(np.argmin(cols[lo:hi] + 0.02 * np.abs(np.arange(lo, hi) - mid))))
    cut.append(int(min(W, cut[-1] + 1.3 * float(np.median(np.diff(cut))))))
    out = []
    for (c, _, _), l, r in zip(found[1:], cut, cut[1:]):
        g = ink[:, l:r] > 0.5
        rows, at = np.flatnonzero(g.any(1)), np.flatnonzero(g.any(0))
        out.append((c, None if len(rows) < 6 or len(at) < 3 else (int(rows[0]), int(rows[-1]) + 1, l + int(at[0]), l + int(at[-1]) + 1)))
    return out


def _band(ink: np.ndarray, box, y0: int, h: int, lo: float, hi: float) -> tuple[float, float, float]:
    """Of a glyph between two heights (fractions of the line's digits): how far apart its ink lies left to right
    (standard deviation in px), its width at half ink, and how much ink there is."""
    g = ink[y0 + int(round(lo * h)):y0 + int(round(hi * h)), box[2]:box[3]]
    cols, total = g.sum(0), float(g.sum())
    if total <= 0:
        return 0.0, 0.0, 0.0
    x = np.arange(g.shape[1])
    mean = (cols * x).sum() / total
    wide = [np.flatnonzero(r > 0.5) for r in g]
    return float(np.sqrt((cols * (x - mean) ** 2).sum() / total)), float(np.mean([w[-1] - w[0] + 1 if len(w) else 0 for w in wide])), total


def _last_glyph(x: np.ndarray, ids: np.ndarray, chars: list[str]) -> str:
    """What the picture says about the last character of a price, whatever the recognizer made of it.

    "V": it has the shape of a V, measured against the 0s printed right before it ("27.00V"), which show what a 0 looks
    like in this type, at this size and blur. A V is open at the top, its strokes stand further apart there than those
    of the 0, and they run together at the bottom. A 0 that has lost its top is open too, but it keeps the bottom of a
    0, and what is left of its top is not wider than before. The 4 of a meter or a pump is open and stands on one stroke
    as well, but on the right one.
    "0": not a V. Its bottom is as wide as that of the 0s (a 0, a U or a บ, with or without its top), or it stands
    lower than the digits before it, so its top is lost.
    "N": between its two stems the paper lies to the right in the upper half and to the left in the lower half: the
    diagonal of an N. An H has its bar across the middle, with the paper centred above and below.
    "?": measured, and neither. "": not measured (too faint, too small, no 0 before it).

    The limits: against the 0s before them, the V's of the development receipts measure 0.74 (spread) and 0.65 (width)
    in the lowest fifth, 0.90 and 0.82 at their 95th percentile, and 1.25 near the top, hardly ever under 1.12. A true
    0 of the same type measures 1.00 everywhere, 0.90 to 1.16 from its 5th to its 95th percentile. No limit is enough
    alone (the one for the spread lets 6% of true 0s pass at the bottom and 17% at the top), so a V must pass them all:
    of 2,050 zeros, U's and บ's, damaged or not, the bottom alone took 66 for a V, the top alone 40, both together none.

    x: the line as the recognizer gets it (3 x 48 x W), ids: its plain decode frame by frame."""
    ink = _ink(x)
    glyphs = _last_glyphs(ink, ids) if ink is not None else []
    if not glyphs:
        return ""
    last = glyphs[-1][1]
    if chars[glyphs[-1][0]] == "H":
        return "N" if last and _diagonal(ink, last) else ""
    digits = [b for c, b in glyphs[:-1] if chars[c].isdigit() and b]
    zeros = [b for c, b in glyphs[:-1] if chars[c] == "0" and b][-2:]      # the nearest two
    if not digits:
        return ""
    if last is None:        # the digits before it show, and it hardly does
        return "?"
    y0, y1 = (int(np.median([b[i] for b in zeros or digits])) for i in (0, 1))
    h = y1 - y0
    if h < 16:
        return ""
    if last[0] - y0 > 0.12 * h:     # shorter than the digits before it: its top is gone, so an open top says nothing
        return "0"
    if not zeros:
        return ""
    def against(lo, hi):   # the last glyph's (spread, width, ink) in a band, as a share of the zeros'
        own, ref = _band(ink, last, y0, h, lo, hi), [_band(ink, z, y0, h, lo, hi) for z in zeros]
        return [a / max(float(np.mean(b)), 1e-3) for a, b in zip(own, zip(*ref))]
    low, up = against(0.75, 0.95), against(0.08, 0.30)
    if low[0] >= 0.95 and low[1] >= 0.95:
        return "0"
    def lean(box):              # how far to the right of its top band the ink of a glyph's bottom band lies
        at = []
        for lo, hi in ((0.08, 0.30), (0.75, 0.95)):
            cols = ink[y0 + int(round(lo * h)):y0 + int(round(hi * h)), box[2]:box[3]].sum(0)
            at.append(float((cols * np.arange(len(cols))).sum() / max(cols.sum(), 1e-3)))
        return at[1] - at[0]
    w = last[3] - last[2]
    c0 = last[2] + int(round(0.35 * w))
    arc = float(ink[y0:y0 + max(2, int(round(0.2 * h))), c0:max(c0 + 1, last[2] + int(round(0.65 * w)))].max(0).mean())
    v = (low[0] <= 0.93 and low[1] <= 0.88                      # narrower at the bottom than a 0,
         and up[0] >= 1.08 and up[2] >= 0.55                    # wider at the top, with both strokes there,
         and arc <= 0.45                                        # nothing across the top,
         and abs(lean(last) - float(np.mean([lean(z) for z in zeros]))) <= 0.12 * w   # its foot under its middle,
         and abs(last[0] - y0) <= 0.12 * h                      # as tall as the 0s,
         and 0.8 <= w / float(np.mean([z[3] - z[2] for z in zeros])) <= 1.25)   # and as wide
    return "V" if v else "?"


def _diagonal(ink: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    """Does a glyph with two stems have the diagonal of an N between them, and not the bar of an H?

    Row by row between the outer edges: the paper of an N lies right of the middle in the upper rows and left of it in
    the lower rows, by 3 to 9% of the glyph's width on the receipts, and its ink the other way round (a slope of 0.04
    to 0.15 from top to bottom). An H gives 0 for all three, 0.02 at most for the two halves at once."""
    y0, y1, l, r = box
    h, w = y1 - y0, r - l
    if h < 16 or w < 6:
        return False
    ys, inked, paper = [], [], []
    for y in range(y0 + int(round(0.12 * h)), y0 + int(round(0.88 * h))):
        row = ink[y, l:r]
        at = np.flatnonzero(row > 0.5)
        if len(at) < 2:
            continue
        seg = row[at[0]:at[-1] + 1]
        x, free = np.arange(len(seg)) - (len(seg) - 1) / 2, 1 - seg
        ys.append((y - y0) / h)
        inked.append((seg * x).sum() / seg.sum() / w)
        paper.append((free * x).sum() / free.sum() / w if free.sum() > 0.5 else 0.0)
    ys, inked, paper = np.array(ys), np.array(inked), np.array(paper)
    if len(ys) < 8 or not (ys < 0.4).any() or not (ys > 0.6).any():
        return False
    return bool(paper[ys < 0.4].mean() >= 0.02 and paper[ys > 0.6].mean() <= -0.02 and np.polyfit(ys, inked, 1)[0] >= 0.03)


def _last_character(ids: np.ndarray) -> tuple[int, int]:
    """First and last frame of the last character of a line."""
    last = int(np.flatnonzero(ids)[-1])
    other = np.flatnonzero(ids[:last] != ids[last])
    return (int(other[-1]) + 1 if len(other) else 0), last


def _seen(p: np.ndarray, c: int) -> float:
    """The most a class gets under the last character of a line."""
    first, last = _last_character(p.argmax(-1))
    return float(p[first:last + 1, c].max())


def _with_tax_letter(p: np.ndarray, chars: list[str], letter: str = "V", was: str = "04Uบ") -> np.ndarray:
    """A copy of a line's class probabilities in which its last character, read as one of `was`, is `letter`."""
    p = p.copy()
    ids = p.argmax(-1)
    first, last = _last_character(ids)
    before = int(np.flatnonzero(ids[:first])[-1]) + 1
    v, same = chars.index(letter), [chars.index(c) for c in was if c in chars]
    p[first:last + 1, v] += p[first:last + 1][:, same].sum(-1)
    for beside in (slice(before, first), slice(last + 1, None)):    # the digit's tail there is no dropped digit
        p[beside, 0] += p[beside][:, same].sum(-1)
    p[before:, same] = 0.0
    return p


def _prep(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    # Narrow upright single-character crops (e.g. receipt qty '1', table digit '0') lose context
    # against SVTR's receptive field when W < H; pad symmetrically with paper edge color so W >= H.
    if h > 0 and w < h:
        pad = (h - w) // 2 + max(2, h // 12)
        # Use median border pixel color (never BORDER_REPLICATE, which smears dark edge ink into bars)
        border = np.concatenate([img[0, :], img[-1, :], img[:, 0], img[:, -1]], axis=0)
        bg = tuple(int(v) for v in np.median(border, axis=0))
        img = cv2.copyMakeBorder(img, 0, 0, pad, pad, cv2.BORDER_CONSTANT, value=bg)
        h, w = img.shape[:2]
    W = min(MAX_W, max(8, int(math.ceil(H * w / max(h, 1)))))
    interp = cv2.INTER_AREA if H < h else (cv2.INTER_CUBIC if H > h else cv2.INTER_LINEAR)
    x = cv2.resize(img, (W, H), interpolation=interp).astype(np.float32) / 255.0
    return ((x - 0.5) / 0.5).transpose(2, 0, 1)


def _dots_lost(was: str, now: str) -> bool:
    """Whether a row of dots in the reading `was` is gone from the reading `now`, or has dashes and stars in it there."""
    return len(_DOT_ROW.findall(now)) < len(_DOT_ROW.findall(was)) or \
        len(_DOT_ROW.findall(was)) > 0 and len(_DASHES.findall(now)) > len(_DASHES.findall(was))


def _widened(crop: np.ndarray, text: str) -> np.ndarray:
    """The picture of a line that reads `text`, made wider if its characters are narrow; else `crop` itself.

    A recognizer looks at a line in steps of 8 pixels and gives at most one character per step, and two like ones in a row
    need a step between them. Condensed type (till receipts, crowded tables) has characters of 8 to 12 pixels, and some of
    them got lost: `5,327.00` came out as `5,27.0`. Stretched to `WIDE_ENOUGH` pixels each they are all there."""
    h, w = crop.shape[:2]
    each = w * H / max(h, 1) / max(1, len(_ABOVE_BELOW.sub("", text)))
    if not text or each >= NARROW:
        return crop
    return cv2.resize(crop, (round(w * min(MOST, WIDE_ENOUGH / each)), h), interpolation=cv2.INTER_CUBIC)

MIXED = 2.0      # what a word of Thai and Latin letters costs a text when two readings of a line are compared (log-probability)


class Recognizer:
    """Batches crops of (nearly) equal width only. Right padding changes the SVTR neck's global attention:
    batching unequal widths together costs ~3 points of exact match, so each batch shares one `bucket`-rounded
    width. On CUDA the batch size is also rounded up to a power of two, because every new input shape costs
    a cuDNN algorithm search."""

    second: "Recognizer | None" = None
    visual = None  # optional ThaiVisual, installed by Converter

    def __init__(self, device: str = "auto", budget: int = 3_000_000, flip: bool | str = True,
                 flip_margin: float = 0.05, bucket: int | None = None, rescorer=None, analyzer=None,
                 flip_auto_cconf: float = 0.92, flip_auto_min: float = 0.72, model_name: str = "rec.onnx",
                 second: "Recognizer | None" = None, second_gate: float = 0.98, second_margin: float = 0.0,
                 second_min: float = 0.6, second_lm: float = 0.1):
        self.sess = session(model_name, device)
        self.input = self.sess.get_inputs()[0].name
        self.chars = json.load(open(model_path("rec_charset.json"), encoding="utf-8"))["chars"]
        self.clusters = Clusters(self.chars)
        self.gpu = self.sess.get_providers()[0] != "CPUExecutionProvider"
        # On CPU, right-padding to 16px buckets saves ~10ms/page while distorting SVTR global attention
        # on tight crops (e.g. flipping 52% vs 45% Thai clusters). Default to unpadded exact widths on CPU.
        self.bucket = int(bucket) if bucket is not None else (16 if self.gpu else 1)
        self.budget, self.flip, self.flip_margin = budget, flip, flip_margin
        self.flip_auto_cconf, self.flip_auto_min = flip_auto_cconf, flip_auto_min
        self.rescorer = rescorer   # lm.Rescorer or None; None keeps the plain greedy decode
        self.analyzer = analyzer   # audit.CTCAnalyzer or None
        # A second recognizer with the same classes, asked about lines this one is unsure of (char_confidence below
        # `second_gate`) and about every line with a digit: a wrong digit is often read with full confidence, and it
        # costs the most. `_choose` says what is kept of the two readings.
        self.second, self.second_gate, self.second_margin = second, second_gate, second_margin
        self.second_min, self.second_lm = second_min, second_lm

    def __call__(self, crops: list[np.ndarray]) -> list[tuple[str, float, float]]:
        """BGR crops -> [(text, confidence, char_confidence)]. With flip=True each crop is also read rotated 180
        degrees and the reading with the higher per-character log-confidence wins (catches upside-down lines).
        With flip='auto', the 180-degree pass runs only on uncertain crops, cutting CPU latency nearly in half."""
        return [(r[0], r[1], r[2]) for r in self.recognize_detailed(crops, collect_audit=False)]

    def recognize_detailed(self, crops: list[np.ndarray], collect_audit: bool = True) -> list[tuple[str, float, float, dict | None, bool]]:
        """BGR crops -> [(text, prod_conf, char_conf, raw_audit_or_None, flipped_180)]."""
        mine: dict[int, Evidence] | None = {} if self.second is not None else None
        out = self._read(crops, collect_audit, mine)
        ask = []
        if self.second is not None:
            ask = [i for i, r in enumerate(out) if r[0] and (r[2] < self.second_gate or _DIGIT.search(r[0]) or MIXED_SCRIPT.search(r[0]))]
        if not ask:
            return out
        turned = [_widened(cv2.rotate(crops[i], cv2.ROTATE_180) if out[i][4] else crops[i], out[i][0]) for i in ask]
        theirs: dict[int, Evidence] = {}
        for n, (i, b) in enumerate(zip(ask, self.second._read(turned, collect_audit, theirs))):
            a = out[i]
            # Two readers disagree about a number, and the second is not guessing: have the line checked, whoever wins.
            differ = _numbers(a[0]) != _numbers(b[0]) or self._after_price(a[0], b[0]) == "other"
            doubt = dict(needs_review=True, has_numeric=True) if b[2] >= self.second_min and differ else {}
            text = self._choose(a, b, mine.get(i), theirs.get(n))
            if text == a[0]:
                if doubt and b[0] and a[3] is not None:
                    a[3].update(doubt, second_reader_differs={"text": b[0], "conf": round(float(b[2]), 4)})
                continue
            new = b if text == b[0] else self._mixed(text, a, b, mine[i], theirs[n], collect_audit)
            if new[3] is not None:   # keep the first recognizer's reading on record
                new[3]["second_reader"] = {"from": a[0], "to": text, "conf": round(float(a[2]), 4)}
                if text != b[0]:
                    new[3]["second_reader"].update(second=b[0], second_conf=round(float(b[2]), 4))
                if doubt:
                    new[3].update(doubt)
                    new[3]["second_reader"]["numbers_differ"] = True
            out[i] = (*new[:4], a[4])
        return out

    def _choose(self, a, b, pa: Evidence | None, pb: Evidence | None) -> str:
        """The line's text, given the first recognizer's reading `a` and the second one's `b`: one of the two, or a mix.

        `b` must be at least `second_min` sure: where both are guessing (handwriting) it is no help. A tax letter after a
        price stays unless `b` has another letter there and is surer. Else every mix of the two readings is scored by both
        recognizers on the picture. The numbers of the best one stand, points, commas and signs included. Among the texts with
        these numbers the language model has a say as well, weighted by `second_lm`, because a wrong reading is often no word
        at all (จากัด for จำกัด), and Thai letters that no dictionary word covers count against a text; not where the readings
        differ in an abbreviation or a code (อว, ภ.พ. 20), which are no words. Thai and Latin letters mixed in a word count
        against a text (`MIXED`) if another one has none, unless that one has a sign there (ห้อง฿12 for ห้องB12).
        `a` stays unless another text is better by more than `second_margin`."""
        if not b[0] or b[0] == a[0] or b[2] < self.second_min:
            return a[0]
        after = self._after_price(a[0], b[0])
        pieces = None if after or pa is None or pb is None else [self.clusters.pieces(r[0]) for r in (a, b)]
        if pieces is None or None in pieces:
            return b[0] if after != "lost" and b[2] > a[2] + self.second_margin else a[0]
        texts = mixes(*pieces)
        words = ["".join(t) for t in texts]
        speaks = self.rescorer is not None and self.second_lm > 0 and self._short_forms(a[0]) == self._short_forms(b[0])
        ids = [[self.clusters.index[c] for c in t] for t in texts]
        score = 0.5 * (log_probabilities(pa.dense(FLOOR), ids) + log_probabilities(pb.dense(FLOOR), ids))
        mixed = np.array([bool(MIXED_SCRIPT.search(w)) for w in words])
        if mixed.any() and not mixed.all():
            signs = np.array([len(_SIGN.findall(w)) for w in words])
            if (signs[~mixed] <= signs[mixed].min()).any():
                score -= MIXED * mixed
            else:                    # a code (ห้องB12): nothing for the language model
                speaks = False
        numbers, best = [_numbers(w) for w in words], int(np.argmax(score))
        mine = np.where([n == _numbers(a[0]) for n in numbers], score, -np.inf)
        if score[best] <= mine.max() + self.second_margin:           # the first reading's numbers are as good
            best = int(np.argmax(mine))
        score[[n != numbers[best] for n in numbers]] = -np.inf
        if speaks:
            lm, oov = self.rescorer.lm, self.rescorer.oov
            score += [self.second_lm * lm.logp(lm.start, _NUMBER.sub("0", w))[0] - min(3.0, self.rescorer.oov_bonus * oov(w.replace(" ", "")))
                      for w in words]
        best = int(np.argmax(score))
        if a[0] in words and score[best] <= score[words.index(a[0])] + self.second_margin:
            return a[0]
        return words[best]

    def _mixed(self, text: str, a, b, pa: Evidence, pb: Evidence, collect_audit: bool):
        """The result for a line whose text is part `a`, part `b`: no surer than the less sure of the two."""
        audit = None
        if collect_audit and self.analyzer is not None:
            ids = [[self.clusters.index[c] for c in self.clusters.split(text)]]
            likely = max((pa, pb), key=lambda p: log_probabilities(p.dense(FLOOR), ids)[0])
            audit = self.analyzer.analyze(likely.dense(), text)
        return text, min(a[1], b[1]), min(a[2], b[2]), audit

    def _short_forms(self, text: str) -> list[str]:
        """The abbreviations and codes in a text: letters without a vowel that are no word."""
        return [t for t in _SHORT_FORM.findall(text) if "." in t or t not in self.rescorer.words]

    @staticmethod
    def _after_price(a: str, b: str) -> str:
        """`a` ends in a price with its tax letter: what does `b` make of the letter, if all else is the same?
        "lost": it is missing or taken for what a V is misread as. "other": it is another letter. "": anything else."""
        if not _TAXED.search(a) or b[:len(a) - 1] != a[:-1] or len(b) > len(a) or a == b:
            return ""
        return "lost" if b[len(a) - 1:] in ("", "0", "4", "U") else "other"

    def read_alone(self, crops: list[np.ndarray], upright: bool = False) -> list[tuple[str, float, float]]:
        """What this recognizer reads without asking the second one. `upright`: and without trying the crops upside down,
        for a crop of a digit or two, where a 6 is as good as a 9."""
        return [r[:3] for r in (self._run(crops, False) if upright else self._read(crops, collect_audit=False))]

    def places(self, crop: np.ndarray, text: str) -> list[tuple[str, float]] | None:
        """Where in the crop each piece (character or cluster) of `text` stands: the middle of it, in pixels. The likeliest way
        to lay the text over the frames of the line. None if it has a character this recognizer does not know."""
        pieces = self.clusters.split(text)
        if not pieces:
            return None
        ids = [self.clusters.index[c] for c in pieces]
        p = self.sess.run(None, {self.input: _prep(crop)[None]})[0][0]
        states = np.zeros(2 * len(ids) + 1, np.int64)                    # blank, c1, blank, c2, ..., blank
        states[1::2] = ids
        if len(p) < len(ids):
            return None
        logp, n = np.log(np.maximum(p, 1e-8)), len(states)
        skip = np.zeros(n, bool)                                         # a blank may be left out between two unlike classes
        skip[3::2] = states[3::2] != states[1:-2:2]
        best, came = np.full(n, -np.inf), np.zeros((len(p), n), np.int64)
        best[:2] = logp[0, states[:2]]
        for t in range(1, len(p)):
            ways = np.full((3, n), -np.inf)                              # stay, one state on, two states on
            ways[0], ways[1, 1:], ways[2, 2:] = best, best[:-1], np.where(skip[2:], best[:-2], -np.inf)
            came[t] = ways.argmax(0)
            best = ways.max(0) + logp[t, states]
        at = n - 1 if best[-1] >= best[-2] else n - 2
        if not np.isfinite(best[at]):
            return None
        path = np.empty(len(p), np.int64)
        for t in range(len(p) - 1, -1, -1):
            path[t] = at
            at -= came[t, at]
        px = crop.shape[1] / len(p)
        frames = [np.flatnonzero(path == 2 * k + 1) for k in range(len(ids))]
        return [(c, float((f[0] + f[-1] + 1) / 2 * px)) for c, f in zip(pieces, frames)]

    def _read(self, crops: list[np.ndarray], collect_audit: bool,
              evidence: dict[int, Evidence] | None = None) -> list[tuple[str, float, float, dict | None, bool]]:
        """This recognizer's own reading of every crop; a line of narrow print is read again from a wider picture
        (`_widened`). Where the dots of a blank or a leader are lost in that reading or have become dashes, it counts only
        if it is the surer one: dots are narrow by nature. `evidence`, if given, receives the probabilities behind each."""
        out = self._read_as_it_is(crops, collect_audit, evidence)
        wide = {i: _widened(crops[i], r[0]) for i, r in enumerate(out)}
        narrow = [i for i, c in wide.items() if c is not crops[i]]
        if not narrow:
            return out
        again: dict[int, Evidence] | None = None if evidence is None else {}
        turned = [cv2.rotate(wide[i], cv2.ROTATE_180) if out[i][4] else wide[i] for i in narrow]
        for k, (i, r) in enumerate(zip(narrow, self._run(turned, collect_audit and self.analyzer is not None, evidence=again))):
            if r[0] and (r[2] >= out[i][2] or not _dots_lost(out[i][0], r[0])):
                out[i] = (*r, out[i][4])
                if again:
                    evidence[i] = again[k]
        return out

    def _read_as_it_is(self, crops, collect_audit, evidence):
        if not crops:
            return []
        want_audit = collect_audit and self.analyzer is not None
        if not self.flip:
            return [(*r, False) for r in self._run(crops, want_audit, evidence=evidence)]

        if self.flip == "auto":
            upright = self._run(crops, want_audit, evidence=evidence)
            need_flip = [
                i for i, r in enumerate(upright)
                if not r[0]
                or r[2] < self.flip_auto_cconf
                or (r[3] is not None and r[3]["min_char_conf"] < self.flip_auto_min)
            ]
            out = [(*r, False) for r in upright]
            if not need_flip:
                return out
            flipped_crops = [cv2.rotate(crops[i], cv2.ROTATE_180) for i in need_flip]
            turned: dict[int, Evidence] | None = None if evidence is None else {}
            flipped_res = self._run(flipped_crops, want_audit, evidence=turned)
            for k, (i, b) in enumerate(zip(need_flip, flipped_res)):
                a = upright[i]
                if self._prefer_flipped(a[0], a[2], b[0], b[2]):
                    out[i] = (*b, True)
                    if turned:
                        evidence[i] = turned[k]
            return out

        # Full 180° double-pass (flip=True, original 1.0.0 behavior)
        n, out = len(crops), []
        both: dict[int, Evidence] | None = None if evidence is None else {}
        res = self._run(list(crops) + [cv2.rotate(c, cv2.ROTATE_180) for c in crops], want_audit, pairs=n, evidence=both)
        for k, (a, b) in enumerate(zip(res[:n], res[n:])):
            flipped = self._prefer_flipped(a[0], a[2], b[0], b[2])
            out.append((*b, True) if flipped else (*a, False))
            if both:
                evidence[k] = both[k + n if flipped else k]
        return out

    def _prefer_flipped(self, text, cconf, flipped_text, flipped_cconf) -> bool:
        """Of a line's upright and 180-degree readings, keep the rotated one? Decided on the greedy decode alone
        (whether there is text, and char_confidence, which is comparable across readings of different length);
        the language model changes neither."""
        return bool(flipped_text) and (
            not text or math.log(max(flipped_cconf, 1e-12)) > math.log(max(cconf, 1e-12)) + self.flip_margin)

    def _run(self, crops, want_audit: bool = False, pairs: int = 0, evidence: dict[int, Evidence] | None = None):
        """-> [(text, product_confidence, char_confidence, raw_audit or None)] per crop.

        `pairs` > 0: crops[i] and crops[i + pairs] are the two readings of one line, of which the caller keeps
        one (`_prefer_flipped`). The language model and the audit analysis then run on the kept reading only:
        the other one, usually an upside-down line with every cluster in doubt, is the costly case for both and
        is thrown away. The discarded reading comes back as its plain greedy decode without an audit."""
        xs = [_prep(c) for c in crops]
        groups = defaultdict(list)
        for i, x in enumerate(xs):
            groups[int(math.ceil(x.shape[2] / self.bucket) * self.bucket)].append(i)
        out: list[tuple[str, float, float, dict | None]] = [("", 0.0, 0.0, None)] * len(xs)
        for W, idx in groups.items():
            step = max(1, self.budget // (H * W))
            for s in range(0, len(idx), step):
                part = idx[s:s + step]
                n = 1 << (len(part) - 1).bit_length() if self.gpu else len(part)
                batch = np.zeros((n, 3, H, W), np.float32)
                for t, k in enumerate(part):
                    batch[t, :, :, : xs[k].shape[2]] = xs[k]
                p = self.sess.run(None, {self.input: batch})[0]
                ids, pr = p.argmax(-1), p.max(-1)
                dec = {}
                for t, k in enumerate(part):
                    T = max(1, int(math.ceil(xs[k].shape[2] / W * p.shape[1])))  # skip timesteps over the padding
                    dec[k] = (t, T, *self._decode(ids[t, :T], pr[t, :T]))
                discard = set()
                for k in part if pairs else ():
                    if k < pairs and k + pairs in dec:   # both readings of this line are in this batch
                        a, b = dec[k], dec[k + pairs]
                        discard.add(k if self._prefer_flipped(a[2], a[4], b[2], b[4]) else k + pairs)
                for k in part:
                    t, T, *read = dec[k]
                    if k in discard:
                        out[k] = (*read, None)
                        continue
                    row = p[t, :T]
                    level = _tax_letter(row, self.chars, read[0])
                    shape = _last_glyph(xs[k], ids[t, :T], self.chars) if _SHAPED.search(read[0]) else ""
                    # A letter goes in without a mark only where the picture and the recognizer both speak for it.
                    letter, sure = "", False
                    if shape == "V":
                        seen = level or _tax_letter(row, self.chars, read[0], _BAHT)
                        if seen or _tax_letter(row, self.chars, read[0], trace=_FAINT):
                            # under a 0 a trace is the recognizer's own doubt. A 4 may be an open one, a U has its share
                            # of "V or U" anyway, a บ does follow prices: there it takes a clear V
                            letter, sure = "V", seen == 2 or seen == 1 and read[0][-1] == "0"
                    elif shape == "N":  # the same two limits as for a V: a trace, clear
                        n = _seen(row, self.chars.index("N"))
                        letter, sure = "N" if n >= 0.005 else "", n >= 0.05
                    elif level == 2 and shape != "0":   # the recognizer is clear, the picture does not say
                        letter = "V"
                    if letter:
                        row = _with_tax_letter(row, self.chars, letter, "H" if letter == "N" else "04Uบ")
                    if evidence is not None:
                        evidence[k] = Evidence(row)
                    if letter:
                        out[k] = self._put_tax_letter(row, read, letter, sure, want_audit)
                        continue
                    visual_input = (xs[k], W, p.shape[1], ids[t, :T], pr[t, :T]) if self.visual is not None else None
                    out[k] = self._settle(row, *read, want_audit, visual_input)
                    # a V that the picture speaks against, or a trace of one with nothing to measure: a true 0 without
                    # its top leaves that too. The number stays, for someone to look at
                    if out[k][3] is not None and (level == 2 or level == 1 and not shape):
                        out[k][3].update(needs_review=True, has_numeric=True)
        return out

    def _put_tax_letter(self, p, read, letter, sure, want_audit):
        """The line with its last character turned into the tax letter (as it is in `p`), on record in the audit, and up
        for review unless `sure`."""
        new = self._decode(p.argmax(-1), p.max(-1))
        out = self._settle(p, *new, want_audit)
        if out[3] is not None:
            out[3]["tax_letter"] = {"from": read[0], "to": new[0], "conf": round(float(read[2]), 4), "sure": bool(sure)}
            if not sure:
                out[3].update(needs_review=True, has_numeric=True)
        return out

    def _settle(self, p, text, pconf, cconf, want_audit, visual_input=None):
        """The line's final text, after the language model, with the audit analysis."""
        greedy = None
        if self.rescorer is not None and text:
            better = self.rescorer(p)
            if better and better != text:
                greedy, text = text, better
        # Keep tax-letter decisions and any language-model correction intact.
        visual_from = None
        if visual_input is not None and greedy is None and text:
            crop, width, steps, ids, probs = visual_input
            proposal = self.visual.propose(crop, width, steps, p, ids, probs, self.chars)
            if proposal and (self.rescorer is None or self.rescorer.oov(proposal) <= self.rescorer.oov(text)):
                visual_from, text = text, proposal
        raw_audit = self.analyzer.analyze(p, text) if want_audit else None
        if raw_audit is not None and visual_from is not None:
            raw_audit["visual_rescored"] = {"from": visual_from, "to": text, "conf": float(cconf)}
        if raw_audit is not None and greedy is not None:
            # the language model overrode the recognizer's first reading: keep that reading on record
            raw_audit["lm_rescored"] = {"from": greedy, "to": text, "conf": round(float(cconf), 4)}
        return text, pconf, cconf, raw_audit

    def _decode(self, ids, probs):
        """-> (text, product_confidence, char_confidence)

        `char_confidence` is the geometric mean of the per-character probabilities, computed in
        log space. Deriving it from the product afterwards does not work: the product underflows
        to exactly 0.0 as soon as one character is near-zero, and 0.0 ** (1/n) is still 0.0, so a
        line with one bad character becomes indistinguishable from a line that is entirely wrong.
        """
        txt, conf, prev = [], [], 0
        for c, q in zip(ids, probs):
            if c != prev and c != 0:
                txt.append(self.chars[c])
                conf.append(q)
            prev = c
        if not conf:
            return "", 0.0, 0.0
        lg = np.log(np.clip(np.asarray(conf, dtype=np.float64), 1e-12, 1.0))
        return "".join(txt), float(np.prod(conf)), float(np.exp(lg.mean()))
