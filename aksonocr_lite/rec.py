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

from .models import model_path, session

H, MAX_W = 48, 3200
_DIGIT = re.compile(r"[0-9๐-๙]")
# A point in front counts in ".50" but not in "พ.ศ.2549" or after a row of dots.
_NUMBER = re.compile(r"(?:[-–—+(]\s*)?(?:฿\s*)?(?:(?<![^\s\-–—+(฿])[.,])?[0-9๐-๙][0-9๐-๙.,]*(?:\s*[-–—)])?")


def _numbers(text: str) -> list[str]:
    """The numbers of a line with their points, commas, signs and brackets, but without a full stop after them."""
    return [re.sub("[–—]", "-", re.sub(r"[\s฿]", "", n)).rstrip(".,") for n in _NUMBER.findall(text)]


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


class Recognizer:
    """Batches crops of (nearly) equal width only. Right padding changes the SVTR neck's global attention:
    batching unequal widths together costs ~3 points of exact match, so each batch shares one `bucket`-rounded
    width. On CUDA the batch size is also rounded up to a power of two, because every new input shape costs
    a cuDNN algorithm search."""

    second: "Recognizer | None" = None

    def __init__(self, device: str = "auto", budget: int = 3_000_000, flip: bool | str = True,
                 flip_margin: float = 0.05, bucket: int | None = None, rescorer=None, analyzer=None,
                 flip_auto_cconf: float = 0.92, flip_auto_min: float = 0.72, model_name: str = "rec.onnx",
                 second: "Recognizer | None" = None, second_gate: float = 0.98, second_margin: float = 0.0,
                 second_min: float = 0.8, second_lm: float = 0.1):
        self.sess = session(model_name, device)
        self.input = self.sess.get_inputs()[0].name
        self.chars = json.load(open(model_path("rec_charset.json"), encoding="utf-8"))["chars"]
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
        # costs the most. `_second_wins` says whose reading of the line is kept.
        self.second, self.second_gate, self.second_margin = second, second_gate, second_margin
        self.second_min, self.second_lm = second_min, second_lm

    def __call__(self, crops: list[np.ndarray]) -> list[tuple[str, float, float]]:
        """BGR crops -> [(text, confidence, char_confidence)]. With flip=True each crop is also read rotated 180
        degrees and the reading with the higher per-character log-confidence wins (catches upside-down lines).
        With flip='auto', the 180-degree pass runs only on uncertain crops, cutting CPU latency nearly in half."""
        return [(r[0], r[1], r[2]) for r in self.recognize_detailed(crops, collect_audit=False)]

    def recognize_detailed(self, crops: list[np.ndarray], collect_audit: bool = True) -> list[tuple[str, float, float, dict | None, bool]]:
        """BGR crops -> [(text, prod_conf, char_conf, raw_audit_or_None, flipped_180)]."""
        out = self._read(crops, collect_audit)
        ask = []
        if self.second is not None:
            ask = [i for i, r in enumerate(out) if r[0] and (r[2] < self.second_gate or _DIGIT.search(r[0]))]
        if not ask:
            return out
        turned = [cv2.rotate(crops[i], cv2.ROTATE_180) if out[i][4] else crops[i] for i in ask]
        for i, b in zip(ask, self.second.recognize_detailed(turned, collect_audit)):
            a = out[i]
            # Two readers disagree about a number, and the second is not guessing: have the line checked, whoever wins.
            doubt = dict(needs_review=True, has_numeric=True) if b[2] >= self.second_min and _numbers(a[0]) != _numbers(b[0]) else {}
            if not self._second_wins(a, b):
                if doubt and b[0] and a[3] is not None:
                    a[3].update(doubt, second_reader_differs={"text": b[0], "conf": round(float(b[2]), 4)})
                continue
            if b[3] is not None:   # keep the first recognizer's reading on record
                b[3]["second_reader"] = {"from": a[0], "to": b[0], "conf": round(float(a[2]), 4)}
                if doubt:
                    b[3].update(doubt)
                    b[3]["second_reader"]["numbers_differ"] = True
            out[i] = (*b[:4], a[4])
        return out

    def _second_wins(self, a, b) -> bool:
        """Is the second recognizer's reading `b` of a line better than the first one's `a`?

        Where both are guessing (handwriting) the surer guess is no better, so `b` must be at least `second_min` sure.
        The language model has a say, weighted by `second_lm`, because a wrong reading is often no word at all (จากัด
        for จำกัด). It has none about numbers, their points, commas and signs included: when those differ, the surer
        reading wins."""
        if not b[0] or b[0] == a[0] or b[2] < self.second_min:
            return False
        lm = self.rescorer.lm if self.rescorer is not None and self.second_lm else None
        if lm is None or _numbers(a[0]) != _numbers(b[0]):
            return b[2] > a[2] + self.second_margin
        score = lambda r: math.log(max(r[1], 1e-300)) + self.second_lm * lm.logp(lm.start, r[0])[0]
        return score(b) > score(a) + self.second_margin

    def _read(self, crops: list[np.ndarray], collect_audit: bool) -> list[tuple[str, float, float, dict | None, bool]]:
        """This recognizer's own reading of every crop."""
        if not crops:
            return []
        want_audit = collect_audit and self.analyzer is not None
        if not self.flip:
            return [(*r, False) for r in self._run(crops, want_audit)]

        if self.flip == "auto":
            upright = self._run(crops, want_audit)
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
            flipped_res = self._run(flipped_crops, want_audit)
            for i, b in zip(need_flip, flipped_res):
                a = upright[i]
                if self._prefer_flipped(a[0], a[2], b[0], b[2]):
                    out[i] = (*b, True)
            return out

        # Full 180° double-pass (flip=True, original 1.0.0 behavior)
        n, out = len(crops), []
        res = self._run(list(crops) + [cv2.rotate(c, cv2.ROTATE_180) for c in crops], want_audit, pairs=n)
        for a, b in zip(res[:n], res[n:]):
            out.append((*b, True) if self._prefer_flipped(a[0], a[2], b[0], b[2]) else (*a, False))
        return out

    def _prefer_flipped(self, text, cconf, flipped_text, flipped_cconf) -> bool:
        """Of a line's upright and 180-degree readings, keep the rotated one? Decided on the greedy decode alone
        (whether there is text, and char_confidence, which is comparable across readings of different length);
        the language model changes neither."""
        return bool(flipped_text) and (
            not text or math.log(max(flipped_cconf, 1e-12)) > math.log(max(cconf, 1e-12)) + self.flip_margin)

    def _run(self, crops, want_audit: bool = False, pairs: int = 0):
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
                    t, T, text, pconf, cconf = dec[k]
                    if k in discard:
                        out[k] = (text, pconf, cconf, None)
                        continue
                    greedy = None
                    if self.rescorer is not None and text:
                        better = self.rescorer(p[t, :T])
                        if better and better != text:
                            greedy, text = text, better
                    raw_audit = self.analyzer.analyze(p[t, :T], text) if want_audit else None
                    if raw_audit is not None and greedy is not None:
                        # the language model overrode the recognizer's first reading: keep that reading on record
                        raw_audit["lm_rescored"] = {"from": greedy, "to": text, "conf": round(float(cconf), 4)}
                    out[k] = (text, pconf, cconf, raw_audit)
        return out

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
