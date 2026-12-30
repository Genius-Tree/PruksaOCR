"""Text boxes that are not lines of the page: scraps of a neighbouring line, a pattern printed behind the text, and one
box run across two columns. Nothing here reads or guesses text; what is left out goes to `log`, for the audit."""
from __future__ import annotations

import re
import statistics

import cv2
import numpy as np

_THAI = re.compile("[ก-ฮะ-ฺเ-๎]")
_DIGIT = re.compile("[0-9๐-๙]")
_READS_AS_TEXT = re.compile("[ก-ฮ]{2}|[A-Za-z]{2}|[0-9๐-๙]{3}")      # more than a mark or a speck is ever read as
_COLUMN_LABELS = frozenset({"text", "abstract", "reference", "content"})


def _leave_out(lines: list[dict], drop: set[int], log: list[dict] | None) -> list[dict]:
    if log is not None:
        log.extend({"from": lines[i]["text"], "to": "", "bbox": lines[i]["bbox"], "conf": float(lines[i]["char_confidence"])} for i in sorted(drop))
    return [l for i, l in enumerate(lines) if i not in drop]


def _contrast(img: np.ndarray, bbox: list[float]) -> float:
    """How far the print in a box stands out from its paper: the 97th percentile of the distance to the median colour."""
    x0, y0, x1, y1 = (int(round(v)) for v in bbox)
    g = img[max(0, y0):y1, max(0, x0):x1]
    if g.size == 0:
        return 0.0
    g = g.reshape(-1, g.shape[-1] if g.ndim == 3 else 1).astype(np.float32)
    return float(np.percentile(np.abs(g - np.median(g, 0)).max(1), 97))


def drop_background(img: np.ndarray, lines: list[dict], log: list[dict] | None = None, faint: float = 0.35, faintest: float = 0.25, repeats: int = 8,
                    alone=None) -> list[dict]:
    """Leave out a pattern printed in pale ink behind the text: seals on a certificate, a logo repeated all over a cover.

    It is boxed as dozens of lines of one to four characters. They are left out together when at least `repeats` of them
    have less than `faintest` of the contrast of the page's real text, near by and over the page, and `_is_pattern` tells
    them from pale print. Other pale marks in the same ink go with them, but not what reads as a Thai word. Apart from that
    a line with less than `faint` goes only where its own reading is a guess. A number of three digits or more always stays.
    `alone(lines)`: these lines as the first of two recognizers reads them. How sure a pattern may be read was set with it."""
    n = [len("".join(l["text"].split())) for l in lines]
    real = [i for i, l in enumerate(lines) if n[i] >= 6 and l["char_confidence"] >= 0.9]
    short = [i for i, l in enumerate(lines) if n[i] <= 4 and len(_DIGIT.findall(l["text"])) < 3]
    if len(real) < 3 or not short:
        return lines
    contrast = {i: _contrast(img, lines[i]["bbox"]) for i in real}
    page = statistics.median(contrast.values())
    mid = {i: ((lines[i]["bbox"][0] + lines[i]["bbox"][2]) / 2, (lines[i]["bbox"][1] + lines[i]["bbox"][3]) / 2) for i in real + short}
    pale, group, ink = [], [], {}
    for i in short:
        near = sorted(real, key=lambda j: (mid[i][0] - mid[j][0]) ** 2 + (mid[i][1] - mid[j][1]) ** 2)[:3]
        ink[i] = _contrast(img, lines[i]["bbox"])
        share = ink[i] / max(1.0, min(page, *(contrast[j] for j in near)))
        if share < faint:
            pale.append(i)
        if share < faintest:
            group.append(i)
    drop = {i for i in pale if lines[i]["char_confidence"] < 0.6}
    print_ = [l["bbox"] for i, l in enumerate(lines) if i not in pale and l["char_confidence"] >= 0.9]      # short labels too: "ม.ค."
    marks = [lines[i] for i in group] if len(group) >= repeats else []
    if marks and _is_pattern(alone(marks) or marks if alone else marks, print_, len(lines) - len(pale)):
        said = {i for i in pale if len(re.findall("[ก-ฮ]", lines[i]["text"])) >= 2}
        drop |= {i for i in pale if i not in said and ink[i] <= 1.15 * max(ink[j] for j in group)}
    return _leave_out(lines, drop, log)


def _is_pattern(group: list[dict], text: list[list[float]], others: int) -> bool:
    """A pattern reads badly, says the same few things again and again or nothing sure, and stands on no line of the text.

    Pale marks that read well are print: DD / MM / YYYY in the boxes of a form, "THB" beside each price, the scale of a chart,
    the days of the next month. Only where the marks outnumber the `others` of the page four to one are they a pattern
    however well they read: the logo all over the cover of a report."""
    sure, few = statistics.median(l["char_confidence"] for l in group), len({l["text"].strip() for l in group}) <= 0.6 * len(group)
    if sure >= 0.9 and not (few and len(group) >= 4 * others) or sure >= 0.7 and not few:
        return False
    beside = lambda p, q: abs(p[1] + p[3] - q[1] - q[3]) <= 0.3 * (q[3] - q[1]) and (p[2] <= q[0] or p[0] >= q[2])
    return sum(any(beside(l["bbox"], q) for q in text) for l in group) < 0.5 * len(group)


def _share_in(l: dict, o: dict) -> tuple[float, bool]:
    """How much of line `l` lies in line `o`, seen along `o`, and whether it is the lower of the two in height."""
    a, b = l["bbox"], o["bbox"]
    if min(a[2], b[2]) <= max(a[0], b[0]) or min(a[3], b[3]) <= max(a[1], b[1]):
        return 0.0, False
    if o.get("poly") is not None and l.get("poly") is not None:
        p, q = np.asarray(o["poly"], np.float64), np.asarray(l["poly"], np.float64)
        w, h = np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[3] - p[0])
        if w > 0 and h > 0:
            along, down = (q - p[0]) @ (p[1] - p[0]) / w, (q - p[0]) @ (p[3] - p[0]) / h
            a, b = [along.min(), down.min(), along.max(), down.max()], [0.0, 0.0, w, h]
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, iw) * max(0.0, ih) / max(1.0, (a[2] - a[0]) * (a[3] - a[1])), a[3] - a[1] < b[3] - b[1]


def drop_scraps(lines: list[dict], log: list[dict] | None = None) -> list[dict]:
    """Leave out a box that lies mostly inside a longer, surely read Thai line: it holds a piece of that line, its tone
    marks or the edges of two lines. Only where its own reading is a guess, or no more than marks are read as. What lies in
    a slanted line is measured along that line: its upright box takes in the ends of the lines above and below."""
    drop: set[int] = set()
    for i, l in enumerate(lines):
        text = "".join(l["text"].split())
        guess = l["char_confidence"] < 0.6
        if not guess and (len(text) > 3 or _READS_AS_TEXT.search(text)):
            continue
        letters = re.sub("[^ก-ฮ]", "", text)                       # "ข้อ" at the head of a clause is a word, "ก็ิ" is a piece
        cover, host = 0.0, False
        for j, o in enumerate(lines):
            if j == i or j in drop or o["char_confidence"] < 0.85 or len(_THAI.findall(o["text"])) < max(6, 2 * len(text)):
                continue
            if not guess and len(letters) >= 2 and text not in "".join(o["text"].split()):
                continue
            share, lower = _share_in(l, o)
            cover += share
            host |= share >= 0.4 and lower
        if host and cover >= (0.6 if guess else 0.85):
            drop.add(i)
    return _leave_out(lines, drop, log)


def split_at_gutters(quads: list[np.ndarray], blocks: list[dict], img: np.ndarray) -> list[np.ndarray]:
    """Cut a box that the detector ran across the gap between two columns.

    Only where the layout model is sure of two text blocks side by side, both reach well above and below the box, and the
    paper between them is blank inside the box."""
    text = [b["bbox"] for b in blocks if b["label"] in _COLUMN_LABELS and b["score"] >= 0.7 and b["bbox"][3] > b["bbox"][1]]
    out: list[np.ndarray] = []
    for q in quads:
        x0, y0, x1, y1 = float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())
        at = _gutter(x0, y0, x1, y1, text, img) if x1 - x0 > 6 * (y1 - y0) and abs(q[0, 1] - q[1, 1]) < 0.3 * (y1 - y0) else None
        if at is None:
            out.append(q)
            continue
        left, right = q.copy(), q.copy()
        left[1, 0] = left[2, 0] = right[0, 0] = right[3, 0] = at
        out += [left, right]
    return out


def _gutter(x0: float, y0: float, x1: float, y1: float, text: list[list[float]], img: np.ndarray) -> float | None:
    """x of the blank gap between two columns of `text` inside the box, or None."""
    h = y1 - y0
    on = [b for b in text if min(y1, b[3]) - max(y0, b[1]) >= 0.5 * h and min(x1, b[2]) - max(x0, b[0]) >= 2 * h]
    cut = None                                   # (rows the two blocks share, middle of the gap, its width)
    for a in on:
        for b in on:
            if (a[2] <= b[0] + 0.3 * h and b[0] - a[2] < 4 * h and min(x1, a[2]) - max(x0, a[0]) >= 0.5 * (a[2] - a[0])
                    and x1 - b[0] >= 2 * h and b[2] >= x1 - h):
                cut = max(cut or (0.0, 0.0, 0.0), (min(a[3], b[3]) - max(a[1], b[1]), (a[2] + b[0]) / 2, b[0] - a[2]))
    if cut is None or cut[0] < 2 * h:
        return None
    crop = img[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
    gray = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop).astype(np.float32)
    core = gray[int(0.2 * h):int(0.85 * h)]
    depth = np.abs(core - np.median(core)).max(0)
    ink = depth > 0.35 * np.percentile(depth, 90)
    reach, c = max(3, int(max(1.0 * h, cut[2] / 2 + 0.3 * h))), int(cut[1] - x0)
    run, best = 0, (0, 0)
    for x in range(max(0, c - reach), min(len(ink), c + reach)):
        run = 0 if ink[x] else run + 1
        best = max(best, (run, x))
    return x0 + best[1] - best[0] / 2 if best[0] >= 0.3 * h else None
