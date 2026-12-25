"""A phrase printed in pale ink all over the page, behind the text: the owner's name on every page of a law from the Council
of State.

Its copies come out as lines of their own, stuck to the ends of real lines, and mixed into them where the two cross
("หมวด ๑" was read as "สำนักงานครหมวด'ดารกฤษฎีกา"). Cutting the words out of the text cannot repair the last kind, so the
phrase is taken out of the picture and the page is read again. All copies look the same: one that stands clear shows where
the others are, also under print, and only its strokes are taken out. Other pale print stays."""
from __future__ import annotations

import difflib
import re
import statistics
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from .cleanup import _contrast, _leave_out

_LETTER = re.compile("[ก-ฮA-Za-z]")
FAINT = 0.25                 # of the contrast of the page's other lines: what is at least this dark is print


@dataclass
class Watermark:
    text: str
    sample: list[float]      # the box of a copy that stands clear
    places: list[list[float]]     # every copy found in the picture, also under print
    crossed: int             # how many of them have print running over them
    page: float              # the contrast of the page's other lines


def _word(line: dict) -> str:
    return "".join(line["text"].split())


def _part_of(text: str, phrase: str) -> bool:
    """Is `text` the phrase, a piece of it, or a slightly misread copy of one?"""
    if len(text) >= 2 and text in phrase:
        return True
    same = sum(m.size for m in difflib.SequenceMatcher(None, text, phrase, autojunk=False).get_matching_blocks())
    return len(text) >= 5 and same >= 0.75 * len(text)


def pale_phrase(img: np.ndarray, lines: list[dict], least: int = 3) -> tuple[str, list[dict], float] | None:
    """The phrase of five letters or more that at least `least` lines in pale ink say, those lines, and the contrast of the
    rest of the page. Shorter marks are the business of `cleanup.drop_background`."""
    words = [_word(l) for l in lines]
    repeated = [p for p, n in Counter(words).most_common() if n >= least and len(_LETTER.findall(p)) >= 5]
    if not repeated:
        return None
    contrast = [_contrast(img, l["bbox"]) for l in lines]
    for phrase in repeated:
        rest = [c for l, w, c in zip(lines, words, contrast) if len(w) >= 4 and l["char_confidence"] >= 0.8 and not _part_of(w, phrase)]
        page = statistics.median(rest) if rest else 0.0
        copies = [l for l, w, c in zip(lines, words, contrast) if w == phrase and c < FAINT * page]
        if len(copies) >= least:
            return phrase, copies, page
    return None


def _taken(img: np.ndarray, stroke: int) -> tuple[np.ndarray, np.ndarray]:
    """The paper, and how much darker the page is than its paper at each point, in the colour where that is most."""
    paper = cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (stroke, stroke)))
    less = cv2.subtract(paper, img)
    return paper, (less if less.ndim == 2 else less.max(-1)).astype(np.float32)


def lift_watermark(img: np.ndarray, lines: list[dict], repeats: int = 8, crossed: int = 2) -> tuple[np.ndarray, Watermark | None]:
    """The page without its watermark, and what was taken out.

    Pale print stays: hints in the fields of a form and grey words in a table are repeated too, but they stand beside their
    label and nothing is printed over them. A watermark has at least `repeats` copies in three rows or more, most of them
    beside no line of print, and print runs over `crossed` of them, or they are four times as many as the other lines."""
    found = pale_phrase(img, lines)
    if found is None:
        return img, None
    phrase, copies, page = found
    height = int(statistics.median(l["bbox"][3] - l["bbox"][1] for l in copies))
    paper, taken = _taken(img, max(5, height | 1))
    cut = lambda b: taken[max(0, int(b[1])):int(b[3]) + 1, max(0, int(b[0])):int(b[2]) + 1]
    ink = statistics.median(float(np.percentile(cut(l["bbox"]), 97)) for l in copies)
    pale = 1.3 * ink + 4                                     # darker than this is print over the phrase
    clear = [l for l in copies if ink >= 4 and np.percentile(cut(l["bbox"]), 97) > 0.6 * ink and np.percentile(cut(l["bbox"]), 99.9) <= pale]
    if not clear:
        return img, None
    sample = max(clear, key=lambda l: l["char_confidence"])
    look = cut(sample["bbox"])
    ys, xs = np.nonzero(look > 0.5 * ink)
    look = look[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    places, over = _find(taken, look, ink, pale)
    rows: list[float] = []
    for _, y in sorted(places, key=lambda p: p[1]):
        if not rows or y - rows[-1] > 0.5 * look.shape[0]:
            rows.append(y)
    h, w = look.shape
    others = [l["bbox"] for l in lines if not _part_of(_word(l), phrase)]
    beside = sum(any(abs(2 * y + h - b[1] - b[3]) <= 0.3 * (b[3] - b[1]) and (x + w <= b[0] or x >= b[2]) for b in others) for x, y in places)
    if len(places) < repeats or len(rows) < 3 or 2 * beside >= len(places) or over < crossed and len(places) < 4 * len(others):
        return img, None
    strokes = np.zeros(taken.shape, np.uint8)
    mark = cv2.dilate(np.pad((look > max(2.0, 0.08 * ink)).astype(np.uint8), 2), np.ones((3, 3), np.uint8))
    for x, y in places:
        y0, x0 = max(0, y - 2), max(0, x - 2)
        part = strokes[y0:y + h + 2, x0:x + w + 2]
        part |= mark[y0 - y + 2:, x0 - x + 2:][:part.shape[0], :part.shape[1]]
    out = img.copy()
    gone = (strokes > 0) & (taken <= pale)
    out[gone] = paper[gone]
    boxes = [[float(x), float(y), float(x + w), float(y + h)] for x, y in places]
    return out, Watermark(phrase, list(sample["bbox"]), boxes, over, page)


def _find(taken: np.ndarray, look: np.ndarray, ink: float, pale: float) -> tuple[list[tuple[int, int]], int]:
    """Where the phrase stands in the picture, and how many of these places have print over it.

    Print counts as ink of the phrase, so a copy under a line of text is found too: every stroke of it must be there or under
    print, and a third of them must be seen. Of those not under print three in five are pale just where they should be;
    the soft edges of dense print, which may be as pale, have fewer there. What speaks for a watermark needs three in four."""
    h, w = look.shape
    if taken.shape[0] < h or taken.shape[1] < w:
        return [], 0
    flat = np.minimum(taken, ink)
    strokes = look > 0.6 * ink
    share = lambda mask: cv2.matchTemplate(mask.astype(np.float32), strokes.astype(np.float32), cv2.TM_CCORR) / strokes.sum()
    there = cv2.dilate(flat, np.ones((3, 3), np.uint8)) > 0.5 * ink      # copies are set to fractions of a pixel
    bare = taken <= pale
    open_ = share(bare)
    exact = share(bare & (flat > 0.5 * ink)) / np.maximum(open_, 1e-3)
    alike = cv2.matchTemplate(flat, np.minimum(look, ink), cv2.TM_CCOEFF_NORMED)
    alike[(share(there) < 0.9) | (share(there & bare) < 0.33) | (exact < 0.6)] = -1
    places, over = [], 0
    while True:
        _, best, _, (x, y) = cv2.minMaxLoc(alike)
        if best < 0.35:
            return places, over
        places.append((x, y))
        over += bool(open_[y, x] <= 0.98 and exact[y, x] >= 0.75)
        alike[max(0, y - h // 2):y + h // 2 + 1, max(0, x - w // 2):x + w // 2 + 1] = -1


def put_back(img: np.ndarray, first: list[dict], lines: list[dict], mark: Watermark) -> list[dict]:
    """The lines of the second reading, with what the first read surely where the watermark does not touch it.

    The picture has not changed there, but the detector boxes small print one time and not the next, or together with its
    neighbour: "ข้อ ๙๐" and the raised "๑๕" of a footnote became "ข้อ ๙๐๑". A line of the first reading that has no box now is
    put back, and a line of the second that is less sure than the lines it is made of gives way to them."""
    def shared(a: list[float], b: list[float]) -> float:
        return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))

    def clear(b: list[float]) -> bool:
        return not any(shared(b, p) for p in mark.places)

    def surer(l: dict) -> list[dict]:
        """The lines of the first reading that stand where `l` does, if they are surer than it and leave none of it out."""
        b = l["bbox"]
        inside = [o for o in seen if shared(o["bbox"], b) >= 0.3 * shared(o["bbox"], o["bbox"])]
        if not inside or not clear(b) or min(o["char_confidence"] for o in inside) <= l["char_confidence"]:
            return []
        covered = np.zeros(int(b[2] - b[0]) + 1, bool)
        for o in inside:
            covered[max(0, int(o["bbox"][0] - b[0])):max(0, int(o["bbox"][2] - b[0]) + 1)] = True
        return inside if covered.mean() >= 0.8 else []

    seen = [l for l in first if clear(l["bbox"]) and _contrast(img, l["bbox"]) >= FAINT * mark.page]
    kept, better = [], set()
    for l in lines:
        instead = surer(l)
        better.update(id(o) for o in instead)
        if not instead:
            kept.append(l)
    return kept + [l for l in seen if (l["char_confidence"] >= 0.9 or id(l) in better)
                   and sum(shared(l["bbox"], o["bbox"]) for o in kept) < 0.5 * shared(l["bbox"], l["bbox"])]


def drop_copies(img: np.ndarray, lines: list[dict], mark: Watermark, log: list[dict] | None = None) -> list[dict]:
    """Leave out pale lines that still say the phrase or a piece of it: copies cut off by the edge of the page."""
    drop = {i for i, l in enumerate(lines) if _part_of(_word(l), mark.text) and _contrast(img, l["bbox"]) < FAINT * mark.page}
    return _leave_out(lines, drop, log)
