"""Small raised numbers: the mark of a footnote, a power.

The recognizer reads a line in one go and says nothing about size or height, so article 93 with footnote 16 came out as
article 9316 ("ข้อ ๙๓๑๖"). The picture tells the two apart: a raised number is smaller than the letters of its line, hangs in
the upper half of it, and the paper under it is blank. Each such group is read on its own as well; it counts only if it
reads as a number there, and if what is left of a number before it is what that number reads as on its own.

In a line's text a raised number stands between `OPEN` and `CLOSE` until the page is put together; how it is written then is
in mdtext.py (`plain_text`, `marked_up`)."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .det import crop_quad
from .mdtext import CLOSE, OPEN, plain_text

_NUMBER = re.compile("[0-9]{1,3}|[๐-๙]{1,3}")
_QUOTED = re.compile("[\"'“”‘’]{1,2} ?([0-9]{1,3}|[๐-๙]{1,3})")       # a footnote mark after a closing quotation mark
_DIGIT = re.compile("[0-9๐-๙]")
_THAI_NUMBER = re.compile("[๐-๙]{1,3}")
_MISREAD = re.compile("[0-9๐-๙*\"'“”‘’`´°^•·.,]+")     # what a raised number is read as, other than itself
_SURE, _SURER = 0.85, 0.95                         # how sure a group must be read alone; where the line was read otherwise
_ABOVE = 0.5                                       # share of the letters' height that is blank under a raised number
_REACH = 1.3                                       # so many line heights beside a line belong to it if nothing is between


@dataclass
class Group:
    """Raised glyphs side by side, in pixels of the picture they were found in."""
    x0: float
    y0: float
    x1: float
    y1: float
    n: int
    before: float            # blank paper between it and the print on its left; inf where there is none
    after: float             # ... and on its right
    pieces: tuple[tuple[int, int], ...] = ()     # each glyph, from where to where

    @property
    def x(self) -> float:
        return (self.x0 + self.x1) / 2


def _letters(glyphs: list[tuple[int, int, int, int]]) -> tuple[float, float]:
    """Foot and height of the letters of a line: of all glyphs that stand on one level and have about one height, those
    with the most ink around them. A box can take in the marks of the line below, or half of the line above."""
    b = np.array([g for g in glyphs if g[3] - g[1] >= 8 and g[2] - g[0] < 3 * (g[3] - g[1])], np.float32).reshape(-1, 4)
    if len(b) < 2:
        return 0.0, 0.0
    foot, tall, size = b[:, 3], b[:, 3] - b[:, 1], (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    level = (np.abs(foot[:, None] - foot) <= 0.12 * tall[:, None]) & (tall >= 0.7 * tall[:, None]) & (tall <= 1.5 * tall[:, None])
    k = int(np.argmax(level @ size))
    if level[k].sum() < 2:
        return 0.0, 0.0
    return float(np.median(foot[level[k]])), float(np.median(tall[level[k]]))


def _next_to(glyphs: list[tuple[int, int, int, int]], left: float, right: float, foot: float, body: float) -> list[tuple[int, ...] | None]:
    """The nearest letter of the line on the left and on the right, no further off than three letters."""
    def stands(b) -> bool:                                           # not a vowel or a tone mark over a letter
        return not any(o[1] >= b[3] - 1 and o[1] < b[3] + 0.4 * body and o[3] - o[1] >= 0.5 * body
                       and min(b[2], o[2]) - max(b[0], o[0]) >= 0.5 * (b[2] - b[0]) for o in glyphs)
    tall = [b for b in glyphs if 0.7 * body <= b[3] - b[1] <= 2 * body and b[2] - b[0] <= 2 * body and abs(b[3] - foot) <= body]
    before = sorted((b for b in tall if b[2] <= left + 0.2 * body and left - b[2] <= 3 * body), key=lambda b: -b[2])
    after = sorted((b for b in tall if b[0] >= right - 0.2 * body and b[0] - right <= 3 * body), key=lambda b: b[0])
    return [next((b for b in side if stands(b)), None) for side in (before, after)]


def find_raised(crop: np.ndarray, x0: float, x1: float) -> tuple[float, list[Group]]:
    """The height of the letters of a line, and the raised groups in its picture and beside it. The line itself reaches
    from `x0` to `x1`; the rest is what stands next to it.

    A raised glyph ends at least `_ABOVE` of the height of the letters above their foot and has nothing under it, where a
    tone mark or a vowel has its letter. The digits of a group are a third to 85% as tall as the letters, or up to three
    quarters of the letter before them."""
    g = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop).astype(np.float32)
    H, W = g.shape
    depth = np.abs(g - np.median(g))
    ink = depth > max(25.0, 0.45 * float(np.percentile(depth, 98)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    glyphs = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, a in stats[1:] if a >= 8]
    foot, body = _letters([b for b in glyphs if b[0] >= x0 - 2 and b[2] <= x1 + 2 and b[1] > 0 and b[3] < H])
    if body < 8:
        return 0.0, []
    high = []                                                        # what hangs over blank paper
    for b in glyphs:
        h, w = b[3] - b[1], b[2] - b[0]
        if h < 0.33 * body or b[3] > foot - _ABOVE * body or b[1] > foot - 0.8 * body or b[3] < foot - 1.9 * body:
            continue
        inset = int(0.15 * w)
        under = ink[b[3] + 1:int(foot + 0.05 * body), b[0] + inset:max(b[0] + inset + 1, b[2] - inset)].any(0)
        if not len(under) or under.mean() <= 0.2:
            high.append(b)
    high.sort()
    runs: list[list[tuple[int, int, int, int]]] = []
    for b in high:
        if runs and b[0] - runs[-1][-1][2] <= 0.45 * body:
            runs[-1].append(b)
        else:
            runs.append([b])
    out = []
    for r in runs:
        size = [b[3] - b[1] for b in r]
        left, right, low = min(b[0] for b in r), max(b[2] for b in r), max(b[3] for b in r)
        before, after = _next_to(glyphs, left, right, foot, body)
        beside = 0.75 * (before[3] - before[1]) if before else 0.0   # 1, 2, 3 are taller than Thai letters: next to one, so is 10³
        # One odd piece and the whole group is out: a number short of a digit is worse than none.
        if (np.median(size) > max(0.85 * body, beside) or max(size) > max(body, beside) or min(b[1] for b in r) < max(1.0, foot - 2.1 * body)
                or not all(0.2 * h <= b[2] - b[0] <= 2.6 * h for b, h in zip(r, size))):
            continue
        # A line on curled paper climbs and falls: the letters next to the group have to stand below it as well.
        if any(near and near[3] - low < _ABOVE * body for near in (before, after)):
            continue
        rest = [b for b in glyphs if b not in r and b[3] - b[1] >= 0.33 * body and b[3] > foot - 1.2 * body and b[1] < foot]
        free = min((b[0] - right for b in rest if b[2] > right), default=np.inf)
        if free >= 0:                                                # else the curl of a broken "ไ", not a number
            out.append(Group(left, min(b[1] for b in r), right, low, len(r),
                             min((left - b[2] for b in rest if b[0] < left), default=np.inf), free, tuple((b[0], b[2]) for b in r)))
    return body, out


def place_of(text: str, places: list[tuple[str, float]], group: Group, number: str, body: float, sure: bool) -> tuple[int, int] | None:
    """Which part of `text`, from where to where, is the raised `number`. None if something else was read in that place.

    `places`: the pieces of the text, each with its middle in the picture. `sure`: the number may also replace a sign or
    other digits read there, or go in where nothing was read (an empty part)."""
    ends = [int(e) for e in np.cumsum([len(p) for p, _ in places])]
    starts, middle = [e - len(p) for e, (p, _) in zip(ends, places)], [x for _, x in places]
    digits = lambda at: at + len(re.match("[0-9๐-๙]*", text[at:])[0])
    best = None
    for a in starts:                                                 # the number as it was read, nearest to the group
        if text.startswith(number, a):
            off = abs(float(np.mean([x for s, x in zip(starts, middle) if a <= s < a + len(number)])) - group.x)
            if off <= 0.8 * body and (best is None or off < best[0]):
                best = off, a
    if best is not None:
        a, b = best[1], best[1] + len(number)
        end = digits(b)
        if end == b:
            return a, b
        if text[a:end].endswith(number):                             # "๑๑๑": the last one is the raised one
            return end - len(number), end
        return (a, end) if end == b + 1 and group.after >= 0.3 * body else None     # a digit read twice: blank paper there
    if not sure:
        return None
    near = [k for k, (p, x) in enumerate(places) if p.strip() and group.x0 - 0.15 * body <= x <= group.x1 + 0.15 * body]
    if near:
        a, b = starts[near[0]], ends[near[-1]]
        if not _MISREAD.fullmatch(text[a:b]):
            return None
        if _DIGIT.search(text[a:b]):                                 # other digits, or fewer of them
            b = digits(b)
            return (a, b) if re.fullmatch("[0-9๐-๙]+", text[a:b]) and b - a <= len(number) else None
        return a, b
    a = next((s for s, x in zip(starts, middle) if x > group.x), len(text))
    a = len(text[:a].rstrip())                                       # nothing was read there: it stands by the word before it
    return a, a


def _frame(line: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    q = np.asarray(line.get("_read_poly", line["poly"]), np.float32)
    w, h = float(np.linalg.norm(q[1] - q[0])), float(np.linalg.norm(q[3] - q[0]))
    return q, (q[1] - q[0]) / max(w, 1e-6), (q[3] - q[0]) / max(h, 1e-6), w, h


def mark_raised(img: np.ndarray, lines: list[dict], rec, log: list[dict] | None = None) -> list[dict]:
    """Set the raised numbers of a page apart from the text they are glued to.

    One in a box of its own joins the line it stands by, and one that no box holds is added to it. `rec` is the recognizer
    (`read_alone`, `places`). What was found goes to `log`, for the audit."""
    found = []                                                       # (line, frame, body, group, its middle on the page)
    for i, l in enumerate(lines):
        q, along, down, w, h = _frame(l)
        if l.get("_flipped") or h < 8 or w < 1.2 * h or len(l["text"].strip()) < 2 or _NUMBER.fullmatch(l["text"].strip()):
            continue
        side, over = _REACH * h, 0.25 * h
        wide = np.float32([q[0] - along * side - down * over, q[1] + along * side - down * over, q[2] + along * side, q[3] - along * side])
        crop = crop_quad(img, wide, allow_rot90=False)
        body, groups = find_raised(crop, side, side + w)
        for g in groups:
            at = q[0] + along * (g.x - side) + down * ((g.y0 + g.y1) / 2 - over)
            found.append(dict(line=i, crop=crop, side=side, over=over, w=w, h=h, body=body, group=g, at=at, along=along, down=down))
    if not found:
        return lines
    read = rec.read_alone([_cut(f["crop"], f["group"]) for f in found], upright=True)
    slant = [k for k, f in enumerate(found) if abs(f["along"][1]) > 0.03]      # a short box may be tilted by the mark itself
    for k, level in zip(slant, rec.read_alone([_cut_level(img, found[k]) for k in slant], upright=True) if slant else ()):
        read[k] = max(read[k], level, key=lambda t: t[2])
    todo = []
    for f, (text, _, sure) in zip(found, read):
        text, g, body = text.strip(), f["group"], f["body"]
        if (m := _QUOTED.fullmatch(text)) and len(g.pieces) > len(m[1]):       # the last glyphs are the number
            text, own = m[1], g.pieces[-len(m[1]):]
            f["group"] = g = replace(g, x0=own[0][0], n=len(own), before=own[0][0] - g.pieces[-len(own) - 1][1])
        if sure < _SURE or not _NUMBER.fullmatch(text) or abs(len(text) - g.n) > 1:
            continue
        f.update(number=text, sure=sure, holder=None)
        x = g.x - f["side"]
        if -0.1 * f["h"] <= x <= f["w"] + 0.1 * f["h"]:
            f["rank"] = 0, 0.0
        else:                                                        # beside the line: the box that holds it, if any
            gap = g.before if x > 0 else g.after
            if gap > (0.6 if x > 0 else 1.2) * body:
                continue
            boxes = [j for j, o in enumerate(lines) if j != f["line"] and _holds(o, f["at"])]
            alone = [j for j in boxes if len(lines[j]["text"].strip()) <= 3 and _MISREAD.fullmatch(lines[j]["text"].strip())]
            if len(boxes) > len(alone) or not _THAI_NUMBER.fullmatch(text) or sure < _SURER:
                continue
            if alone and _THAI_NUMBER.fullmatch(own := lines[alone[0]]["text"].strip()) and own != text:
                continue
            f["holder"], f["rank"] = (alone[0] if alone else None), (1 if x > 0 else 2, gap)
        todo.append(f)
    todo.sort(key=lambda f: f["rank"])
    drop: set[int] = set()
    done: list[tuple[np.ndarray, float]] = []
    edits: dict[int, list[tuple[int, int, str]]] = {}                # line -> (from, to, number), all in the text as it was read
    for f in todo:
        i, where = f["line"], f["rank"][0]
        if i in drop or any(np.linalg.norm(f["at"] - at) < 0.5 * size for at, size in done):
            continue
        part = _part_of_line(img, lines[i], f, rec) if where == 0 else _end_of_line(img, lines[i], f, rec) if where == 1 else (0, 0)
        if part and lines[i]["text"][slice(*part)] != f["number"] and not _seen_again(f, rec, at_start=part[0] == 0):
            continue
        if part is None or any(part[0] < b and a < part[1] for a, b, _ in edits.get(i, ())):
            continue
        edits.setdefault(i, []).append((*part, f["number"]))
        done.append((f["at"], f["body"]))
        if where:
            _reach_to(lines[i], f)
        if f["holder"] is not None:
            drop.add(f["holder"])
    for i, parts in edits.items():
        l = lines[i]
        was = text = l["text"]
        for a, b, number in sorted(parts, reverse=True):
            text = text[:a] + OPEN + number + CLOSE + ("" if a or b else " ") + text[b:]
        l["text"] = text
        if log is not None:
            log.append({"from": was, "to": plain_text(text), "bbox": l["bbox"], "numbers": [n for *_, n in sorted(parts)],
                        "conf": float(l.get("char_confidence", 0.0))})
    return [l for i, l in enumerate(lines) if i not in drop]


def _cut(crop: np.ndarray, g: Group) -> np.ndarray:
    pad = 0.3 * (g.y1 - g.y0)
    return crop[max(0, int(g.y0 - pad)):int(g.y1 + pad) + 1, max(0, int(g.x0 - pad)):int(g.x1 + pad) + 1]


def _cut_level(img: np.ndarray, f: dict) -> np.ndarray:
    """The same piece as it lies on the page, whatever the slope of the line's box."""
    g, half = f["group"], ((f["group"].x1 - f["group"].x0) / 2, (f["group"].y1 - f["group"].y0) / 2)
    x, y = (abs(f["along"][k]) * half[0] + abs(f["down"][k]) * half[1] for k in (0, 1))
    return _cut(img, replace(g, x0=max(0.0, f["at"][0] - x), y0=max(0.0, f["at"][1] - y), x1=f["at"][0] + x, y1=f["at"][1] + y))


def _holds(l: dict, p: np.ndarray) -> bool:
    """Whether the point stands in the line. The lowest part of its box may reach into the line below."""
    q, along, down, w, h = _frame(l)
    return 0 <= float((p - q[0]) @ along) <= w and 0 <= float((p - q[0]) @ down) <= 0.75 * h


def _part_of_line(img: np.ndarray, l: dict, f: dict, rec) -> tuple[int, int] | None:
    """The part of the line's text that is the raised number `f`, or None."""
    g, side, body, text = f["group"], f["side"], f["body"], l["text"]
    places = rec.places(crop_quad(img, _frame(l)[0], allow_rot90=False), text)
    if places is None:
        return None
    here = Group(g.x0 - side, g.y0, g.x1 - side, g.y1, g.n, g.before, g.after)
    part = place_of(text, places, here, f["number"], body, f["sure"] >= _SURER and bool(_THAI_NUMBER.fullmatch(f["number"])))
    left = re.search("[0-9๐-๙]*$", text[:part[0]])[0] if part else ""
    if left:                       # the number before it, read without the raised one, must be what is left of it
        x0 = max(0, int(g.x0 - (len(left) + 2.5) * body))
        alone = rec.read_alone([f["crop"][int(0.5 * f["over"]):, x0:int(g.x0)]], upright=True)[0][0]
        if re.search("[0-9๐-๙]*$", alone.strip())[0][-len(left):] != left:
            return None
    return part


def _end_of_line(img: np.ndarray, l: dict, f: dict, rec) -> tuple[int, int]:
    """Where a raised number to the right of the line goes: after its text, or in place of the sign that the piece of it
    inside the line's box was read as."""
    end, x0 = len(l["text"].rstrip()), f["group"].x0 - f["side"]
    if x0 < f["w"] and end > 1 and _MISREAD.fullmatch(sign := l["text"][end - 1]) and not _DIGIT.match(sign):
        places = rec.places(crop_quad(img, _frame(l)[0], allow_rot90=False), l["text"][:end])
        if places and places[-1][0] == sign and places[-1][1] >= x0 - 0.1 * f["body"]:
            return end - 1, end
    return end, end


def _seen_again(f: dict, rec, at_start: bool) -> bool:
    """Whether to believe in a number that the line was read without. One of the size that raised numbers are printed in, yes.
    A smaller one may be a loose stroke of handwriting: it has to be read again together with the letters before it, or
    after it `at_start`."""
    g, body = f["group"], f["body"]
    near = lambda gap: min(0.3 * body, 0.5 * gap)
    if 0.45 * body <= g.y1 - g.y0:              # as large as a raised number is set in print
        return True
    x0, x1 = (g.x0 - near(g.before), g.x1 + 4 * body) if at_start else (g.x0 - 3.5 * body, g.x1 + near(g.after))
    text = rec.read_alone([f["crop"][:, max(0, int(x0)):int(x1) + 1]], upright=True)[0][0].strip()
    return bool(re.match(f["number"] + "(?![0-9๐-๙])", text)) if at_start else text.endswith(f["number"])


def _reach_to(l: dict, f: dict) -> None:
    """Let the line's box take in a raised number beside it."""
    g, b = f["group"], list(l["bbox"])
    poly = np.asarray(l["poly"], np.float32)
    l.setdefault("_read_poly", l["poly"])
    x0, x1 = g.x0 - f["side"], g.x1 - f["side"]
    if x0 > 0:
        poly[1:3] += f["along"] * max(0.0, x1 - f["w"])
    else:
        poly[[0, 3]] += f["along"] * min(0.0, x0)
    l["poly"] = poly.tolist()
    l["bbox"] = [min(b[0], float(poly[:, 0].min())), b[1], max(b[2], float(poly[:, 0].max())), b[3]]
