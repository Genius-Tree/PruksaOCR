"""Dotted blanks of a form: the detector passes over them, or the recognizer gives two or three dots for a row of forty.

What is left out then is where the form is to be filled in: "วันที่ .......... เดือน ...................." comes back as
"วันที่ เดือน". The dots are small, round and evenly spaced, so they are found and counted in the picture. Only dots are ever
added, taken away or counted here: every letter, digit and sign that was read stays as it was read."""
from __future__ import annotations

import difflib
import re

import cv2
import numpy as np

from .det import crop_quad

_DOTS_RE = re.compile(r"[.…·․‥\s]+")
_FILLED = 1.0          # so many clear rows for each one with text on it still count as the rules of a filled-in form
_ROOM = 0.43            # less than this (in line heights) between a text and the dots under it: a rule, no room to write
_FOOT = 0.55            # full stops stand in the lower part of the line they belong to
_LEADING_RE = re.compile(r"^(?:\s*[.…·][.…·\s]+|[.…·\s]+(?!\d))")      # a single dot before a digit may be a decimal point
_WORD_RE = re.compile(r"[^\W_]")
_DOT_JUNK = frozenset("-–—_~=*^`'\"")      # what else a row of dots is read as
_HYPHEN_RE = re.compile(r"[A-Za-z0-9๐-๙][-–](?![-–—_~=*^`'\"])")      # not a row of dots read as dashes
_SLASH_SEP_RE = re.compile(r"[A-Za-z0-9๐-๙]/")
_POINT_RE = re.compile(r"\.\d{1,2}(?![\d,])")      # .50, but not the last dot of a blank before 1,250 or 2567
_TINT = 30             # so many dots in a square of one line height are a tint
_MOST_SPECKS = 20000   # dot-like specks in a picture: with more it is grain, not print
# Dots at the end of a word that belong to the blank after it. One dot may close an abbreviation ("พ.ศ.", "โทร."), but
# not a word with a vowel or a tone mark above it ("วันที่.").
_TRAILING_RE = re.compile(r"\s*[.…·]{2,}$|\s+[.…·]$|(?<=[\u0e31\u0e34-\u0e3a\u0e47-\u0e4e])[.…·]$|(?<=[\u0e31\u0e34-\u0e3a\u0e47-\u0e4e][ก-ฮะาำ])[.…·]$|^[.…·]+$")


def find_dot_rows(img: np.ndarray, height: float, least: int = 5, widest: float = 0.26, text=()) -> list[tuple[float, float, float, int, float]]:
    """Rows of evenly spaced dots as (x0, y, x1, count, step), left to right. `height`: height of a line of text here;
    `widest`: the longest step between two dots of a blank, as a share of it; `text`: boxes of the lines of text. In a
    picture with many more specks beside the text than there are dots in rows, some specks form a row by chance."""
    if height < 14 or min(img.shape[:2]) < 8:
        return []
    k = min(1.0, 56.0 / height)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if k < 1.0:
        g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h = height * k
    if np.median(g[:: max(1, g.shape[0] // 200), :: max(1, g.shape[1] // 200)]) < 110:
        g = 255 - g
    w = int(h) | 1
    # The grain of a photo is no ink: on clean paper it is 0.
    grain = float(np.median(cv2.absdiff(g, cv2.medianBlur(g, 3))[::7, ::7]))
    ink = (g.astype(np.int16) < cv2.blur(g, (w, w), borderType=cv2.BORDER_REPLICATE).astype(np.int16) - max(22.0, 6.5 * grain)).astype(np.uint8)
    n, _, st, ce = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n < least + 1:
        return []
    st, ce = st[1:], ce[1:]
    bw, bh, area = st[:, 2], st[:, 3], st[:, 4]
    dot = (np.maximum(bw, bh) <= max(3, 0.2 * h)) & (np.maximum(bw, bh) <= 2.0 * np.minimum(bw, bh) + 1) & (area >= 0.45 * bw * bh)
    p, size = ce[dot].astype(np.float64), np.maximum(bw, bh)[dot]
    # Many dots all around are a tint: a grey box of a black-and-white scan. A row of dots has 13 at most in the window.
    at = np.zeros(g.shape, np.float32)
    at[p[:, 1].astype(int), p[:, 0].astype(int)] = 1.0
    sole = cv2.boxFilter(at, -1, (w, w), normalize=False, borderType=cv2.BORDER_CONSTANT)[p[:, 1].astype(int), p[:, 0].astype(int)] <= _TINT
    p, size = p[sole], size[sole]
    if not least <= len(p) <= _MOST_SPECKS:
        return []
    p, size = p[(o := np.argsort(p[:, 0], kind="stable"))], size[o]
    # The next dot of a row stands a short step to the right, at the same height.
    nxt = np.full(len(p), -1)
    reach, slack = 0.75 * h, max(1.0, 0.05 * h)
    ends = np.searchsorted(p[:, 0], p[:, 0] + reach, side="right")
    for i in range(len(p)):
        c = np.arange(i + 1, ends[i])
        c = c[(np.abs(p[c, 1] - p[i, 1]) <= slack) & (p[c, 0] - p[i, 0] >= 1.5)]
        if len(c):
            nxt[i] = c[0]
    rows, seen = [], np.zeros(len(p), bool)
    for i in range(len(p)):
        if seen[i]:
            continue
        chain, j = [], i
        while j >= 0 and not seen[j]:
            seen[j] = True
            chain.append(j)
            j = nxt[j]
        if len(chain) < least:
            continue
        x, gaps = p[chain, 0], np.diff(p[chain, 0])
        step = float(np.median(gaps))
        # Finer than any full stop is set: a drawn rule. Wider than any: a dotted line of a drawing or squared paper.
        if not 0.08 * h <= step <= widest * h:
            continue
        start = 0
        for m in range(len(gaps) + 1):
            if m < len(gaps) and 0.6 * step <= gaps[m] <= 1.5 * step:
                continue
            part = chain[start:m + 1]
            start = m + 1
            if len(part) < least:
                continue
            d = np.diff(p[part, 0])
            if np.std(d) > 0.25 * np.mean(d) or np.std(size[part]) > 0.35 * np.mean(size[part]) + 0.5:
                continue
            rows.append([p[part[0], 0], float(np.mean(p[part, 1])), p[part[-1], 0], len(part), float(np.mean(d))])
    if len(text):
        beside = np.ones(g.shape, bool)
        for a, b, c, d in text:
            beside[max(0, int(b * k - 0.3 * h)):int(d * k + 0.3 * h) + 1, max(0, int(a * k - 0.3 * h)):int(c * k + 0.3 * h) + 1] = False
        loose = int(beside[p[:, 1].astype(int), p[:, 0].astype(int)].sum())
        if loose > 200 + 3 * sum(r[3] for r in rows):
            return []
    # A dot that touches a letter or was lost in the scan leaves a hole of one or two steps, with nothing written in it.
    empty = lambda q, r: ink[max(0, int(q[1] - 0.7 * h)):max(1, int(q[1] - 0.1 * h)), int(q[2] + 0.4 * q[4]):max(int(q[2] + 0.4 * q[4]) + 1, int(r[0] - 0.4 * q[4]))].sum() <= 2
    rows.sort(key=lambda r: (round(r[1] / (0.2 * h)), r[0]))
    out: list[list[float]] = []
    for r in rows:
        q = out[-1] if out else None
        if q and abs(q[1] - r[1]) <= 2 * slack and 0 < r[0] - q[2] <= 3.4 * q[4] and abs(q[4] - r[4]) <= 0.2 * q[4] and empty(q, r):
            q[3] += r[3] + max(0, round((r[0] - q[2]) / q[4]) - 1)
            q[2] = r[2]
        else:
            out.append(r)
    # Rows of dots one under another, closer than lines of text can stand, are a tint or a pattern.
    y = np.array([r[1] for r in out])
    keep = [r for i, r in enumerate(out)
            if not any(j != i and 1.0 < abs(y[j] - r[1]) < 0.55 * h and min(r[2], out[j][2]) > max(r[0], out[j][0]) for j in range(len(out)))]
    # With something printed or written on it the row is a rule under that text, not a blank.
    # What sticks out of it beside the text belongs to the same rule.
    under = [r for r in keep if _share_written(ink, r, h) > 0.15 or _stands_on(ink, r, h) or _runs_on(ink, r, keep, h)]
    keep = [r for r in keep if r not in under]
    # A form that has been filled in has text on most of its rules; the rest of them, set alike, are no blanks either.
    if len(under) >= 3:
        step = float(np.median([r[4] for r in under]))
        alike = [r for r in keep if abs(r[4] - step) <= 0.05 * step]
        if len(alike) <= _FILLED * len(under):
            under += alike
            keep = [r for r in keep if r not in alike]
    grown = True
    while grown and under:
        more = [r for r in keep if any(abs(r[1] - u[1]) <= 3 * slack and max(r[0] - u[2], u[0] - r[2]) <= 4 * h for u in under)]
        grown = bool(more)
        under += more
        keep = [r for r in keep if r not in more]
    return [(r[0] / k, r[1] / k, r[2] / k, int(r[3]), r[4] / k) for r in keep]


def _share_written(ink, row, h) -> float:
    x0, y, x1 = row[:3]
    band = ink[max(0, int(y - 0.55 * h)):max(1, int(y - 0.14 * h)), int(x0):int(x1) + 1]
    return float(band.any(axis=0).mean()) if band.size else 0.0


def _stands_on(ink, row, h) -> bool:
    """Whether the text next to the dots stands above them, as on a ruled line, and not on the same foot as the dots."""
    x0, y, x1 = row[:3]
    for a, b in ((x0 - 3.0 * h, x0 - 0.25 * h), (x1 + 0.25 * h, x1 + 3.0 * h)):
        side = ink[max(0, int(y - 0.6 * h)):int(y) + 1, max(0, int(a)):max(0, int(b))]
        if side.shape[0] < int(0.5 * h) or side.shape[1] < 2 * h:
            continue
        fill = side.mean(axis=1)
        body = float(np.median(fill[: max(1, int(0.35 * h))]))
        foot = fill[-1 - max(3, round(0.14 * h)): -1 - max(1, round(0.045 * h))]
        if body > 0.08 and len(foot) and float(foot.min()) < 0.3 * body:
            return True
    return False


def _runs_on(ink, row, rows, h) -> bool:
    """Whether the dots go on under the text beside them: a rule that has been written on, not a blank."""
    x0, y, x1, _, step = row
    y0, y1 = max(0, int(y) - 1), int(y) + 2
    reach = min(24, int(3.0 * h / step))
    for end, way in ((x0, -1), (x1, 1)):
        at = np.round(end + way * step * np.arange(1, reach + 1)).astype(int)
        at = at[(at >= 1) & (at < ink.shape[1] - 1)]
        for r in rows:                                                 # the next blank of the line is not under a text
            if abs(r[1] - y) <= 0.15 * h:
                at = at[(at < r[0] - step) | (at > r[2] + step)]
        if len(at) < 8:
            continue
        above = ink[max(0, int(y - 0.55 * h)):max(1, int(y - 0.14 * h)), at.min():at.max() + 1]
        if not above.size or above.any(axis=0).mean() < 0.3:          # nothing is written there
            continue
        foot = ink[y0:y1].any(axis=0)
        between = np.clip(np.round(at + 0.5 * step).astype(int), 1, ink.shape[1] - 2)
        # The foot of an upright stroke has ink right above it; of the dots of a rule at least some have none.
        free = foot & ~ink[max(0, int(y - 0.18 * h)):max(1, int(y - 0.11 * h) + 1)].any(axis=0)
        if any(foot[at + d].mean() >= 0.85 and foot[between + d].mean() <= foot[at + d].mean() - 0.3 and free[at + d].mean() > 0.25 for d in (-1, 0, 1)):
            return True
    return False


def _letters(text: str) -> str:
    return _DOTS_RE.sub("", text)


def _within(line: dict, x0: float, y: float, x1: float) -> bool:
    a, b, c, d = line["bbox"]
    return b + _FOOT * (d - b) <= y <= d + 0.1 * (d - b) and min(x1, c) - max(x0, a) > 0.5 * (x1 - x0)


def add_dotted_blanks(img: np.ndarray, lines: list[dict], read, tables=()) -> list[dict]:
    """Put the dotted blanks back. `read(crops)` gives [(text, confidence)]; it is asked only for lines with a blank inside.

    A blank beside a line becomes part of it, so that the order of reading stays what it was; one with no line on its row
    becomes a line of its own, unless a text stands so close above it that there is no room to write: then it is the rule
    under that text. In a table a row of dots over half its width is the rule between two rows, and a blank belongs to a
    word only when it follows it closely: across a gap it stands in the next cell."""
    heights = [l["bbox"][3] - l["bbox"][1] for l in lines if len(l["text"].strip()) >= 3 and l["bbox"][2] - l["bbox"][0] > l["bbox"][3] - l["bbox"][1]]
    if not heights:
        return lines
    med = float(np.median(heights))

    def table_of(r):
        return next((t["bbox"] for t in tables if t["bbox"][0] <= (r[0] + r[2]) / 2 <= t["bbox"][2] and t["bbox"][1] <= r[1] <= t["bbox"][3]), None)

    rows = [r for r in find_dot_rows(img, med, text=[l["bbox"] for l in lines]) if (t := table_of(r)) is None or r[2] - r[0] <= 0.5 * (t[2] - t[0])]
    if not rows:
        return lines
    wide = max(l["bbox"][2] for l in lines) - min(l["bbox"][0] for l in lines)
    out = [dict(l) for l in lines]
    inside: dict[int, list] = {}
    beside = []
    for r in rows:
        hit = next((i for i, l in enumerate(out) if _within(l, r[0], r[1], r[2])), None)
        if hit is None:
            beside.append(r)
        elif not out[hit].get("_flipped"):
            inside.setdefault(hit, []).append(r)
    _fill_inside(img, out, inside, read)
    new, joined, filled = [], bool(inside), set()             # filled: lines that have been given a blank already
    for r in beside:
        x0, y, x1, n, step = r
        in_table = table_of(r) is not None
        near = (0.6 if in_table else 2.0) * med
        # The box of a single digit fits it closely, so the dots may stand under it.
        row = [l for l in out if l["bbox"][1] + _FOOT * (l["bbox"][3] - l["bbox"][1]) <= y
               and y <= max(l["bbox"][3] + 0.1 * (l["bbox"][3] - l["bbox"][1]), (l["bbox"][1] + l["bbox"][3]) / 2 + 0.6 * med) and l["bbox"][3] - l["bbox"][1] <= 2.2 * med]
        left = max((l for l in row if l["bbox"][0] < x0 and l["bbox"][2] <= x0 + 6 * step + 0.3 * med), key=lambda l: l["bbox"][2], default=None)
        right = min((l for l in row if l["bbox"][2] > x1 and l["bbox"][0] >= x1 - 6 * step - 0.3 * med), key=lambda l: l["bbox"][0], default=None)
        dots = "." * n
        # The first or last dots were read with the words, or boxed by themselves.
        for l in row:
            if id(l) not in filled and (l is not left and abs(l["bbox"][0] - x1) <= 1.2 * med or l["bbox"][0] >= x0 - med and l["bbox"][2] <= x1 + med):
                text = _LEADING_RE.sub("", l["text"])
                if text != l["text"]:
                    l["text"] = text
                    if text and l["bbox"][0] < x1 < l["bbox"][2]:
                        _move_edges(l, x1, l["bbox"][2])
        if left is not None and not left["text"]:
            left = None
        if left is not None and x0 - left["bbox"][2] <= near:
            text = left["text"] if id(left) in filled else _TRAILING_RE.sub("", left["text"].rstrip())
            left["text"] = (text + " " + dots).strip()
            # only up to the next box of the row: two that overlap would be taken for two rows
            end = min([x1] + [l["bbox"][0] for l in row if l is not left and l["text"] and l["bbox"][0] > left["bbox"][2]])
            _move_edges(left, left["bbox"][0], max(end, left["bbox"][2]))
            filled.add(id(left))
            joined = True
        elif right is not None and right["bbox"][0] - x1 <= near:
            right["text"] = dots + " " + right["text"]
            _move_edges(right, min(x0, right["bbox"][0]), right["bbox"][2])
            filled.add(id(right))
            joined = True
        elif in_table or x1 - x0 >= 0.5 * wide:                   # a row to write on; a short one by itself is an ornament
            # as high as the words on its row, so that whoever sorts by the upper edge finds them on one row
            mate = min(row, key=lambda l: max(l["bbox"][0] - x1, x0 - l["bbox"][2]), default=None)
            top, foot = (mate["bbox"][1], mate["bbox"][3]) if mate is not None else (y - 0.7 * med, y + 0.2 * med)
            box = [float(x0), float(top), float(x1), float(foot)]
            blank = dict(text=dots, bbox=box, poly=[[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]],
                         confidence=0.9, char_confidence=0.9, _flipped=False)
            if in_table or not _under_text(r, out, med):
                new.append(blank)
    # Rows by themselves are blanks on a form, which has others beside its words; elsewhere they are ornaments.
    out = [l for i, l in enumerate(out) if l["text"] or not lines[i]["text"]]
    return out + new if joined or len(new) >= 3 else out


def _under_text(row, lines: list[dict], med: float) -> bool:
    """Is the row of dots the rule under a line of text? Between the foot of the text and such a rule there is 0.1 to 0.4 of
    a line height, above a row to write on 0.46 or more at the tightest single spacing. On a tilted page the foot of the box
    is not the foot of the text: it is taken from the outline and carried on, with the slope of the page, to the row."""
    x0, y, x1 = row[:3]
    slopes = [(p[1][1] - p[0][1]) / (p[1][0] - p[0][0]) for l in lines if (p := l.get("_read_poly", l["poly"]))[1][0] - p[0][0] > 4 * med]
    slope = float(np.median(slopes)) if slopes else 0.0
    for l in lines:
        p, b = np.asarray(l.get("_read_poly", l["poly"]), np.float64), l["bbox"]
        if min(x1, b[2]) - max(x0, b[0]) < 0.5 * min(x1 - x0, b[2] - b[0]) or not _WORD_RE.search(l["text"]):
            continue                                                   # beside the row, not over it
        foot = (p[2] + p[3]) / 2
        room = y - foot[1] - slope * ((x0 + x1) / 2 - foot[0])
        if 0 <= room < _ROOM * min(med, float(np.hypot(*(p[3] - p[0])))):
            return True
    return False


def _move_edges(line: dict, x0: float, x1: float) -> None:
    """Let a line begin at `x0` and end at `x1`. The outline that was read is kept: the audit places its marks on it."""
    b = line["bbox"]
    poly = np.asarray(line["poly"], np.float32)
    line.setdefault("_read_poly", line["poly"])
    along = (poly[1] - poly[0]) / max(1.0, abs(float(poly[1, 0] - poly[0, 0])))
    move = np.stack([along * (x0 - b[0]), along * (x1 - b[2]), along * (x1 - b[2]), along * (x0 - b[0])])
    line["bbox"], line["poly"] = [float(x0), b[1], float(x1), b[3]], (poly + move).tolist()


def _fill_inside(img, lines, inside, read) -> None:
    """Lines with a blank in their box: the pieces between the blanks are read on their own, to find the place of each
    blank in the text, and the counted dots are put there."""
    jobs, crops = [], []
    for i in inside:
        line = lines[i]
        crop = crop_quad(img, np.asarray(line["poly"], np.float32), allow_rot90=False)
        h, w = crop.shape[:2]
        runs = sorted(find_dot_rows(crop, h * 0.8, least=4, widest=0.33))      # left to right, whatever their height
        if not runs or h < 8:
            continue
        cuts, parts = [0.0], []
        for x0, _, x1, n, step in runs:
            cuts += [x0 - 0.5 * step, x1 + 0.5 * step]
        cuts.append(float(w))
        for k in range(0, len(cuts), 2):
            a, b = int(max(0, cuts[k])), int(min(w, cuts[k + 1]))
            if b - a >= 0.22 * h:
                parts.append(len(crops))
                crops.append(crop[:, a:b])
            else:
                parts.append(None)
        jobs.append((line, [r[3] for r in runs], parts))
    if not jobs:
        return
    got = read(crops) if crops else []
    for line, counts, parts in jobs:
        pieces = [got[p][0].strip() if p is not None else "" for p in parts]
        # What keeps two rows apart is a sign, also where it was too narrow to be read: any will do, that of the text stays.
        text = put_dots(line["text"], pieces[:1] + [p or "/" for p in pieces[1:-1]] + pieces[-1:], counts)
        if text is not None:
            line["text"] = text


def put_dots(text: str, pieces: list[str], counts: list[int]) -> str | None:
    """`text` with a row of `counts[k]` full stops where `pieces[k]` ends and `pieces[k + 1]` begins; the dots and spaces it
    has there go. None if the pieces do not read like the text, or if something else would be lost with the dots."""
    at = [i for i, c in enumerate(text) if not _DOTS_RE.fullmatch(c)]
    a, parts = [text[i] for i in at], [_letters(p) for p in pieces]
    b = "".join(parts)
    match = difflib.SequenceMatcher(None, a, b, autojunk=False)
    if len(a) >= 3 and match.ratio() < 0.8:
        return None
    ops = [o for o in match.get_opcodes() if o[4] > o[3]]              # (kind, a from, a to, b from, b to)

    def before(k):                                                     # how many letters of `a` stand before letter k of `b`
        for _, i1, i2, j1, j2 in ops:
            if j1 < k <= j2:
                return i2 if k == j2 else min(i2, i1 + k - j1)
        return 0

    def after(k):
        for _, i1, i2, j1, j2 in ops:
            if j1 <= k < j2:
                return min(i2, i1 + k - j1)
        return len(a)

    def head(i, piece):                                                # a decimal point goes with its digit: .50
        j = at[i]
        point = j and _POINT_RE.match(text, j - 1) and (piece[:1] == "." != piece[1:2] or not text[max(0, j - 2):j - 1].strip())
        return j - 1 if point else j

    ends = [before(k) for k in np.cumsum([len(p) for p in parts])]
    out, start, k = "", 0, 0                                           # start: how many letters of `a` have been used
    for n, part, piece in zip(counts, parts, pieces):
        k += len(part)
        end, go_on = before(k), after(k)
        if (
            end > start
            and end == go_on < len(a) - 1
            and a[end] == "/"
            and a[end + 1] == "/"
            and _SLASH_SEP_RE.match(text, at[end - 1])
            and _DOTS_RE.search(text[at[end] + 1:at[end + 1]])
        ):
            go_on = end + 1
        attached_slash = (
            end > start
            and end < go_on
            and a[end] == "/"
            and all(c in _DOT_JUNK for c in a[end + 1:go_on])
            and bool(_SLASH_SEP_RE.match(text, at[end - 1]))
        )
        if end < start or (not attached_slash and not all(c in _DOT_JUNK for c in a[end:go_on])):
            return None
        gap_from = at[end] + 1 if attached_slash else (at[end - 1] + 1 if end else 0)
        gap = text[gap_from:at[go_on] if go_on < len(a) else None]
        if gap.count(".") > 1.25 * sum(m for m, e in zip(counts, ends) if e == end) + 2:
            return None                                                # only a part of the row was found: what was read is nearer
        words = text[head(start, piece):at[end - 1] + 1] if end > start else ""
        if words and piece.endswith(".") and text[at[end - 1] + 1:at[end - 1] + 2] == ".":
            words += "."                                               # the full stop of an abbreviation: พ.ศ. ........
        elif words and (_HYPHEN_RE.match(text, at[end - 1]) or attached_slash):
            words += text[at[end - 1] + 1]                             # the hyphen/slash of a number to be filled in: 02-........, ๐๖๑๕/.........
        sep = (
            ""
            if len(words) >= 2
            and words[-1] == "/"
            and (words[-2].isalnum() or "\u0e31" <= words[-2] <= "\u0e3a" or "\u0e47" <= words[-2] <= "\u0e4e")
            else " "
        )
        out += words + sep + "." * n + " "
        start = go_on
    return (out + (text[head(start, pieces[-1]):] if start < len(a) else "")).strip()
