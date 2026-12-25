"""Round ink stamps: the seal of an office or a company, the mark of a library.

The words of a stamp run round its rim and come out as scraps ("euoicppa"), and its ink spoils the print it was put on:
"อธิบดีกรมการค้าภายใน" under a red seal was read as "อธิบดีกรตภายใน". A stamp in coloured ink is taken out of the picture
before the page is read, so the print over it stays and is read clean. A stamp as dark as the print cannot be told from it
by colour: there only lines that lie in the stamp and read badly are left out."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .cleanup import _leave_out

SIDE = 1000                  # px, long side of the picture the search works on
CLEAR = 0.75                 # an ink is coloured when it takes at most this share of its strongest colour from its weakest
_TURN = np.linspace(0, 2 * np.pi, 240, endpoint=False)
_COS, _SIN = np.cos(_TURN), np.sin(_TURN)


@dataclass
class Stamp:
    x: float
    y: float
    r: float                 # the outermost ring, in page pixels
    ink: tuple[float, float, float] | None      # what the ink takes from the paper in B, G, R (sum of squares 1). None: dark ink

    @property
    def bbox(self) -> list[float]:
        return [self.x - self.r, self.y - self.r, self.x + self.r, self.y + self.r]


def _taken(img: np.ndarray, stroke: int) -> tuple[np.ndarray, np.ndarray]:
    """The paper, and the share (0 to 255) print takes from it, per colour: black takes the same of all three on yellow paper
    too. Strokes thinner than `stroke` are print, anything wider is paper."""
    paper = cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (stroke, stroke)))
    return paper, cv2.subtract(paper, img).astype(np.float32) * (255.0 / np.maximum(paper, 40).astype(np.float32))


def _part(taken: np.ndarray, ink: np.ndarray) -> np.ndarray:
    """How much of this ink explains the colour at each point: black and grey have none, whatever is printed over them."""
    weak, strong = int(ink.argmin()), int(ink.argmax())
    return np.clip((taken[..., strong] - taken[..., weak]) / float(ink[strong] - ink[weak]), 0, None)


def _like(taken: np.ndarray, ink: np.ndarray, least: float = 25.0) -> np.ndarray:
    """Where the print is in this ink. A thin or pale stroke takes less, but in the same proportion of the three colours."""
    size = np.sqrt((taken ** 2).sum(-1))
    return (size >= least) & (np.sqrt(((taken - _part(taken, ink)[..., None] * ink) ** 2).sum(-1)) <= 0.4 * size)


def _around(mask: np.ndarray, x: float, y: float, radii: np.ndarray) -> np.ndarray:
    """mask read along circles: one row per radius, one column per direction."""
    h, w = mask.shape[:2]
    px, py = np.rint(x + radii[:, None] * _COS).astype(int), np.rint(y + radii[:, None] * _SIN).astype(int)
    inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    got = mask[np.clip(py, 0, h - 1), np.clip(px, 0, w - 1)]
    return got * (inside if got.ndim == 2 else inside[..., None])


def _line_at(size: np.ndarray, x: float, y: float, r: float) -> tuple[np.ndarray, np.ndarray]:
    """For each direction: is something drawn at about `r`, and is it a thin line, with bare paper on both sides of it."""
    gap = max(3.0, 0.04 * r)
    on = (_around(size, x, y, np.array([r - 1, r, r + 1])) >= 25).any(0)
    out = (_around(size, x, y, np.array([r + gap, r + gap + 1])) < 25).all(0)
    within = (_around(size, x, y, np.array([r - gap, r - gap - 1])) < 25).all(0)
    return on, on & out & within


def _fit(size: np.ndarray, x: float, y: float, r: float) -> tuple[float, float, float, float] | None:
    """The thin line drawn all the way round near this circle: (x, y, r, share of it that is drawn). None: there is none."""
    if (_around(size, x, y, np.arange(r - 4, r + 5)) >= 25).any(0).mean() < 0.6:
        return None
    best = (0.0, x, y, r)
    for step in (2.0, 1.0):
        _, x, y, r = best
        for dx in (-step, 0.0, step):
            for dy in (-step, 0.0, step):
                for dr in (-2 * step, -step, 0.0, step, 2 * step):
                    best = max(best, (float(_line_at(size, x + dx, y + dy, r + dr)[1].mean()), x + dx, y + dy, r + dr))
    thin, x, y, r = best
    on = _line_at(size, x, y, r)[0]
    if thin < 0.4 or on.mean() < 0.6 or (on.reshape(12, -1).mean(1) >= 0.3).sum() < 10:
        return None
    return x, y, r, float(on.mean())


def find_stamps(img: np.ndarray, dark: bool = False) -> list[Stamp]:
    """Round stamps on the page: those in coloured ink, or with `dark` those in black, grey or navy.

    A circle alone is not one: diagrams, icons and "O"s are circles too, and what stands in a circle of a diagram is text.
    A stamp is a thin line drawn round on the paper, with writing along its inside or a second line within the first."""
    h, w = img.shape[:2]
    s = min(1.0, SIDE / max(h, w))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    short = min(small.shape[:2])
    if short < 200:
        return []
    paper, taken = _taken(small, max(9, short // 60) | 1)
    size = np.sqrt((taken ** 2).sum(-1))
    out: list[Stamp] = []
    pic = size if dark else taken.max(-1) - taken.min(-1)
    if (pic >= 25).mean() < 2e-4:                                        # nothing on the page in such an ink
        return []
    g = 255 - np.clip(1.5 * pic, 0, 255).astype(np.uint8)
    found = cv2.HoughCircles(cv2.GaussianBlur(g, (3, 3), 0), cv2.HOUGH_GRADIENT_ALT, 1.5, 8, param1=150, param2=0.6,
                             minRadius=int(0.045 * short), maxRadius=int(0.25 * short))
    for x, y, r in [] if found is None else found.reshape(-1, found.shape[-1])[:40, :3].astype(float):
        if any((x / s - o.x) ** 2 + (y / s - o.y) ** 2 < (0.5 * o.r) ** 2 for o in out):
            continue
        stamp = _stamp_at(x, y, r, paper, taken, size)
        if stamp is not None and (stamp.ink is None) == dark:
            out.append(Stamp(float(stamp.x / s), float(stamp.y / s), float(stamp.r / s), stamp.ink))
    return out


def _stamp_at(x: float, y: float, r: float, paper: np.ndarray, taken: np.ndarray, size: np.ndarray) -> Stamp | None:
    ring = _fit(size, x, y, r)
    if ring is None:
        return None
    x, y, r, _ = ring
    near = [f for q in (0.62, 0.7, 0.78, 0.85, 0.91, 1.1, 1.2, 1.32, 1.45, 1.6) if q * r >= 12 and (f := _fit(size, x, y, q * r)) is not None
            and abs(f[2] / r - 1) > 0.05 and np.hypot(f[0] - x, f[1] - y) < 1.5 + 0.02 * r]          # drawn round the same centre
    rings = sorted([r] + [f[2] for f in near])
    r, inner = rings[-1], rings[-2] if len(rings) > 1 else 0.0
    ground = _around(paper, x, y, np.arange(0.1, 1.15, 0.05) * r).astype(np.float32)
    if (np.abs(ground - np.median(ground[-3:], (0, 1))).max(-1) > 60).mean() > 0.2:                  # a filled disc, a photograph
        return None
    line = _around(taken, x, y, np.array([r - 1, r, r + 1])).reshape(-1, 3)
    line = line[np.sqrt((line ** 2).sum(-1)) >= 25]
    ink = np.median(line, axis=0)
    ink = ink / max(1e-6, float(np.linalg.norm(ink)))
    dark = float(ink.min()) > CLEAR * float(ink.max())
    same = size >= 25 if dark else _like(taken, ink)
    written = lambda a, b: float(_around(same, x, y, np.arange(a, b, 0.01) * r).reshape(-1, 48, 5).any((0, 2)).mean())   # of 48 directions
    rim = written(inner / r + 0.03, 0.96) if inner and inner / r < 0.9 else 0.0
    # In dark ink a diagram of circles with words in them looks much the same: there it takes two rings with writing between.
    if not (inner and rim >= 0.3 if dark else inner and (rim >= 0.12 or inner / r >= 0.9) or written(0.64, 0.93) >= 0.6):
        return None
    if (_around(size, x, y, np.arange(0.1, 0.93, 0.02) * r) < 25).mean() < 0.4:
        return None
    return Stamp(x, y, r, None if dark else tuple(float(v) for v in ink))


def shares_ink(img: np.ndarray, stamp: Stamp) -> bool:
    """Is there a line of print or writing in the ink of the stamp to its left or right? Taking the ink out could cut it."""
    x0, y0, crop = cut_round(img, stamp, 1.6)
    s = min(1.0, 400 / max(crop.shape[:2]))
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else crop
    x, y, r = (stamp.x - x0) * s, (stamp.y - y0) * s, stamp.r * s
    same = _like(_taken(crop, _stroke(r))[1], np.asarray(stamp.ink, np.float32)).astype(np.float32)
    rows = same[max(0, int(y - 0.95 * r)):int(y + 0.95 * r) + 1]
    for side in (rows[:, max(0, int(x - 1.5 * r)):max(0, int(x - 1.08 * r))], rows[:, int(x + 1.08 * r) + 1:int(x + 1.5 * r) + 1]):
        if side.shape[1] >= 0.1 * r and float(cv2.blur(side.mean(1, keepdims=True), (1, max(3, int(0.15 * r)))).max()) >= 0.08:
            return True
    return False


def _stroke(r: float) -> int:
    return max(9, int(0.14 * r)) | 1


def cut_round(img: np.ndarray, stamp: Stamp, reach: float) -> tuple[int, int, np.ndarray]:
    h, w = img.shape[:2]
    x0, y0 = max(0, int(stamp.x - reach * stamp.r)), max(0, int(stamp.y - reach * stamp.r))
    return x0, y0, img[y0:min(h, int(stamp.y + reach * stamp.r) + 1), x0:min(w, int(stamp.x + reach * stamp.r) + 1)]


def crosses(img: np.ndarray, line: dict, stamp: Stamp) -> bool:
    """Does this line run out of the stamp, and is it printed in its ink?"""
    p = np.asarray(line["poly"], np.float64)
    a, b = (p[0] + p[3]) / 2, (p[1] + p[2]) / 2
    along = a + np.linspace(0, 1, 21)[:, None] * (b - a)
    outside = float((np.hypot(along[:, 0] - stamp.x, along[:, 1] - stamp.y) > 1.08 * stamp.r).mean())
    if not 0.08 <= outside <= 0.9:
        return False
    x0, y0, x1, y1 = (max(0, int(v)) for v in line["bbox"])
    yy, xx = np.mgrid[y0:min(y1, img.shape[0]), x0:min(x1, img.shape[1])]
    away = np.hypot(xx - stamp.x, yy - stamp.y) > 1.08 * stamp.r
    taken = _taken(img[y0:y1, x0:x1], _stroke(stamp.r))[1][away]
    drawn = taken[np.sqrt((taken ** 2).sum(-1)) >= 60]
    if len(drawn) < 10:
        return False
    ink = np.median(drawn, axis=0)
    return float(ink @ np.asarray(stamp.ink)) > float(ink.sum()) / np.sqrt(3)         # nearer to the stamp's colour than to black


def lift_stamps(img: np.ndarray, stamps: list[Stamp]) -> np.ndarray:
    """The page without the ink of these stamps. What is printed over or under them stays, in grey.

    Each point takes light from the paper in three colours. The part of it in the proportions of the stamp's ink is given
    back; the colour that ink takes least of shows what else is there."""
    out = img
    for st in stamps:
        if st.ink is None:
            continue
        out = out.copy() if out is img else out
        x0, y0, crop = cut_round(out, st, 1.06)
        paper, taken = _taken(crop, _stroke(st.r))
        ink = np.asarray(st.ink, np.float32)
        weak = int(ink.argmin())
        rest = np.clip(taken[..., weak] - _part(taken, ink) * float(ink[weak]), 0, 255) / 255.0
        yy, xx = np.mgrid[:crop.shape[0], :crop.shape[1]]
        disc = np.hypot(xx + x0 - st.x, yy + y0 - st.y) <= 1.05 * st.r
        crop[disc] = np.clip(paper * (1.0 - rest[..., None]), 0, 255).astype(np.uint8)[disc]
    return out


def touches(quad: np.ndarray, stamps: list[Stamp]) -> bool:
    """Does this text box reach into the square round one of the stamps?"""
    (x0, y0), (x1, y1) = quad.min(0), quad.max(0)
    return any(x0 < s.x + 1.06 * s.r and x1 > s.x - 1.06 * s.r and y0 < s.y + 1.06 * s.r and y1 > s.y - 1.06 * s.r for s in stamps)


def is_stamp(bbox: list[float], stamps: list[Stamp]) -> bool:
    """Is this block of the layout one of the stamps, or the emblem in it? (three quarters of it lie in the stamp's square)"""
    x0, y0, x1, y1 = bbox
    for s in stamps:
        a, b, c, d = s.bbox
        if max(0.0, min(x1, c) - max(x0, a)) * max(0.0, min(y1, d) - max(y0, b)) >= 0.75 * max(1.0, (x1 - x0) * (y1 - y0)):
            return True
    return False


def drop_stamp_lines(lines: list[dict], stamps: list[Stamp], log: list[dict] | None = None, sure: float = 0.7) -> list[dict]:
    """Leave out what was read inside a stamp that has the colour of the print, where the reading is a guess (below `sure`).
    A line that runs out of the stamp, or that was read well, may be print and stays."""
    drop = set()
    for i, l in enumerate(lines):
        if l["char_confidence"] >= sure:
            continue
        p = np.asarray(l["poly"], np.float64)
        spots = np.concatenate([p, (p + np.roll(p, 1, 0)) / 2, p.mean(0, keepdims=True)])
        if any((np.hypot(spots[:, 0] - s.x, spots[:, 1] - s.y) <= 1.05 * s.r).mean() >= 0.75 for s in stamps):
            drop.add(i)
    return _leave_out(lines, drop, log)
