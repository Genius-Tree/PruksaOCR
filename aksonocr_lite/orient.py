"""Orientation classifiers: PP-LCNet_x1_0_doc_ori (page, 0/90/180/270) and textline_ori (line, 0/180)."""
from __future__ import annotations

import cv2
import numpy as np

from .models import session

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _norm(rgb):
    return ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


class PageOrientation:
    ANGLES = (0, 90, 180, 270)

    def __init__(self, device: str = "auto"):
        self.sess = session("doc_ori.onnx", device)
        self.input = self.sess.get_inputs()[0].name

    def classify(self, img_bgr: np.ndarray) -> tuple[int, float]:
        """-> (label, score): label is the counter-clockwise rotation that makes the page upright."""
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        s = 256 / min(h, w)
        rgb = cv2.resize(rgb, (round(w * s), round(h * s)))
        h, w = rgb.shape[:2]
        y, x = (h - 224) // 2, (w - 224) // 2
        p = self.sess.run(None, {self.input: _norm(rgb[y:y + 224, x:x + 224])[None]})[0][0]
        k = int(p.argmax())
        return self.ANGLES[k], float(p[k])


    def __call__(self, img_bgr: np.ndarray, single_pass_min: float = 0.92, min_conf: float = 0.85,
                 margin: float = 0.05) -> int:
        """-> counter-clockwise rotation (0/90/180/270) to apply with `rotate()`.

        One pass when the classifier is confident; otherwise score every candidate rotation by its "upright"
        probability, settle 90/270 first, then 0/180, and leave the page alone when it stays ambiguous.
        Tiny single-line crops/snippets are skipped (LineOrientation + Recognizer flip handle them)."""
        h, w = img_bgr.shape[:2]
        short, long_ = min(h, w), max(h, w)
        if short < 160 or (short < 220 and long_ / max(short, 1) >= 4.0):
            return 0
        probe = _downscale(img_bgr, 1280)
        label, conf = self.classify(probe)
        if conf >= single_pass_min:
            return label
        scores = self._upright_scores(probe)
        side = 90 if scores[90] >= scores[270] else 270
        stage1 = 0
        if scores[side] >= min_conf and scores[side] >= max(scores[0], scores[180]) + margin:
            stage1 = side
            scores = self._upright_scores(rotate(probe, side))
        flip = 180 if scores[180] >= scores[0] + margin and scores[180] >= min_conf else 0
        return (stage1 + flip) % 360

    def _upright_scores(self, img):
        out = {}
        for a in self.ANGLES:
            label, conf = self.classify(rotate(img, a))
            out[a] = conf if label == 0 else 0.0
        return out


def _downscale(img, max_side):
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    s = max_side / max(h, w)
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


def rotate(img, angle: int):
    """Rotate counter-clockwise by `angle` (0/90/180/270), like PIL's Image.rotate(angle, expand=True)."""
    return {0: img, 90: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), 180: cv2.rotate(img, cv2.ROTATE_180),
            270: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)}[angle % 360]


def text_direction(quads, min_lines: int = 4, near: float = 12.0, min_share: float = 0.7, level_share: float = 0.25) -> float | None:
    """Which way a page's text runs, in degrees clockwise from level, in (-90, 90]; None when that is unclear.

    `level(img, degrees)` makes the lines horizontal, upright or upside down. The answer is the commonest direction of the
    long boxes, and at least `min_share` of their length has to run within `near` degrees of it. It also counts as unclear
    when `level_share` of all the boxes are level while the long ones are not: the long ones are then column headings set
    on end, the labels of a chart, or a second sheet. Short boxes matter there, as a table's figures are often its only
    level text; a box that is nearly square says level or slanted, but not level or on end."""
    angles, lengths, thicks = [], [], []
    for q in quads:
        q = np.asarray(q, np.float32)
        across, down = ((q[1] - q[0]) + (q[2] - q[3])) / 2, ((q[3] - q[0]) + (q[2] - q[1])) / 2
        a, b = float(np.linalg.norm(across)), float(np.linalg.norm(down))
        way, length, thick = (across, a, b) if a >= b else (down, b, a)
        angles.append(float(np.degrees(np.arctan2(way[1], way[0]))))
        lengths.append(length)
        thicks.append(max(thick, 1.0))
    angles, lengths, shape = np.array(angles), np.array(lengths), np.array(lengths) / np.array(thicks)
    long_ = shape >= 4
    if long_.sum() < min_lines:
        return None
    ways, weights = angles[long_], lengths[long_]
    close = np.abs(_apart(ways[:, None], ways[None])) <= near
    best = close[np.argmax(close @ weights)]
    if weights[best].sum() < min_share * weights.sum():
        return None
    lean = float(np.degrees(np.angle((weights[best] * np.exp(2j * np.radians(ways[best]))).sum()) / 2))   # doubled: a line has no sign
    turn = np.where(shape >= 1.3, 180.0, 90.0)                    # a square looks the same after a quarter turn
    level_ = (np.abs(_apart(angles, 0.0, turn)) <= near) & (np.abs(_apart(angles, lean, turn)) > near)
    return None if level_.mean() >= level_share else lean


def _apart(a, b, turn=180.0):
    """Degrees from direction b to direction a, where a turn of `turn` degrees changes nothing."""
    return (a - b + turn / 2) % turn - turn / 2


def level(img, degrees: float):
    """Rotate counter-clockwise by any angle, on a canvas large enough to keep the whole picture."""
    if not degrees:
        return img
    h, w = img.shape[:2]
    M, W, H = _levelling(w, h, degrees)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def level_quads(quads, w: int, h: int, degrees: float) -> list[np.ndarray]:
    """Text boxes of a (w, h) image after `level(img, degrees)`."""
    M = _levelling(w, h, degrees)[0].astype(np.float32)
    return [q @ M[:, :2].T + M[:, 2] for q in quads]


def _levelling(w: int, h: int, degrees: float):
    M = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    W, H = int(np.ceil(w * c + h * s)), int(np.ceil(w * s + h * c))
    M[:, 2] += (W - w) / 2, (H - h) / 2
    return M, W, H


def rotate_quads(quads, w: int, h: int, angle: int) -> list[np.ndarray]:
    """Text boxes of a (w, h) image after `rotate(img, angle)`; the corner order starts at the new top left."""
    k = angle // 90 % 4
    for _ in range(k):
        quads = [np.stack([q[:, 1], w - q[:, 0]], 1)[[1, 2, 3, 0]] for q in quads]
        w, h = h, w
    return list(quads)


def upright(img, page):
    """The image that was read, turned and levelled as `page` says. A page with `flattened` set was flattened after this:
    `Converter.picture` gives the picture that its coordinates refer to."""
    return level(rotate(img, page.rotation), page.deskew)


class LineOrientation:
    def __init__(self, device: str = "auto", batch: int = 64):
        self.sess = session("textline_ori.onnx", device)
        self.input, self.batch = self.sess.get_inputs()[0].name, batch

    def __call__(self, crops_bgr: list[np.ndarray]) -> list[bool]:
        """-> True for crops classified as upside down."""
        out = []
        for i in range(0, len(crops_bgr), self.batch):
            x = np.stack([_norm(cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (160, 80))) for c in crops_bgr[i:i + self.batch]])
            out += list(self.sess.run(None, {self.input: x})[0].argmax(-1) == 1)
        return out
