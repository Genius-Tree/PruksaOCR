"""Table structure recognition: TATR v1.1 (MIT), OpenCV Wired-Line Grid, and PaddlePaddle PP-TableMagic
(SLANeXt / SLANet_plus + RT-DETR-L table cell detection, Apache-2.0).

All backends produce a uniform list of grid cells:
  {"bbox": [x0, y0, x1, y1], "row": r, "col": c, "rowspan": rs, "colspan": cs, "is_header": bool}
so OCR line matching, cell-level ink recovery, and accounting arithmetic auditing work identically
across every table backend, and Thai/numeric text ALWAYS comes from the grounded recognizer (zero-halu).
"""
from __future__ import annotations

import html
import re
import statistics

import cv2
import numpy as np

from .mdtext import marked_up
from .models import session

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
LABELS = ["table", "table column", "table row", "table column header", "table projected row header",
          "table spanning cell"]

# Official 50-token PaddleOCR SLA vocabulary (merge_no_span_structure=True, Apache-2.0)
SLA_VOCAB = (
    ["sos", "<thead>", "</thead>", "<tbody>", "</tbody>", "<tr>", "</tr>", "<td", ">", "</td>"]
    + [f' colspan="{i}"' for i in range(2, 21)]
    + [f' rowspan="{i}"' for i in range(2, 21)]
    + ["<td></td>", "eos"]
)
_COLSPAN_RE = re.compile(r'colspan="(\d+)"')
_ROWSPAN_RE = re.compile(r'rowspan="(\d+)"')


# ------------------------------------------------------------------ Backend 1: TATR v1.1 (original MIT baseline)
class TableStructure:
    def __init__(self, device: str = "auto", threshold: float = 0.5, pad: int = 20, longest: int = 1000):
        self.sess = session("tatr.onnx", device)
        self.threshold, self.pad, self.longest = threshold, pad, longest

    def detect(self, crop_bgr: np.ndarray) -> list[dict]:
        h, w = crop_bgr.shape[:2]
        k = self.longest / max(h, w)
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_LINEAR)
        x = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        logits, boxes = self.sess.run(None, {"pixel_values": x})
        e = np.exp(logits[0] - logits[0].max(-1, keepdims=True))
        prob = (e / e.sum(-1, keepdims=True))[:, :-1]  # last class is "no object"
        labels, scores = prob.argmax(-1), prob.max(-1)
        out = []
        for lab, sc, (cx, cy, bw, bh) in zip(labels, scores, boxes[0]):
            if sc <= self.threshold:
                continue
            out.append({"label": LABELS[int(lab)], "score": float(sc),
                        "bbox": [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]})
        return out

    def __call__(self, crop_bgr: np.ndarray, lines: list[dict] | None = None) -> tuple[list[dict], float]:
        """Table crop -> (grid cells in crop pixels, mean row/column score). `lines`: its text lines, in crop pixels."""
        h, w = crop_bgr.shape[:2]
        p = self.pad
        canvas = cv2.copyMakeBorder(crop_bgr, p, p, p, p, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        objs = fit_rows_to_rules(self.detect(canvas), canvas)
        if lines:
            placed = [dict(l, bbox=[v + p for v in l["bbox"]]) for l in lines]
            objs = part_header_from_items(fit_rows_to_print(objs, placed, canvas), placed)
        cells, score = grid_cells(objs)
        for c in cells:
            x0, y0, x1, y1 = c["bbox"]
            c["bbox"] = [max(0.0, x0 - p), max(0.0, y0 - p), min(float(w), x1 - p), min(float(h), y1 - p)]
        return cells, score


def horizontal_rules(crop_bgr: np.ndarray, min_width: float = 0.6, work_max_side: int = 1600) -> list[float]:
    """y of every drawn horizontal line that crosses at least `min_width` of the crop."""
    H0, W0 = crop_bgr.shape[:2]
    s = min(1.0, work_max_side / max(H0, W0, 1))
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    if s < 1.0:
        gray = cv2.resize(gray, (max(1, round(W0 * s)), max(1, round(H0 * s))), interpolation=cv2.INTER_AREA)
    H, W = gray.shape
    bg = cv2.blur(gray, (31, 31))
    ink = (bg.astype(np.int16) - gray.astype(np.int16) > 18).astype(np.uint8)
    # a slightly tilted line is several runs on neighbouring rows: thicken first, then keep the long runs
    ink = cv2.dilate(ink, np.ones((3, 1), np.uint8))
    runs = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(25, W // 12)), np.uint8))
    n, lab, st, mid = cv2.connectedComponentsWithStats(runs, connectivity=8)
    thin = [(float(mid[k][1]), int(st[k][0]), int(st[k][0] + st[k][2])) for k in range(1, n) if st[k][3] <= max(12, H // 60)]
    out: list[float] = []
    for y in _cluster_coords(np.array([t[0] for t in thin]), tol=max(4, H // 150)):
        cover = np.zeros(W, bool)
        for ty, x0, x1 in thin:
            if abs(ty - y) <= max(5, H // 120):
                cover[x0:x1] = True
        if cover.mean() >= min_width:
            out.append(y / s)
    return out


def fit_rows_to_rules(objs: list[dict], canvas_bgr: np.ndarray) -> list[dict]:
    """Make the predicted rows agree with the lines drawn across the table.

    On small ruled tables TATR now and then finds the header row alone, or one row for header and body, and
    "งบประมาณ (บาท)" and "๕,๓๕๑,๑๕๔,๒๐๐" end up in the same cell. A drawn line is never inside a row, so a row is cut
    there; and print between two drawn lines that no row covers is a row that was missed. Rows are never joined, so a
    table with vertical lines alone keeps its predicted rows."""
    rows = _dedupe([o for o in objs if o["label"] == "table row"], 1)
    if not rows:
        return objs
    rules = horizontal_rules(canvas_bgr)
    if not rules:
        return objs
    gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY) if canvas_bgr.ndim == 3 else canvas_bgr
    heights = sorted(o["bbox"][3] - o["bbox"][1] for o in rows)
    slack = max(6.0, 0.22 * heights[len(heights) // 2])
    out = [o for o in objs if o["label"] != "table row"]
    for o in rows:
        x0, y0, x1, y1 = o["bbox"]
        edges = [y0] + [y for y in rules if y0 + slack < y < y1 - slack] + [y1]
        parts = [(a, b) for a, b in zip(edges, edges[1:])]
        if len(parts) > 1 and all(_has_print(gray, x0, a, x1, b) for a, b in parts):
            out += [{**o, "bbox": [x0, a, x1, b]} for a, b in parts]
        else:
            out.append(o)
    x0, x1 = min(o["bbox"][0] for o in rows), max(o["bbox"][2] for o in rows)
    have = [(o["bbox"][1], o["bbox"][3]) for o in out if o["label"] == "table row"]
    for a, b in zip(rules, rules[1:] + [float(gray.shape[0])]):
        if b - a > 2 * slack and sum(max(0.0, min(b, d) - max(a, c)) for c, d in have) < 0.2 * (b - a) and _has_print(gray, x0, a, x1, b):
            out.append({"label": "table row", "score": 0.5, "bbox": [x0, a, x1, b]})
    return out


def _printed_rows(lines: list[dict]) -> tuple[float, list[list[dict]], list[float]]:
    """The height of a text line, the lines that stand on the same height as one printed row each, and the height of each row."""
    h = statistics.median(l["bbox"][3] - l["bbox"][1] for l in lines)
    printed: list[list[dict]] = []
    for l in sorted(lines, key=lambda l: l["bbox"][1] + l["bbox"][3]):
        c = (l["bbox"][1] + l["bbox"][3]) / 2
        if printed and c - statistics.mean((m["bbox"][1] + m["bbox"][3]) / 2 for m in printed[-1]) <= 0.4 * h:
            printed[-1].append(l)
        else:
            printed.append([l])
    return h, printed, [statistics.mean((m["bbox"][1] + m["bbox"][3]) / 2 for m in p) for p in printed]


_SUM_RE = re.compile(r"[-–−+฿$€£ ]*(?:(?:THB|USD)\s*)?[0-9๐-๙]{1,3}(?:,[0-9๐-๙]{3})+(?:\.[0-9๐-๙]+)?(?:\s*(?:บาท|บ\.|THB|USD)|\.?-)?\s*\*{0,2}")


def fit_rows_to_print(objs: list[dict], lines: list[dict], canvas_bgr: np.ndarray) -> list[dict]:
    """Make the predicted rows of a table without drawn lines agree with its printed rows.

    Two things a row of such a table never does: cut a printed row in half, so that the item is in one row and its sum in
    the next; and hold two sums one right under the other. An edge that runs through a printed row moves to the nearer
    side of it, and a row with two sums on neighbouring printed rows is cut between them."""
    rows = _dedupe([o for o in objs if o["label"] == "table row"], 1)
    if len(rows) < 2 or len(lines) < 4:
        return objs
    y0, y1 = rows[0]["bbox"][1], rows[-1]["bbox"][3]
    if sum(y0 + 2 < y < y1 - 2 for y in horizontal_rules(canvas_bgr)) >= 2:
        return objs
    h, printed, mids = _printed_rows(lines)
    if any(b - a < 0.8 * h for a, b in zip(mids, mids[1:])):
        return objs                      # columns that do not share their rows: the print does not say where rows are
    edges = [(a["bbox"][3] + b["bbox"][1]) / 2 for a, b in zip(rows, rows[1:])]
    for n, e in enumerate(edges):
        for k, m in enumerate(mids):
            if abs(e - m) < 0.35 * h:
                above = (mids[k - 1] + m) / 2 if k else m - 0.6 * h
                below = (m + mids[k + 1]) / 2 if k + 1 < len(mids) else m + 0.6 * h
                edges[n] = below if e > m else above
    cuts = [y0] + edges + [y1]
    out, start = [o for o in objs if o["label"] != "table row"], y0
    for o, b in zip(rows, cuts[1:]):
        a = start
        inner = [k for k, m in enumerate(mids) if a < m < b]
        if not inner and b < y1:
            continue                     # no print of its own: the halves of a cut row, now whole in its neighbour
        start = b
        sums = {k: [m["bbox"] for m in printed[k] if _SUM_RE.fullmatch(m["text"].strip())] for k in inner}
        at = [a]
        for k in inner:
            # A printed row that is nothing but a sum belongs to the item above it: "15,000" over "- 18,000" is one salary.
            if k + 1 in sums and len(printed[k + 1]) > 1 and any(
                    min(p[2], q[2]) - max(p[0], q[0]) >= 0.5 * min(p[2] - p[0], q[2] - q[0]) for p in sums[k] for q in sums[k + 1]):
                at.append((mids[k] + mids[k + 1]) / 2)
        at.append(b)
        out += [{**o, "bbox": [o["bbox"][0], c, o["bbox"][2], d]} for c, d in zip(at, at[1:])]
    return out


_MONEY = r"(?:[0-9๐-๙]{1,3}(?:,[0-9๐-๙]{3})+(?:\.[0-9๐-๙]+)?|[0-9๐-๙]+\.[0-9๐-๙]{2})(?!\.?[0-9๐-๙])"
_MONEY_RE = re.compile(rf"[-–−+฿$€£(\s]*(?:(?:THB|USD)\s*)?{_MONEY}\)?(?:\s*(?:บาท|บ\.|THB|USD)|\.?-)?\s*\*{{0,2}}")
_HOLDS_MONEY_RE = re.compile(_MONEY)


def part_header_from_items(objs: list[dict], lines: list[dict]) -> list[dict]:
    """Make the header a row of its own where the print shows it is one.

    The header is the printed row right above the first one with amounts: several pieces of text, no amount among them or
    above them, and one of them names the column of an amount. No row, spanning cell or header of the table model holds both
    of these printed rows: "จำนวนเงิน" over "5,332.80" are two cells. A cell over two header rows has no text level with the
    amounts and stays whole; where all cells over both rows are such cells, the amounts are a second header row (sizes)."""
    if len(lines) < 4:
        return objs
    h, printed, mids = _printed_rows(lines)
    bands: list[tuple[list[dict], list[float]]] = []
    for p, m in zip(printed, mids):      # on a page that leans a little one row stands at two heights
        if bands and m - bands[-1][1][-1] < 0.8 * h:
            bands[-1][0].extend(p)
            bands[-1][1].append(m)
        else:
            bands.append((list(p), [m]))
    k = next((k for k, (p, _) in enumerate(bands) if any(_HOLDS_MONEY_RE.search(m["text"]) for m in p)), 0)
    if not k or min(len(bands[k - 1][0]), len(bands[k][0])) < 2:
        return objs
    (names, above), (item, below) = bands[k - 1], bands[k]
    sums = [m["bbox"] for m in item if _MONEY_RE.fullmatch(m["text"].strip())]
    if not any(min(a[2], b["bbox"][2]) > max(a[0], b["bbox"][0]) for a in sums for b in names):
        return objs                      # the first line of an item over a line with its amounts: nothing stands above them
    both = [n for n, o in enumerate(objs) if o["bbox"][1] < statistics.mean(above) and statistics.mean(below) < o["bbox"][3]]
    cells = [n for n in both if objs[n]["label"] in ("table spanning cell", "table projected row header")]
    glued = [n for n in cells if any(objs[n]["bbox"][0] < (m["bbox"][0] + m["bbox"][2]) / 2 < objs[n]["bbox"][2] for m in item)]
    if cells and not glued:
        return objs
    cut, out = (above[-1] + below[0]) / 2, []
    for n, o in enumerate(objs):
        x0, y0, x1, y1 = o["bbox"]
        if n in glued or n in both and o["label"] in ("table row", "table column header"):
            out.append({**o, "bbox": [x0, y0, x1, cut]})
            if o["label"] == "table row":
                out.append({**o, "bbox": [x0, cut, x1, y1]})
        else:
            out.append(o)
    return out


def _has_print(gray: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> bool:
    """Whether the band holds letters: dark marks on several of its pixel rows once the lines at its edges are left out."""
    m = max(4, int(0.12 * (y1 - y0)))
    band = gray[max(0, int(y0) + m):max(0, int(y1) - m), max(0, int(x0)):int(x1)]
    if band.shape[0] < 5 or band.shape[1] < 20:
        return False
    paper = float(np.median(band))
    runs = (np.diff((band < paper - 40).astype(np.int8), axis=1) == 1).sum(axis=1)  # vertical lines give one or two per column
    return int((runs >= 6).sum()) >= 5


# ------------------------------------------------------------------ Backend 2: OpenCV Wired-Line Pixel-Exact Grid
def _cluster_coords(positions: np.ndarray, tol: int = 8) -> list[int]:
    if len(positions) == 0:
        return []
    pos = np.sort(positions)
    clusters: list[list[int]] = [[int(pos[0])]]
    for v in pos[1:]:
        if int(v) - clusters[-1][-1] <= tol:
            clusters[-1].append(int(v))
        else:
            clusters.append([int(v)])
    return [int(round(sum(c) / len(c))) for c in clusters]


def extract_wired_grid(
    crop_bgr: np.ndarray,
    min_rows: int = 2,
    min_cols: int = 2,
    work_max_side: int = 1600,
) -> tuple[list[dict], float]:
    """Detect a pixel-exact cell grid (with automatic rowspan/colspan!) for fully bordered wired tables.

    Normalizes ultra-high-DPI crops (>= 300-600 DPI) to <= work_max_side before morphological line
    extraction so ruling-line thickness thresholds are resolution-invariant, then maps cell bboxes back
    to original crop pixels. Returns ([], 0.0) on borderless/semi-bordered tables.
    """
    H0, W0 = crop_bgr.shape[:2]
    if H0 < 40 or W0 < 60:
        return [], 0.0
    scale = min(1.0, float(work_max_side) / max(H0, W0, 1))
    if scale < 0.999:
        W, H = max(1, int(round(W0 * scale))), max(1, int(round(H0 * scale)))
        work = cv2.resize(crop_bgr, (W, H), interpolation=cv2.INTER_AREA)
    else:
        W, H = W0, H0
        work = crop_bgr
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work
    # Local adaptive dark pixel mask (robust to shaded scans)
    bg = cv2.blur(gray, (31, 31))
    binary = ((bg.astype(np.int16) - gray.astype(np.int16) > 25) & (gray < 200)).astype(np.uint8) * 255

    # Extract long horizontal and vertical ruling lines
    hk_len = max(25, int(W * 0.22))
    vk_len = max(25, int(H * 0.22))
    h_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hk_len, 1)))
    v_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk_len)))
    h_mask = cv2.dilate(h_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
    v_mask = cv2.dilate(v_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)))

    # Project onto Y (rows) and X (cols): keep ruling positions covering >= 35% of the table width/height
    h_proj = (h_mask > 0).mean(axis=1)
    v_proj = (v_mask > 0).mean(axis=0)
    ys = _cluster_coords(np.where(h_proj >= 0.35)[0], tol=max(6, H // 80))
    xs = _cluster_coords(np.where(v_proj >= 0.35)[0], tol=max(6, W // 80))

    if len(ys) < min_rows + 1 or len(xs) < min_cols + 1:
        return [], 0.0

    # Verify this is genuinely a full wired table: both horizontal AND vertical outer/inner grid coverage must be strong
    grid_h = ys[-1] - ys[0]
    grid_w = xs[-1] - xs[0]
    if grid_h < 0.55 * H or grid_w < 0.55 * W:
        return [], 0.0

    # Check intersections between ruling lines (wired tables have crisp H/V crossings)
    inter = cv2.bitwise_and(h_mask, v_mask)
    expected_cross = len(ys) * len(xs)
    found_cross = 0
    for y in ys:
        for x in xs:
            y0, y1 = max(0, y - 5), min(H, y + 6)
            x0, x1 = max(0, x - 5), min(W, x + 6)
            if inter[y0:y1, x0:x1].any():
                found_cross += 1
    cross_ratio = found_cross / max(expected_cross, 1)
    if cross_ratio < 0.55:
        return [], 0.0

    n_r, n_c = len(ys) - 1, len(xs) - 1
    # Helper: check whether an internal border segment actually exists in the image (detects merged spans!)
    def _has_v_wall(r: int, c_wall: int) -> bool:
        x = xs[c_wall]
        y0, y1 = ys[r] + 3, ys[r + 1] - 3
        if y1 <= y0:
            return True
        strip = v_mask[y0:y1, max(0, x - 4):min(W, x + 5)]
        return float((strip.max(axis=1) > 0).mean()) >= 0.55

    def _has_h_wall(r_wall: int, c: int) -> bool:
        y = ys[r_wall]
        x0, x1 = xs[c] + 3, xs[c + 1] - 3
        if x1 <= x0:
            return True
        strip = h_mask[max(0, y - 4):min(H, y + 5), x0:x1]
        return float((strip.max(axis=0) > 0).mean()) >= 0.55

    # Greedily merge atomic (r, c) slots that lack internal walls into rectangular (rowspan, colspan) cells
    visited = [[False] * n_c for _ in range(n_r)]
    cells: list[dict] = []
    for r in range(n_r):
        for c in range(n_c):
            if visited[r][c]:
                continue
            # Expand right while no vertical wall exists
            c1 = c
            while c1 + 1 < n_c and not visited[r][c1 + 1] and not _has_v_wall(r, c1 + 1):
                c1 += 1
            # Expand down while no horizontal wall across [c..c1] and side walls are consistent
            r1 = r
            while r1 + 1 < n_r:
                if any(visited[r1 + 1][cc] for cc in range(c, c1 + 1)):
                    break
                if any(_has_h_wall(r1 + 1, cc) for cc in range(c, c1 + 1)):
                    break
                if any(_has_v_wall(r1 + 1, cc) for cc in range(c + 1, c1 + 1)):
                    break
                r1 += 1
            for rr in range(r, r1 + 1):
                for cc in range(c, c1 + 1):
                    visited[rr][cc] = True
            inv = 1.0 / scale
            cells.append({
                "bbox": [
                    min(float(W0), float(xs[c]) * inv),
                    min(float(H0), float(ys[r]) * inv),
                    min(float(W0), float(xs[c1 + 1]) * inv),
                    min(float(H0), float(ys[r1 + 1]) * inv),
                ],
                "row": r,
                "col": c,
                "rowspan": r1 - r + 1,
                "colspan": c1 - c + 1,
                "is_header": r == 0,
            })
    return cells, round(float(cross_ratio), 4)


# ------------------------------------------------------------------ Backend 3: PaddlePaddle SLANeXt / SLANet_plus (Apache-2.0)
class TableClassifier:
    """PP-LCNet_x1_0_table_cls (Apache-2.0, 6.8 MB): classifies table crop as 'wired' or 'wireless'."""

    def __init__(self, device: str = "auto"):
        self.sess = session("table_cls.onnx", device)
        self.input = self.sess.get_inputs()[0].name

    def __call__(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        s = 256.0 / max(min(h, w), 1)
        rgb = cv2.resize(rgb, (max(224, round(w * s)), max(224, round(h * s))))
        h, w = rgb.shape[:2]
        y, x = (h - 224) // 2, (w - 224) // 2
        crop = ((rgb[y:y + 224, x:x + 224].astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        p = self.sess.run(None, {self.input: crop})[0][0]
        k = int(p.argmax())
        return ("wired" if k == 0 else "wireless"), float(p[k])


def parse_sla_structure(tokens: list[str], cell_boxes: list[list[float]]) -> list[dict]:
    """Convert PaddleOCR SLA HTML tokens + per-cell bboxes into our unified grid cell list."""
    cells: list[dict] = []
    occupied: set[tuple[int, int]] = set()
    r = -1
    c = 0
    in_thead = False
    box_idx = 0
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]
        if tok == "<thead>":
            in_thead = True
        elif tok == "</thead>":
            in_thead = False
        elif tok == "<tr>":
            r += 1
            c = 0
        elif tok == "<td></td>":
            if r < 0:
                r = 0
            while (r, c) in occupied:
                c += 1
            bbox = cell_boxes[box_idx] if box_idx < len(cell_boxes) else [0.0, 0.0, 0.0, 0.0]
            box_idx += 1
            occupied.add((r, c))
            cells.append({"bbox": bbox, "row": r, "col": c, "rowspan": 1, "colspan": 1, "is_header": in_thead or r == 0})
            c += 1
        elif tok == "<td":
            if r < 0:
                r = 0
            while (r, c) in occupied:
                c += 1
            rs = cs = 1
            j = i + 1
            while j < n and tokens[j] not in (">", "</tr>", "<tr>", "<td></td>", "<td"):
                m_c = _COLSPAN_RE.search(tokens[j])
                m_r = _ROWSPAN_RE.search(tokens[j])
                if m_c:
                    cs = max(1, int(m_c.group(1)))
                if m_r:
                    rs = max(1, int(m_r.group(1)))
                j += 1
            bbox = cell_boxes[box_idx] if box_idx < len(cell_boxes) else [0.0, 0.0, 0.0, 0.0]
            box_idx += 1
            for rr in range(r, r + rs):
                for cc in range(c, c + cs):
                    occupied.add((rr, cc))
            cells.append({"bbox": bbox, "row": r, "col": c, "rowspan": rs, "colspan": cs, "is_header": in_thead or r == 0})
            c += cs
            i = j
        i += 1
    return cells


class SLATableStructure:
    """ONNX runner for PaddlePaddle SLANet_plus (488px, pad-normalized boxes) and SLANeXt_wired/wireless (512px, wh-normalized boxes)."""

    def __init__(self, model_name: str, device: str = "auto", size: int = 512, box_scale: str = "wh"):
        self.sess = session(model_name, device)
        self.input = self.sess.get_inputs()[0].name
        self.size = size
        self.box_scale = box_scale

    def __call__(self, crop_bgr: np.ndarray) -> tuple[list[dict], float]:
        h, w = crop_bgr.shape[:2]
        S = self.size
        scale = S / max(h, w, 1)
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        res = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        x = (res.astype(np.float32) / 255.0 - MEAN) / STD
        pad = np.zeros((S, S, 3), np.float32)
        pad[:nh, :nw] = x
        locs, probs = self.sess.run(None, {self.input: pad.transpose(2, 0, 1)[None]})
        ids = probs[0].argmax(-1)
        confs = probs[0].max(-1)
        toks: list[str] = []
        boxes: list[list[float]] = []
        scores: list[float] = []
        sx = float(w) if self.box_scale == "wh" else float(S / scale)
        sy = float(h) if self.box_scale == "wh" else float(S / scale)
        for t, idx in enumerate(ids):
            tok = SLA_VOCAB[int(idx)]
            if tok == "eos":
                break
            if tok == "sos":
                continue
            toks.append(tok)
            scores.append(float(confs[t]))
            if tok in ("<td></td>", "<td"):
                b = locs[0, t]
                xs, ys = b[0::2] * sx, b[1::2] * sy
                boxes.append([
                    float(np.clip(xs.min(), 0.0, w)),
                    float(np.clip(ys.min(), 0.0, h)),
                    float(np.clip(xs.max(), 0.0, w)),
                    float(np.clip(ys.max(), 0.0, h)),
                ])
        cells = parse_sla_structure(toks, boxes)
        if self.box_scale == "wh" and cells:
            cells = regularize_grid_boxes(cells, w, h)
        mean_sc = float(sum(scores) / len(scores)) if scores else 0.0
        return cells, round(mean_sc, 4)


def regularize_grid_boxes(cells: list[dict], w: int, h: int) -> list[dict]:
    """Snap overlapping per-cell boxes into a clean non-overlapping rectangular grid using row/col medians."""
    import statistics as _stats

    if not cells:
        return cells
    n_r = max(c["row"] + c["rowspan"] for c in cells)
    n_c = max(c["col"] + c["colspan"] for c in cells)
    ry: list[list[float | None]] = [[None, None] for _ in range(n_r)]
    cx: list[list[float | None]] = [[None, None] for _ in range(n_c)]
    for r in range(n_r):
        cs = [c["bbox"] for c in cells if c["row"] == r and c["rowspan"] == 1 and c["bbox"][3] > c["bbox"][1]]
        if cs:
            ry[r] = [_stats.median(b[1] for b in cs), _stats.median(b[3] for b in cs)]
    for col in range(n_c):
        cs = [c["bbox"] for c in cells if c["col"] == col and c["colspan"] == 1 and c["bbox"][2] > c["bbox"][0]]
        if cs:
            cx[col] = [_stats.median(b[0] for b in cs), _stats.median(b[2] for b in cs)]

    def _fill(edges: list[list[float | None]], limit: int) -> list[list[float]]:
        known = [i for i, e in enumerate(edges) if e[0] is not None]
        if not known:
            step = limit / max(len(edges), 1)
            return [[i * step, (i + 1) * step] for i in range(len(edges))]
        resolved: list[list[float]] = []
        for i in range(len(edges)):
            if edges[i][0] is not None:
                resolved.append([float(edges[i][0]), float(edges[i][1])])  # type: ignore[arg-type]
            else:
                prev = max((k for k in known if k < i), default=None)
                nxt = min((k for k in known if k > i), default=None)
                if prev is not None and nxt is not None:
                    frac = (i - prev) / (nxt - prev)
                    c0 = float(edges[prev][1]) + frac * (float(edges[nxt][0]) - float(edges[prev][1]))  # type: ignore[arg-type]
                    resolved.append([c0, c0])
                elif prev is not None:
                    resolved.append([float(edges[prev][1]), float(limit)])  # type: ignore[arg-type]
                else:
                    resolved.append([0.0, float(edges[nxt][0])])  # type: ignore[arg-type]
        centers = [0.5 * (e[0] + e[1]) for e in resolved]
        for i in range(1, len(centers)):
            if centers[i] <= centers[i - 1]:
                centers[i] = centers[i - 1] + 1.0
        out = [[0.0, 0.0] for _ in range(len(resolved))]
        out[0][0] = max(0.0, min(resolved[0][0], centers[0]))
        out[-1][1] = min(float(limit), max(resolved[-1][1], centers[-1]))
        for i in range(len(resolved) - 1):
            mid = 0.5 * (centers[i] + centers[i + 1])
            out[i][1] = mid
            out[i + 1][0] = mid
        return out

    ry_f = _fill(ry, h)
    cx_f = _fill(cx, w)
    out = []
    for c in cells:
        c2 = dict(c)
        r0, r1 = c["row"], min(n_r - 1, c["row"] + c["rowspan"] - 1)
        c0, c1 = c["col"], min(n_c - 1, c["col"] + c["colspan"] - 1)
        c2["bbox"] = [cx_f[c0][0], ry_f[r0][0], cx_f[c1][1], ry_f[r1][1]]
        out.append(c2)
    return out


class TableCellDetector:
    """PaddlePaddle RT-DETR-L wired/wireless table cell detector (129 MB, Apache-2.0).

    Produces pixel-accurate physical cell bounding boxes `[x0, y0, x1, y1]` in table crop coordinates
    that fuse with SLANeXt / SLANet_plus HTML structure topology (PP-TableMagic / PP-StructureV3).
    """

    def __init__(self, model_name: str, device: str = "auto", threshold: float = 0.35, size: int = 640):
        self.sess = session(model_name, device)
        self.names = [i.name for i in self.sess.get_inputs()]
        self.threshold = threshold
        self.size = size

    def __call__(self, crop_bgr: np.ndarray) -> list[list[float]]:
        h, w = crop_bgr.shape[:2]
        if h < 16 or w < 16:
            return []
        S = self.size
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (S, S), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        feeds = {
            "im_shape": np.array([[float(S), float(S)]], np.float32),
            "image": x.transpose(2, 0, 1)[None],
            "scale_factor": np.array([[float(S) / h, float(S) / w]], np.float32),
        }
        boxes, num = self.sess.run(None, {k: feeds[k] for k in self.names})
        n = int(num[0])
        scored: list[tuple[float, list[float]]] = []
        for row in boxes[:n]:
            sc = float(row[1])
            if sc < self.threshold:
                continue
            bx0 = float(np.clip(row[2], 0.0, w))
            by0 = float(np.clip(row[3], 0.0, h))
            bx1 = float(np.clip(row[4], 0.0, w))
            by1 = float(np.clip(row[5], 0.0, h))
            if (bx1 - bx0) >= 4.0 and (by1 - by0) >= 4.0:
                scored.append((sc, [bx0, by0, bx1, by1]))
        return _nms_cell_boxes(scored, iou_thr=0.65)


def _nms_cell_boxes(scored_boxes: list[tuple[float, list[float]]], iou_thr: float = 0.65) -> list[list[float]]:
    keep: list[tuple[float, list[float]]] = []
    for sc, b in sorted(scored_boxes, key=lambda t: -t[0]):
        if all(_iou(b, kb) < iou_thr for _, kb in keep):
            keep.append((sc, b))
    return [b for _, b in keep]


def linear_sum_assignment_np(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact minimum-cost bipartite matching (Kuhn-Munkres / Hungarian, pure NumPy, zero extra deps)."""
    C = np.asarray(cost, dtype=np.float64)
    if C.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    n_rows, n_cols = C.shape
    transposed = False
    if n_rows > n_cols:
        C = C.T
        n_rows, n_cols = n_cols, n_rows
        transposed = True
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)
    INF = 1e18
    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, INF, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            cur = C[i0 - 1] - u[i0] - v[1:]
            mask = ~used[1:]
            better = mask & (cur < minv[1:])
            if better.any():
                idx = np.where(better)[0] + 1
                minv[idx] = cur[idx - 1]
                way[idx] = j0
            avail = np.where(mask)[0] + 1
            best_k = int(avail[int(np.argmin(minv[avail]))])
            delta = minv[best_k]
            used_idx = np.where(used)[0]
            u[p[used_idx]] += delta
            v[used_idx] -= delta
            minv[avail] -= delta
            j0 = best_k
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    row_ind = np.empty(n_rows, dtype=np.int64)
    col_ind = np.empty(n_rows, dtype=np.int64)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_ind[p[j] - 1] = p[j] - 1
            col_ind[p[j] - 1] = j - 1
    if transposed:
        return col_ind, row_ind
    return row_ind, col_ind


def _filter_atomic_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Filter out spanning boxes (rowspan/colspan) that enclose >=2 strictly narrower non-overlapping boxes,
    while preserving naturally wide single columns (e.g. Thai item-description column 0)."""
    by_len = sorted(intervals, key=lambda t: t[1] - t[0])
    atomic: list[tuple[float, float]] = []
    for a, b in intervals:
        L = b - a
        inner_cs: list[float] = []
        for oa, ob in by_len:
            oL = ob - oa
            if oL >= 0.72 * L:
                break
            oc = 0.5 * (oa + ob)
            if a + 1.5 <= oc <= b - 1.5 and (min(b, ob) - max(a, oa)) / max(oL, 1.0) >= 0.75:
                if all(abs(oc - pc) > max(6.0, 0.35 * oL) for pc in inner_cs):
                    inner_cs.append(oc)
                    if len(inner_cs) >= 2:
                        break
        if len(inner_cs) < 2:
            atomic.append((a, b))
    return atomic


def _cluster_1d_bands(intervals: list[tuple[float, float]], target_n: int, limit: float) -> list[tuple[float, float]]:
    """Cluster non-spanning 1D cell intervals into `target_n` ordered physical row/column bands."""
    if not intervals or target_n <= 0:
        return []
    atomic = _filter_atomic_intervals(intervals)
    if len(atomic) < max(2, target_n):
        atomic = intervals
    atomic_sorted = sorted(atomic, key=lambda t: 0.5 * (t[0] + t[1]))
    clusters: list[list[tuple[float, float]]] = []
    for a, b in atomic_sorted:
        best_idx = -1
        best_ov = 0.0
        for ci, cl in enumerate(clusters):
            ca = statistics.median(x[0] for x in cl)
            cb = statistics.median(x[1] for x in cl)
            ov = max(0.0, min(b, cb) - max(a, ca)) / max(min(b - a, cb - ca), 1.0)
            if ov >= 0.50 and ov > best_ov:
                best_ov = ov
                best_idx = ci
        if best_idx >= 0:
            clusters[best_idx].append((a, b))
        else:
            clusters.append([(a, b)])
    bands = sorted(
        [(statistics.median(x[0] for x in cl), statistics.median(x[1] for x in cl), len(cl)) for cl in clusters],
        key=lambda t: 0.5 * (t[0] + t[1]),
    )
    # Merge weakest overlapping/closest bands if over-segmented
    while len(bands) > target_n and len(bands) > 1:
        best_i = min(
            range(len(bands) - 1),
            key=lambda i: (bands[i + 1][0] - bands[i][1], min(bands[i][2], bands[i + 1][2])),
        )
        a0, b0, n0 = bands[best_i]
        a1, b1, n1 = bands[best_i + 1]
        if n0 >= 3 * n1:
            merged = (a0, max(b0, b1), n0 + n1)
        elif n1 >= 3 * n0:
            merged = (min(a0, a1), b1, n0 + n1)
        else:
            merged = (min(a0, a1), max(b0, b1), n0 + n1)
        bands[best_i:best_i + 2] = [merged]
    out = [(a, b) for a, b, _ in bands]
    # If under-segmented, prefer filling genuine empty gaps before splitting existing bands
    while len(out) < target_n and out:
        med_w = statistics.median(b - a for a, b in out)
        gaps: list[tuple[float, int, tuple[float, float]]] = []
        if out[0][0] >= 0.70 * med_w:
            gaps.append((out[0][0], 0, (0.0, out[0][0])))
        for i in range(len(out) - 1):
            g = out[i + 1][0] - out[i][1]
            if g >= 0.65 * med_w:
                gaps.append((g, i + 1, (out[i][1], out[i + 1][0])))
        if limit - out[-1][1] >= 0.70 * med_w:
            gaps.append((limit - out[-1][1], len(out), (out[-1][1], float(limit))))
        if gaps:
            _, ins_idx, new_band = max(gaps, key=lambda t: t[0])
            out.insert(ins_idx, new_band)
        else:
            wi = max(range(len(out)), key=lambda i: out[i][1] - out[i][0])
            a, b = out[wi]
            mid = 0.5 * (a + b)
            out[wi:wi + 1] = [(a, mid), (mid, b)]
    return out


def fuse_topology_with_cell_det(
    sla_cells: list[dict],
    det_boxes: list[list[float]],
    w: int,
    h: int,
) -> list[dict]:
    """Fuse exact HTML grid topology (`row`, `col`, `rowspan`, `colspan`) from SLANeXt / SLANet_plus
    with pixel-accurate physical cell bboxes from RT-DETR-L table cell detection.

    Avoids relying on SLANeXt's noisy regression `loc` boxes by inferring physical row/column bands
    directly from RT-DETR-L's non-spanning boxes, projecting each logical cell onto those bands, and
    running exact 1-to-1 Hungarian assignment. Falls back safely to `sla_cells` if the cell detector
    did not fire cleanly (e.g. minimalist borderless summaries).
    """
    if not sla_cells or len(det_boxes) < max(3, int(0.45 * len(sla_cells))):
        return sla_cells
    n_r = max(c["row"] + c["rowspan"] for c in sla_cells)
    n_c = max(c["col"] + c["colspan"] for c in sla_cells)
    y_bands = _cluster_1d_bands([(b[1], b[3]) for b in det_boxes], n_r, float(h))
    x_bands = _cluster_1d_bands([(b[0], b[2]) for b in det_boxes], n_c, float(w))
    if len(y_bands) != n_r or len(x_bands) != n_c:
        return sla_cells

    proj: list[list[float]] = []
    for c in sla_cells:
        r0, r1 = c["row"], min(n_r - 1, c["row"] + c["rowspan"] - 1)
        c0, c1 = c["col"], min(n_c - 1, c["col"] + c["colspan"] - 1)
        proj.append([x_bands[c0][0], y_bands[r0][0], x_bands[c1][1], y_bands[r1][1]])

    N = len(sla_cells)
    A = np.array(proj, dtype=np.float64)
    D = np.array(det_boxes, dtype=np.float64)
    ix0 = np.maximum(A[:, None, 0], D[None, :, 0])
    iy0 = np.maximum(A[:, None, 1], D[None, :, 1])
    ix1 = np.minimum(A[:, None, 2], D[None, :, 2])
    iy1 = np.minimum(A[:, None, 3], D[None, :, 3])
    inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
    aw = np.maximum(1.0, A[:, 2] - A[:, 0])
    ah = np.maximum(1.0, A[:, 3] - A[:, 1])
    dw = np.maximum(1.0, D[:, 2] - D[:, 0])
    dh = np.maximum(1.0, D[:, 3] - D[:, 1])
    union = aw[:, None] * ah[:, None] + dw[None, :] * dh[None, :] - inter
    iou = inter / np.maximum(union, 1.0)
    acx, acy = 0.5 * (A[:, 0] + A[:, 2]), 0.5 * (A[:, 1] + A[:, 3])
    dcx, dcy = 0.5 * (D[:, 0] + D[:, 2]), 0.5 * (D[:, 1] + D[:, 3])
    cd = np.abs(acx[:, None] - dcx[None, :]) / aw[:, None] + np.abs(acy[:, None] - dcy[None, :]) / ah[:, None]
    sd = np.abs(np.log((dw[None, :] + 1.0) / (aw[:, None] + 1.0))) + np.abs(np.log((dh[None, :] + 1.0) / (ah[:, None] + 1.0)))
    cost = (1.0 - iou) + 0.5 * np.minimum(cd, 4.0) + 0.25 * np.minimum(sd, 3.0)

    r_ind, c_ind = linear_sum_assignment_np(cost)
    out = [dict(c) for c in sla_cells]
    matched: set[int] = set()
    for i, j in zip(r_ind, c_ind):
        if iou[i, j] >= 0.20 or cd[i, j] <= 0.70:
            out[int(i)]["bbox"] = [float(v) for v in det_boxes[int(j)]]
            matched.add(int(i))
    # Safety guard: if fewer than half the cells matched RT-DETR cleanly, keep SLA boxes
    if len(matched) < max(2, int(0.50 * N)):
        return sla_cells
    for i in range(N):
        if i not in matched:
            out[i]["bbox"] = [float(v) for v in proj[i]]
    return out


class HybridTableStructure:
    """Unified Phase 2 / 2.5 table structure engine (100% Commercial-Open).

    Modes:
      - 'tatr'             : Original Microsoft TATR v1.1 (MIT)
      - 'wired'            : OpenCV wired grid (<5ms) -> fallback TATR v1.1 (zero extra downloads!)
      - 'slanet_plus'      : OpenCV wired grid -> PaddlePaddle SLANet_plus (7.8 MB, Apache-2.0)
      - 'slanet_det'       : OpenCV wired grid -> SLANet_plus (7.8 MB) + RT-DETR-L_wireless cell det (129 MB, Apache-2.0)
      - 'slanext'          : Full PP-TableMagic: OpenCV wired -> table_cls -> SLANeXt_wired/wireless + RT-DETR-L cell det (Apache-2.0)
      - 'slanext_wireless' : OpenCV wired grid -> SLANeXt_wireless + RT-DETR-L_wireless cell det (Apache-2.0)
    """

    VALID_MODES = ("tatr", "wired", "slanet_plus", "slanet_det", "slanext", "slanext_wireless")

    def __init__(
        self,
        mode: str = "tatr",
        device: str = "auto",
        use_wired_grid: bool = True,
        use_cell_det: bool = True,
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(f"unsupported table_model: {mode!r} (expected one of {self.VALID_MODES})")
        self.mode = mode
        self.device = device
        self.use_wired_grid = use_wired_grid
        self.use_cell_det = use_cell_det
        # Lazy-loaded neural sessions: never consume RAM/startup on pages without tables or fully wired OpenCV grids
        self._tatr: TableStructure | None = None
        self._cls: TableClassifier | None = None
        self._slanet: SLATableStructure | None = None
        self._slanext_w: SLATableStructure | None = None
        self._slanext_wl: SLATableStructure | None = None
        self._cell_det_w: TableCellDetector | None = None
        self._cell_det_wl: TableCellDetector | None = None

    @property
    def tatr(self) -> TableStructure | None:
        if self.mode not in ("tatr", "wired"):
            return None
        if self._tatr is None:
            self._tatr = TableStructure(self.device)
        return self._tatr

    @property
    def cls(self) -> TableClassifier | None:
        if self.mode != "slanext":
            return None
        if self._cls is None:
            self._cls = TableClassifier(self.device)
        return self._cls

    @property
    def slanet(self) -> SLATableStructure | None:
        if self.mode not in ("slanet_plus", "slanet_det"):
            return None
        if self._slanet is None:
            self._slanet = SLATableStructure("slanet_plus.onnx", self.device, size=488, box_scale="max_hw")
        return self._slanet

    @property
    def slanext_w(self) -> SLATableStructure | None:
        if self.mode != "slanext":
            return None
        if self._slanext_w is None:
            self._slanext_w = SLATableStructure("slanext_wired.onnx", self.device, size=512, box_scale="wh")
        return self._slanext_w

    @property
    def slanext_wl(self) -> SLATableStructure | None:
        if self.mode not in ("slanext", "slanext_wireless"):
            return None
        if self._slanext_wl is None:
            self._slanext_wl = SLATableStructure("slanext_wireless.onnx", self.device, size=512, box_scale="wh")
        return self._slanext_wl

    @property
    def cell_det_w(self) -> TableCellDetector | None:
        if not (self.use_cell_det and self.mode == "slanext"):
            return None
        if self._cell_det_w is None:
            self._cell_det_w = TableCellDetector("table_cell_det_wired.onnx", self.device)
        return self._cell_det_w

    @property
    def cell_det_wl(self) -> TableCellDetector | None:
        if not (self.use_cell_det and self.mode in ("slanet_det", "slanext", "slanext_wireless")):
            return None
        if self._cell_det_wl is None:
            self._cell_det_wl = TableCellDetector("table_cell_det_wireless.onnx", self.device)
        return self._cell_det_wl

    def _fuse_with_det(self, crop_bgr: np.ndarray, cells: list[dict], kind: str) -> list[dict]:
        if not self.use_cell_det or not cells:
            return cells
        h, w = crop_bgr.shape[:2]
        if kind == "wired" and self.cell_det_w is not None:
            det_boxes = self.cell_det_w(crop_bgr)
            # Thai semi-wired tables (horizontal rules only) often classify as 'wired' while RT-DETR_wireless
            # recovers all borderless columns — pick whichever detector matches SLA cell count better!
            if self.cell_det_wl is not None and len(det_boxes) < int(0.90 * len(cells)):
                alt = self.cell_det_wl(crop_bgr)
                if abs(len(alt) - len(cells)) < abs(len(det_boxes) - len(cells)):
                    det_boxes = alt
        elif self.cell_det_wl is not None:
            det_boxes = self.cell_det_wl(crop_bgr)
            if self.cell_det_w is not None and len(det_boxes) < int(0.70 * len(cells)):
                alt = self.cell_det_w(crop_bgr)
                if abs(len(alt) - len(cells)) < abs(len(det_boxes) - len(cells)):
                    det_boxes = alt
        else:
            return cells
        return fuse_topology_with_cell_det(cells, det_boxes, w, h)

    def __call__(self, crop_bgr: np.ndarray, lines: list[dict] | None = None) -> tuple[list[dict], float]:
        # 1. Pixel-exact OpenCV wired-line grid for fully bordered tables (< 5 ms, zero ML hallucination)
        if self.use_wired_grid and self.mode != "tatr":
            w_cells, w_sc = extract_wired_grid(crop_bgr)
            if w_cells:
                return w_cells, w_sc
        # 2. Neural table structure (+ optional RT-DETR-L physical cell detection fusion)
        if self.mode in ("tatr", "wired"):
            return self.tatr(crop_bgr, lines)
        if self.mode == "slanet_plus":
            return self.slanet(crop_bgr)
        if self.mode == "slanet_det":
            cells, sc = self.slanet(crop_bgr)
            return self._fuse_with_det(crop_bgr, cells, "wireless"), sc
        if self.mode == "slanext_wireless":
            cells, sc = self.slanext_wl(crop_bgr)
            return self._fuse_with_det(crop_bgr, cells, "wireless"), sc
        # mode == "slanext": route wired vs wireless via PP-LCNet_x1_0_table_cls + RT-DETR-L cell det
        kind, _ = self.cls(crop_bgr)
        cells, sc = self.slanext_w(crop_bgr) if kind == "wired" else self.slanext_wl(crop_bgr)
        return self._fuse_with_det(crop_bgr, cells, kind), sc


# ------------------------------------------------------------------ TATR grid assembly & improved cell matching
def _overlap_1d(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0)) / max(min(a1 - a0, b1 - b0), 1e-6)


def _dedupe(objs, axis):
    keep = []
    for o in sorted(objs, key=lambda o: -o["score"]):
        b = o["bbox"]
        if all(_overlap_1d(b[axis], b[axis + 2], q["bbox"][axis], q["bbox"][axis + 2]) < 0.5 for q in keep):
            keep.append(o)
    return sorted(keep, key=lambda o: o["bbox"][axis])


def grid_cells(objs):
    rows = _dedupe([o for o in objs if o["label"] == "table row"], 1)
    cols = _dedupe([o for o in objs if o["label"] == "table column"], 0)
    if not rows or not cols:
        return [], 0.0
    ry = [[r["bbox"][1], r["bbox"][3]] for r in rows]
    cx = [[c["bbox"][0], c["bbox"][2]] for c in cols]
    for edges in (ry, cx):
        for i in range(len(edges) - 1):
            m = (edges[i][1] + edges[i + 1][0]) / 2
            edges[i][1] = edges[i + 1][0] = m
    heads = [o["bbox"] for o in objs if o["label"] == "table column header"]
    header = [any(_overlap_1d(a, b, hb[1], hb[3]) > 0.5 for hb in heads) for a, b in ry]
    spans = []
    for o in objs:
        if o["label"] not in ("table spanning cell", "table projected row header"):
            continue
        b = o["bbox"]
        rs = [i for i, (a, c) in enumerate(ry) if max(0.0, min(c, b[3]) - max(a, b[1])) > 0.5 * (c - a)]
        cs = [j for j, (a, c) in enumerate(cx) if max(0.0, min(c, b[2]) - max(a, b[0])) > 0.5 * (c - a)]
        if o["label"] == "table projected row header":
            cs = list(range(len(cx)))
        if rs and cs and len(rs) * len(cs) > 1:
            spans.append((min(rs), max(rs), min(cs), max(cs)))
    taken, cells = set(), []
    for r0, r1, c0, c1 in sorted(spans, key=lambda t: -(t[1] - t[0] + 1) * (t[3] - t[2] + 1)):
        slots = {(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)}
        if slots & taken:
            continue
        taken |= slots
        cells.append((r0, r1, c0, c1))
    cells += [(r, r, c, c) for r in range(len(ry)) for c in range(len(cx)) if (r, c) not in taken]
    out = [{"bbox": [cx[c0][0], ry[r0][0], cx[c1][1], ry[r1][1]], "row": r0, "col": c0,
            "rowspan": r1 - r0 + 1, "colspan": c1 - c0 + 1, "is_header": bool(header[r0])}
           for r0, r1, c0, c1 in cells]
    return out, sum(o["score"] for o in rows + cols) / (len(rows) + len(cols))


def _distance(a, b):
    d = abs(b[0] - a[0]) + abs(b[1] - a[1]) + abs(b[2] - a[2]) + abs(b[3] - a[3])
    return d + min(abs(b[0] - a[0]) + abs(b[1] - a[1]), abs(b[2] - a[2]) + abs(b[3] - a[3]))


def _inter_area(a, b):
    l, r, t, btm = max(a[0], b[0]), min(a[2], b[2]), max(a[1], b[1]), min(a[3], b[3])
    return 0.0 if l >= r or t >= btm else (r - l) * (btm - t)


def _iou(a, b):
    inter = _inter_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = max(0.0, (a[2] - a[0]) * (a[3] - a[1])) + max(0.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / union if union > 0 else 0.0


def match_lines_to_cells(cell_boxes, line_boxes):
    """Assign each OCR line to the cell that best contains it (containment ratio first, then center-inside,
    then IoU, then L1 corner distance). Prevents short lines inside wide/colspan cells from jumping to
    smaller neighbouring cells, and sorts multi-line cells top-to-bottom then left-to-right."""
    matched: dict[int, list[int]] = {}
    if not cell_boxes or not line_boxes:
        return matched
    for i, lb in enumerate(line_boxes):
        la = max(1.0, (lb[2] - lb[0]) * (lb[3] - lb[1]))
        cx, cy = 0.5 * (lb[0] + lb[2]), 0.5 * (lb[1] + lb[3])

        def _score(j: int):
            cb = cell_boxes[j]
            inter = _inter_area(cb, lb)
            cont = inter / la
            center_in = 1 if (cb[0] <= cx <= cb[2] and cb[1] <= cy <= cb[3]) else 0
            # Primary: line containment (quantized to 0.05 so nearly-fully-contained lines prefer center_in & higher IoU)
            return (-round(cont, 2), -center_in, -_iou(cb, lb), _distance(cb, lb))

        best = min(range(len(cell_boxes)), key=_score)
        matched.setdefault(best, []).append(i)

    # Sort multiple lines within the same cell in reading order (DPI-adaptive y-band, left-to-right)
    med_lh = statistics.median(max(4.0, lb[3] - lb[1]) for lb in line_boxes)
    y_band = max(4.0, 0.45 * med_lh)
    for j, idxs in matched.items():
        if len(idxs) > 1:
            idxs.sort(key=lambda k: (round(line_boxes[k][1] / y_band), line_boxes[k][0]))
    return matched


_AMOUNT_RE = re.compile(r"[-–−]?[0-9๐-๙][0-9๐-๙,]*[.,][0-9๐-๙]{2}\s?[A-Za-z]?")      # 27.00, 27.00V


def _is_number_line(text: str) -> bool:
    chars = [c for c in (text or "") if c.isalnum()]
    return bool(chars) and 2 * sum(c.isdigit() for c in chars) >= len(chars)


def _same_printed_row(a: list[float], b: list[float]) -> bool:
    return min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * min(a[3] - a[1], b[3] - b[1])


def rows_as_printed(cells: list[dict], lines: list[dict]) -> bool:
    """Whether a predicted grid can be trusted with the printed rows (`lines`: text and bbox, in the pixels of the cells).

    On photos the grid often is wrong where the plain lines are right, so a table is only worth having when
    - its first row names the columns: at least two cells with print and no amount among them. A till receipt starts with an
      item, and a grid that glues the first item to the header has that item's sum up there;
    - no cell holds two numbers printed one below the other: two items became one row;
    - every number begins in the same row as the text printed beside it, else its item has become someone else's."""
    if len(lines) < 4 or len({c["row"] for c in cells}) < 2 or len({c["col"] for c in cells}) < 2:
        return False
    boxes = [l["bbox"] for l in lines]
    held = match_lines_to_cells([c["bbox"] for c in cells], boxes)
    top = [ks for j, ks in held.items() if cells[j]["row"] == 0]
    names = [(lines[k]["text"] or "").strip() for ks in top for k in ks]
    if len(top) < 2 or any(_AMOUNT_RE.fullmatch(t) or _SUM_RE.fullmatch(t) for t in names):
        return False
    home = {k: j for j, ks in held.items() for k in ks}
    numbers = [k for k in sorted(home) if _is_number_line(lines[k]["text"])]
    for n, k in enumerate(numbers):
        if any(home[k] == home[j] and not _same_printed_row(boxes[k], boxes[j]) for j in numbers[:n]):
            return False
        beside = {j: max(boxes[k][0] - boxes[j][2], boxes[j][0] - boxes[k][2]) for j in home
                  if j != k and _same_printed_row(boxes[k], boxes[j])}
        beside = {j: gap for j, gap in beside.items() if gap >= -2}
        if beside and cells[home[min(beside, key=beside.get)]]["row"] != cells[home[k]]["row"]:
            return False
    return True


def is_likely_chart_crop(
    crop_bgr: np.ndarray,
    block_bbox: list[float],
    other_blocks: list[dict] | None = None,
) -> bool:
    """Demote a mislabelled `table` block to `chart` when it strongly overlaps a detected `chart` block
    or contains substantial solid filled non-white bar/wedge graphics (stops broken HTML tables on bar charts)."""
    if other_blocks:
        for ob in other_blocks:
            if ob.get("label") == "chart" and _iou(block_bbox, ob["bbox"]) >= 0.45:
                return True
    if crop_bgr is None or crop_bgr.size == 0:
        return False
    H0, W0 = crop_bgr.shape[:2]
    if min(H0, W0) < 60:
        return False
    scale = min(1.0, 480.0 / max(H0, W0))
    W, H = max(1, int(round(W0 * scale))), max(1, int(round(H0 * scale)))
    work = cv2.resize(crop_bgr, (W, H), interpolation=cv2.INTER_AREA) if scale < 0.999 else crop_bgr
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    # Non-white solid fill: either visibly dark (V < 180) OR clearly chromatic (S > 45 and V < 240)
    non_white = ((hsv[:, :, 2] < 180) | ((hsv[:, :, 1] > 45) & (hsv[:, :, 2] < 240))).astype(np.uint8) * 255
    # 11x11 morphological opening completely erases text strokes and thin table gridlines, keeping only solid bars/wedges
    solid = cv2.morphologyEx(non_white, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    solid_ratio = float((solid > 0).mean())
    if solid_ratio < 0.16:
        return False
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    big_bars = sum(1 for cid in range(1, n_cc) if stats[cid, cv2.CC_STAT_AREA] >= 220 and stats[cid, cv2.CC_STAT_AREA] < 0.45 * W * H)
    return big_bars >= 2


def _is_thai_char(ch: str) -> bool:
    return "\u0e00" <= ch <= "\u0e7f"


def _join_cell_texts(parts: list[str]) -> str:
    """Join wrapped lines inside one cell: avoid inserting artificial spaces between wrapped Thai words."""
    clean = [p for p in parts if p]
    if not clean:
        return ""
    out = [clean[0]]
    for nxt in clean[1:]:
        prev = out[-1]
        if _is_thai_char(prev[-1]) and _is_thai_char(nxt[0]):
            out.append(nxt)
        else:
            out.append(" " + nxt)
    return "".join(out)


def _prune_empty_columns(cells: list[dict], matched: dict[int, list[int]]) -> list[dict]:
    """Drop phantom columns where EVERY atomic non-spanning cell has zero matched text (e.g. spacer gaps)."""
    if not cells:
        return cells
    n_cols = max(c["col"] + c["colspan"] for c in cells)
    if n_cols <= 2:
        return cells
    col_has_text = [False] * n_cols
    col_has_span = [False] * n_cols
    for idx, c in enumerate(cells):
        has_t = bool(matched.get(idx))
        for cc in range(c["col"], c["col"] + c["colspan"]):
            if has_t:
                col_has_text[cc] = True
            if c["colspan"] > 1:
                col_has_span[cc] = True
    drop_cols = {cc for cc in range(n_cols) if not col_has_text[cc] and not col_has_span[cc]}
    if not drop_cols or len(drop_cols) >= n_cols:
        return cells
    remap = {}
    new_c = 0
    for cc in range(n_cols):
        if cc not in drop_cols:
            remap[cc] = new_c
            new_c += 1
    out = []
    for c in cells:
        if c["colspan"] == 1 and c["col"] in drop_cols:
            continue
        c2 = dict(c)
        c2["col"] = remap[c["col"]]
        out.append(c2)
    return out


def is_dash_ink(crop_bgr: np.ndarray, line_h: float) -> bool:
    """True when the only ink in `crop_bgr` is one short, solid, horizontal bar: a lone '-' in a table cell.

    The recognizer reads a line of text; a single dash floating in an otherwise empty box gives it nothing to
    anchor on and it answers blank (or a stray glyph at p < 0.4). The shape itself is unambiguous, so it is
    tested directly. `line_h` is the page's median text-line height, which keeps the limits DPI-independent.
    """
    if crop_bgr is None or crop_bgr.size == 0 or line_h <= 0:
        return False
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    h, w = gray.shape[:2]
    if h < 2 or w < 3:
        return False
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg = float(np.percentile(border, 80))
    ink = ((bg - gray.astype(np.float32) > 28) & (gray < 195)).astype(np.uint8)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n_cc < 2:
        return False
    areas = stats[1:, cv2.CC_STAT_AREA]
    main = 1 + int(np.argmax(areas))
    x, y, bw, bh, area = (int(v) for v in stats[main])
    if int(areas.sum()) - area > max(2, 0.10 * area):
        return False  # something else is in the box: not a lone mark
    if x == 0 or y == 0 or x + bw == w or y + bh == h:
        return False  # runs off the box: a fragment of a ruling line or of a neighbouring glyph
    return bool(
        bw >= 3
        and bw >= 2.0 * bh
        and bh <= max(2.0, 0.30 * line_h)
        and bw <= 1.2 * line_h
        and area >= 0.5 * bw * bh
    )


_FIGURE_CELL_RE = re.compile(r"[-–( ]*[0-9๐-๙][0-9๐-๙,. ]*%?[) ]*")


def find_lone_dashes(table_bgr: np.ndarray, lines: list[dict], line_h: float) -> list[list[float]]:
    """Boxes of the lone '-' marks printed in a table ("nothing here") that no text line covers.

    Neither the detector nor a cell grid is asked: the mark is a few pixels wide, the detector passes over most of
    them, and a grid that puts two printed rows in one cell would hide the second. A mark counts when all of this holds:
      - its shape: one solid flat bar, at least twice as wide as high, no wider than a line is high;
      - nothing else is printed right around it (a bullet, a tone mark, a dotted or broken rule all have neighbours);
      - it stands at the middle height of a printed line of the table, where a dash stands, not on the foot of a row;
      - it is in a column of figures, or it is not alone: another such mark stands in its column or on its row;
      - it is printed in the ink of the text: a coloured bar beside black print is the key of a chart.
    A crop with more loose specks than dashes is a dirty scan and gives nothing."""
    if table_bgr is None or table_bgr.size == 0 or line_h <= 0 or not lines:
        return []
    gray = cv2.cvtColor(table_bgr, cv2.COLOR_BGR2GRAY) if table_bgr.ndim == 3 else table_bgr
    k = max(15, int(round(1.3 * line_h)) | 1)
    bg = cv2.blur(gray, (k, k)).astype(np.int16)
    ink = ((bg - gray.astype(np.int16) > 28) & (gray < 195)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n < 2:
        return []
    st = stats[1:].astype(np.float64)
    x0, y0, w, h, area = st[:, 0], st[:, 1], st[:, 2], st[:, 3], st[:, 4]
    x1, y1 = x0 + w, y0 + h
    boxes = np.array([l["bbox"] for l in lines], np.float64)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    covered = ((cx[:, None] >= boxes[None, :, 0] - 1) & (cx[:, None] <= boxes[None, :, 2] + 1)
               & (cy[:, None] >= boxes[None, :, 1] - 1) & (cy[:, None] <= boxes[None, :, 3] + 1)).any(1)
    flat = (w >= max(3.0, 0.15 * line_h)) & (w >= 2 * h) & (w <= 1.0 * line_h) & (h <= max(2.0, 0.25 * line_h)) & (area >= 0.6 * w * h)
    rule = (w > 2.0 * line_h) | (h > 2.0 * line_h)
    loose = ~covered & ~rule
    # a mark right beside a line is a tone mark or a point its box cut off; a speck stands on its own
    away = np.maximum(np.maximum(boxes[None, :, 0] - x1[:, None], x0[:, None] - boxes[None, :, 2]),
                      np.maximum(boxes[None, :, 1] - y1[:, None], y0[:, None] - boxes[None, :, 3])).min(1) > 0.3 * line_h
    specks = int((loose & ~flat & away & (area >= 2)).sum())
    if table_bgr.ndim == 3:
        colour = table_bgr.max(2).astype(np.int16) - table_bgr.min(2)
        printed = [colour[int(b[1]):int(b[3]) + 1, int(b[0]):int(b[2]) + 1][ink[int(b[1]):int(b[3]) + 1, int(b[0]):int(b[2]) + 1] > 0] for b in np.maximum(boxes, 0)]
        text_colour = float(np.median(np.concatenate(printed))) if any(len(v) for v in printed) else 0.0
    cand = []
    for i in np.where(loose & flat)[0]:
        near = (x0 < x1[i] + 0.6 * line_h) & (x1 > x0[i] - 0.6 * line_h) & (y0 < y1[i] + 0.35 * line_h) & (y1 > y0[i] - 0.35 * line_h) & (area >= 2)
        near[i] = False
        if (near & ~rule).any():
            continue
        # a ruling may be close (the cell's own border) but must not touch: then this is a piece of it
        around = labels[max(0, int(y0[i]) - 2):int(y1[i]) + 2, max(0, int(x0[i]) - 2):int(x1[i]) + 2]
        if ((around != 0) & (around != i + 1)).any():
            continue
        if table_bgr.ndim == 3:
            own = np.s_[int(y0[i]):int(y1[i]), int(x0[i]):int(x1[i])]
            if np.median(colour[own][labels[own] == i + 1]) > text_colour + 60:
                continue
        at = (cy[i] - boxes[:, 1]) / np.maximum(1.0, boxes[:, 3] - boxes[:, 1])
        if ((at >= 0.3) & (at <= 0.8) & (boxes[:, 3] - boxes[:, 1] <= 1.8 * line_h)).any():
            cand.append(i)
    if not cand or specks > len(cand):
        return []
    fig = np.array([bool(_FIGURE_CELL_RE.fullmatch((l.get("text") or "").strip())) for l in lines])
    out = []
    for i in cand:
        in_figures = (fig & (boxes[:, 0] - line_h <= cx[i]) & (boxes[:, 2] + line_h >= cx[i])).any()
        fellow = any(j != i and (abs(cx[j] - cx[i]) <= 0.5 * line_h or abs(cy[j] - cy[i]) <= 0.3 * line_h) for j in cand)
        if in_figures or fellow:
            out.append([float(x0[i]), float(y0[i]), float(x1[i]), float(y1[i])])
    return out


def find_empty_ink_cells(
    crop_bgr: np.ndarray,
    cells: list[dict],
    lines: list[dict],
    min_ink_px: int = 5,
    work_max_side: int = 1400,
) -> list[dict]:
    """Inspect table cells that received zero OCR lines and return those containing genuine dark ink.

    Normalizes ultra-high-DPI crops (300-600 DPI scans) to <= `work_max_side` during morphological
    ruling-line removal and dash geometry detection so behavior is 100% DPI-invariant, then maps
    tight ink crops back to original crop coordinates with resolution-scaled padding.

    Each returned item carries:
      - cell_idx, cell_bbox (in table crop coords)
      - ink_bbox (tight ink bbox in table crop coords, padded for recognizer input)
      - raw_ink_px (in normalized analysis pixels), is_dash_shape (True for centered '-')
    """
    if not cells or crop_bgr is None or crop_bgr.size == 0:
        return []
    H0, W0 = crop_bgr.shape[:2]
    matched = match_lines_to_cells([c["bbox"] for c in cells], [l["bbox"] for l in lines]) if lines else {}
    scale = min(1.0, float(work_max_side) / max(H0, W0, 1))
    if scale < 0.999:
        W, H = max(1, int(round(W0 * scale))), max(1, int(round(H0 * scale)))
        work = cv2.resize(crop_bgr, (W, H), interpolation=cv2.INTER_AREA)
    else:
        W, H = W0, H0
        work = crop_bgr
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work
    bg = cv2.blur(gray, (31, 31))
    ink = ((bg.astype(np.int16) - gray.astype(np.int16) > 28) & (gray < 195)).astype(np.uint8) * 255

    # Remove long horizontal and vertical ruling lines once for the entire table
    h_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, W // 12), 1)))
    v_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, H // 12))))
    grid = cv2.dilate(cv2.bitwise_or(h_lines, v_lines), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    clean_ink = cv2.bitwise_and(ink, cv2.bitwise_not(grid))

    # Also erase pixels already covered by detected OCR lines so bleed-over from neighbour lines isn't re-read
    for l in lines:
        lx0, ly0, lx1, ly1 = [int(round(v * scale)) for v in l["bbox"]]
        cv2.rectangle(clean_ink, (max(0, lx0 - 1), max(0, ly0 - 1)), (min(W - 1, lx1 + 1), min(H - 1, ly1 + 1)), 0, -1)

    inv = 1.0 / scale
    found: list[dict] = []
    for idx, cell in enumerate(cells):
        if idx in matched:
            continue
        x0, y0, x1, y1 = [int(round(v * scale)) for v in cell["bbox"]]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        cw, ch = x1 - x0, y1 - y0
        if cw < 10 or ch < 10:
            continue
        pad_x = min(4, max(2, int(cw * 0.08)))
        pad_y = min(4, max(2, int(ch * 0.10)))
        ix0, iy0, ix1, iy1 = x0 + pad_x, y0 + pad_y, x1 - pad_x, y1 - pad_y
        if ix1 <= ix0 + 3 or iy1 <= iy0 + 3:
            continue
        sub = clean_ink[iy0:iy1, ix0:ix1]
        ys_nz, xs_nz = np.where(sub > 0)
        raw_px = int(len(xs_nz))
        if raw_px < min_ink_px:
            continue
        bx0, bx1 = int(xs_nz.min()), int(xs_nz.max()) + 1
        by0, by1 = int(ys_nz.min()), int(ys_nz.max()) + 1
        iw, ih = bx1 - bx0, by1 - by0
        if iw < 3 or ih < 2:
            continue
        # Detect centered short horizontal dash ('-' / '–') commonly used for zero in Thai financial tables;
        # reject hollow/vertical-stroke gridline remnants via fill density.
        cy_rel = (by0 + by1) / (2.0 * max(iy1 - iy0, 1))
        fill_ratio = raw_px / max(iw * ih, 1)
        is_dash = bool(
            (iw / max(ih, 1) >= 2.0)
            and (4 <= iw <= min(32, int(cw * 0.65)))
            and (1 <= ih <= 7)
            and (0.20 <= cy_rel <= 0.85)
            and (5 <= raw_px <= 120)
            and (fill_ratio >= 0.30)
        )
        # Skip tiny noise/border slivers unless they form a centered dash or substantial glyph ink
        if (not is_dash) and (ih < 5 or raw_px < 16):
            continue
        ox0, oy0, ox1, oy1 = cell["bbox"]
        ox0, oy0 = max(0.0, float(ox0)), max(0.0, float(oy0))
        ox1, oy1 = min(float(W0), float(ox1)), min(float(H0), float(oy1))
        crop_x0 = max(ox0, (ix0 + bx0 - 6) * inv)
        crop_y0 = max(oy0, (iy0 + by0 - 6) * inv)
        crop_x1 = min(ox1, (ix0 + bx1 + 6) * inv)
        crop_y1 = min(oy1, (iy0 + by1 + 6) * inv)
        found.append({
            "cell_idx": idx,
            "cell_bbox": [ox0, oy0, ox1, oy1],
            "ink_bbox": [crop_x0, crop_y0, crop_x1, crop_y1],
            "raw_ink_px": raw_px,
            "is_dash_shape": is_dash,
        })
    return found


def grid_to_html(cells, lines, prune_empty_cols: bool = False):
    """cells (row/col/span, crop coords) + lines [{"text", "bbox"}] in crop coords -> <table> HTML."""
    if not cells:
        return ""
    matched = match_lines_to_cells([c["bbox"] for c in cells], [l["bbox"] for l in lines]) if lines else {}
    if prune_empty_cols and lines:
        cells = _prune_empty_columns(cells, matched)
        matched = match_lines_to_cells([c["bbox"] for c in cells], [l["bbox"] for l in lines])
    n_rows = max(c["row"] + c["rowspan"] for c in cells)
    n_cols = max(c["col"] + c["colspan"] for c in cells)
    occupied = [[False] * n_cols for _ in range(n_rows)]
    origin = {}
    for i, c in enumerate(cells):
        origin.setdefault((c["row"], c["col"]), i)
    parts = ["<table>"]
    for r in range(n_rows):
        parts.append("<tr>")
        c = 0
        while c < n_cols:
            if occupied[r][c]:
                c += 1
                continue
            idx = origin.get((r, c))
            if idx is None:
                parts.append("<td></td>")
                c += 1
                continue
            cell = cells[idx]
            for rr in range(r, min(n_rows, r + cell["rowspan"])):
                for cc in range(c, min(n_cols, c + cell["colspan"])):
                    occupied[rr][cc] = True
            text = _join_cell_texts([(lines[k]["text"] or "").strip() for k in matched.get(idx, [])])
            tag = "th" if cell["is_header"] else "td"
            attrs = (f' rowspan="{cell["rowspan"]}"' if cell["rowspan"] > 1 else "") + \
                    (f' colspan="{cell["colspan"]}"' if cell["colspan"] > 1 else "")
            parts.append(f"<{tag}{attrs}>{marked_up(html.escape(text, quote=False))}</{tag}>")
            c += cell["colspan"]
        parts.append("</tr>")
    parts.append("</table>")
    return "".join(parts)
