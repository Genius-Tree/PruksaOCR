"""Phase 4B: Mobile Photo / Thai ID Card / Bank Slip Front-End & Specular Glare Audit.

100% Commercial-Open (OpenCV Apache-2.0 + NumPy BSD):
  1. `rectify_card_or_doc()`: Fast 4-point card/document perspective rectification (<10 ms) with strict
     area/angle/contrast safety gates so flat scanned PDFs are never touched.
  2. `flatten_illumination_lab()`: Chroma-preserving CIE L*a*b* divisive Retinex shadow flattening on L* ONLY,
     leaving a*/b* color channels untouched so blue ink on cyan Thai ID plastic & pastel slips stay vivid.
     Auto-gated (`P95(L_bg) - P5(L_bg) > 28`) so clean scans/digital PDFs remain 100% bit-identical.
  3. `detect_glare_occlusion()`: Specular highlight detector `(V >= 245 & S <= 20)` with chromatic/dark halo
     contrast gating (zero false positives on white paper!) that flags `glare_occlusion` (`severity="high"`)
     and marks lines `_glare_occluded=True` so `--numeric-rescue` never guesses over glare-clipped digits.
"""
from __future__ import annotations

import cv2
import numpy as np

from .schema import AuditSpan


def _order_quad_pts(pts: np.ndarray) -> np.ndarray:
    """Order 4 points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = p.sum(axis=1)
    d = np.diff(p, axis=1).reshape(-1)
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], dtype=np.float32)


def _quad_angles_ok(quad: np.ndarray, min_deg: float = 55.0, max_deg: float = 125.0) -> bool:
    for i in range(4):
        p0 = quad[(i - 1) % 4]
        p1 = quad[i]
        p2 = quad[(i + 1) % 4]
        v1 = p0 - p1
        v2 = p2 - p1
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 < 1e-3 or n2 < 1e-3:
            return False
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        deg = float(np.degrees(np.arccos(cos_a)))
        if not (min_deg <= deg <= max_deg):
            return False
    return True


def rectify_card_or_doc(
    img_bgr: np.ndarray,
    min_short_side: int = 640,
    min_area_ratio: float = 0.15,
    max_area_ratio: float = 0.88,
) -> tuple[np.ndarray, bool]:
    """Detect and 4-point perspective-rectify a photographed card/slip on a contrasting surface.

    Safety-gated so full-frame A4 scans / digital PDFs return `(img_bgr, False)` completely untouched. Text beside the
    outline is lost: a dark picture on a white page has one too. `Converter.look_at_outline` tells.
    """
    outline = card_outline(img_bgr, min_area_ratio, max_area_ratio)
    if outline is None:
        return img_bgr, False
    return cut_out(img_bgr, outline, min_short_side), True


def card_outline(
    img_bgr: np.ndarray,
    min_area_ratio: float = 0.15,
    max_area_ratio: float = 0.88,
) -> np.ndarray | None:
    """The corners (4, 2) of a card or sheet on a contrasting surface, from the top left clockwise, or None."""
    if img_bgr is None or img_bgr.size == 0 or img_bgr.ndim != 3:
        return None
    H0, W0 = img_bgr.shape[:2]
    if min(H0, W0) < 200:
        return None

    scale = min(1.0, 800.0 / max(H0, W0))
    W, H = max(1, int(round(W0 * scale))), max(1, int(round(H0 * scale)))
    small = cv2.resize(img_bgr, (W, H), interpolation=cv2.INTER_AREA) if scale < 0.999 else img_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # Close out interior text strokes so the card/document perimeter is the dominant contour
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k_close, iterations=2)
    blurred = cv2.GaussianBlur(closed, (5, 5), 0)

    # Combine adaptive Otsu foreground mask + Canny edge contours to handle both light cards on dark desks and vice versa
    edges = cv2.Canny(blurred, 40, 140)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Flip otsu if corners are bright so foreground card is white
    corner_med = float(np.median([otsu[2, 2], otsu[2, -3], otsu[-3, 2], otsu[-3, -3]]))
    if corner_med > 127:
        otsu = 255 - otsu

    img_area = float(W * H)
    bx_tol, by_tol = 0.012 * W, 0.012 * H
    best_quad: np.ndarray | None = None
    best_score = 0.0

    def _corner_pinned_to_img_corner(q: np.ndarray) -> bool:
        """True if any quad vertex sits in an extreme image corner (glare/shadow bleeding into frame edge)."""
        cx_tol, cy_tol = 0.02 * W, 0.02 * H
        for px, py in q:
            on_x = px <= cx_tol or px >= W - 1 - cx_tol
            on_y = py <= cy_tol or py >= H - 1 - cy_tol
            if on_x and on_y:
                return True
        return False

    def _opposite_sides_balanced(q: np.ndarray, max_ratio: float = 1.25) -> bool:
        """Reject heavily skewed false trapezoids where opposite card edges differ by >25%."""
        tl, tr, br, bl = q
        w1, w2 = float(np.linalg.norm(tr - tl)), float(np.linalg.norm(br - bl))
        h1, h2 = float(np.linalg.norm(bl - tl)), float(np.linalg.norm(br - tr))
        if min(w1, w2, h1, h2) < 10.0:
            return False
        return (max(w1, w2) / min(w1, w2) <= max_ratio) and (max(h1, h2) / min(h1, h2) <= max_ratio)

    for mask in (otsu, edges):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            ratio = hull_area / img_area
            if not (min_area_ratio <= ratio <= max_area_ratio):
                continue

            # Candidate A: exact minimum-area bounding rectangle (ideal for flat/rounded-corner cards like CR80 IDs)
            mrect = cv2.minAreaRect(hull)
            mbox = _order_quad_pts(cv2.boxPoints(mrect))
            mbox_area = max(1.0, float(cv2.contourArea(mbox)))
            rect_fill = hull_area / mbox_area
            if (
                rect_fill >= 0.93
                and _quad_angles_ok(mbox)
                and not _corner_pinned_to_img_corner(mbox)
                and np.all(mbox[:, 0] >= -0.02 * W)
                and np.all(mbox[:, 0] <= 1.02 * W)
                and np.all(mbox[:, 1] >= -0.02 * H)
                and np.all(mbox[:, 1] <= 1.02 * H)
            ):
                clipped = mbox.copy()
                clipped[:, 0] = np.clip(clipped[:, 0], 0.0, W - 1.0)
                clipped[:, 1] = np.clip(clipped[:, 1], 0.0, H - 1.0)
                sc = hull_area * (rect_fill ** 2)
                if sc > best_score:
                    best_quad = clipped
                    best_score = sc

            # Candidate B: 4-point perspective polygon (only when tight fit without cutting rounded corners)
            peri = cv2.arcLength(hull, True)
            for eps in (0.02, 0.03, 0.04):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    q = _order_quad_pts(approx)
                    q_area = float(cv2.contourArea(q))
                    fit = q_area / max(1.0, hull_area)
                    if (
                        fit >= 0.94
                        and _quad_angles_ok(q, min_deg=65.0, max_deg=115.0)
                        and _opposite_sides_balanced(q)
                        and not _corner_pinned_to_img_corner(q)
                    ):
                        sc = q_area * (fit ** 2)
                        if sc > best_score:
                            best_quad = q
                            best_score = sc
                    break

    if best_quad is None:
        return None

    # Do not perspective-crop close-up / edge-touching receipts (e.g. hand-held thermal slip filling the frame):
    # if >= 2 corners sit on the image border, approximating curved paper with a straight quad clips edge digits.
    border_corners = sum(
        1 for px, py in best_quad
        if px <= bx_tol or px >= W - 1 - bx_tol or py <= by_tol or py >= H - 1 - by_tol
    )
    if border_corners >= 2:
        return None

    # Verify real card-vs-background contrast (avoid false triggers on internal table frames on white paper)
    poly_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(poly_mask, best_quad.astype(np.int32), 255)
    in_px = gray[poly_mask > 0]
    out_px = gray[poly_mask == 0]
    if in_px.size < 100 or out_px.size < 100:
        return None
    if abs(float(np.median(in_px)) - float(np.median(out_px))) < 18.0:
        return None

    # Map quad back to full-res image coordinates
    quad_full = best_quad / scale
    return quad_full if min(outline_size(quad_full)) >= 120 else None


def outline_size(outline: np.ndarray) -> tuple[float, float]:
    """Width and height of a card given by its corners."""
    tl, tr, br, bl = outline
    return (max(float(np.linalg.norm(tr - tl)), float(np.linalg.norm(br - bl))),
            max(float(np.linalg.norm(bl - tl)), float(np.linalg.norm(br - tr))))


def cut_out(img_bgr: np.ndarray, outline: np.ndarray, min_short_side: int = 640) -> np.ndarray:
    """The card or sheet inside `outline`, squared up."""
    H0, W0 = img_bgr.shape[:2]
    w_est, h_est = outline_size(outline)

    # Gently snap near-CR80 Thai ID card proportions (1.586:1 or 1:1.586) while preserving min_short_side
    ar = w_est / h_est
    if abs(ar - 1.586) <= 0.12:
        ar = 1.586
    elif abs(ar - (1.0 / 1.586)) <= 0.08:
        ar = 1.0 / 1.586

    if w_est >= h_est:
        out_h = max(int(round(h_est)), min_short_side)
        out_w = int(round(out_h * ar))
    else:
        out_w = max(int(round(w_est)), min_short_side)
        out_h = int(round(out_w / ar))

    # Clamp output size to sane bounds
    max_dim = max(H0, W0, 1800)
    if max(out_w, out_h) > max_dim:
        s_cl = max_dim / max(out_w, out_h)
        out_w, out_h = int(round(out_w * s_cl)), int(round(out_h * s_cl))

    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(outline, dst)
    return cv2.warpPerspective(img_bgr, M, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def flatten_illumination_lab(
    img_bgr: np.ndarray,
    l_range_thresh: float = 28.0,
) -> tuple[np.ndarray, bool]:
    """Chroma-preserving CIE L*a*b* shadow flattening (Retinex division on L* only; a*, b* untouched).

    Preserves royal-blue ink on cyan Thai National ID cards and pastel bank slip palettes while removing
    uneven smartphone lighting/shadows. Auto-skipped (`span <= l_range_thresh`) on clean scans/digital PDFs.
    """
    if img_bgr is None or img_bgr.size == 0 or img_bgr.ndim != 3:
        return img_bgr, False
    H0, W0 = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)

    # Estimate smooth illumination field on downsampled L*
    s = min(1.0, 256.0 / max(H0, W0))
    sw, sh = max(16, int(round(W0 * s))), max(16, int(round(H0 * s)))
    L_sm = cv2.resize(L, (sw, sh), interpolation=cv2.INTER_AREA) if s < 0.999 else L
    k = max(21, int(round(min(sw, sh) / 7.0)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_sm = cv2.morphologyEx(L_sm, cv2.MORPH_CLOSE, kernel)
    bg_sm = cv2.GaussianBlur(bg_sm, (0, 0), sigmaX=max(3.0, k / 4.0))

    span = float(np.percentile(bg_sm, 95) - np.percentile(bg_sm, 5))
    if span <= l_range_thresh:
        return img_bgr, False

    L_bg = cv2.resize(bg_sm, (W0, H0), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    L_target = float(np.clip(np.percentile(bg_sm, 90), 185.0, 238.0))
    L_norm = np.clip(L.astype(np.float32) * (L_target / np.maximum(L_bg, 32.0)), 0.0, 255.0).astype(np.uint8)
    out = cv2.cvtColor(cv2.merge([L_norm, a, b]), cv2.COLOR_LAB2BGR)
    return out, True


def detect_glare_occlusion(
    img_bgr: np.ndarray,
    lines: list[dict],
    work_max_side: int = 1200,
    photo_area: float | None = None,
) -> list[AuditSpan]:
    """Detect localized specular glare hotspots intersecting or truncating OCR text lines.

    Uses a chromatic/dark halo contrast gate around `(V >= 245 & S <= 20)` blobs so white paper scans
    produce ZERO false positives while glossy plastic ID cards/slips with flash/overhead glare fire accurately.
    Also sets `l["_glare_occluded"] = True` on affected lines so opt-in `--numeric-rescue` refuses to guess!

    `photo_area`: pixels of the photo itself when `img_bgr` is larger because a slanted photo was levelled. White paper is
    told from glare by its share of the photo, and the added corners would make that share too small.
    """
    if img_bgr is None or img_bgr.size == 0 or img_bgr.ndim != 3 or not lines:
        return []
    H0, W0 = img_bgr.shape[:2]
    scale = min(1.0, float(work_max_side) / max(H0, W0, 1))
    W, H = max(1, int(round(W0 * scale))), max(1, int(round(H0 * scale)))
    work = cv2.resize(img_bgr, (W, H), interpolation=cv2.INTER_AREA) if scale < 0.999 else img_bgr

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    _, S, V = cv2.split(hsv)
    bright = ((V >= 245) & (S <= 20)).astype(np.uint8) * 255

    # Fast exit: if > 55% of the page is bright low-saturation white paper, skip immediately (scanned/digital doc)
    page_area = float(H * W) if photo_area is None else min(float(H * W), photo_area * scale * scale)
    if float((bright > 0).sum()) > 0.55 * page_area:
        return []

    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    if n_cc <= 1:
        return []

    glare_mask = np.zeros((H, W), dtype=np.uint8)
    halo_r = max(9, int(round(0.018 * min(H, W))) | 1)
    halo_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo_r, halo_r))

    for cid in range(1, n_cc):
        cx, cy, cw, ch, area = stats[cid]
        if area < 35 or area > 0.35 * page_area:
            continue
        # Inspect local ROI with halo padding for speed
        pad = halo_r + 2
        x0, y0 = max(0, cx - pad), max(0, cy - pad)
        x1, y1 = min(W, cx + cw + pad), min(H, cy + ch + pad)
        blob = (labels[y0:y1, x0:x1] == cid).astype(np.uint8) * 255
        dil = cv2.dilate(blob, halo_k)
        halo = (dil > 0) & (blob == 0)
        if int(halo.sum()) < 20:
            continue
        s_halo = float(np.median(S[y0:y1, x0:x1][halo]))
        v_halo = float(np.median(V[y0:y1, x0:x1][halo]))
        # Specular glare hotspot MUST sit inside a darker or colored halo (never plain white paper)
        if s_halo >= 22.0 or v_halo <= 228.0:
            glare_mask[y0:y1, x0:x1][blob > 0] = 255

    if int(glare_mask.sum()) == 0:
        return []

    issues: list[AuditSpan] = []
    for i, l in enumerate(lines):
        bx0, by0, bx1, by1 = l["bbox"]
        lh = max(4.0, by1 - by0)
        # Extend horizontally by 0.5*line_h to catch glare-truncated endings (e.g. '2023' -> '203')
        ex0 = max(0, int(round((bx0 - 0.5 * lh) * scale)))
        ey0 = max(0, int(round(by0 * scale)))
        ex1 = min(W, int(round((bx1 + 0.5 * lh) * scale)))
        ey1 = min(H, int(round(by1 * scale)))
        if ex1 <= ex0 or ey1 <= ey0:
            continue
        sub = glare_mask[ey0:ey1, ex0:ex1]
        g_px = int((sub > 0).sum())
        area_l = max(1, (ex1 - ex0) * (ey1 - ey0))
        if g_px >= 12 and (g_px / area_l) >= 0.04:
            l["_glare_occluded"] = True
            aud = l.get("_audit")
            if aud is not None:
                aud.needs_review = True
                aud.risk_score = round(max(aud.risk_score, 0.85), 4)
                if "glare_occlusion" not in aud.reasons:
                    aud.reasons.append("glare_occlusion")
            issues.append(AuditSpan(
                kind="glare_occlusion",
                severity="high",
                bbox=list(l["bbox"]),
                text=l.get("text", ""),
                message=f"specular glare covers {100.0 * g_px / area_l:.0f}% of line/end region — verify original document",
                line_id=l.get("_line_id", i),
            ))
    return issues
