"""Public, reproducible Thai financial/accounting numeric stress-test generator (100% Exact GT).

Generates 600 synthetic line crops across 6 realistic stress conditions targeting the hardest
failure modes for Thai digits, decimal points ('.'), and commas (','):
  1. clean_hires       : clean 28-36px font (equivalent to ~250-300 DPI)
  2. low_150dpi        : downsampled & upsampled to simulate 150 DPI PDF rendering
  3. tiny_font         : 13-17px font height (7-9pt table cells at 150 DPI -> '.' is ~1.5px!)
  4. blur_jpeg         : slight scan blur + JPEG compression artifacts (Q=35-55)
  5. dot_comma_speckle : random 1-2px dust/speckle noise near baseline + faint ink (confuses '.' / ',')
  6. thai_digits       : Thai numerals (๐-๙) with commas, decimals, percentages, and dates
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

THAI_DIGITS_MAP = str.maketrans("0123456789", "๐๑๒๓๔๕๖๗๘๙")

# Candidate clean fonts (SIL OFL / macOS standard Thai fonts)
FONT_CANDIDATES = [
    ("THSarabunNew", "~/Library/Fonts/THSarabunNew.ttf"),
    ("Sarabun", "~/Library/Fonts/Sarabun-Regular.ttf"),
    ("IBMPlexSansThai", "~/Library/Fonts/IBMPlexSansThai-Regular.ttf"),
    ("Tahoma", "/System/Library/Fonts/Supplemental/Tahoma.ttf"),
    ("Ayuthaya", "/System/Library/Fonts/Supplemental/Ayuthaya.ttf"),
    ("Krungthep", "/System/Library/Fonts/Supplemental/Krungthep.ttf"),
]

THAI_LABELS = [
    "รวมทั้งสิ้น",
    "ภาษีมูลค่าเพิ่ม 7%",
    "ยอดชำระสุทธิ",
    "ค่าวัสดุสำนักงาน",
    "ค่าจ้างเหมาบริการ",
    "งบประมาณรายจ่าย",
    "ส่วนลดการค้า",
    "จำนวนเงิน (บาท)",
    "คงเหลือยกไป",
    "เงินสดและรายการเทียบเท่า",
    "เลขประจำตัวผู้เสียภาษี",
    "ใบกำกับภาษีเลขที่",
]


@dataclass
class StressSample:
    key: str
    condition: str
    font_name: str
    label: str
    img_bgr: np.ndarray


def discover_fonts() -> list[tuple[str, str]]:
    found = []
    for name, raw in FONT_CANDIDATES:
        p = Path(os.path.expanduser(raw))
        if p.exists():
            found.append((name, str(p)))
    if not found:
        raise RuntimeError("No Thai fonts found on system for synth_stress benchmark")
    return found


def _random_amount(rng: random.Random) -> str:
    style = rng.choices(
        ["thousands", "millions", "small_dec", "neg_paren", "pct", "int_comma", "date_code"],
        weights=[30, 20, 15, 10, 10, 8, 7],
    )[0]
    if style == "thousands":
        n = rng.randint(1_000, 999_999)
        c = rng.randint(0, 99)
        return f"{n:,}.{c:02d}"
    if style == "millions":
        n = rng.randint(1_000_000, 999_999_999)
        c = rng.randint(0, 99)
        return f"{n:,}.{c:02d}"
    if style == "small_dec":
        n = rng.randint(0, 999)
        c = rng.randint(0, 99)
        return f"{n}.{c:02d}"
    if style == "neg_paren":
        n = rng.randint(100, 5_000_000)
        c = rng.randint(0, 99)
        return f"({n:,}.{c:02d})" if rng.random() < 0.6 else f"-{n:,}.{c:02d}"
    if style == "pct":
        n = rng.randint(0, 100)
        c = rng.randint(0, 99)
        return f"{n}.{c:02d}%"
    if style == "int_comma":
        return f"{rng.randint(1_000, 99_999_999):,}"
    # date_code
    d, m, y = rng.randint(1, 28), rng.randint(1, 12), rng.randint(2560, 2569)
    return f"{d:02d}/{m:02d}/{y}" if rng.random() < 0.6 else f"{d:02d}.{m:02d}.{y}"


def _random_line(rng: random.Random, thai_digits: bool = False) -> str:
    kind = rng.choices(["cell", "label_amount", "multi_col"], weights=[45, 35, 20])[0]
    if kind == "cell":
        s = _random_amount(rng)
    elif kind == "label_amount":
        lbl = rng.choice(THAI_LABELS)
        amt = _random_amount(rng)
        s = f"{lbl} {amt}"
    else:
        a1, a2, a3 = _random_amount(rng), _random_amount(rng), _random_amount(rng)
        s = f"{a1}   {a2}   {a3}"
    if thai_digits:
        s = s.translate(THAI_DIGITS_MAP)
    return s


def _render_line(text: str, font_path: str, font_size: int, pad_y: int = 8, pad_x: int = 10,
                 fg: int = 20, bg: int = 252) -> np.ndarray:
    font = ImageFont.truetype(font_path, font_size)
    # Measure with Pillow (uses libraqm if DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib on macOS)
    dummy = Image.new("L", (4000, 200), bg)
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = max(8, bbox[2] - bbox[0])
    th = max(8, bbox[3] - bbox[1])
    W, H = tw + 2 * pad_x, th + 2 * pad_y
    img = Image.new("RGB", (W, H), (bg, bg, bg))
    d = ImageDraw.Draw(img)
    d.text((pad_x - bbox[0], pad_y - bbox[1]), text, font=font, fill=(fg, fg, fg))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _degrade(img: np.ndarray, condition: str, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    if condition == "clean_hires":
        return img
    if condition == "low_150dpi":
        # Simulate 300 -> 150 DPI downscale with mild scan blur
        scale = rng.uniform(0.45, 0.55)
        small = cv2.resize(img, (max(8, int(w * scale)), max(12, int(h * scale))), interpolation=cv2.INTER_AREA)
        return small
    if condition == "tiny_font":
        # Already rendered at tiny font size; add slight scanner softness
        if rng.random() < 0.6:
            img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 0.6))
        return img
    if condition == "blur_jpeg":
        sigma = rng.uniform(0.5, 1.1)
        out = cv2.GaussianBlur(img, (3, 3), sigma)
        q = rng.randint(32, 55)
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else out
    if condition == "dot_comma_speckle":
        # Realistic scan dust + faint ink + subtle background gray
        out = img.astype(np.float32)
        # Fade ink slightly & add subtle Gaussian noise
        alpha = rng.uniform(0.70, 0.90)
        out = 250.0 - alpha * (250.0 - out)
        out += np_rng.normal(0.0, rng.uniform(3.0, 7.0), out.shape)
        out = np.clip(out, 0, 255).astype(np.uint8)
        # Add 2-6 tiny 1x1 or 2x2 dark speckles near the text baseline
        for _ in range(rng.randint(2, 6)):
            sx = rng.randint(4, max(5, w - 5))
            sy = rng.randint(int(h * 0.45), max(int(h * 0.45) + 1, int(h * 0.90)))
            sz = rng.choice([1, 2])
            val = rng.randint(30, 110)
            out[sy:min(h, sy + sz), sx:min(w, sx + sz)] = val
        return out
    if condition == "thai_digits":
        # Mix of clean and realistic 200-DPI JPEG scan on Thai numerals
        if rng.random() < 0.5:
            q = rng.randint(45, 75)
            ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else img
        return img
    return img


def generate_stress_dataset(n_per_condition: int = 100, seed: int = 20261208) -> list[StressSample]:
    """Generate deterministic public Thai financial/numeric stress dataset."""
    fonts = discover_fonts()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    conditions = ["clean_hires", "low_150dpi", "tiny_font", "blur_jpeg", "dot_comma_speckle", "thai_digits"]
    samples: list[StressSample] = []

    for cond in conditions:
        for i in range(n_per_condition):
            fname, fpath = fonts[i % len(fonts)]
            label = _random_line(rng, thai_digits=(cond == "thai_digits"))
            if cond == "tiny_font":
                fsize = rng.randint(13, 17)
                pad_y = rng.randint(4, 8)
            elif cond == "low_150dpi":
                fsize = rng.randint(26, 34)
                pad_y = rng.randint(6, 12)
            else:
                fsize = rng.randint(24, 34)
                pad_y = rng.randint(6, 12)
            fg = rng.randint(10, 45)
            bg = rng.randint(242, 255)
            img = _render_line(label, fpath, fsize, pad_y=pad_y, pad_x=rng.randint(8, 16), fg=fg, bg=bg)
            img = _degrade(img, cond, rng, np_rng)
            samples.append(StressSample(
                key=f"{cond}/{i:04d}",
                condition=cond,
                font_name=fname,
                label=label,
                img_bgr=img,
            ))
    return samples
