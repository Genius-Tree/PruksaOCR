"""Paired line-level tests for an optional Thai visual verifier, with exact labels."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein

from aksonocr_lite import Converter
from aksonocr_lite.thai_visual import ThaiVisual
from eval.synth_stress import StressSample, _degrade, _render_line, generate_stress_dataset

# Families excluded from the visual classifier's training fonts.
FONTS = ("NotoSansThaiLooped[wdth,wght]", "KoHo-Regular", "ChakraPetch-Regular",
         "Mitr-Regular", "Thasadith-Regular", "Kodchasan-Regular")
SUBJECTS = (
    "ผู้ขอรับสิทธิ์", "เจ้าหน้าที่ประจำชั้น", "ผู้ซื้อบ้าน", "ฝ่ายบัญชี", "ผู้เช่าซื้อ",
    "ผู้จัดการส่วนกลาง", "เจ้าของห้องชุด", "พนักงานจัดซื้อ", "ผู้รับมอบอำนาจ", "ผู้เสียภาษี",
)
ACTIONS = (
    "ยื่นคำร้องขอคืนเงิน", "ติดต่อสำนักงาน", "ตรวจสอบข้อมูลแล้ว", "ลงชื่อในสัญญา",
    "ชำระค่าใช้จ่าย", "รับหนังสือแจ้งหนี้", "แจ้งเปลี่ยนที่อยู่", "ยืนยันยอดคงเหลือ",
)


def lines(root):
    rng = random.Random(20261227)
    noise = np.random.default_rng(20261227)
    for condition, size in (("clean_hires", 32), ("low_150dpi", 28), ("tiny_font", 14)):
        for font in FONTS:
            for subject in SUBJECTS:
                for action in ACTIONS:
                    label = subject + action
                    image = _render_line(label, str(root / (font + ".ttf")), size, size//4, 8)
                    image = _degrade(image, condition, rng, noise)
                    yield StressSample(f"{font}/{label}", condition, font, label, image)


def compare(rec, visual, samples):
    images = [sample.img_bgr for sample in samples]
    rec.visual = None
    baseline = rec(images)
    rec.visual = visual
    variant = rec(images)
    counts = {"lines": len(samples), "characters": 0, "baseline_errors": 0, "visual_errors": 0,
              "baseline_exact": 0, "visual_exact": 0, "changed": 0, "better": 0, "worse": 0}
    changes = []
    for sample, (a, *_), (b, *_) in zip(samples, baseline, variant, strict=True):
        ref = sample.label
        old, new = Levenshtein.distance(a, ref), Levenshtein.distance(b, ref)
        counts["characters"] += len(ref)
        counts["baseline_errors"] += old
        counts["visual_errors"] += new
        counts["baseline_exact"] += int(old == 0)
        counts["visual_exact"] += int(new == 0)
        counts["changed"] += int(a != b)
        counts["better"] += int(new < old)
        counts["worse"] += int(new > old)
        if a != b:
            changes.append({"font": sample.font_name, "truth": ref, "baseline": a, "visual": b})
    return {**counts, "examples": changes[:5]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonts", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=Path("eval/thai_visual_v1.npz"))
    parser.add_argument("--thai-only", action="store_true", help="skip the separate financial stress suite")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rec = Converter(device="cpu").rec
    visual = ThaiVisual(args.model, rec.rescorer)
    samples = list(lines(args.fonts))
    groups = {name: [s for s in samples if s.condition == name]
              for name in ("clean_hires", "low_150dpi", "tiny_font")}
    if not args.thai_only:
        groups["financial"] = generate_stress_dataset()
    print(json.dumps({name: compare(rec, visual, group) for name, group in groups.items()},
                     indent=2, ensure_ascii=False))
