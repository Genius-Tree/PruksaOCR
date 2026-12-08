"""Unit tests for Phase 3 AksonNum-H64 preprocessing and Thai ID/date verification (pure runtime, no torch)."""
from __future__ import annotations

import numpy as np

from aksonocr_lite.audit import audit_thai_id_and_dates, check_numeric_syntax, validate_thai_13digit_id
from aksonocr_lite.num_h64 import _preprocess_h64


def test_preprocess_h64_padding_and_range():
    crop = np.full((30, 77, 3), 255, dtype=np.uint8)
    chw = _preprocess_h64(crop)
    assert chw.shape[0] == 3 and chw.shape[1] == 64
    assert chw.shape[2] % 4 == 0
    assert float(chw.min()) >= -1.01 and float(chw.max()) <= 1.01

    # White right-padding (+1.0) check for dark ink crop
    dark = np.zeros((64, 50, 3), dtype=np.uint8)
    chw_w = _preprocess_h64(dark, pad_val=1.0)
    assert chw_w.shape == (3, 64, 52)
    assert float(chw_w[:, :, 50:].min()) > 0.99


def test_thai_id_mod11_checksum_and_be_ce_date_crosscheck():
    # Valid synthetic 13-digit ID (1*13+2*12+...+2*2 = 352, 352%11=0, (11-0)%10=1)
    assert validate_thai_13digit_id("1234567890121") is True
    assert validate_thai_13digit_id("๑๒๓๔๕๖๗๘๙๐๑๒๑") is True
    assert validate_thai_13digit_id("1234567890123") is False  # 1-digit error!

    # check_numeric_syntax catches corrupted 1-4-5-2-1 Thai ID & labeled Tax ID, never flags valid ID
    assert check_numeric_syntax("1 2345 67890 12 1") == []
    bad = check_numeric_syntax("1 2345 67890 12 3")
    assert any(code == "invalid_thai_id_checksum" and sev == "high" for code, sev, _ in bad)
    bad_tax = check_numeric_syntax("เลขประจำตัวผู้เสียภาษี 1234567890129")
    assert any(code == "invalid_thai_id_checksum" for code, _, _ in bad_tax)

    # Bilingual BE/CE date cross-check catches glare-truncated CE year ('31 NMar. 203' vs '31 มี.ค. 2566')
    lines = [
        {"text": "31 มี.ค. 2566", "bbox": [10.0, 100.0, 120.0, 125.0], "char_confidence": 0.99},
        {"text": "31 NMar. 203", "bbox": [10.0, 130.0, 120.0, 155.0], "char_confidence": 0.74},
        {"text": "29 มี.ค. 2575", "bbox": [200.0, 100.0, 310.0, 125.0], "char_confidence": 0.96},
        {"text": "29 Mar. 2032", "bbox": [200.0, 130.0, 310.0, 155.0], "char_confidence": 0.99},
    ]
    issues = audit_thai_id_and_dates(lines)
    assert len(issues) == 1
    assert issues[0].kind == "date_be_ce_mismatch" and issues[0].severity == "high"
    assert "2023" in issues[0].message
