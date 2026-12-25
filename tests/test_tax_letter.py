"""A tax letter V right after a price ("27.00V"), which the recognizer reads as a 0, a 4 or a U.

Pure-python: no model weights needed.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from aksonocr_lite.audit import CTCAnalyzer, audit_table_arithmetic, materialize_line_audit, parse_accounting_number
from aksonocr_lite.lm import Rescorer, load_lm, load_words
from aksonocr_lite.pipeline import _AMOUNT_RE, _FIGURE_RE, READING_RECORDS, attach_row_amounts
from aksonocr_lite.rec import Recognizer, _tax_letter, _with_tax_letter
from test_tax_letter_glyph import PRICE, crop

CHARS = [""] + list("0123456789.,-VUNบ ก")
POLY = [[100, 200], [400, 200], [400, 240], [100, 240]]


def line(text, last=None, digits=None):
    """(T, classes) posteriors that decode to `text`: two frames a character with a blank between. `last` is what the
    model sees under the last character, `digits` what it sees under every digit before it."""
    rows = []

    def frame(seen):
        row = np.full(len(CHARS), 1e-7, np.float32)
        for c, v in seen.items():
            row[CHARS.index(c)] = v
        row[0] += max(0.0, 1.0 - row.sum())
        rows.append(row)

    for i, c in enumerate(text):
        seen = {c: 0.999}
        if i == len(text) - 1 and last:
            seen = last
        elif c.isdigit() and digits:
            seen = digits | {c: 0.95}
        frame({}), frame(seen), frame(seen)
    frame({})
    return np.stack(rows)


def read(*lines, analyzer=None, rescorer=None, picture=None):
    """What the recognizer makes of a page with these lines: [(text, product_conf, char_conf, raw_audit)]. Without a
    `picture` the crops are blank, and the shape of the glyph has no say (for that, see test_tax_letter_glyph.py)."""
    rec = Recognizer.__new__(Recognizer)
    left = list(lines)
    rec.chars, rec.input = CHARS, "x"
    rec.sess = SimpleNamespace(run=lambda *_: [left.pop(0)[None]])
    rec.gpu, rec.bucket, rec.budget = False, 1, 1        # one line a batch
    rec.rescorer, rec.analyzer = rescorer, analyzer
    blank = np.full((48, 96, 3), 255, np.uint8)
    return rec._run([blank if picture is None else picture] * len(lines), want_audit=analyzer is not None)


CLEAR = {"0": 0.80, "U": 0.12, "V": 0.03}
TRACE = {"0": 0.95, "U": 0.02, "V": 0.001}


@pytest.mark.parametrize("text, last, want", [
    ("27.000", CLEAR, "27.00V"),
    ("1,250.500", {"0": 0.90, "V": 0.06}, "1,250.50V"),
    ("-18.000", {"0": 0.60, "V": 0.30}, "-18.00V"),
    ("ก 27.000", CLEAR, "ก 27.00V"),
    ("VN 27.000", CLEAR, "VN 27.00V"),                   # a V elsewhere in the line does not count against it
    ("27.004", {"4": 0.60, "U": 0.20, "V": 0.10}, "27.00V"),
    ("27.00U", {"U": 0.80, "V": 0.10}, "27.00V"),
])
def test_a_clear_v_after_a_price_is_put_right(text, last, want):
    assert read(line(text, last))[0][0] == want


@pytest.mark.parametrize("text, last", [
    ("1.250", {"0": 0.99}),                              # a true third decimal: no letter in sight
    ("27.000", {"0": 0.70, "8": 0.20}),                  # unsure, but between digits
    ("27.000", {"0": 0.70, "บ": 0.20}),                  # baht, not a tax letter
    ("27.00U", {"U": 0.95}),                             # a true U
    ("27,000", {"0": 0.70, "V": 0.20}),                  # a point or a comma: 1,000 times the difference
    ("2.7.000", {"0": 0.70, "V": 0.20}),                 # not a price
    ("27.0000", {"0": 0.70, "V": 0.20}),
    ("1000", {"0": 0.70, "V": 0.20}),
    ("27.005", {"5": 0.70, "V": 0.20}),                  # never seen for a V
    ("27.00N", {"N": 0.70, "V": 0.20}),
])
def test_other_line_ends_stay(text, last):
    """... on a page full of tax letters too."""
    assert read(line(text, last), line("19.00V"), line("5.00V"))[0][0] == text


def test_a_trace_of_a_v_changes_nothing_but_is_up_for_review():
    """A 0 that has lost its top looks a little like a U: "2,675.900" must not become "2,675.90V", on any page."""
    worn = line("2,675.900", {"0": 0.99, "U": 0.006, "V": 0.001})
    assert not read(line("2,675.900"), analyzer=CTCAnalyzer(CHARS))[0][3]["needs_review"]
    for page in ([worn], [worn] * 5, [worn, line("19.00V"), line("42.50N"), line("6.000", CLEAR)]):
        text, _, _, raw = read(*page, analyzer=CTCAnalyzer(CHARS))[0]
        assert text == "2,675.900" and raw["needs_review"] and "tax_letter" not in raw


def test_the_recognizer_alone_is_never_certain():
    """Zeros with the same damage can all look like a V: however many there are, someone has to look."""
    for page in ([line("48.400", CLEAR)] * 4, [line("48.400", CLEAR), line("5.00V"), line("42.50N")]):
        text, _, _, raw = read(*page, analyzer=CTCAnalyzer(CHARS))[0]
        assert text == "48.40V" and raw["needs_review"] and not raw["tax_letter"]["sure"]


def test_a_likelier_letter_is_no_sign_of_a_v():
    """Prices in baht, "175.12บ", with the บ read as a 0."""
    baht = line("175.120", {"0": 0.70, "บ": 0.15, "V": 0.06, "U": 0.02})
    assert _tax_letter(baht, CHARS, "175.120") == 1
    assert [r[0] for r in read(*[baht] * 5)] == ["175.120"] * 5


def test_a_top_worn_off_without_any_v_never_counts():
    assert read(line("100.000", {"0": 0.90, "U": 0.09}), line("19.00V"), line("5.00V"))[0][0] == "100.000"


def test_a_blurred_line_is_no_evidence():
    """Every digit looks a little like a V: then the last one is no different."""
    seen = {"0": 0.80, "V": 0.06}
    assert _tax_letter(line("27.000", seen, digits={"V": 0.02}), CHARS, "27.000") == 0
    assert _tax_letter(line("27.000", seen, digits={"V": 0.002}), CHARS, "27.000") == 2


def test_the_posteriors_stay_probabilities_and_the_input_is_not_changed():
    p = line("27.000", CLEAR)
    kept = p.copy()
    q = _with_tax_letter(p, CHARS)
    assert (p == kept).all() and np.allclose(q.sum(-1), p.sum(-1), atol=1e-6)


def test_on_a_receipt_the_first_reading_is_on_record_and_the_line_needs_no_review():
    p = line("27.000", {"0": 0.60, "U": 0.20, "V": 0.15})
    p[-1, CHARS.index("0")], p[-1, 0] = 0.3, 0.7         # the digit's tail is no dropped digit either
    analyzer = CTCAnalyzer(CHARS)
    assert analyzer.analyze(p, "27.000")["needs_review"]
    text, _, cconf, raw = read(p, analyzer=analyzer, picture=crop(*PRICE, "V"))[0]
    assert text == "27.00V" and cconf > 0.9 and not raw["needs_review"]
    audit = materialize_line_audit(raw, POLY, line_id=3)
    assert not audit.needs_review
    span, = audit.spans
    assert (span.kind, span.severity, span.candidates[0][0], span.line_id) == ("tax_letter", "low", "27.000", 3)
    assert span.kind in READING_RECORDS


def test_the_only_tax_letter_of_a_page_is_put_up_for_review():
    raw = read(line("27.000", CLEAR), line("กก"), analyzer=CTCAnalyzer(CHARS))[0][3]
    audit = materialize_line_audit(raw, POLY, line_id=0)
    assert audit.needs_review and [(s.kind, s.severity) for s in audit.spans] == [("tax_letter", "medium")]


def test_a_doubtful_price_is_still_reviewed():
    p = line("27.000", {"0": 0.60, "V": 0.35})
    seven, one = CHARS.index("7"), CHARS.index("1")
    p[p[:, seven] > 0.5] = [0.5 if i == seven else 0.45 if i == one else 1e-7 for i in range(len(CHARS))]
    text, _, _, raw = read(p, line("19.00V"), analyzer=CTCAnalyzer(CHARS))[0]
    assert text == "27.00V" and raw["needs_review"]


def test_the_record_holds_only_what_the_tax_letter_changed():
    """The language model re-read a letter of the same line: that is its own record."""
    p = line("ก 27.000", CLEAR)
    raw = read(p, analyzer=CTCAnalyzer(CHARS), rescorer=lambda _: "บ 27.00V")[0][3]
    assert (raw["tax_letter"]["from"], raw["tax_letter"]["to"]) == ("ก 27.000", "ก 27.00V")
    assert (raw["lm_rescored"]["from"], raw["lm_rescored"]["to"]) == ("ก 27.00V", "บ 27.00V")


def test_characters_without_a_v_are_left_alone():
    assert _tax_letter(np.zeros((3, 4), np.float32), ["", "0", ".", "2"], "20.000") == 0


# ---------------------------------------------------------------- the second recognizer
class Reads(Recognizer):
    """Answers with one (text, char_confidence)."""

    def __init__(self, text, conf, second=None):
        self.answer, self.second = (text, conf, conf, {}, False), second
        self.second_gate, self.second_margin, self.second_min, self.second_lm = 0.98, 0.0, 0.8, 0.1
        self.rescorer = Rescorer(load_lm(), load_words(), [])

    def _read(self, crops, collect_audit, seen=None):
        return [(*self.answer[:3], dict(self.answer[3]), False) for _ in crops]


def two(first, conf, second, sure):
    text, _, _, raw, _ = Reads(first, conf, Reads(second, sure)).recognize_detailed([np.zeros((4, 8, 3), np.uint8)])[0]
    return text, raw.get("needs_review", False)


def test_the_second_recognizer_does_not_take_the_tax_letter_away():
    assert two("27.00V", 0.96, "27.00", 0.999) == ("27.00V", False)
    assert two("27.00V", 0.96, "27.00U", 0.97) == ("27.00V", False)
    assert two("27.00V", 0.96, "27.000", 0.99) == ("27.00V", True)      # three decimals after all? have it checked


def test_another_letter_after_the_price_goes_to_the_surer_reading_and_is_checked():
    assert two("20.50V", 0.97, "20.50บ", 0.99) == ("20.50บ", True)
    assert two("20.50V", 0.97, "20.50บ", 0.90) == ("20.50V", True)
    assert two("42.50N", 0.90, "42.50V", 0.95) == ("42.50V", True)


def test_the_second_recognizer_still_settles_the_price():
    for other in ("21.00V", "21.00", "127.00V"):
        assert two("27.00V", 0.90, other, 0.99) == (other, True)


# ---------------------------------------------------------------- what reads the price afterwards
def test_a_price_with_a_tax_letter_is_still_a_number():
    assert parse_accounting_number("27.00V") == 27.0
    assert parse_accounting_number("-1,250.50N") == -1250.5
    for text in ("27V", "A27.00VX", "27.0V", "V", "27.00 V", "5.50A", "2.35B", "900.00M"):
        assert parse_accounting_number(text) is None


def test_a_price_with_a_tax_letter_is_an_amount_and_a_figure():
    for text in ("27.00V", "1,250.00N", "-18.00V"):
        assert _AMOUNT_RE.fullmatch(text) and _FIGURE_RE.fullmatch(text)
    for text in ("27V", "27.00VAT", "27.0V", "5.50A", "66.00W", "2.10A"):
        assert not _AMOUNT_RE.fullmatch(text) and not _FIGURE_RE.fullmatch(text)


def test_prices_with_a_tax_letter_join_their_items():
    def at(text, x0, y0, x1):
        return dict(text=text, bbox=[x0, y0, x1, y0 + 20], conf=0.99)
    lines = [at("เอสเพลย์", 10, 0, 200), at("นมสด", 10, 40, 150), at("27.00V", 500, 0, 560), at("54.00V", 500, 40, 560)]
    items = dict(label="text", bbox=[10, 0, 200, 60], _lines=[0, 1])
    sums = dict(label="text", bbox=[500, 0, 560, 60], _lines=[2, 3])
    assert attach_row_amounts([items, sums], lines) == 1


def test_magnitudes_are_not_added_up_as_prices():
    """900.00M + 1.10B + 350.00M is 2.35B: no sum to check here."""
    rows = [("รายการ", "ยอดขาย"), ("ก", "900.00M"), ("ข", "1.10B"), ("ค", "350.00M"), ("รวม", "2.35B")]
    html = "<table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"
    assert not audit_table_arithmetic(html, [0, 0, 100, 100])
    assert audit_table_arithmetic(html.replace("900.00M", "9.00V").replace("1.10B", "1.00V").replace("350.00M", "3.00N").replace("2.35B", "99.00"), [0, 0, 100, 100])


def table(*rows):
    return "<table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def test_a_receipt_taken_for_a_table_gets_no_false_alarm():
    """Subtotal, discount, cash and change of a till receipt do not add up in their column. Before tax letters were
    read as such, "27.000" beside "42.50" kept most of these checks silent."""
    items = [("สินค้า", "ราคา"), ("นม", "27.00V"), ("ไข่", "42.50N"), ("ข้าว", "30.00V")]
    receipt = table(*items, ("ส่วนลด", "9.50"), ("รวม", "90.00"), ("เงินสด", "100.00"), ("เงินทอน", "10.00"), ("รวมทั้งสิ้น", "90.00"))
    assert not audit_table_arithmetic(receipt, [0, 0, 100, 100])
    plain = receipt.replace("V<", "<").replace("N<", "<")
    assert not audit_table_arithmetic(plain, [0, 0, 100, 100])                   # 27 + 42.50 + 30 - 9.50 = 90
    assert audit_table_arithmetic(plain.replace("90.00", "95.00", 1), [0, 0, 100, 100])     # a plain table is checked


def test_a_wrong_total_under_lettered_prices_is_still_found():
    items = [("สินค้า", "ราคา"), ("นม", "27.00V"), ("ไข่", "42.50N"), ("ข้าว", "30.00V")]
    assert not audit_table_arithmetic(table(*items, ("รวม", "99.50")), [0, 0, 100, 100])
    assert audit_table_arithmetic(table(*items, ("รวม", "89.50")), [0, 0, 100, 100])
    more = [("ผัก", "10.00V"), ("ปลา", "20.00V")]                                 # two totals, one of which adds up
    assert not audit_table_arithmetic(table(*items, ("รวม", "99.50"), *more, ("รวม", "30.00")), [0, 0, 100, 100])
    assert audit_table_arithmetic(table(*items, ("รวม", "99.50"), *more, ("รวม", "80.00")), [0, 0, 100, 100])


def test_a_verifier_without_letters_does_not_clear_an_unsure_letter():
    """AksonNum-H64 reads "27.00" too: that says the amount is right, and nothing about the V."""
    from aksonocr_lite.num_h64 import AksonNumH64Verifier

    def after(sure):
        text, _, _, raw = read(line("27.000", CLEAR), analyzer=CTCAnalyzer(CHARS), picture=crop(*PRICE, "V") if sure else None)[0]
        a = materialize_line_audit(raw, POLY, 0)
        a.risk_score = max(a.risk_score, 0.1)
        h64 = AksonNumH64Verifier.__new__(AksonNumH64Verifier)
        h64.engine = SimpleNamespace(recognize_detailed=lambda crops, collect_audit: [{"text": "27.00", "char_confidence": 0.99, "audit": {}}])
        h64.verify_lines([None], [{"text": text, "bbox": [0, 0, 9, 9], "confidence": 0.9, "char_confidence": 0.9}], [a])
        assert a.verifier_agrees_num and any(r.startswith("h64_agree_damped") for r in a.reasons) == sure
        return a.needs_review

    assert after(sure=False) and not after(sure=True)
