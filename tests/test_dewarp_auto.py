"""`dewarp="auto"`, the default: which pages count as photographed, and what happens to them. No model weights needed."""
import warnings

import numpy as np
import pytest

from aksonocr_lite import cli, dewarp
from aksonocr_lite.dewarp import looks_photographed
from aksonocr_lite.pipeline import Config, Converter, qr_payloads


def lines(slopes, length=600.0, height=30.0):
    out = []
    for k, deg in enumerate(slopes):
        u = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
        v, o = np.array([-u[1], u[0]]) * height, np.array([100.0, 100.0 + 60 * k])
        out.append(np.array([o, o + u * length, o + u * length + v, o + v], np.float32))
    return out


@pytest.mark.parametrize("slopes,photo", [
    ([0, 0.1, -0.1, 0.2, 0, 0], False),         # a scan
    ([0.9, 1.0, 1.1, 1.0, 0.9, 1.0], False),    # a sheet laid slightly askew on the scanner
    ([3.0, 3.1, 2.9, 3.0, 3.0], True),          # a tilted camera
    ([-2, -1.2, -0.4, 0.4, 1.2, 2], True),      # perspective: level on average, fanned out
    ([90, 90, 90, 90, 90], False),              # a sideways scan is the page rotation step's business
])
def test_slopes(slopes, photo):
    assert looks_photographed(lines(slopes), 1000) is photo


def test_too_few_or_too_short_lines_say_nothing():
    assert looks_photographed(lines([5, 5, 5]), 1000) is False
    assert looks_photographed(lines([5] * 8, length=100), 1000) is False      # short beside its height
    assert looks_photographed(lines([5] * 8, length=300), 4000) is False      # short beside the page
    assert looks_photographed([], 1000) is False


class Flattener:
    """Stands in for `Dewarper`: halves the picture, and counts how often it was built and used."""
    built = used = 0

    def __init__(self, device="auto"):
        Flattener.built += 1

    def __call__(self, img, quads=(), wanted=None):
        Flattener.used += 1
        return img[::2, ::2].copy(), True


class Reader:
    analyzer = None

    def recognize_detailed(self, crops, collect_audit=True):
        return [("กขคง", 0.99, 0.99, None, False) for _ in crops]


@pytest.fixture
def flattener(monkeypatch):
    Flattener.built = Flattener.used = 0
    monkeypatch.setattr(dewarp, "Dewarper", Flattener)
    return Flattener


def converter(slope, **cfg):
    """A converter without weights, in front of a picture 1000 pixels wide whose text lines lean by `slope` degrees."""
    conv = object.__new__(Converter)
    conv.cfg = Config(**{"rotate": False, "tables": False, "lm": False, **cfg})
    conv.layout, conv.rec, conv.line_ori = lambda img: [], Reader(), lambda crops: [False] * len(crops)
    conv.det = conv.table_det = lambda img, unclip_ratio=None: lines([slope] * 6) if img.shape[1] == 1000 else []
    conv.verifier = conv.page_ori = conv.tatr = conv.dewarper = None
    return conv


PHOTO = np.random.default_rng(0).integers(0, 255, (1200, 1000, 3), np.uint8)


def test_it_is_the_default_and_can_be_turned_off(monkeypatch):
    assert Config().dewarp == "auto"
    asked = []
    monkeypatch.setattr("aksonocr_lite.load", lambda **kw: asked.append(kw["dewarp"]) or converter(0))
    for flags in ([], ["--dewarp-auto"], ["--dewarp"], ["--no-dewarp"]):
        with pytest.raises(FileNotFoundError):
            cli.main(["no-such-file.png", *flags])
    assert asked == ["auto", "auto", True, False]
    with pytest.raises(SystemExit):
        cli.main(["page.png", "--dewarp", "--no-dewarp"])


def test_a_photo_is_flattened_and_a_scan_never_loads_the_weights(flattener):
    page = converter(0.3).page(PHOTO)
    assert (page.flattened, page.dewarped, page.width, flattener.built) == (False, False, 1000, 0)
    conv = converter(3.0)
    page = conv.page(PHOTO)
    assert (page.flattened, page.dewarped, page.width, page.height) == (True, True, 500, 600)
    conv.page(PHOTO)
    assert (flattener.built, flattener.used) == (1, 2)               # loaded once
    conv.cfg.dewarp = False                                          # turned off after the weights were loaded
    assert conv.page(PHOTO).flattened is False


def test_picture_gives_what_the_coordinates_refer_to(flattener):
    conv = converter(3.0)
    first, second = conv.page(PHOTO), conv.page(PHOTO)
    assert flattener.used == 2
    assert np.array_equal(conv.picture(PHOTO, second), PHOTO[::2, ::2]) and flattener.used == 2      # still at hand
    assert np.array_equal(conv.picture(PHOTO, first), PHOTO[::2, ::2]) and flattener.used == 3       # made again
    scan = converter(0.3)
    assert scan.picture(PHOTO, scan.page(PHOTO)) is PHOTO


def test_without_the_weights_a_photo_is_still_read(monkeypatch):
    tries = []

    def unreachable(device):
        tries.append(device)
        raise FileNotFoundError("dewarp_mask.onnx not found")

    monkeypatch.setattr(dewarp, "Dewarper", unreachable)
    conv = converter(3.0)
    with pytest.warns(UserWarning, match="without flattening.*dewarp_mask.onnx not found"):
        page = conv.page(PHOTO)
    assert page.flattened is False and len(page.lines) == 6
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        conv.page(PHOTO)                                             # no second attempt, and no second warning, at once
    assert len(tries) == 1
    conv._dewarp_retry = 0.0                                         # ten minutes later
    monkeypatch.setattr(dewarp, "Dewarper", Flattener)
    assert conv.page(PHOTO).flattened is True


def test_with_rotation_off_a_slanted_sheet_is_left_alone(flattener):
    """Nothing has levelled it, and the net bends a sheet that does not stand upright."""
    assert converter(12.0).page(PHOTO).flattened is False
    assert converter(-3.0).page(PHOTO).flattened is True


@pytest.mark.parametrize("lean,flattened", [(3.0, True), (12.0, False)])
def test_a_sheet_that_could_not_be_turned_level_is_left_alone(flattener, lean, flattened):
    conv = converter(lean)
    conv.page_ori, conv._follow_lines = lambda img: 0, lambda img, found: (img, 0, 0.0, found)
    assert conv.page(PHOTO).flattened is flattened


def test_a_photo_found_upside_down_is_checked_again_for_lost_text(flattener):
    conv, asked = converter(3.0), []
    conv.det = lambda img, unclip_ratio=None: lines([3.0] * 6)
    conv.page_ori, conv._follow_lines = lambda img: 0, lambda img, found: (img, 0, 0.0, found)
    conv.rec.recognize_detailed = lambda crops, collect_audit=True: [("ข้อความ", 0.9, 0.9, None, True) for _ in crops]
    conv._flatten_photo = lambda img, quads: asked.append(len(quads)) or (img, len(asked) == 1)
    page = conv.page(PHOTO)
    assert asked == [6, 6] and page.flattened is False and page.rotation == 180


def two_sheets(second_seen=True, desk=False):
    """A `Dewarper` whose nets see a sheet on the left of a 1000 x 800 photo, and perhaps a smaller one on its right, or
    take the desk for the sheet. With one sheet the flat picture ends at x = 586."""
    paper = np.zeros((1, 1, 512, 512), np.float32)
    paper[..., 50:460, 30:(490 if desk else 300)] = 1
    if second_seen:
        paper[..., 100:250, 380:480] = 1
    g = np.stack(np.meshgrid(np.linspace(-.9, .9, 16), np.linspace(-.9, .9, 16)))[None].astype(np.float32)
    net = lambda out: type("Net", (), {"run": lambda self, names, feeds: [out]})()
    d = object.__new__(dewarp.Dewarper)
    d.mask, d.grid, d.mask_thresh, d.skip_coverage, d.min_text = net(paper), net(g), 0.8, 0.9, 0.2
    return d


def boxed(x, y, width=100, height=20):
    return np.float32([[x, y], [x + width, y], [x + width, y + height], [x, y + height]])


BLANK, SHEET = np.zeros((800, 1000, 3), np.uint8), [boxed(120, y, 400) for y in range(150, 650, 40)]


def test_a_photo_of_two_sheets_keeps_both():
    beside = [boxed(800, 250)]                                       # one line on the second sheet
    assert two_sheets()(BLANK, quads=SHEET)[1] is True
    assert two_sheets()(BLANK)[1] is True                            # dewarp=True: every page, whatever lies beside it
    kept, flat = two_sheets()(BLANK, quads=SHEET + beside)
    assert kept is BLANK and flat is False


def test_text_beside_the_sheet_is_given_up_only_when_it_is_not_wanted():
    beside, asked = [boxed(800, 250)], []
    d = two_sheets(second_seen=False)                                # a package, or a slip too small for the net
    assert d(BLANK, quads=SHEET + beside, wanted=lambda lost: asked.append(lost))[1] is True
    assert len(asked[0]) == 1 and asked[0][0] is beside[0]
    assert d(BLANK, quads=SHEET + beside, wanted=lambda lost: True)[1] is False
    assert d(BLANK, quads=SHEET, wanted=lambda lost: pytest.fail("nothing is lost"))[1] is True


def test_no_line_is_cut():
    d = two_sheets(second_seen=False)
    assert d(BLANK, quads=SHEET + [boxed(400, 660, 250)], wanted=lambda lost: False)[1] is False     # its last digits
    assert d(BLANK, quads=SHEET + [boxed(400, 660, 190)])[1] is True                                 # only the box, 4 px


@pytest.mark.parametrize("after,flattened", [(["A", "B"], True), (["A"], False), ([], False)])
def test_a_qr_code_that_could_be_read_must_still_be_readable(flattener, monkeypatch, after, flattened):
    codes = lambda img, **k: [dict(payload=p) for p in (["B", "A"] if img.shape[1] == 1000 else after)]
    monkeypatch.setattr("aksonocr_lite.pipeline.detect_and_decode_qrs", codes)
    conv = converter(3.0)
    page = conv.page(PHOTO)                      # without the audit nobody reads the code
    assert page.flattened is True and flattener.used == 1
    conv.cfg.audit, conv.cfg.audit_glare = True, False
    page = conv.page(PHOTO)
    assert page.flattened is flattened and flattener.used == 2 and (flattened or len(page.lines) == 6)


def test_qr_codes_are_read_at_both_sizes(monkeypatch):
    """A small code on a large photo is gone at 1600 px; the page's own check still finds it, so the guard must too."""
    asked = []
    def codes(img, work_max_side=1600):
        asked.append(work_max_side)
        return [dict(payload="small" if work_max_side > 1600 else "large")]
    monkeypatch.setattr("aksonocr_lite.pipeline.detect_and_decode_qrs", codes)
    assert qr_payloads(np.zeros((3000, 4000, 3), np.uint8)) == {"small", "large"} and sorted(asked) == [1600, 4000]
    asked.clear()
    assert qr_payloads(np.zeros((800, 600, 3), np.uint8)) == {"large"} and asked == [800]


def test_a_desk_taken_for_the_page_is_not_flattened():
    far = [boxed(400, y, 150) for y in range(300, 420, 30)]
    assert two_sheets(second_seen=False, desk=True)(BLANK, quads=far)[1] is False
    assert two_sheets(second_seen=False, desk=True)(BLANK, quads=SHEET)[1] is True


@pytest.mark.parametrize("texts,sure,wanted", [
    (["โอนเงินสำเร็จ"], 0.97, True), (["1,450.75 บาท"], 0.95, True), (["โอนเงินสำเร็จ"], 0.8, False), ([""], 0.0, False),
    (["TOTAL", "351.59", "VISA"], 0.99, True),                       # a receipt in English
    (["HK5", "INC", "~", "8", "x", "K", "oo", "0", "09"], 0.99, False)])    # packages
def test_what_can_be_read_is_wanted(texts, sure, wanted):
    conv = converter(0)
    conv.rec.recognize_detailed = lambda crops, collect_audit=True: [(t, sure, sure, None, False) for t, _ in zip(texts, crops)]
    assert conv._can_be_read(PHOTO, [boxed(100, 100 + 40 * k) for k in range(len(texts))]) is wanted


def test_the_second_recognizer_has_no_say_in_what_is_wanted():
    """The bars were set with the first one. Two that agree on a scrap beside the sheet are surer of it."""
    conv, other = converter(0), object()
    conv.rec.second = other
    conv.rec.recognize_detailed = lambda crops, collect_audit=True: [("ONX", *((0.68,) * 2 if conv.rec.second is None else (0.92,) * 2), None, False)] * len(crops)
    assert conv._can_be_read(PHOTO, [boxed(100, 100)]) is False and conv.rec.second is other


def test_a_photo_that_cannot_be_flattened_is_still_read(flattener, monkeypatch):
    conv = converter(3.0)
    monkeypatch.setattr(Flattener, "__call__", lambda self, *a, **k: (_ for _ in ()).throw(MemoryError("no room")))
    with pytest.warns(UserWarning, match="without flattening.*no room"):
        page = conv.page(PHOTO)
    assert page.flattened is False and len(page.lines) == 6
    conv.cfg.dewarp = True                                           # asked for by name: say so
    with pytest.raises(MemoryError):
        conv.page(PHOTO)


def test_dewarp_true_set_later_loads_the_weights(flattener):
    conv = converter(0.0)
    conv.cfg.dewarp = True
    assert conv.page(PHOTO).flattened is True and flattener.built == 1


def test_picture_of_a_flat_page_without_weights_says_what_is_missing(flattener, monkeypatch):
    page = converter(3.0).page(PHOTO)

    def unreachable(device):
        raise OSError("dewarp_mask.onnx is not there")
    monkeypatch.setattr(dewarp, "Dewarper", unreachable)
    with pytest.raises(OSError, match="dewarp_mask"):
        converter(3.0).picture(PHOTO, page)


def test_the_flattening_nets_do_not_keep_their_working_memory(monkeypatch):
    from aksonocr_lite import models
    seen = {}
    monkeypatch.setattr(models, "model_path", lambda name: name)
    monkeypatch.setattr(models.ort, "InferenceSession", lambda name, so, providers: seen.update({name: so}))
    models.session.cache_clear()
    try:
        dewarp.Dewarper("cpu")
        models.session("det.onnx", "cpu")
    finally:
        models.session.cache_clear()
    assert {n: (s.enable_cpu_mem_arena, s.enable_mem_pattern) for n, s in seen.items()} == {
        "dewarp_mask.onnx": (False, False), "dewarp_grid.onnx": (False, False), "det.onnx": (True, True)}
