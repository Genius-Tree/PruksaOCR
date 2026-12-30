"""Which recognizers the website (space/app.py) reads with: the engine picked, and the weight files a server has."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("gradio")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))
app = pytest.importorskip("app")


def test_cpu_review_modes_are_local_to_each_upload(monkeypatch):
    import json

    import numpy as np

    from aksonocr_lite import Page

    conv = SimpleNamespace(cfg=app.Config())
    seen = []

    def page(img, index):
        cfg = conv.cfg
        seen.append((cfg.mode, cfg.thai_regions, cfg.thai_chart_tables, cfg.thai_quote_adaptive,
                     cfg.reading_order, cfg.table_cell_recovery))
        return Page(index, 300, 200, 0, False, "คุณกุ้ง", [], [], {}, regions=[])

    conv.page = page
    monkeypatch.setattr(app, "get_converter", lambda: conv)
    monkeypatch.setattr(app, "use_recognizer", lambda *args: None)
    monkeypatch.setattr(app, "_load_bgr_page", lambda *args: (np.full((200, 300, 3), 255, np.uint8), "test.png"))
    for preset in (app.PRESET_HISTORICAL, app.PRESET_TABLE_REVIEW, app.PRESET_GENERAL):
        out = app.run_ocr("test.png", None, 1, preset, app.REC_MODEL_STOCK, False, False, True, False, False)
        assert json.loads(out[5])["markdown"] == "คุณกุ้ง"
    assert seen == [
        ("historical", True, False, True, "layout", False),
        ("table", True, True, False, "layout", False),
        ("standard", True, False, False, "layout", False),
    ]


@pytest.fixture
def server(monkeypatch, tmp_path):
    """server(page, second, thermal): a converter without models on a server that holds these weight files."""
    def make(*files):
        for name in ("page", "second", "thermal"):
            path = tmp_path / f"{name}.onnx"
            if name in files:
                path.touch()
            monkeypatch.setattr(app, f"{name.upper()}_REC_PATH", str(path))
        for name, value in dict(_STOCK_REC_SESS="stock", _THERMAL_REC_SESS=None, _PAGE_REC=None, _BASE_RESCORER="lm").items():
            monkeypatch.setattr(app, name, value)
        monkeypatch.setattr(app, "ort_session", lambda path, device: Path(path).stem)
        monkeypatch.setattr(app, "Recognizer", lambda device, model_name, **kw: SimpleNamespace(name=Path(model_name).stem))
        return SimpleNamespace(cfg=SimpleNamespace(small_device="cpu", rec_budget=1, second_rec_path=None),
                               rec=SimpleNamespace(sess="stock", second=None, rescorer="lm", analyzer="audit"))
    return make


def reads_with(conv, choice, thai_lm=True):
    app.use_recognizer(conv, choice, thai_lm)
    assert bool(conv.cfg.second_rec_path) == (conv.rec.second is not None)      # the page rules ask the first one alone
    return conv.rec.sess, getattr(conv.rec.second, "name", None)


def test_hybrid_takes_the_best_recognizers_the_server_has(server):
    assert reads_with(server("page", "second", "thermal"), app.REC_MODEL_HYBRID) == ("page", "second")
    assert reads_with(server("page", "second"), app.REC_MODEL_PAGE) == ("page", "second")


def test_without_the_files_the_site_reads_as_before(server, tmp_path):
    conv = server()
    assert not app._has_page_rec() and reads_with(conv, app.REC_MODEL_HYBRID) == ("stock", None)
    conv = server("page", "thermal")                                            # one of the two is no use
    assert not app._has_page_rec() and reads_with(conv, app.REC_MODEL_HYBRID) == ("thermal", None)


def test_the_other_engines_never_keep_the_second_recognizer(server):
    conv = server("page", "second", "thermal")
    reads_with(conv, app.REC_MODEL_HYBRID)
    assert reads_with(conv, app.REC_MODEL_THERMAL) == ("thermal", None)
    reads_with(conv, app.REC_MODEL_PAGE)
    assert reads_with(conv, app.REC_MODEL_STOCK) == ("stock", None)


def test_the_language_model_switch_reaches_both(server):
    conv = server("page", "second")
    reads_with(conv, app.REC_MODEL_HYBRID, thai_lm=False)
    assert conv.rec.rescorer is None and conv.rec.second.rescorer is None and conv.rec.second.analyzer == "audit"
    reads_with(conv, app.REC_MODEL_HYBRID)
    assert conv.rec.rescorer == conv.rec.second.rescorer == "lm"
