"""The website while the computer behind its VLM is off: the engines that need the VLM cannot be picked, and the CPU reads."""
import http.server
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aksonocr_lite import schema
from aksonocr_lite.vlm import check_vlm_server

gr = pytest.importorskip("gradio")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))
app = pytest.importorskip("app")


@pytest.fixture
def vlm(monkeypatch):
    """vlm(answers): a website set up with a VLM that answers or not. Returns the list of times it was asked."""
    def make(answers, url="http://vlm.test/v1"):
        asked = []
        monkeypatch.setattr(app, "VLM_URL", url)
        monkeypatch.setattr(app, "_VLM_SEEN", (float("-inf"), False))
        monkeypatch.setattr(app, "check_vlm_server", lambda base, **kw: asked.append(base) or (answers, []))
        return asked
    return make


def _radio():
    return next(b for b in app.build_demo().blocks.values() if isinstance(b, gr.Radio))


def test_the_cpu_is_picked_until_the_vlm_has_answered(vlm):
    vlm(False)
    radio = _radio()
    assert [c[0] for c in radio.choices] == [*app.VLM_ENGINES, *app._cpu_engines()]          # shown, though switched off
    assert radio.value == app._cpu_engines()[0] and radio.value not in app.VLM_ENGINES


def test_hybrid_auto_is_picked_only_while_the_vlm_answers(vlm):
    vlm(True)
    on, engine, hint = app._offer_vlm()
    assert on is True and engine["value"] == app.REC_MODEL_HYBRID and "Hybrid Auto" in hint
    vlm(False)
    on, engine, hint = app._offer_vlm()
    assert on is False and "value" not in engine and "VLM ปิดอยู่" in hint               # what the visitor picked stays


def test_a_website_without_a_vlm_does_not_speak_of_one(vlm):
    asked = vlm(True, url="")
    assert [c[0] for c in _radio().choices] == app._cpu_engines()
    assert app._vlm_answers() is False and asked == [] and "VLM" not in app._engine_hint(False)


def test_the_vlm_is_asked_again_only_after_a_while(vlm, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(app.time, "monotonic", lambda: now[0])
    asked = vlm(False)
    for now[0] in (1000.0, 1010.0, 1019.0):
        assert app._vlm_answers() is False
    assert len(asked) == 1
    now[0] = 1021.0
    app._vlm_answers()
    assert len(asked) == 2


@pytest.fixture
def read(monkeypatch):
    """read(engine): a page that asks for the VLM, read with an engine. The VLM must not be sent a page."""
    page = schema.Page(index=0, width=300, height=200, rotation=0, dewarped=False, markdown="ก ข", lines=[], blocks=[], timings={})
    monkeypatch.setattr(app, "get_converter", lambda: SimpleNamespace(cfg=SimpleNamespace(), page=lambda img, index=0: page))
    monkeypatch.setattr(app, "use_recognizer", lambda *a: None)
    monkeypatch.setattr(app, "_load_bgr_page", lambda *a: (np.full((200, 300, 3), 255, np.uint8), "page.jpg"))
    monkeypatch.setattr(app, "should_escalate_to_vlm", lambda p: SimpleNamespace(escalate=True, to_dict=lambda: {"reasons": []}))
    monkeypatch.setattr(app, "get_vlm_converter", lambda: pytest.fail("a page was sent to a VLM that is off"))
    return lambda engine: app.run_ocr("page.jpg", None, 1, app.PRESET_GENERAL, engine, False, False, True, False, False)


def test_a_page_opened_before_the_vlm_went_off_still_reads(vlm, read):
    vlm(False)
    assert read(app.REC_MODEL_HYBRID)[4] == "ก ข"
    with pytest.raises(gr.Error, match=app._cpu_engines()[0]):                              # says what to pick instead
        read(app.REC_MODEL_VLM)


def test_a_vlm_that_wants_a_key_is_there_too():
    class Server(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            ok = self.path == "/v1/models" and self.headers.get("Authorization") == "Bearer k"
            self.send_response(200 if ok else 401)
            self.end_headers()
            self.wfile.write(b'{"data": [{"id": "m"}]}' if ok else b"{}")

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        assert check_vlm_server(url, api_key="k") == (True, ["m"])
        assert check_vlm_server(url) == (False, [])
    finally:
        server.shutdown()
        server.server_close()
    assert check_vlm_server(url, api_key="k") == (False, [])
