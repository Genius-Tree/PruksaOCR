"""A weights name that is neither a file nor a published model says so. Pure-python: nothing is downloaded."""
import pytest

from aksonocr_lite.models import model_path


def test_a_missing_file_is_named(monkeypatch):
    monkeypatch.delenv("AKSONOCR_WEIGHTS", raising=False)
    with pytest.raises(FileNotFoundError, match="no/such.onnx"):
        model_path("no/such.onnx")
