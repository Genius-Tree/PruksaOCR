"""Tests for version consistency and eval.bench_layout_fixes worker import isolation."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

import aksonocr_lite
from eval.bench_layout_fixes import ROOT_DIR, _WORKER_BOOTSTRAP, _worker_env


def test_version_matches_pyproject() -> None:
    text = (ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    assert m is not None, "Could not find version in pyproject.toml"
    pyproject_version = m.group(1)
    assert aksonocr_lite.__version__ == "1.0.0"
    assert aksonocr_lite.__version__ == pyproject_version


def test_worker_bootstrap_prefers_base_src_over_cwd_root(tmp_path: Path) -> None:
    fake_base = tmp_path / "base_src"
    pkg_dir = fake_base / "aksonocr_lite"
    pkg_dir.mkdir(parents=True)
    init_file = pkg_dir / "__init__.py"
    init_file.write_text('__version__ = "0.0.0-fake-base"\n', encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-c", _WORKER_BOOTSTRAP + "\nprint(aksonocr_lite.__file__)"],
        cwd=ROOT_DIR,
        env=_worker_env(f"{fake_base}{os.pathsep}{ROOT_DIR}"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert os.path.realpath(proc.stdout.strip()) == os.path.realpath(init_file)


def test_worker_bootstrap_fails_when_base_src_missing_package(tmp_path: Path) -> None:
    empty_base = tmp_path / "empty_base"
    empty_base.mkdir(parents=True)

    proc = subprocess.run(
        [sys.executable, "-c", _WORKER_BOOTSTRAP + "\nprint(aksonocr_lite.__file__)"],
        cwd=ROOT_DIR,
        env=_worker_env(f"{empty_base}{os.pathsep}{ROOT_DIR}"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Loaded aksonocr_lite from" in proc.stderr


def test_worker_bootstrap_loads_root_dir_for_new_worker() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _WORKER_BOOTSTRAP + "\nprint(aksonocr_lite.__file__)"],
        cwd=ROOT_DIR,
        env=_worker_env(str(ROOT_DIR)),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert os.path.realpath(proc.stdout.strip()) == os.path.realpath(ROOT_DIR / "aksonocr_lite" / "__init__.py")
