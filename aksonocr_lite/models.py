"""Model files and ONNX Runtime sessions.

Weights are fetched from the Hugging Face Hub on first use and cached by huggingface_hub.
Set AKSONOCR_WEIGHTS=/path/to/dir to use a local directory with the same file names instead.
Set AKSONOCR_THREADS=N to fix the CPU threads per ONNX session (default: min(usable cores, 16)).
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import onnxruntime as ort

ort.set_default_logger_severity(3)  # silence per-node fallback warnings from the CUDA provider

# file name -> (hf repo, file in repo). layout/det/doc_ori/textline_ori are unchanged copies of the official
# PaddlePaddle ONNX exports (Apache-2.0), mirrored so every file loads from one repo.
MODEL_FILES = {
    "layout.onnx": ("Remtir/AksonOCR-Lite", "layout.onnx"),
    "det.onnx": ("Remtir/AksonOCR-Lite", "det.onnx"),
    # Smaller tiers of the same detector family (official PaddlePaddle ONNX exports, Apache-2.0), fetched only
    # when Config.det_model asks for them. Same pre/post-processing as det.onnx (PP-OCRv6_medium_det).
    "det_small.onnx": ("PaddlePaddle/PP-OCRv6_small_det_onnx", "inference.onnx"),
    "det_tiny.onnx": ("PaddlePaddle/PP-OCRv6_tiny_det_onnx", "inference.onnx"),
    "doc_ori.onnx": ("Remtir/AksonOCR-Lite", "doc_ori.onnx"),
    "textline_ori.onnx": ("Remtir/AksonOCR-Lite", "textline_ori.onnx"),
    "rec.onnx": ("Remtir/AksonOCR-Lite", "rec.onnx"),
    "rec_charset.json": ("Remtir/AksonOCR-Lite", "rec_charset.json"),
    "tatr.onnx": ("Remtir/AksonOCR-Lite", "tatr.onnx"),
    "dewarp_mask.onnx": ("Remtir/AksonOCR-Lite", "dewarp_mask.onnx"),
    "dewarp_grid.onnx": ("Remtir/AksonOCR-Lite", "dewarp_grid.onnx"),
    "config.json": ("Remtir/AksonOCR-Lite", "config.json"),  # pipeline manifest (also what the Hub counts downloads by)
    # Phase 2 / 2.5 optional Apache-2.0 official PaddlePaddle ONNX table structure & cell detection models (lazy)
    "layout_v4.onnx": ("PaddlePaddle/PP-DocLayoutV4_onnx", "inference.onnx"),
    "table_cls.onnx": ("PaddlePaddle/PP-LCNet_x1_0_table_cls_onnx", "inference.onnx"),
    "slanet_plus.onnx": ("PaddlePaddle/SLANet_plus_onnx", "inference.onnx"),
    "slanext_wired.onnx": ("PaddlePaddle/SLANeXt_wired_onnx", "inference.onnx"),
    "slanext_wireless.onnx": ("PaddlePaddle/SLANeXt_wireless_onnx", "inference.onnx"),
    "table_cell_det_wired.onnx": ("PaddlePaddle/RT-DETR-L_wired_table_cell_det_onnx", "inference.onnx"),
    "table_cell_det_wireless.onnx": ("PaddlePaddle/RT-DETR-L_wireless_table_cell_det_onnx", "inference.onnx"),
}


def model_path(name: str) -> str:
    if name == "rec.onnx":
        rec_override = os.getenv("PRUKSAOCR_REC_ONNX")
        if rec_override:
            p = Path(rec_override)
            if not p.exists():
                raise FileNotFoundError(f"{p} not found (PRUKSAOCR_REC_ONNX={rec_override})")
            return str(p)
    if os.path.isabs(name) or Path(name).is_file():
        p = Path(name)
        if not p.exists():
            raise FileNotFoundError(f"{p} not found")
        return str(p)
    local = os.getenv("AKSONOCR_WEIGHTS")
    if local:
        p = Path(local) / name
        if not p.exists():
            raise FileNotFoundError(f"{p} not found (AKSONOCR_WEIGHTS={local})")
        return str(p)
    from huggingface_hub import hf_hub_download

    if name not in MODEL_FILES:
        raise FileNotFoundError(f"{name}: no such file, and not one of the published weights")
    repo, fname = MODEL_FILES[name]
    return hf_hub_download(repo, fname)


def touch_manifest() -> None:
    """Fetch config.json from the model repo once per load() (cached; skipped offline or with local weights)."""
    if os.getenv("AKSONOCR_WEIGHTS"):
        return
    try:
        model_path("config.json")
    except Exception:  # noqa: BLE001 (offline, no network: the weights are already cached)
        pass


def providers(device: str = "auto") -> list:
    avail = ort.get_available_providers()
    if device == "cpu" or (device == "auto" and "CUDAExecutionProvider" not in avail):
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" not in avail:
        raise RuntimeError("device='cuda' requested but onnxruntime-gpu with CUDA is not installed")
    # inputs have a dynamic width: cuDNN EXHAUSTIVE costs ~1 s per new shape, HEURISTIC ~0.5 s, DEFAULT ~50 ms
    opts = {"cudnn_conv_algo_search": "DEFAULT"}
    if os.getenv("AKSONOCR_GPU_MEM_GB"):  # cap each session's CUDA memory pool (several processes sharing one GPU)
        opts.update(gpu_mem_limit=int(float(os.environ["AKSONOCR_GPU_MEM_GB"]) * 2**30),
                    arena_extend_strategy="kSameAsRequested")
    return [("CUDAExecutionProvider", opts), "CPUExecutionProvider"]


_FIXED_SHAPE_COREML_MODELS = frozenset({
    "layout.onnx",
    "layout_v4.onnx",
    "table_cell_det_wired.onnx",
    "table_cell_det_wireless.onnx",
})


@lru_cache(maxsize=1)
def _apple_pcores() -> int | None:
    """Return physical performance-core count on Apple Silicon so ORT threads don't spill onto slow E-cores."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return None
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.perflevel0.physicalcpu"], timeout=2, text=True).strip()
        val = int(out)
        return val if val > 0 else None
    except Exception:  # noqa: BLE001
        return None


def cpu_threads() -> int:
    """Usable cores: honours cgroup CPU quota on Linux and caps to Apple Silicon P-cores (<= 8) on arm64 macOS."""
    pcores = _apple_pcores()
    if pcores is not None:
        return min(pcores, 8)
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return n


@lru_cache(maxsize=None)
def session(name: str, device: str = "auto", threads: int = 0, keep_memory: bool = True) -> ort.InferenceSession:
    """keep_memory=False: hand the working memory back after every run instead of keeping it for the next one. For a
    large net that few pages need; the output is the same."""
    so = ort.SessionOptions()
    so.enable_cpu_mem_arena = so.enable_mem_pattern = keep_memory
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = threads or int(os.getenv("AKSONOCR_THREADS", 0)) or min(cpu_threads(), 16)
    so.log_severity_level = 3
    provs = providers(device)
    if (
        os.getenv("AKSONOCR_COREML") == "1"
        and device in ("auto", "cpu")
        and name in _FIXED_SHAPE_COREML_MODELS
        and "CoreMLExecutionProvider" in ort.get_available_providers()
    ):
        provs = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(model_path(name), so, providers=provs)
