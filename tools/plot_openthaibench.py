"""Generate publication-grade Light & Dark PNG benchmark charts for PruksaOCR README & BENCHMARKS.md
directly from verified `eval/openthaibench_v1_results.json` (415 Thai pages, 36 official models).

Usage:
    python tools/plot_openthaibench.py --results eval/openthaibench_v1_results.json --out assets/charts
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402


THEMES = {
    "light": dict(
        bg="#ffffff",
        card="#f6f8fa",
        ink="#1f2329",
        muted="#59636e",
        grid="#e5e7eb",
        ours="#059669",        # Pruksa Emerald
        ours_alt="#34d399",    # Pruksa Emerald light (rows mode)
        ours_edge="#047857",
        cpu="#94a3b8",         # Other CPU/System OCR
        vlm="#cbd5e1",         # Open VLM (GPU)
        api="#e2e8f0",         # Paid Frontier API
        pill_ec="#d0d7de",
        pill_ours_ec="#059669",
        pill_ours_bg="#ecfdf5",
    ),
    "dark": dict(
        bg="#0d1117",
        card="#161b22",
        ink="#e6edf3",
        muted="#8b949e",
        grid="#262c36",
        ours="#10b981",
        ours_alt="#6ee7b7",
        ours_edge="#34d399",
        cpu="#64748b",
        vlm="#475569",
        api="#334155",
        pill_ec="#30363d",
        pill_ours_ec="#10b981",
        pill_ours_bg="#064e3b",
    ),
}

OURS = "pruksaocr (default)"
OURS_ROWS = "pruksaocr (--reading-order rows)"
V1 = "aksonocr-lite-v4 (V4+layout+rescue)"          # PruksaOCR 1.0 as first released

# Curated representative peers across Paid API, Open VLM, and CPU/System tiers
ENGINE_META = {
    OURS:                                  ("PruksaOCR (default)", "ours"),
    OURS_ROWS:                             ("PruksaOCR (rows)", "ours_alt"),
    "gpt-6.2-sol":                         ("GPT-6.2 Sol", "api"),
    "gpt-6.2-astra":                       ("GPT-6.2 Astra", "api"),
    "gemini-4-argon":                      ("Gemini 4 Argon", "api"),
    "gemini-3.8-flash":                    ("Gemini 3.8 Flash", "api"),
    "gpt-6.1-terra":                       ("GPT-6.1 Terra", "api"),
    "muse-spark-1.3":                      ("Muse Spark 1.3", "api"),
    "muse-glimmer-30b":                    ("Muse Glimmer 30B", "vlm"),
    "openthai2.2-ocr-markdown-2.2.2":      ("OpenThai2.2 MD", "vlm"),
    "gemma-4-31b-10k-context":             ("Gemma 4 31B", "vlm"),
    "gemini-3.1-pro-preview":              ("Gemini 3.1 Pro", "api"),
    "typhoon-ocr-v2-2b":                   ("Typhoon V2 2B", "vlm"),
    "p220-thaiocr-9b":                     ("P220-ThaiOCR 9B", "vlm"),
    "openthai2.2-ocr-text-2.2.1":          ("OpenThai2.2 Text", "vlm"),
    "ovisocr3":                            ("OvisOCR3", "vlm"),
    "gemini-2.5-flash-nov-2026-run":       ("Gemini 2.5 Flash", "api"),
    "pathumma-vision-3.0.0-preview":       ("Pathumma 3.0", "vlm"),
    "dots.mocr":                           ("dots.mocr", "vlm"),
    "oneocr-windows-snipping-tool-engine": ("OneOCR (Win)", "cpu"),
    "typhoon-ocr-v2-0.8b":                 ("Typhoon V2 0.8B", "vlm"),
    "apple-vision-macos":                  ("Apple Vision", "cpu"),
    "qwen3-vl-8b-instruct":                ("Qwen3-VL 8B", "vlm"),
    "google-cloud-vision-document-text-detection": ("Google Cloud Vision", "api"),
    "paddleocr":                           ("PaddleOCR", "cpu"),
    "tesseract-tha-eng":                   ("Tesseract", "cpu"),
}


def rank(rows: dict, key: str, value=lambda r: r["acc"]) -> int:
    """Place of `key` among the published engines (our own other runs do not count)."""
    return 1 + sum(value(r) > value(rows[key]) for n, r in rows.items() if not n.startswith(("aksonocr", "pruksaocr")))


def with_all_ahead(keys: list[str], rows: dict, value) -> list[str]:
    """`keys` and every published engine that scores higher than our default: a chart must not leave out who is ahead."""
    ahead = [n for n, r in rows.items() if not n.startswith(("aksonocr", "pruksaocr")) and value(r) > value(rows[OURS])]
    if unnamed := [n for n in ahead if n not in ENGINE_META]:
        raise SystemExit(f"add a chart label to ENGINE_META for: {', '.join(unnamed)}")
    return keys + [n for n in ahead if n not in keys]


def _color_for(kind: str, c: dict) -> str:
    return c[kind]


def _bar_chart(
    items: list[tuple[str, float, str]],
    *,
    title: str,
    subtitle: str,
    footer: str,
    theme: str,
    out_path: Path,
    ylabel: str = "Accuracy (%)",
    ylim: tuple[float, float] | None = None,
    figsize: tuple[float, float] | None = None,
    show_legend: bool = True,
) -> None:
    """Clean editorial vertical bar chart matching AksonOCR-Lite's visual standard with Pruksa Emerald highlights."""
    c = THEMES[theme]
    plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": 10})
    n = len(items)
    w, h = figsize or (max(10.5, n * 0.72 + 1.8), 5.6)
    fig, ax = plt.subplots(figsize=(w, h), facecolor=c["bg"])
    ax.set_facecolor(c["bg"])

    vals = [v for _, v, _ in items]
    if ylim is None:
        lo = max(0.0, math.floor((min(vals) - 5.0) / 5.0) * 5.0)
        hi = min(100.0, max(vals) + max(4.0, (max(vals) - lo) * 0.20))
    else:
        lo, hi = ylim

    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(c["grid"])
    ax.spines["bottom"].set_linewidth(1.0)
    ax.grid(True, axis="y", color=c["grid"], linewidth=0.85, zorder=0)
    ax.tick_params(axis="y", colors=c["muted"], length=0, pad=8, labelsize=9.5)
    ax.tick_params(axis="x", length=0, pad=7)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))

    for i, (label, val, kind) in enumerate(items):
        is_ours = kind in ("ours", "ours_alt")
        bar_c = _color_for(kind, c)
        ec = c["ours_edge"] if is_ours else c["bg"]
        lw = 1.4 if is_ours else 0.8
        ax.bar(i, val - lo, bottom=lo, width=0.66, color=bar_c, edgecolor=ec, linewidth=lw, zorder=3)
        ax.annotate(
            f"{val:.2f}",
            (i, val),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.6 if n > 14 else 9.2,
            fontweight="bold" if is_ours else "normal",
            color=c["ink"],
            zorder=5,
            bbox=dict(
                boxstyle="round,pad=0.26,rounding_size=0.22",
                fc=c["pill_ours_bg"] if is_ours else c["bg"],
                ec=c["pill_ours_ec"] if is_ours else c["pill_ec"],
                lw=1.1 if is_ours else 0.8,
            ),
        )

    ax.set_xlim(-0.65, n - 0.35)
    ax.set_ylim(lo, hi)
    ax.set_xticks(range(n))
    ax.set_xticklabels([lbl for lbl, _, _ in items], rotation=32, ha="right", rotation_mode="anchor", fontsize=9.0)
    for tick, (_, _, kind) in zip(ax.get_xticklabels(), items):
        is_ours = kind in ("ours", "ours_alt")
        tick.set_color(c["ours"] if kind == "ours" else (c["ink"] if is_ours else c["muted"]))
        tick.set_fontweight("bold" if is_ours else "normal")

    if lo > 0:
        ax.text(
            1.0, 1.02, f"axis starts at {lo:g}%", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8.8, style="italic", color=c["muted"],
        )

    ax.set_ylabel(ylabel, color=c["muted"], fontsize=9.5, labelpad=8)
    fig.text(0.055, 0.955, title, color=c["ink"], fontsize=14.0, fontweight="bold", va="top")
    fig.text(0.055, 0.902, subtitle, color=c["muted"], fontsize=9.8, va="top")

    if show_legend:
        handles = [
            Patch(facecolor=c["ours"], edgecolor=c["ours_edge"], lw=1.2, label="PruksaOCR (CPU ONNX, $0 API)"),
            Patch(facecolor=c["cpu"], edgecolor=c["bg"], label="Other CPU / System OCR"),
            Patch(facecolor=c["vlm"], edgecolor=c["bg"], label="Open VLM (GPU)"),
            Patch(facecolor=c["api"], edgecolor=c["bg"], label="Paid Frontier API"),
        ]
        if any(k == "ours_alt" for _, _, k in items):
            handles.insert(1, Patch(facecolor=c["ours_alt"], edgecolor=c["ours_edge"], lw=1.2, label="PruksaOCR (--reading-order rows)"))
        ax.legend(
            handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.09),
            ncol=min(len(handles), 5), frameon=False, fontsize=8.5,
            labelcolor=c["muted"], handlelength=1.1, columnspacing=1.2,
        )

    fig.text(0.055, 0.02, footer, color=c["muted"], fontsize=8.3, va="bottom")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.79 if show_legend else 0.84, bottom=0.24)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=c["bg"])
    plt.close(fig)


def _budget(row: dict) -> float:
    return row["sets"]["budget"]


def _dual_panel_budget(by_name: dict, num_by_name: dict, theme: str, out_path: Path) -> None:
    """Two side-by-side horizontal bar panels for Thai Parliament Budget PDFs: Overall & Strict Numeric."""
    c = THEMES[theme]
    plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": 9.8})
    keys = [
        OURS_ROWS,
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gemini-4-argon",
        "oneocr-windows-snipping-tool-engine",
        "dots.mocr",
        "openthai2.2-ocr-markdown-2.2.2",
        "typhoon-ocr-v2-2b",
        OURS,
        "gemma-4-31b-10k-context",
        "paddleocr",
        "gemini-3.1-pro-preview",
        "google-cloud-vision-document-text-detection",
        "apple-vision-macos",
    ]
    keys = with_all_ahead(with_all_ahead(keys, by_name, _budget), num_by_name, _budget)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.4), facecolor=c["bg"])

    specs = [
        (axes[0], "Budget PDFs Overall Accuracy (54 pages) ↑", lambda k: by_name[k]["sets"]["budget"], (45, 84)),
        (axes[1], "Budget Strict Numeric Accuracy (digits, . ,) ↑", lambda k: num_by_name[k]["sets"]["budget"], (50, 93)),
    ]
    for ax, ptitle, getter, (lo, hi) in specs:
        ax.set_facecolor(c["bg"])
        ranked = sorted(keys, key=getter)  # bottom to top
        for sp in ("top", "right", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(c["grid"])
        ax.grid(True, axis="x", color=c["grid"], linewidth=0.8, zorder=0)
        ax.tick_params(axis="x", colors=c["muted"], length=0, pad=6, labelsize=8.8)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.set_title(ptitle, loc="left", color=c["ink"], fontsize=11.0, fontweight="bold", pad=10)

        labels = []
        for idx, k in enumerate(ranked):
            lbl, kind = ENGINE_META[k]
            lbl = lbl.replace("\n", " ")
            labels.append(lbl)
            val = getter(k)
            is_ours = kind in ("ours", "ours_alt")
            ax.barh(
                idx, val - lo, left=lo, height=0.66,
                color=_color_for(kind, c),
                edgecolor=c["ours_edge"] if is_ours else c["bg"],
                linewidth=1.3 if is_ours else 0.7,
                zorder=3,
            )
            ax.text(
                val + 0.55, idx, f"{val:.2f}%",
                va="center", ha="left", fontsize=8.7,
                fontweight="bold" if is_ours else "normal",
                color=c["ours"] if kind == "ours" else (c["ink"] if is_ours else c["muted"]),
            )
        ax.set_yticks(range(len(ranked)))
        ax.set_yticklabels(labels, fontsize=8.8)
        for tick, k in zip(ax.get_yticklabels(), ranked):
            _, kind = ENGINE_META[k]
            is_ours = kind in ("ours", "ours_alt")
            tick.set_color(c["ours"] if kind == "ours" else (c["ink"] if is_ours else c["muted"]))
            tick.set_fontweight("bold" if is_ours else "normal")
        ax.set_xlim(lo, hi)

    handles = [
        Patch(facecolor=c["ours_alt"], edgecolor=c["ours_edge"], lw=1.2, label=f"PruksaOCR (--reading-order rows, #{rank(by_name, OURS_ROWS, _budget)} Budget / #{rank(num_by_name, OURS_ROWS, _budget)} Num)"),
        Patch(facecolor=c["ours"], edgecolor=c["ours_edge"], lw=1.2, label="PruksaOCR (default)"),
        Patch(facecolor=c["cpu"], edgecolor=c["bg"], label="CPU / System OCR"),
        Patch(facecolor=c["vlm"], edgecolor=c["bg"], label="Open VLM"),
        Patch(facecolor=c["api"], edgecolor=c["bg"], label="Paid Frontier API"),
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.035, 0.905),
        ncol=3, frameon=False, fontsize=8.5, labelcolor=c["muted"], handlelength=1.1,
    )
    fig.text(0.035, 0.965, "Thai Parliament Budget PDFs: Overall & Numeric Accuracy", color=c["ink"], fontsize=14.0, fontweight="bold", va="top")
    fig.text(
        0.035, 0.018,
        "Source: iapp/OpenThaiOCR-Bench-v1 (54 Thai Parliament Budget pages), official ocrbench_score.py + strict numeric stream accuracy.",
        color=c["muted"], fontsize=8.3,
    )
    fig.subplots_adjust(left=0.155, right=0.975, top=0.77, bottom=0.09, wspace=0.45)
    fig.savefig(out_path, dpi=200, facecolor=c["bg"])
    plt.close(fig)


def _three_set_grid(by_name: dict, theme: str, out_path: Path) -> None:
    """3-panel horizontal comparison for Royal Gazette (47), Old Books (61), and OCR104 (58)."""
    c = THEMES[theme]
    plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": 9.3})
    keys = [
        "gpt-6.2-sol",
        "openthai2.2-ocr-markdown-2.2.2",
        "gemma-4-31b-10k-context",
        OURS,
        "typhoon-ocr-v2-2b",
        "p220-thaiocr-9b",
        "gemini-2.5-flash-nov-2026-run",
        "oneocr-windows-snipping-tool-engine",
        "apple-vision-macos",
        "google-cloud-vision-document-text-detection",
        "paddleocr",
        "tesseract-tha-eng",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 6.4), facecolor=c["bg"])
    panels = [
        (axes[0], "Royal Gazette (47 pages) ↑", "royal_gazette", (75, 100)),
        (axes[1], "Old Books (61 vintage pages) ↑", "old_books", (48, 90)),
        (axes[2], "OCR104 (58 pages) ↑", "ocr104", (75, 103.5)),
    ]
    for ax, ptitle, skey, (lo, hi) in panels:
        ax.set_facecolor(c["bg"])
        ranked = sorted(with_all_ahead(keys, by_name, lambda r: r["sets"][skey]), key=lambda k: by_name[k]["sets"][skey])
        for sp in ("top", "right", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(c["grid"])
        ax.grid(True, axis="x", color=c["grid"], linewidth=0.8, zorder=0)
        ax.tick_params(axis="x", colors=c["muted"], length=0, pad=5, labelsize=8.3)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.set_title(ptitle, loc="left", color=c["ink"], fontsize=10.5, fontweight="bold", pad=10)

        labels = []
        for idx, k in enumerate(ranked):
            lbl, kind = ENGINE_META[k]
            lbl = lbl.replace("\n(V4+D2RO, CPU)", " (CPU)")
            labels.append(lbl)
            val = by_name[k]["sets"][skey]
            is_ours = kind == "ours"
            ax.barh(
                idx, val - lo, left=lo, height=0.66,
                color=_color_for(kind, c),
                edgecolor=c["ours_edge"] if is_ours else c["bg"],
                linewidth=1.3 if is_ours else 0.7,
                zorder=3,
            )
            ax.text(
                val + 0.45, idx, f"{val:.1f}%",
                va="center", ha="left", fontsize=8.3,
                fontweight="bold" if is_ours else "normal",
                color=c["ours"] if is_ours else c["muted"],
            )
        ax.set_yticks(range(len(ranked)))
        ax.set_yticklabels(labels, fontsize=8.4)
        for tick, k in zip(ax.get_yticklabels(), ranked):
            _, kind = ENGINE_META[k]
            tick.set_color(c["ours"] if kind == "ours" else c["muted"])
            tick.set_fontweight("bold" if kind == "ours" else "normal")
        ax.set_xlim(lo, hi)

    fig.text(0.03, 0.96, "Per-Category Breakdown: Royal Gazette, Old Books & OCR104", color=c["ink"], fontsize=13.8, fontweight="bold", va="top")
    fig.text(
        0.03, 0.02,
        "Source: iapp/OpenThaiOCR-Bench-v1 (official ocrbench_score.py). Highlighted in emerald: PruksaOCR (default settings, CPU ONNX).",
        color=c["muted"], fontsize=8.3,
    )
    fig.subplots_adjust(left=0.11, right=0.985, top=0.83, bottom=0.10, wspace=0.52)
    fig.savefig(out_path, dpi=200, facecolor=c["bg"])
    plt.close(fig)


def _progression_chart(by_name: dict, theme: str, out_path: Path) -> None:
    """Verified engineering progression across all 415 OpenThaiOCR-Bench-v1 pages (accuracy)."""
    c = THEMES[theme]
    plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": 10})
    now, rows_now = by_name[OURS], by_name[OURS_ROWS]
    stages = [
        ("Baseline\n(V3 + rows)", 82.51, "#19/37"),
        ("+ Diacritics &\nOrphan Fix", 85.44, "#14/37"),
        ("+ Orient & Layout\nOrder (V3)", 87.10, "#12/37"),
        ("PruksaOCR 1.0\n(LayoutV4 D2RO)", by_name[V1]["acc"], f"#{rank(by_name, V1)}/37"),
        ("Now: Thai LM\n& Page Rules", now["acc"], f"#{rank(by_name, OURS)}/37"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), facecolor=c["bg"], gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Overall accuracy bars
    ax1.set_facecolor(c["bg"])
    for sp in ("top", "right", "left"):
        ax1.spines[sp].set_visible(False)
    ax1.spines["bottom"].set_color(c["grid"])
    ax1.grid(True, axis="y", color=c["grid"], linewidth=0.8, zorder=0)
    ax1.tick_params(axis="y", colors=c["muted"], length=0, pad=6)
    ax1.tick_params(axis="x", length=0, pad=7)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    xs = range(len(stages))
    bar_cols = [c["cpu"], c["vlm"], c["vlm"], c["ours_alt"], c["ours"]]
    for i, (lbl, acc, rk) in enumerate(stages):
        is_last = i == len(stages) - 1
        ax1.bar(i, acc - 78, bottom=78, width=0.56, color=bar_cols[i],
                edgecolor=c["ours_edge"] if is_last else c["bg"], linewidth=1.5 if is_last else 0.8, zorder=3)
        ax1.annotate(
            f"{acc:.2f}%\n({rk})",
            (i, acc), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom",
            fontsize=8.6, fontweight="bold" if is_last else "normal", color=c["ink"],
            bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.22",
                      fc=c["pill_ours_bg"] if is_last else c["bg"],
                      ec=c["pill_ours_ec"] if is_last else c["pill_ec"], lw=1.1 if is_last else 0.8),
        )
    ax1.set_ylim(78, 93)
    ax1.set_xticks(list(xs))
    ax1.set_xticklabels([s[0] for s in stages], fontsize=8.8)
    for idx, tick in enumerate(ax1.get_xticklabels()):
        tick.set_color(c["ours"] if idx == len(stages) - 1 else c["muted"])
        tick.set_fontweight("bold" if idx == len(stages) - 1 else "normal")
    ax1.set_title("Overall Accuracy (415 pages) ↑", loc="left", color=c["ink"], fontsize=11.0, fontweight="bold", pad=10)

    # Right: Before vs After by set
    ax2.set_facecolor(c["bg"])
    for sp in ("top", "right", "bottom"):
        ax2.spines[sp].set_visible(False)
    ax2.spines["left"].set_color(c["grid"])
    ax2.grid(True, axis="x", color=c["grid"], linewidth=0.8, zorder=0)
    ax2.tick_params(axis="x", colors=c["muted"], length=0, pad=5, labelsize=8.6)
    ax2.tick_params(axis="y", length=0, pad=6)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    sets_cmp = [
        ("Old Books (61)", 66.41, now["sets"]["old_books"]),
        ("ThaiOCRBench (195)", 82.73, now["sets"]["thaiocrbench"]),
        ("Royal Gazette (47)", 92.86, now["sets"]["royal_gazette"]),
        ("OCR104 (58)", 95.21, now["sets"]["ocr104"]),
        ("Budget rows (54)", 75.33, rows_now["sets"]["budget"]),
    ]
    h_bar = 0.34
    for i, (sname, b0, b1) in enumerate(sets_cmp):
        ax2.barh(i - h_bar / 2, b0 - 55, left=55, height=h_bar, color=c["cpu"], edgecolor=c["bg"], zorder=3, label="Baseline" if i == 0 else None)
        ax2.barh(i + h_bar / 2, b1 - 55, left=55, height=h_bar, color=c["ours"], edgecolor=c["ours_edge"], lw=1.0, zorder=3, label="PruksaOCR now" if i == 0 else None)
        ax2.text(b1 + 0.6, i + h_bar / 2, f"+{b1 - b0:.2f}pp", va="center", ha="left", fontsize=8.5, fontweight="bold", color=c["ours"])
    ax2.set_yticks(range(len(sets_cmp)))
    ax2.set_yticklabels([s[0] for s in sets_cmp], fontsize=8.8, color=c["ink"])
    ax2.set_xlim(55, 106)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=8.4, labelcolor=c["muted"])
    ax2.set_title("Per-Category Gains (Baseline → Now)", loc="left", color=c["ink"], fontsize=11.0, fontweight="bold", pad=10)

    fig.text(0.04, 0.96, f"PruksaOCR Engineering Progression: +{now['acc'] - stages[0][1]:.2f} pp Accuracy on CPU", color=c["ink"], fontsize=13.6, fontweight="bold", va="top")
    fig.text(0.04, 0.02, "Evaluated on all 415 real Thai pages of iapp/OpenThaiOCR-Bench-v1 (official ocrbench_score.py, Apple Silicon CPU ONNX, $0 API).", color=c["muted"], fontsize=8.3)
    fig.subplots_adjust(left=0.06, right=0.975, top=0.81, bottom=0.18, wspace=0.42)
    fig.savefig(out_path, dpi=200, facecolor=c["bg"])
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate PruksaOCR Light & Dark benchmark PNG charts")
    ap.add_argument("--results", default="eval/openthaibench_v1_results.json")
    ap.add_argument("--out", default="assets/charts")
    a = ap.parse_args()

    data = json.loads(Path(a.results).read_text(encoding="utf-8"))
    by_name = {r["name"]: r for r in data["official_leaderboard"]}
    num_by_name = {r["name"]: r for r in data["numeric_leaderboard"]}
    out = Path(a.out)
    ours, thai = by_name[OURS], (lambda k: by_name[k]["sets"]["thaiocrbench"])
    vs_oneocr = ours["acc"] - by_name["oneocr-windows-snipping-tool-engine"]["acc"]

    overall_keys = [
        "gpt-6.2-sol",
        "muse-spark-1.3",
        "muse-glimmer-30b",
        "gemini-4-argon",
        "openthai2.2-ocr-markdown-2.2.2",
        "gemma-4-31b-10k-context",
        "gemini-3.1-pro-preview",
        OURS,
        "typhoon-ocr-v2-2b",
        OURS_ROWS,
        "p220-thaiocr-9b",
        "openthai2.2-ocr-text-2.2.1",
        "ovisocr3",
        "gemini-2.5-flash-nov-2026-run",
        "pathumma-vision-3.0.0-preview",
        "dots.mocr",
        "oneocr-windows-snipping-tool-engine",
        "typhoon-ocr-v2-0.8b",
        "apple-vision-macos",
        "qwen3-vl-8b-instruct",
        "google-cloud-vision-document-text-detection",
        "paddleocr",
        "tesseract-tha-eng",
    ]
    thai_keys = [
        "gpt-6.2-sol",
        "gemini-4-argon",
        "gemini-3.1-pro-preview",
        "gemma-4-31b-10k-context",
        "openthai2.2-ocr-markdown-2.2.2",
        OURS,
        "muse-spark-1.3",
        "typhoon-ocr-v2-2b",
        "apple-vision-macos",
        "gemini-2.5-flash-nov-2026-run",
        "typhoon-ocr-v2-0.8b",
        "pathumma-vision-3.0.0-preview",
        "google-cloud-vision-document-text-detection",
        "ovisocr3",
        "p220-thaiocr-9b",
        "oneocr-windows-snipping-tool-engine",
        "dots.mocr",
        "paddleocr",
    ]

    overall_keys = with_all_ahead(overall_keys, by_name, lambda r: r["acc"])
    thai_keys = with_all_ahead(thai_keys, by_name, lambda r: r["sets"]["thaiocrbench"])
    behind = [k for k in sorted(thai_keys, key=thai, reverse=True) if thai(k) < thai(OURS)]
    for theme in ("light", "dark"):
        ov_items = sorted(
            [(ENGINE_META[k][0], by_name[k]["acc"], ENGINE_META[k][1]) for k in overall_keys],
            key=lambda x: -x[1],
        )
        _bar_chart(
            ov_items,
            title="OpenThaiOCR-Bench-v1: Overall Thai OCR Accuracy (415 Pages)",
            subtitle=f"PruksaOCR (CPU ONNX, $0 API) ranks #{rank(by_name, OURS)}/37 overall and #1 among CPU/System OCRs (+{vs_oneocr:.2f} pp over OneOCR)",
            footer="Official scorer: ocrbench_score.py (macro-average of 5 sets: Royal Gazette, Budget, Old Books, ThaiOCRBench, OCR104).",
            theme=theme,
            out_path=out / f"overall_{theme}.png",
            ylim=(65, 95),
            figsize=(15.6, 5.9),
        )

        th_items = sorted(
            [(ENGINE_META[k][0].replace(" (default)", " (CPU)"), by_name[k]["sets"]["thaiocrbench"], ENGINE_META[k][1]) for k in thai_keys],
            key=lambda x: -x[1],
        )
        _bar_chart(
            th_items,
            title="ThaiOCRBench (195 Real Thai Pages): PruksaOCR vs Top VLMs & APIs",
            subtitle=f"PruksaOCR reaches {thai(OURS):.2f}% on CPU, ahead of " + ", ".join(f"{ENGINE_META[k][0]} ({thai(k):.2f}%)" for k in behind[:4]),
            footer="Source: iapp/OpenThaiOCR-Bench-v1 (thaiocrbench subset, 195 pages), official ocrbench_score.py.",
            theme=theme,
            out_path=out / f"thaiocrbench_{theme}.png",
            ylim=(70, 100.5),
            figsize=(14.8, 5.6),
        )

        _dual_panel_budget(by_name, num_by_name, theme, out / f"budget_{theme}.png")
        _three_set_grid(by_name, theme, out / f"per_set_grid_{theme}.png")
        _progression_chart(by_name, theme, out / f"progression_{theme}.png")

    print(f"Generated 10 crisp Light & Dark PNG charts in {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
