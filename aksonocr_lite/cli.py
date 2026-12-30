"""Command line: aksonocr FILE [FILE ...] [--format md|text|json] [--out DIR]."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .pipeline import DOCUMENT_MODES


def main(argv=None):
    ap = argparse.ArgumentParser(prog="aksonocr", description="Thai document OCR: PDF/image -> Markdown, text or JSON.")
    ap.add_argument("inputs", nargs="+", help="PDF or image files")
    ap.add_argument("--format", "-f", choices=["md", "text", "json"], default="md")
    ap.add_argument("--mode", choices=DOCUMENT_MODES, default="standard",
                    help="JSON annotations: standard regions (default), table grids in charts, "
                         "or historical quote detection. These modes preserve text and Markdown.")
    ap.add_argument("--out", "-o", help="output directory (default: print to stdout)")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--dpi", type=int, default=150, help="PDF render resolution")
    ap.add_argument("--max-pages", type=int, default=None)
    dw = ap.add_mutually_exclusive_group()
    dw.add_argument("--dewarp-auto", dest="dewarp", action="store_const", const="auto", default="auto",
                    help="flatten only the pages whose text lines lean or fan out, as in a phone photo (default; "
                         "fetches about 290 MB of weights at the first such page)")
    dw.add_argument("--dewarp", dest="dewarp", action="store_const", const=True, help="try to flatten every page")
    dw.add_argument("--no-dewarp", dest="dewarp", action="store_const", const=False, help="never flatten a page")
    ap.add_argument("--mobile-preprocess", action="store_true",
                    help="4-pt card/slip perspective rectification + chroma-safe CIE L*a*b* shadow flattening")
    ap.add_argument("--no-rotate", action="store_true", help="skip page orientation correction")
    ap.add_argument("--no-tables", action="store_true", help="emit tables as plain text (skip table structure)")
    ap.add_argument("--table-model", choices=["tatr", "wired", "slanet_plus", "slanet_det", "slanext", "slanext_wireless"], default="tatr",
                    help="table structure backend (slanet_det/slanext fuse Apache-2.0 PaddlePaddle structure + RT-DETR-L cell det)")
    ap.add_argument("--no-table-cell-det", action="store_true",
                    help="disable RT-DETR-L cell box fusion for slanext/slanet_det modes")
    ap.add_argument("--cell-recovery", action="store_true",
                    help="crop and re-read empty table cells containing dark ink (recovers missed '-' / short numbers)")
    ap.add_argument("--det-model", choices=["medium", "small", "tiny"], default="medium",
                    help="text detector for the full-page pass: medium (default), or a smaller tier that is about a "
                         "third faster per page and about one benchmark point less accurate. Table and chart regions "
                         "are always re-detected with medium")
    ap.add_argument("--layout-model", choices=["v3", "v4"], default="v4",
                    help="layout backend: v4 (PP-DocLayoutV4 quad + D2RO reading order, default) or v3 (PP-DocLayoutV3)")
    ap.add_argument("--reading-order", choices=["layout", "rows", "xycut"], default="layout")
    ap.add_argument("--no-order-guard", action="store_true",
                    help="keep the layout model's reading order even when it reads most stacked blocks bottom first "
                         "(by default such a page falls back to rows order)")
    ap.add_argument("--no-settle-order", action="store_true",
                    help="keep the layout model's reading order where the lines show another (by default a paragraph "
                         "read before the one above it, a column of running text left half-way and notes in the "
                         "margin read in one go are put right)")
    ap.add_argument("--no-frame-order", action="store_true",
                    help="join rows across drawn boxes (by default the boxes of a flow chart, form or poster are "
                         "read one at a time)")
    ap.add_argument("--no-row-amounts", action="store_true",
                    help="leave sums of money where the layout model put them (by default a sum boxed on its own goes "
                         "back to the row of its item)")
    ap.add_argument("--no-dotted-blanks", action="store_true",
                    help="leave out the dotted blanks of a form (by default a row of dots to write on is counted in the "
                         "picture and printed as that many full stops)")
    ap.add_argument("--keep-stamps", action="store_true",
                    help="read round ink stamps too (by default their words are left out, and a coloured stamp is taken "
                         "out of the picture so that print under it is read clean)")
    ap.add_argument("--keep-watermark", action="store_true",
                    help="read a watermark like any other print (by default a phrase printed in pale ink all over the "
                         "page behind the text is taken out of the picture, and the page is read again)")
    ap.add_argument("--no-raised-numbers", action="store_true",
                    help="read a small raised number (footnote mark, power) as part of the text beside it (by default it is "
                         "kept apart: <sup>๑๖</sup> in Markdown, [๑๖] in plain text)")
    ap.add_argument("--no-table-dashes", action="store_true",
                    help="leave out the lone dashes of a table that the detector passed over (by default they are put "
                         "back where they stand in a column of figures)")
    ap.add_argument("--no-line-image", action="store_true",
                    help="do not re-read an input that is itself one text line as a whole")
    ap.add_argument("--no-line-fallback", action="store_true",
                    help="always read a page through the layout model's regions, even when they hold at most half "
                         "of its text lines (by default such a page is read as lines, row by row)")
    ap.add_argument("--figure-text", choices=["keep", "confident", "drop"], default="keep",
                    help="text found inside pictures: keep it (default), keep it only when it reads like print, "
                         "or drop it (photos of packaging and signage otherwise add noise)")
    ap.add_argument("--no-lm", action="store_true",
                    help="plain greedy decode: do not re-read uncertain Thai clusters and document English words "
                         "against the language model and word list")
    ap.add_argument("--lm-path", default=None,
                    help="your own character n-gram model instead of the bundled one "
                         "(build: python -m aksonocr_lite.lm build corpus.txt model.npz)")
    ap.add_argument("--second-rec", default=None, metavar="ONNX",
                    help="weights of a second recognizer, asked about lines the first is unsure of and lines with digits")
    ap.add_argument("--thai-visual-path", help="experimental Thai verifier (.npz) for substitutions only, "
                    "preserving existing vowel and tone positions")
    ap.add_argument("--thai-consonants-only", action="store_true",
                    help="allow the Thai visual verifier to change consonants only")
    repeat = ap.add_mutually_exclusive_group()
    repeat.add_argument("--thai-repeat", action="store_true",
                        help="require a repeated common word in the same document, consonants only")
    repeat.add_argument("--thai-repeat-bonus", action="store_true",
                        help="use repeated words as supporting evidence for Thai consonants only")
    repeat.add_argument("--thai-context-names", action="store_true",
                        help="use the Thai repeat bonus with context-sensitive protection for names")
    ap.add_argument("--thai-overlap", action="store_true",
                    help="re-read full Thai lines to verify short overlapping noise rows (experimental, pages only)")
    ap.add_argument("--thai-ornaments", action="store_true",
                    help="extend --thai-overlap to visually verified Latin noise and decorative rules (pages only)")
    ap.add_argument("--thai-recovery", action="store_true",
                    help="insert missing printed Thai text from unboxed ink after verification (experimental, pages only)")
    ap.add_argument("--thai-reading-order", action="store_true",
                    help="reorder intact Thai boxes by position after OCR (experimental, pages only)")
    ap.add_argument("--thai-line-segmentation", action="store_true",
                    help="regroup existing Thai OCR boxes into visual lines (experimental, pages only)")
    ap.add_argument("--thai-small-boxes", action="store_true",
                    help="move raised right-edge markers after their Thai text, preserving all characters (experimental)")
    ap.add_argument("--thai-quote-pairs", action="store_true",
                    help="report visual Thai quote pairs in page audit issues (experimental)")
    ap.add_argument("--thai-quote-order", action="store_true",
                    help="also reorder detached closing quotes confirmed by paired ink (experimental)")
    ap.add_argument("--thai-regions", action=argparse.BooleanOptionalAction, default=True,
                    help="include read-only text regions in JSON (default on, disable for compact RC1 output)")
    ap.add_argument("--thai-chart-tables", action="store_true",
                    help="separate data grids within chart regions in JSON (requires --thai-regions)")
    ap.add_argument("--region-reference", type=Path,
                    help="compare a single page with a UTF-8 transcript after OCR (requires --thai-regions, JSON only)")
    ap.add_argument("--thai-quote-adaptive", action="store_true",
                    help="report extra Thai quote pairs using local thresholds and two image scales (read-only)")
    ap.add_argument("--line-flip", choices=["on", "off", "auto"], default="auto",
                    help="180-deg line re-read: auto (uncertain lines only, default), on (always), off")
    ap.add_argument("--audit", action="store_true",
                    help="enable 5-layer zero-halu audit engine (numeric margins, blank drops, ink loss, table math)")
    ap.add_argument("--audit-threshold", type=float, default=0.25, help="risk_score cutoff for flagging lines")
    ap.add_argument("--verifier", choices=["none", "openthai22", "akson_num_h64", "triple"], default="none",
                    help="optional Apache-2.0 verifier (openthai22 | akson_num_h64 | triple)")
    ap.add_argument("--verifier-dir", default=None, help="optional weights directory for verifier")
    ap.add_argument("--numeric-rescue", action="store_true",
                    help="opt-in conservative AksonNum-H64 rescue on syntax-error / low-margin numeric cells (audited)")
    ap.add_argument("--quiet", "-q", action="store_true")
    a = ap.parse_args(argv)
    if not a.thai_regions and (a.mode == "table" or a.thai_chart_tables or a.region_reference is not None):
        ap.error("--no-thai-regions conflicts with --mode table, --thai-chart-tables and --region-reference")
    reference = None
    if a.region_reference is not None:
        if len(a.inputs) != 1 or a.format != "json":
            ap.error("--region-reference requires one input and --format json")
        reference = a.region_reference.read_text(encoding="utf-8-sig")
        if not reference.strip():
            ap.error("--region-reference is empty")
    if a.no_lm and a.lm_path:
        ap.error("--lm-path has no effect together with --no-lm")
    if a.thai_consonants_only and not a.thai_visual_path:
        ap.error("--thai-consonants-only requires --thai-visual-path")
    if (a.thai_repeat or a.thai_repeat_bonus or a.thai_context_names) and (not a.thai_visual_path or a.no_lm):
        ap.error("Thai repeat policies require --thai-visual-path and the language model")

    from . import load

    flip_val = {"on": True, "off": False, "auto": "auto"}[a.line_flip]
    verifier_val = None if a.verifier == "none" else a.verifier
    conv = load(
        mode=a.mode, device=a.device, dpi=a.dpi, dewarp=a.dewarp, mobile_preprocess=a.mobile_preprocess,
        rotate=not a.no_rotate, tables=not a.no_tables,
        table_model=a.table_model, table_cell_det=not a.no_table_cell_det, table_cell_recovery=a.cell_recovery,
        det_model=a.det_model,
        layout_model=a.layout_model, reading_order=a.reading_order, figure_text=a.figure_text, line_flip=flip_val,
        order_guard=not a.no_order_guard, settle_order=not a.no_settle_order, frame_order=not a.no_frame_order,
        row_amounts=not a.no_row_amounts,
        dotted_blanks=not a.no_dotted_blanks, table_dashes=not a.no_table_dashes, skip_stamps=not a.keep_stamps,
        skip_watermark=not a.keep_watermark, raised_numbers=not a.no_raised_numbers,
        line_image=not a.no_line_image, line_fallback=not a.no_line_fallback,
        lm=not a.no_lm, lm_path=a.lm_path, second_rec_path=a.second_rec,
        thai_visual_path=a.thai_visual_path,
        thai_consonants_only=a.thai_consonants_only, thai_repeat=a.thai_repeat,
        thai_repeat_bonus=a.thai_repeat_bonus, thai_context_names=a.thai_context_names,
        thai_overlap=a.thai_overlap, thai_ornaments=a.thai_ornaments,
        thai_recovery=a.thai_recovery, thai_reading_order=a.thai_reading_order,
        thai_line_segmentation=a.thai_line_segmentation, thai_small_boxes=a.thai_small_boxes,
        thai_quote_pairs=a.thai_quote_pairs, thai_quote_order=a.thai_quote_order,
        thai_quote_adaptive=a.thai_quote_adaptive, thai_regions=a.thai_regions,
        thai_chart_tables=a.thai_chart_tables,
        audit=a.audit or (verifier_val is not None), audit_threshold=a.audit_threshold,
        verifier=verifier_val, verifier_dir=a.verifier_dir, numeric_rescue=a.numeric_rescue,
    )
    out_dir = Path(a.out) if a.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    ext = {"md": ".md", "text": ".txt", "json": ".json"}[a.format]
    for src in a.inputs:
        t0 = time.time()
        pages = list(conv.convert(src, max_pages=a.max_pages))
        if a.format == "json":
            output = {"source": src, "pages": [p.to_dict() for p in pages]}
            if reference is not None:
                from .thai_regions import audit_reference, audit_body
                if len(pages) != 1:
                    ap.error("--region-reference requires one output page")
                output["transcript_review"] = {
                    "visual": audit_reference(pages[0], reference),
                    "unmatched_body": audit_body(pages[0], reference),
                }
            body = json.dumps(output, ensure_ascii=False, indent=1)
        else:
            sep = "\n\n<!-- page break -->\n\n" if a.format == "md" else "\n\n\f"
            body = sep.join(p.markdown if a.format == "md" else p.text for p in pages)
        if out_dir:
            (out_dir / (Path(src).stem + ext)).write_text(body, encoding="utf-8")
        else:
            sys.stdout.write(body + "\n")
        if not a.quiet:
            extra = ""
            if a.audit or verifier_val:
                fl = sum(p.audit_summary.get("flagged_lines", 0) for p in pages)
                tl = sum(p.audit_summary.get("total_lines", 0) for p in pages)
                hi = sum(p.audit_summary.get("high_severity_issues", 0) for p in pages)
                extra = f" | audit: {fl}/{tl} lines flagged, {hi} high-severity issues"
            print(f"{src}: {len(pages)} page(s) in {time.time() - t0:.2f}s{extra}", file=sys.stderr)


if __name__ == "__main__":
    main()
