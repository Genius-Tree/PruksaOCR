"""Rerender the same held-out reports at two other resolutions. Never pool these repeats."""
import argparse
import json

from eval import bench_body_tables as bench


def render(rows, root, dpi):
    import pypdfium2 as pdf

    root.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for row in rows:
        path = bench.ROOT / (row["document"] + ".pdf")
        if not path.exists():
            path = bench.ROOT.parent / "sparse_tables" / path.name
        if bench.sha(path.read_bytes()) != row["pdf_sha256"]:
            raise ValueError("Unpinned PDF")
        with pdf.PdfDocument(path) as doc:
            image = doc[row["page"] - 1].render(scale=dpi/72).to_pil()
            dest = root / (row["key"] + ".img")
            image.save(dest, format="PNG")
            hashes[row["key"]] = bench.sha(dest.read_bytes())
    manifest = root / "inputs.json"
    if manifest.exists() and json.loads(manifest.read_text()) != hashes:
        raise ValueError("Incompatible cached images")
    manifest.write_text(json.dumps(hashes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    rows, refs = bench.validate()
    results = {}
    for dpi in (96, 216):
        root = bench.ROOT / str(dpi)
        print("DPI", dpi, flush=True)
        render(rows, root, dpi)
        bench.run(rows, args.workers, root=root)
        bench.score(rows, refs, root=root, output=root)
        result = json.loads((root / "body_tables_results.json").read_text())
        pages = bench.base.read(root / "body_tables_pages.jsonl")
        results[dpi] = dict(overall=result["overall"], paired=result["paired"],
                            hashes=json.loads((root / "inputs.json").read_text()),
                            details={s["key"]: dict(delta=s["delta"], targets=s["targets"],
                                     raw_equal=s["latest"]["markdown_sha256"] == s["body"]["markdown_sha256"])
                                     for s in pages})
        (bench.REPORT / "body_tables_resolutions.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
