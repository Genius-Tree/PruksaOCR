"""Offline only. Run 'data' with the OCR environment, then 'fit' in a PySR environment."""
import argparse
import ast
import hashlib
import json
import operator
from pathlib import Path

import numpy as np

ROOT = Path(".cache/thai_pysr")
REPORT = Path("eval")
SEEDS = [17, 37, 71]
KINDS = ("fourier", "gradient", "both")


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equation(source, x):
    """Interpret our exported arithmetic subset, with no Python eval or model pickle."""
    def visit(node):
        if isinstance(node, ast.Name) and node.id.startswith("x") and node.id[1:].isdigit():
            i = int(node.id[1:])
            if i < x.shape[1]:
                return x[:, i]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp):
            fn = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}.get(type(node.op))
            if fn:
                return fn(visit(node.left), visit(node.right))
        raise ValueError("Unexpected symbolic expression")

    return np.broadcast_to(visit(ast.parse(source, mode="eval").body), (len(x),))


def choose_cutoff(scores, labels):
    """Maximize fixed minus false proposals. Break ties by fewer false proposals."""
    s, y = np.asarray(scores), np.asarray(labels, bool)
    best, counts = None, (0, 0)
    for threshold in sorted(set(s[np.isfinite(s)]), reverse=True):
        pred = np.isfinite(s) & (s >= threshold)
        hit, miss = int(np.sum(pred & y)), int(np.sum(pred & ~y))
        if (hit - miss, -miss) > (counts[0] - counts[1], -counts[1]):
            best, counts = float(threshold), (hit, miss)
    return best, counts


def data():
    from aksonocr_lite.thai_visual import alternatives, features, ThaiVisual
    from aksonocr_lite import Converter
    from eval.train_thai_real import lines, split_books
    from eval.bench_thai_wikisource import pages

    root = Path(".cache/thai_real")
    parts = split_books(pages(Path(".cache/wikisource_oldbooks"), Path("../AksonOCR-Lite/.cache/openthaibench_v1")))
    if {k: [r["id"] for r in rows] for k, rows in parts.items()} != json.loads((root/"split.json").read_text()):
        raise ValueError("Unexpected crop split")
    scorer = ThaiVisual(REPORT/"thai_visual_real.npz", Converter(device="cpu").rec.rescorer, consonants_only=True)
    summary, manifest = {}, []
    for name, rows in parts.items():
        crops, labels, keys, pairs, prob, ids = [], [], [], [], [], []
        aligned = base_errors = 0
        for r in rows:
            manifest.append(dict(id=r["id"], split=name, book=r["book"], crop_sha=sha(root/(r["id"]+".npz"))))
        for pid, x, top, p, truth in lines(rows, root):
            for i, t in enumerate(truth):
                if not t:
                    continue
                first, second = top[i, :2]
                aligned += 1
                base_errors += int(bool(first) and "ก" <= t[0] <= "ฮ" and first[0] != t[0])
                pair = alternatives(first, second)
                if pair is None or pair[0]:
                    continue
                crops.append(x[i])
                keys.append(first[0]+second[0])
                ids.append(pid)
                labels.append(second == t)
                pairs.append(pair[1:])
                prob.append(p[i,:2])
        x = np.stack(crops)
        z = features(x)
        logits = scorer.logits(x)[0]
        a, b = np.asarray(pairs).T
        k = np.arange(len(x))
        prev = logits[k,b]-logits[k,a]
        prev[logits.argmax(1) != b] = -np.inf
        np.savez(ROOT/(name+".npz"), x=z, y=labels, pair=keys, prob=prob, old=prev, ids=ids)
        summary[name] = dict(pages=len(rows), books=len({r["book"] for r in rows}), aligned=aligned,
                             base_errors=base_errors, pairs=len(keys), positives=int(sum(labels)),
                             uncertain_positives=int(sum(y and p1 < .98 and p2 >= .02
                                                         for y, (p1,p2) in zip(labels, prob))))
    dump(REPORT/"thai_pysr_split.json", manifest)
    dump(ROOT/"data.json", summary)
    print(summary)


def scale(x, settings):
    return np.clip((x[:, settings["columns"]] - np.asarray(settings["mean"])) /
                   np.asarray(settings["std"]), -5, 5)


def variables(x, y, kind):
    # Rank only on training data. Use 6 Fourier / 6 gradient components or their union.
    std = x.std(axis=0).clip(.001)
    importance = abs(x[y].mean(0)-x[~y].mean(0))/std
    f = np.argsort(-importance[:120], kind="stable")[:6]
    g = np.argsort(-importance[120:], kind="stable")[:6]+120
    cols = {"fourier": f, "gradient": g, "both": np.r_[f, g]}[kind]
    return dict(columns=cols.tolist(), mean=x[:, cols].mean(0).tolist(), std=std[cols].tolist())


def fit():
    import pysr
    from pysr import PySRRegressor
    from time import monotonic
    started = monotonic()
    tr, dev = (dict(np.load(ROOT/(s+".npz"))) for s in ("train", "dev"))
    report = dict(data=json.loads((ROOT/"data.json").read_text()), seeds=SEEDS, version=pysr.__version__,
                  split_sha=sha(REPORT/"thai_pysr_split.json"), pairs={}, runs=0)
    config = dict(niterations=14, populations=3, population_size=24, ncycles_per_iteration=60,
                  binary_operators=["+", "-", "*"], unary_operators=[], maxsize=15,
                  parallelism="serial", deterministic=True, progress=False, verbosity=0)
    report["config"] = config
    for key in sorted(set(tr["pair"])):
        train, valid = tr["pair"] == key, dev["pair"] == key
        x0, y = tr["x"][train].astype(float), tr["y"][train]
        z0, truth = dev["x"][valid].astype(float), dev["y"][valid]
        rec = dict(train=len(y), positives=int(y.sum()), dev=len(truth), dev_positives=int(truth.sum()))
        report["pairs"][key] = rec
        if min(y.sum(), (~y).sum()) < 5 or not len(truth):
            continue
        print(key, rec, flush=True)
        w = np.where(y, len(y)/(2*y.sum()), len(y)/(2*(~y).sum()))
        rec["variants"] = {}
        for kind in KINDS:
            sc = variables(x0,y,kind)
            x, z = scale(x0, sc), scale(z0, sc)
            # Class-balanced ridge, same examples, feature mask and weights as the symbolic fit.
            m = np.c_[np.ones(len(y)), x]
            penalty = np.eye(m.shape[1])
            penalty[0,0] = 0
            coef = np.linalg.solve((m.T*w) @ m + penalty, (m.T*w) @ y)
            best = None
            for seed in SEEDS:
                model = PySRRegressor(**config, random_state=seed, output_directory=str(ROOT/"search"),
                                      run_id=f"{ord(key[0])}_{ord(key[1])}_{kind}_{seed}")
                model.fit(x, y.astype(float), weights=w)
                report["runs"] += 1
                for _, row in model.equations_.iterrows():
                    score = equation(row.equation, z)
                    if not np.isfinite(score).all():
                        continue
                    cut, (ok, bad) = choose_cutoff(score, truth)
                    order = (ok-bad, -bad, -int(row.complexity), -float(row.loss))
                    if best is None or order > best[0]:
                        best = order, dict(seed=seed, expression=row.equation, size=int(row.complexity),
                                           cutoff=cut, tp=ok, fp=bad)
            expr = best[1]
            cut, (ok,bad) = choose_cutoff(coef[0] + z @ coef[1:], truth)
            rec["variants"][kind] = dict(**sc, symbolic=expr, linear=dict(
                coef=coef.tolist(), cutoff=cut, tp=ok, fp=bad))
            dump(ROOT/"progress.json", report)
    def merit(kind):
        items = [r["variants"][kind]["symbolic"] for r in report["pairs"].values() if "variants" in r]
        return (sum(m["tp"]-m["fp"] for m in items), -sum(m["fp"] for m in items), -sum(m["size"] for m in items))
    report["dev_net_negfp_negsize"] = {kind: merit(kind) for kind in KINDS}
    report["variant"] = max(KINDS, key=merit)
    cut, counts = choose_cutoff(dev["old"], dev["y"])
    report["previous"] = dict(cutoff=cut, tp=counts[0], fp=counts[1])
    report["seconds"] = monotonic()-started
    dump(REPORT/"thai_pysr_models.json", report)
    print(report["variant"], report["dev_net_negfp_negsize"], report["runs"], report["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["data","fit"])
    ROOT.mkdir(exist_ok=True, parents=True)
    {"data": data, "fit": fit}[parser.parse_args().action]()
