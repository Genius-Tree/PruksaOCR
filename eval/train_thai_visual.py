"""Train a compact visual second opinion with synthetic Thai line crops only."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from aksonocr_lite.rec import Recognizer, _prep
from aksonocr_lite.thai_visual import BASES, MARKS, features, peaks, windows
from eval.synth_stress import _render_line

FONTS = ("Sarabun-Regular", "Sarabun-Bold", "THSarabunNew", "THSarabunNew Bold",
         "Arundina", "Arundinab", "Niramit-Regular", "Trirong-Regular",
         "IBMPlexSansThaiLooped-Regular", "IBMPlexSansThai-Regular", "Kanit-Regular",
         "BaiJamjuree-Regular", "Maitree-Regular", "Pridi-Regular", "Krub-Medium",
         "Taviraj-Medium", "K2D-Regular", "Athiti-Regular", "Prompt-Regular")


def samples(root, count, seed=67):
    rec = Recognizer("cpu", flip=False)
    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    alphabet = BASES * 4 + "กจทปรถยพอมวงหศธภผฟฎญณฆทมกอยวร"
    for _ in range(count):
        font = root / (rng.choice(FONTS) + ".ttf")
        symbols = []
        for _ in range(20):
            base = rng.choice(alphabet)
            mark = rng.choice(MARKS + ("",) * 7 + ("่", "้", "ิ", "ั"))
            symbols.append(base + mark)
        size = rng.randint(21, 54)
        image = _render_line("".join(symbols), str(font), size,
                             rng.randint(2, max(3, size//3)), 6)
        if rng.random() < .7:
            scale = rng.uniform(.52, .95)
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            image = cv2.GaussianBlur(image, (5, 5), rng.uniform(.25, .85))
        if rng.random() < .5:
            image = np.clip(image + noise.normal(0, rng.uniform(1, 18), image.shape), 0, 255).astype('uint8')
        x = _prep(image)
        p = rec.sess.run(None, {rec.input: x[None]})[0][0]
        ids = p.argmax(1)
        steps = list(peaks(ids, p.max(1)))
        if len(steps) != len(symbols):
            continue
        # Reject lines likely to include a shifted alignment (an insertion plus a deletion).
        if sum(rec.chars[ids[t]][:1] == c[0] for t, c in zip(steps, symbols)) < 16:
            continue
        y = [[BASES.find(c[0]), MARKS.index(c[1:])] for c in symbols]
        yield windows(x, steps, x.shape[-1], len(p)), np.asarray(y)


def collect(root, count):
    patches, labels = [], []
    for x, y in samples(root, count):
        patches.append(x)
        labels.append(y)
        if len(labels) % 500 == 0:
            print(len(labels), "aligned lines", flush=True)
    if not patches:
        raise ValueError("No lines passed the CTC alignment checks")
    batches = [features(np.concatenate(patches[i:i+50])) for i in range(0, len(patches), 50)]
    return np.concatenate(batches), np.concatenate(labels)


def fit(x, labels, epochs=32, use="both"):
    """Shared ReLU layer and two independent heads for the base and the stacked marks."""
    rng = np.random.default_rng(11)
    mean, std = x.mean(0), x.std(0).clip(.05)
    data = np.clip((x - mean) / std, -5, 5)
    # For matched ablations, start with identical weights, disable a set of inputs
    # and remove their connections from the exported file as well.
    disabled = {"gradient": slice(0, 120), "fourier": slice(120, None), "both": slice(0, 0)}[use]
    data[:, disabled] = 0
    width = 96
    classes = len(BASES) + len(MARKS)

    def init(a, b):
        return (rng.standard_normal((a, b)) * np.sqrt(2 / a)).astype(np.float32)

    params = dict(w=init(data.shape[1], width), b=np.zeros(width, np.float32),
                  v=init(width, classes), c=np.zeros(classes, np.float32))
    means = [np.zeros_like(a) for a in params.values()]
    variances = [np.zeros_like(a) for a in params.values()]
    for ep in range(epochs):
        rate = np.float32(.001 * (.55 + .45 * np.cos(ep * np.pi / epochs)))
        order = rng.permutation(len(data))
        for i in range(0, len(order), 512):
            j = order[i:i+512]
            batch = data[j]
            hidden = np.maximum(0, batch @ params["w"] + params["b"])
            hidden *= (rng.random(hidden.shape, dtype=np.float32) >= .12) / np.float32(.88)
            grad = hidden @ params["v"] + params["c"]
            for part, y in zip((grad[:, :len(BASES)], grad[:, len(BASES):]), labels[j].T):
                part -= part.max(1, keepdims=True)
                np.exp(part, out=part)
                part /= part.sum(1, keepdims=True)
                valid = y >= 0  # unrelated consonants are context for the mark head only
                part[np.flatnonzero(valid), y[valid]] -= 1
                part[~valid] = 0
            grad /= len(j)
            dh = (grad @ params["v"].T) * (hidden > 0) / .88
            gradients = (batch.T @ dh, dh.sum(0), hidden.T @ grad, grad.sum(0))
            for w, m, v, g in zip(params.values(), means, variances, gradients):
                m *= .9
                m += .1 * g
                v *= .999
                v += .001 * g * g
                w -= rate * m / (np.sqrt(v) + 1e-7)
        if (ep+1) % 8 == 0:
            print(f"epoch {ep+1}", flush=True)
    params["w"][disabled] = 0
    return dict(mean=mean, std=std, **params, bases=BASES, marks=MARKS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(".cache/thai_visual/model.npz"))
    parser.add_argument("--lines", type=int, default=8000)
    parser.add_argument("--features", choices=("both", "gradient", "fourier"), default="both")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    x, y = collect(args.fonts, args.lines)
    print(len(x), "training patches")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **fit(x, y, use=args.features))
