"""Screen refinements on archived maps. Scores are tolerance-based, not ODS/OIS."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter

if __package__:
    from .edge_refine import color_gradient, read_dark_map, read_rgb, refine
else:
    from edge_refine import color_gradient, read_dark_map, read_rgb, refine

THRESHOLDS = np.arange(1, 100) / 100


def hist(values):
    counts = np.bincount(np.searchsorted(THRESHOLDS, values, side="right"),
                         minlength=len(THRESHOLDS)+1)
    return np.cumsum(counts[::-1])[::-1][1:]


def counts(score, gt, faint, dark):
    # Chebyshev radius 2; not the official one-to-one benchmark matching.
    near_label = maximum_filter(gt, size=5)
    near_prediction = maximum_filter(score, size=5)
    return np.stack([hist(score.ravel()), hist(score[near_label]),
                     hist(near_prediction[gt]), np.full(len(THRESHOLDS), gt.sum()),
                     hist(near_prediction[faint]), np.full(len(THRESHOLDS), faint.sum()),
                     hist(near_prediction[dark]), np.full(len(THRESHOLDS), dark.sum())])


def report(n, i):
    predicted, matched_pred, matched_gt, gt, matched_faint, faint, matched_dark, dark = n[:, i]
    p = matched_pred / max(1, predicted)
    r = matched_gt / max(1, gt)
    return dict(threshold=float(THRESHOLDS[i]), precision=float(p), recall=float(r),
                f1=float(2*p*r/max(p+r, 1e-12)),
                faint_recall=float(matched_faint/max(1, faint)),
                relatively_dark_recall=float(matched_dark/max(1, dark)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("uded", type=Path)
    p.add_argument("maps", type=Path)
    a = p.parse_args()
    strengths = (0., .10, .20, .35)
    totals = {split: {s: np.zeros((8, len(THRESHOLDS)), dtype=np.int64)
                      for s in strengths} for split in ("dev", "holdout")}
    sizes = dict(dev=0, holdout=0)
    maps = {f.stem.split("-", 1)[1]: f for f in a.maps.glob("*.png")}
    heldout = {s: [] for s in strengths}
    for ix, (img, lab) in enumerate(json.loads((a.uded/"test_pair.lst").read_text())):
        key = Path(img).stem.split("-", 1)[1]
        if key not in maps:
            print("Skipped (no matching map):", img)
            continue
        rgb = read_rgb(a.uded/img)
        score = read_dark_map(maps[key], 143)
        with Image.open(a.uded/lab) as label:
            gt = np.asarray(label.convert("L")) >= 128
        if gt.shape != score.shape or gt.shape != rgb.shape[:2] or not gt.any():
            raise ValueError(f"Unexpected dimensions or empty reference: {img}")
        gradient = color_gradient(rgb)
        faint = gt & (gradient <= np.median(gradient[gt]))
        brightness = rgb @ np.array([.299, .587, .114], dtype=np.float32)
        dark = gt & (brightness <= np.quantile(brightness[gt], .25))
        split = "holdout" if ix % 2 else "dev"
        sizes[split] += 1
        for s in strengths:
            cf = refine(rgb, score, s)
            if s:
                cf = 1 - np.rint(255*(1-cf)) / 255  # Match actual PNG export.
            c = counts(cf, gt, faint, dark)
            totals[split][s] += c
            if split == "holdout":
                heldout[s].append(c)
    print(sizes)
    settings = {s: max(range(len(THRESHOLDS)),
                       key=lambda j: report(totals["dev"][s], j)["f1"])
                for s in strengths}
    selected = max(strengths, key=lambda s: report(totals["dev"][s], settings[s])["f1"])
    for s in strengths:
        print(s, "dev", report(totals["dev"][s], settings[s]))
    for s in dict.fromkeys((0., selected)):
        print(s, "holdout", report(totals["holdout"][s], settings[s]))
    n = len(heldout[0.])
    indices = np.random.default_rng(541).integers(0, n, (2000, n))
    source = np.asarray(heldout[0.])[:, :, settings[0.]]
    candidate = np.asarray(heldout[selected])[:, :, settings[selected]]
    def image_bootstrap_f1(a):
        pred, pred_match, gt_match, gt = a[indices].sum(1)[:, :4].T
        p, r = pred_match / pred.clip(1), gt_match / gt.clip(1)
        return 2*p*r/(p+r).clip(1e-12)
    print("Descriptive paired image bootstrap F1 delta 95% interval:",
          np.quantile(image_bootstrap_f1(candidate)-image_bootstrap_f1(source),
                      [.025, .975]))


if __name__ == "__main__":
    main()
