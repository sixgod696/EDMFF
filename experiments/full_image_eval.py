"""Full-resolution BIPEDv2 research comparison. Not the official ODS protocol."""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from edmff import EDMFF
from .check_uded import THRESHOLDS, counts, report
from .contrast_model import DetailEDMFF
from .edge_refine import color_gradient
from .train_biped import load, norm, pairs, shift


def center(a, size):
    h, w = a.shape[:2]
    y, x = max((h-size)//2, 0), max((w-size)//2, 0)
    return a[y:y+min(h,size), x:x+min(w,size), ...]


def one_to_one(pred, gt, faint, radius=2):
    """Maximum cardinality match at Chebyshev radius; not a distance-minimum match."""
    if pred.shape != gt.shape or gt.shape != faint.shape or not pred.ndim == 2:
        raise ValueError("Aligned 2D masks are required")
    py, px = np.nonzero(pred)
    gy, gx = np.nonzero(gt)
    h, w = gt.shape
    index = np.full((h, w), -1, dtype=np.int32)
    index[gy, gx] = np.arange(len(gy), dtype=np.int32)
    src, dst = [], []
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            sy, sx = py+dy, px+dx
            ok = (sy>=0) & (sy<h) & (sx>=0) & (sx<w)
            rows = np.flatnonzero(ok)
            cols = index[sy[ok], sx[ok]]
            near = cols >= 0
            src.append(rows[near])
            dst.append(cols[near])
    rows, cols = np.concatenate(src), np.concatenate(dst)
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)),
                       shape=(len(py), len(gy))).tocsr()
    gt_matched = maximum_bipartite_matching(graph, perm_type="row") >= 0
    return np.array([len(py), len(gy), gt_matched.sum(),
                     (gt_matched & faint[gt]).sum(), (gt & faint).sum()], dtype=np.int64)


def strict_report(c):
    n_pred, n_gt, n_match, n_faint_match, n_faint = map(int,c)
    return {"precision": n_match/max(1,n_pred), "recall": n_match/max(1,n_gt),
            "f1": 2*n_match/max(1,n_gt+n_pred), "faint_recall": n_faint_match/max(1,n_faint),
            "unmatched_predictions":n_pred-n_match, "predictions":n_pred,
            "labels":n_gt, "matched":n_match, "faint_labels":n_faint}


def run(a):
    torch.set_num_threads(a.threads)
    models = dict(baseline=EDMFF(), detail=DetailEDMFF(),
                  fixed_scale=DetailEDMFF(normalize=False))
    for k,m in models.items():
        m.load_state_dict(torch.load(a.weights/f"{k}-seed{a.seed}.pth",
                                     weights_only=True,map_location="cpu"))
        m.eval().to(memory_format=torch.channels_last)
    dev, test = pairs(a.root,"train"), pairs(a.root,"test")
    assert not ({p.stem for p,_ in dev} & {p.stem for p,_ in test})
    random.Random(413).shuffle(dev)
    dev = dev[:20]
    conditions = ("clean","dark")
    sums = {k: {split: {c: np.zeros((8,len(THRESHOLDS)),dtype=np.int64) for c in conditions}
                for split in ("dev","test")} for k in models}
    strict = {k:{c:np.zeros(5,dtype=np.int64) for c in conditions} for k in models}
    timings = {k:[] for k in models}
    selected = {}
    with torch.inference_mode():
        for split, data in (("dev",dev),("test",test)):
            if split == "test":
                selected = {k:max(range(len(THRESHOLDS)),key=lambda i:
                                  sum(report(sums[k]["dev"][c],i)["f1"] for c in conditions))
                           for k in models}
            for i,p in enumerate(data):
                rgb, gt = load(p)
                assert gt.any()
                lin = rgb.astype(np.float32)/255
                gradient = color_gradient(lin)
                faint = gt & (gradient <= np.median(gradient[gt]))
                lm = lin @ np.array([.299,.587,.114], dtype=np.float32)
                dark = gt & (lm <= np.quantile(lm[gt],.25))
                for c,img in (("clean",rgb),("dark",shift(rgb,np.random.default_rng(12170+i)))):
                    inp = torch.from_numpy(norm(img[None])).contiguous(memory_format=torch.channels_last)
                    for k,m in models.items():
                        start = perf_counter()
                        scores = m(inp)[-1].sigmoid()[0,0].numpy()
                        if split == "test" and c == "clean":
                            timings[k].append(1000*(perf_counter()-start))
                        sums[k][split][c] += counts(scores,gt,faint,dark)
                        if split == "test" and i%5 == 0:
                            mask = center(scores,a.strict_crop) >= THRESHOLDS[selected[k]]
                            strict[k][c] += one_to_one(mask,center(gt,a.strict_crop),
                                                       center(faint,a.strict_crop))
                if (i+1)%5 == 0:
                    print(a.seed,split,i+1,"/",len(data),flush=True)
    result = {k:{"dev":{c:report(sums[k]["dev"][c],selected[k]) for c in conditions},
                 "test":{c:report(sums[k]["test"][c],selected[k]) for c in conditions},
                 "one_to_one_crop":{c:strict_report(strict[k][c]) for c in conditions},
                 "clean_forward_median_ms":float(np.median(timings[k])),
                 "parameters":sum(p.numel() for p in models[k].parameters())} for k in models}
    a.output.write_text(json.dumps(dict(seed=a.seed, dev=len(dev), test=len(test),
        strict_crop=a.strict_crop, strict_ids=[x.stem for x,_ in test[::5]], results=result),
        indent=2) + "\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--strict-crop",type=int,default=256)
    a=p.parse_args()
    if min(a.threads,a.strict_crop) < 1:
        p.error("threads and strict-crop must be positive")
    run(a)
