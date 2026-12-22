"""Select feasible thresholds using BIPED development images only."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from .check_uded import THRESHOLDS, counts, report
from .edge_refine import color_gradient
from .full_image_eval import center, one_to_one, strict_report
from .train_biped import load, pairs, shift
from .weak_eval import CONDITIONS, model_at, old_record, score, tensor

TOL = ("precision", "recall", "f1", "faint_recall")
STRICT = ("precision", "recall", "f1")


def tolerant_feasible(options, reference):
    return all(options[c][metric] >= reference[c][metric]
               for c in CONDITIONS for metric in TOL)


def strict_feasible(options, reference):
    return all(options[c]["unmatched_predictions"] <= reference[c]["unmatched_predictions"]
               and all(options[c][metric] >= reference[c][metric] for metric in STRICT)
               for c in CONDITIONS)


def strict_counts(windows, threshold):
    return strict_report(sum(one_to_one(s >= threshold, gt, faint)
                             for s, gt, faint in windows))


def run(a):
    torch.set_num_threads(a.threads)
    ref = old_record(a.prior, a.seed)["results"]["baseline"]
    threshold = ref["dev"]["clean"]["threshold"]
    ref_index = int(np.argmin(np.abs(THRESHOLDS-threshold)))
    train = pairs(a.data, "train")
    random.Random(413).shuffle(train)
    dev = train[:20]
    results = {}
    for kind in ("baseline", *a.candidates):
        model = model_at(a.start if kind=="baseline" else a.weights, kind, a.seed)
        sums = {c:np.zeros((8,len(THRESHOLDS)),dtype=np.int64) for c in CONDITIONS}
        windows = {c:[] for c in CONDITIONS}
        with torch.inference_mode():
            for i,pair in enumerate(dev):
                img,gt = load(pair)
                grad = color_gradient(img.astype(np.float32)/255)
                faint = gt & (grad<=np.median(grad[gt]))
                brightness = img.astype(np.float32) @ np.array([.299,.587,.114],np.float32)
                dark = gt & (brightness<=np.quantile(brightness[gt], .25))
                for c,im in zip(CONDITIONS,(img,shift(img,np.random.default_rng(12170+i)))):
                    pred = score(model,tensor(im))
                    sums[c] += counts(pred,gt,faint,dark)
                    if i%2==0:
                        windows[c].append(tuple(center(x,256).copy() for x in (pred,gt,faint)))
        if kind=="baseline":
            reference={c:report(sums[c],ref_index) for c in CONDITIONS}
            strict_ref={c:strict_counts(windows[c],threshold) for c in CONDITIONS}
            results[kind]=dict(threshold=threshold,tolerance=reference,strict=strict_ref)
            continue
        grid = {}
        for j,t in enumerate(THRESHOLDS):
            r = {c:report(sums[c],j) for c in CONDITIONS}
            if tolerant_feasible(r,reference):
                s = {c:strict_counts(windows[c],t) for c in CONDITIONS}
                grid[format(t,".2f")] = dict(tolerance=r,strict=s,passes=strict_feasible(s,strict_ref))
        eligible = [k for k,v in grid.items() if v["passes"]]
        locked = max(eligible,key=lambda k:sum(grid[k]["strict"][c]["f1"] for c in CONDITIONS)) if eligible else None
        results[kind]=dict(locked=locked,tolerant_feasible=len(grid),all_feasible=len(eligible),grid=grid)
        print(a.seed,kind,len(grid),len(eligible),locked,flush=True)
    a.output.write_text(json.dumps(dict(seed=a.seed,dev=[p.stem for p,_ in dev],
        strict=[p.stem for p,_ in dev[::2]],models=results),indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","start","weights","prior","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--candidates",nargs="+",default=("ordinary","weak"))
    a=p.parse_args()
    run(a)


if __name__=="__main__":
    main()
