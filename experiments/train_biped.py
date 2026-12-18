"""Paired cloud CPU experiment: run from repository root with python -m."""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from edmff import EDMFF
from .contrast_model import DetailEDMFF
from .check_uded import counts, report, THRESHOLDS

MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float32)


def pairs(root, split):
    im = list((root/"imgs"/split).rglob("*.png")) + list((root/"imgs"/split).rglob("*.jpg"))
    labels = {p.stem: p for p in (root/"edge_maps"/split).rglob("*.png")}
    result = []
    for p in sorted(im):
        if p.stem not in labels:
            raise ValueError(f"No exact mask for {p.name}")
        result.append((p, labels[p.stem]))
    if not result or len({x.stem for x, _ in result}) != len(result):
        raise ValueError(f"No images or duplicate identities: {split}")
    return result


def load(pair):
    with Image.open(pair[0]) as im, Image.open(pair[1]) as label:
        rgb = np.asarray(im.convert("RGB"))
        gt = np.asarray(label.convert("L")) >= 128
    if rgb.shape[:2] != gt.shape:
        raise ValueError(f"Image and mask shape differ: {pair[0]}")
    return rgb, gt


def shift(rgb, rng):
    gamma = rng.uniform(1.35, 2.05)
    gain = rng.uniform(.45, .75)
    z = (rgb.astype(np.float32)/255)**gamma * gain
    # Add a small deterministic read-noise component before 8-bit quantization.
    return np.clip(np.rint(255*z + rng.normal(0, 1.2, rgb.shape)), 0, 255).astype(np.uint8)


def norm(rgb):
    return (rgb[..., ::-1].astype(np.float32) - MEAN).transpose(0, 3, 1, 2).copy()


def loss(scores, target):
    pos = target.sum()
    weight = ((target.numel()-pos)/(pos+1)).clamp(1, 12)
    def bce(s):
        return F.binary_cross_entropy_with_logits(s, target, pos_weight=weight)
    final = scores[-1].sigmoid()
    dice = 1 - (2*(final*target).sum()+1)/(final.sum()+pos+1)
    return bce(scores[-1]) + .5*dice + .15*sum(bce(s) for s in scores[:-1])


def experiment(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    baseline = EDMFF()
    candidate = DetailEDMFF()
    missing, extra = candidate.load_state_dict(baseline.state_dict(), strict=False)
    assert missing and all(s.startswith("detail.") for s in missing) and not extra
    models = { "baseline": baseline, "detail": candidate }
    if args.ablation:
        raw = DetailEDMFF(normalize=False)
        raw.load_state_dict(candidate.state_dict())
        models["fixed_scale"] = raw
        assert sum(p.numel() for p in raw.parameters()) == sum(p.numel() for p in candidate.parameters())
    opts = {k: torch.optim.AdamW(m.parameters(), lr=.001) for k,m in models.items()}
    training, test = pairs(args.root,"train"), pairs(args.root,"test")
    assert not ({x.stem for x,_ in training} & {x.stem for x,_ in test})
    random.Random(413).shuffle(training)
    dev, train = training[:20], [load(p) for p in training[20:]]
    rng = np.random.default_rng(args.seed)
    t = perf_counter()
    train_s = dict.fromkeys(models, 0.)
    for it in range(args.steps):
        x, y = [], []
        for j in range(args.batch):
            rgb, gt = train[int(rng.integers(len(train)))]
            w = args.crop
            a, b = int(rng.integers(rgb.shape[0]-w+1)), int(rng.integers(rgb.shape[1]-w+1))
            xx, yy = rgb[a:a+w,b:b+w], gt[a:a+w,b:b+w]
            if rng.random() < .5:
                xx, yy = xx[:, ::-1], yy[:, ::-1]
            x.append(shift(xx, rng) if rng.random() < .5 else xx)
            y.append(yy)
        inputs = torch.from_numpy(norm(np.stack(x)))
        labels = torch.from_numpy(np.stack(y)[:, None].astype(np.float32))
        log = {}
        for k, m in models.items():
            start = perf_counter()
            opts[k].zero_grad(set_to_none=True)
            l = loss(m(inputs), labels)
            l.backward()
            opts[k].step()
            log[k] = float(l.detach())
            train_s[k] += perf_counter() - start
        if it == 0 or (it+1) % 50 == 0 or it+1 == args.steps:
            print("step", it+1, "elapsed", round(perf_counter()-t), log, flush=True)
    if args.weights:
        args.weights.mkdir(parents=True, exist_ok=True)
        for k,m in models.items():
            torch.save(m.state_dict(), args.weights/f"{k}-seed{args.seed}.pth")
    print("TRAIN_TIMES", json.dumps(train_s), flush=True)
    if args.fit_only:
        return
    report_all = {}
    for k,m in models.items():
        m.eval()
        sums = {s: np.zeros((8,len(THRESHOLDS)),dtype='int64') for s in
                ("dev-clean","dev-dark","test-clean","test-dark")}
        for split, dat in (("dev",dev),("test",test)):
            for i,p in enumerate(dat):
                rgb, gt = load(p)
                # Preserve a real image region at native resolution. This is a
                # center-window pilot, not full-resolution BIPED ODS.
                hh,ww = gt.shape
                hh2,ww2 = min(args.eval_crop,hh), min(args.eval_crop,ww)
                r,c = (hh-hh2)//2,(ww-ww2)//2
                rgb,gt=rgb[r:r+hh2,c:c+ww2],gt[r:r+hh2,c:c+ww2]
                if not gt.any():
                    continue
                luminance = rgb @ np.array([.299,.587,.114],dtype=np.float32)
                dark = gt & (luminance <= np.quantile(luminance[gt], .25))
                for setting,z in (("clean",rgb),("dark",shift(rgb,np.random.default_rng(8170+i)))):
                    with torch.inference_mode():
                        score=m(torch.from_numpy(norm(z[None])))[-1].sigmoid()[0,0].numpy()
                    sums[f"{split}-{setting}"] += counts(score,gt,gt,dark)
        best = max(range(len(THRESHOLDS)),key=lambda i:
                   .5*(report(sums["dev-clean"],i)["f1"]+report(sums["dev-dark"],i)["f1"]))
        report_all[k]={s:report(arr,best) for s,arr in sums.items()}
        report_all[k]["parameters"]=sum(p.numel() for p in m.parameters())
    print(json.dumps(dict(seed=args.seed,steps=args.steps, train=len(train), dev=len(dev),
                          test=len(test), results=report_all),indent=2),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--crop",type=int,default=112)
    p.add_argument("--eval-crop",type=int,default=256)
    p.add_argument("--batch",type=int,default=6)
    p.add_argument("--seed",type=int,default=41)
    p.add_argument("--weights",type=Path)
    p.add_argument("--ablation", action="store_true")
    p.add_argument("--fit-only", action="store_true")
    a = p.parse_args()
    if a.fit_only and a.weights is None:
        p.error("--fit-only requires --weights")
    if min(a.steps, a.threads, a.crop, a.eval_crop, a.batch) < 1:
        p.error("steps, threads, crop, eval-crop and batch must be positive")
    experiment(a)
