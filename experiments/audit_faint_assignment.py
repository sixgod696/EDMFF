"""Assignment-invariant strict faint-recall diagnostic on locked dev masks."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from utils.AF.Fsmish import smish
from .audit_gate_placement import replay
from .edge_refine import color_gradient
from .eval_local_contrast import stress, CONDS
from .full_image_eval import center, one_to_one, strict_report
from .gap_bridge import equal_count
from .reliable_fusion import model_at
from .train_biped import load, pairs, shift
from .weak_eval import tensor


def faint_bounds(pred, gt, faint):
    """Return original counts and attainable min/max faint hits at maximal cardinality."""
    faint = faint & gt
    counts = one_to_one(pred, gt, faint)
    upper = int(one_to_one(pred, faint, faint)[2])
    other = int(one_to_one(pred, gt & ~faint, np.zeros_like(gt))[2])
    lower = int(counts[2]) - other
    assert 0 <= lower <= int(counts[3]) <= upper <= int(counts[4])
    return np.r_[counts, lower, upper]


def report_bounds(counts):
    out = strict_report(counts[:5])
    out.update(faint_hits_lower=int(counts[5]), faint_hits_upper=int(counts[6]),
               faint_recall_lower=float(counts[5] / max(1, counts[4])),
               faint_recall_upper=float(counts[6] / max(1, counts[4])))
    return out


def run(a):
    torch.set_num_threads(2)
    dev = pairs(a.data, "train")
    random.Random(413).shuffle(dev)
    dev = dev[:20]
    prior = json.loads(a.prior.read_text())
    assert a.seed == prior["seed"]
    assert prior["ids"] == [p.stem for p,_ in dev[::2]]
    t = prior["threshold"]
    model = model_at(a.weights, "dynamic", a.seed)
    cache = []
    hook = model.block_cat.register_forward_pre_hook(lambda mod, args: cache.append(args[0]))
    modes = ("locked", "equal_center_count")
    variants = ("baseline", "aligned")
    total = {mode:{c:{k:np.zeros(7,np.int64) for k in variants} for c in CONDS} for mode in modes}
    windows = []
    with torch.inference_mode():
        for i in range(0,20,2):
            rgb,g = load(dev[i])
            grad = color_gradient(rgb.astype(np.float32)/255)
            faint = g & (grad <= np.median(grad[g]))
            h,w = g.shape
            g0,f0 = center(g,256),center(faint,256)
            for c,im in zip(CONDS,(rgb,shift(rgb,np.random.default_rng(12170+i)),stress(rgb,i))):
                cache.clear()
                actual = model(tensor(im))[-1]
                votes = model.block_cat.votes(cache[0])
                deltas = model.block_cat.deltas(votes)
                torch.testing.assert_close(replay(votes,deltas)[...,:h,:w],actual,rtol=0,atol=0)
                scores = { "baseline": center(smish(votes.sum(1,keepdim=True)).sigmoid()[0,0,:h,:w].numpy(),256),
                           "aligned": center(actual.sigmoid()[0,0,:h,:w].numpy(),256)}
                ref = scores["aligned"] >= t
                for mode in modes:
                    rec = {"mode":mode,"condition":c,"id":dev[i][0].stem}
                    for k in variants:
                        mask = scores[k] >= t if mode == "locked" else (ref if k == "aligned" else equal_count(scores[k],np.zeros_like(ref),int(ref.sum())))
                        q = faint_bounds(mask,g0,f0)
                        total[mode][c][k] += q
                        rec[k] = report_bounds(q)
                    windows.append(rec)
            print(a.seed, i//2+1, "/ 10", flush=True)
    hook.remove()
    result = {}
    for mode,conditions in total.items():
        result[mode] = {}
        for c, sides in conditions.items():
            result[mode][c] = row = {}
            for k,q in sides.items():
                assert strict_report(q[:5]) == prior["results"][mode][k][c]["strict"]
                row[k] = report_bounds(q)
            b,d = row["baseline"], row["aligned"]
            row["delta_recall_lower"] = d["faint_recall_lower"] - b["faint_recall_upper"]
            row["delta_recall_upper"] = d["faint_recall_upper"] - b["faint_recall_lower"]
    a.output.write_text(json.dumps(dict(seed=a.seed,threshold=t,ids=prior["ids"],results=result,windows=windows),indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","weights","prior","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True)
    run(p.parse_args())
