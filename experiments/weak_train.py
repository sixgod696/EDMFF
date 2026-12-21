"""Fine-tune EDMFF without adding any inference operators."""
import argparse
from pathlib import Path
import random
import numpy as np
import torch
from torch.nn import functional as F
from edmff import EDMFF
from .train_biped import load, loss, norm, pairs


def weak_weights(inputs, target):
    # A small blur avoids promoting isolated simulated sensor noise.
    gray = inputs.mean(1, keepdim=True) / 255
    soft = F.avg_pool2d(F.pad(gray, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    padded = F.pad(soft, (1, 1, 1, 1), mode="replicate")
    dx = (padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2]).abs()
    dy = (padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1]).abs()
    return (.035 / (.035 + dx + dy)) * target


def weak_loss(scores, y, weak):
    # Keep base supervision. Relative positive weights emphasize faint labels
    # without raising the total positive weight or rewarding nearby duplicates.
    logit = scores[-1]
    pos = y.sum()
    weight = ((y.numel()-pos)/(pos+1)).clamp(1, 12)
    importance = 1 + .7 * weak
    importance = torch.where(y.bool(), importance * pos.clamp_min(1) /
                             (importance*y).sum().clamp_min(1), 1.0)
    primary = (F.binary_cross_entropy_with_logits(
        logit, y, pos_weight=weight, reduction="none") * importance).mean()
    pr = logit.sigmoid()
    dice = 1-(2*(pr*y).sum()+1)/(pr.sum()+pos+1)
    side = sum(F.binary_cross_entropy_with_logits(s, y, pos_weight=weight) for s in scores[:-1])
    # Training-only penalty on confident background near positive labels.
    band = (F.max_pool2d(y, 7, stride=1, padding=3) > 0).float() - y
    clutter = (band*pr.square()).sum()/band.sum().clamp_min(1)
    return primary + .5*dice + .15*side + .18*clutter


def sample(train, rng, batch, crop):
    x, y = [], []
    for j in range(batch):
        rgb, gt = train[int(rng.integers(len(train)))]
        row = int(rng.integers(rgb.shape[0]-crop+1))
        col = int(rng.integers(rgb.shape[1]-crop+1))
        im, mask = rgb[row:row+crop,col:col+crop], gt[row:row+crop,col:col+crop]
        if rng.random() < .5:
            im, mask = im[:, ::-1], mask[:, ::-1]
        if rng.random() < .5:
            z = (im.astype(np.float32)/255)**rng.uniform(1.35, 2.05)*rng.uniform(.45,.75)
            im = np.clip(np.rint(255*z+rng.normal(0,1.2,z.shape[:2]+(1,))),0,255).astype(np.uint8)
        x.append(im)
        y.append(mask)
    return (torch.from_numpy(norm(np.stack(x))),
            torch.from_numpy(np.stack(y)[:,None].astype(np.float32)))


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    state=torch.load(a.start/f"baseline-seed{a.seed}.pth",weights_only=True,map_location="cpu")
    models={k:EDMFF() for k in ("ordinary","weak")}
    for model in models.values():
        model.load_state_dict(state)
    opts={k:torch.optim.AdamW(m.parameters(),lr=.00025) for k,m in models.items()}
    training=pairs(a.root,"train")
    random.Random(413).shuffle(training)
    train=[load(p) for p in training[20:]]
    rng=np.random.default_rng(a.seed+9131)
    for i in range(a.steps):
        x,y=sample(train,rng,a.batch,a.crop)
        weak=weak_weights(x,y)
        for k,m in models.items():
            opts[k].zero_grad(set_to_none=True)
            scores=m(x)
            obj=loss(scores,y) if k=="ordinary" else weak_loss(scores,y,weak)
            obj.backward()
            opts[k].step()
        if (i+1)%50==0 or i+1==a.steps:
            print(a.seed,i+1,float(obj.detach()),flush=True)
    a.output.mkdir(parents=True,exist_ok=True)
    for k,m in models.items():
        torch.save(m.state_dict(),a.output/f"{k}-seed{a.seed}.pth")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","start","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--steps",type=int,default=650)
    p.add_argument("--crop",type=int,default=112)
    p.add_argument("--batch",type=int,default=6)
    a=p.parse_args()
    if min(a.threads,a.steps,a.crop,a.batch)<1:
        p.error("threads, steps, crop and batch must be positive")
    run(a)
