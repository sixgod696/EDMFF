"""Training-only ranking against nearby background; no new inference operators."""
import argparse
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from edmff import EDMFF
from .train_biped import load, loss, pairs
from .weak_train import sample


def ranking_loss(logits, target, margin=.35):
    """A labeled edge should outrank its strongest nearby background response."""
    y = target.bool()
    around = (~y) & F.max_pool2d(target, 5, 1, 2).bool()
    background = logits.masked_fill(~around, -1e4)
    hardest = F.max_pool2d(background, 5, 1, 2)
    valid = y & (hardest > -9999)
    ranks = F.softplus(hardest - logits + margin)
    return (ranks*valid).sum()/valid.sum().clamp_min(1)


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    m=EDMFF()
    m.load_state_dict(torch.load(a.start/f"baseline-seed{a.seed}.pth",
                                 weights_only=True,map_location="cpu"))
    opt=torch.optim.AdamW(m.parameters(),lr=.00025)
    training=pairs(a.data,"train")
    random.Random(413).shuffle(training)
    examples=[load(p) for p in training[20:]]
    rng=np.random.default_rng(a.seed+9131)
    for i in range(a.steps):
        x,y=sample(examples,rng,6,112)
        opt.zero_grad(set_to_none=True)
        scores=m(x)
        obj=loss(scores,y)+.35*ranking_loss(scores[-1],y)
        obj.backward()
        opt.step()
        if (i+1)%100==0 or i+1==a.steps:
            print(a.seed,i+1,float(obj.detach()),flush=True)
    a.output.mkdir(exist_ok=True,parents=True)
    torch.save(m.state_dict(),a.output/f"thin-seed{a.seed}.pth")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","start","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--steps",type=int,default=400)
    run(p.parse_args())


if __name__=="__main__":
    main()
