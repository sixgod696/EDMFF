"""Training-only equal-mass side supervision probe; no new inference operators."""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from edmff import EDMFF
from .train_local_contrast import sample
from .train_biped import load,loss,pairs,MEAN
from .edge_refine import color_gradient

ALLOC={"control":(0.,0.,0.),"shallow":(2.,1.5,1.),
       "uniform":(1.5,1.5,1.5),"coarse":(1.,1.5,2.)}


def weak_mask(x,y):
    # Contrast measured on transformed inputs. All extra supervision is on
    # existing positive annotation pixels, not new or relabeled edges.
    raw=(x.numpy().transpose(0,2,3,1)+MEAN)[...,::-1]/255.
    out=np.zeros(y.shape,dtype=np.float32)
    for i,im in enumerate(raw):
        gt=y[i,0].numpy().astype(bool)
        if gt.any():
            g=color_gradient(im.astype(np.float32))
            out[i,0]=gt&(g<=np.median(g[gt]))
    return torch.from_numpy(out)


def weak_extra(scores,selected,weights):
    # Each eligible crop contributes the same total positive coefficient
    # irrespective of its edge density. Empty crops contribute zero.
    den=selected.sum((1,2,3)).clamp_min(1)
    return sum(w*((F.softplus(-s)*selected).sum((1,2,3))/den).mean()
               for s,w in zip(scores[:3],weights))


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    train=pairs(a.data,"train");random.Random(413).shuffle(train)
    train=[load(p) for p in train[20:]]
    state=torch.load(a.start/f"baseline-seed{a.seed}.pth",weights_only=True,map_location="cpu")
    arms={k:EDMFF() for k in ALLOC}
    for m in arms.values():m.load_state_dict(state)
    opts={k:torch.optim.AdamW(m.parameters(),lr=.00015) for k,m in arms.items()}
    rng=np.random.default_rng(31711+a.seed)
    selected_n=labels_n=0
    for i in range(a.steps):
        _,x,y=sample(train,rng,a.crop)
        faint=weak_mask(x,y);selected_n+=int(faint.sum());labels_n+=int(y.sum())
        for k,m in arms.items():
            opts[k].zero_grad(set_to_none=True)
            scores=m(x)
            obj=loss(scores,y)+a.strength*weak_extra(scores,faint,ALLOC[k])
            obj.backward()
            opts[k].step()
        if (i+1)%25==0 or i+1==a.steps:
            print(a.seed,i+1,float(obj.detach()),flush=True)
    a.output.mkdir(exist_ok=True,parents=True)
    for k,m in arms.items():
        torch.save(m.state_dict(),a.output/f"{k}-seed{a.seed}.pth")
    (a.output/f"scale-{a.seed}.json").write_text(json.dumps(dict(seed=a.seed,steps=a.steps,
        train_images=len(train),crop=a.crop,strength=a.strength,alloc=ALLOC,
        positive_pixels=labels_n,selected=selected_n),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","start","output"):p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--crop",type=int,default=112)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--strength",type=float,default=.06)
    a=p.parse_args()
    if min(a.steps,a.crop,a.threads)<1 or a.strength<0:p.error("invalid settings")
    run(a)
