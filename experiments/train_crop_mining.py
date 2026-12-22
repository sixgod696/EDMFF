"""Sample minority low-contrast training patches without changing EDMFF inference."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from edmff import EDMFF
from .train_biped import load, loss, norm, pairs
from .train_transfer import distort

NORMALS = ((0,1),(1,0),(1,1),(1,-1))
CONTRAST_RANGE = (4,20)  # gray levels; fixed before training


def local_contrast(rgb, gt, radius=1):
    """Radius-one center-to-flank score; channelwise max after tangent medians."""
    y,x = np.nonzero(gt)
    if not len(y):
        return np.empty(0,dtype=np.int16)
    pad=radius+1
    y,x=y+pad,x+pad
    im=np.pad(rgb,((pad,pad),(pad,pad),(0,0)),mode="edge")
    cue=np.zeros(len(y),dtype=np.int16)
    for dy,dx in NORMALS:
        a,b,c=[np.median(np.stack([im[y+i*dy+j*dx,x+i*dx-j*dy]
                             for j in (-1,0,1)]),axis=0).astype(np.int16)
               for i in (-radius,0,radius)]
        cue=np.maximum(cue,np.maximum(np.abs(a-b).max(1),np.abs(b-c).max(1)))
    return cue


def crop_at(im,gt,row,crop):
    y,x=map(int,row[:2])
    return im[y:y+crop,x:x+crop],gt[y:y+crop,x:x+crop]


def build_bank(train,crop,count=16):
    rng=np.random.default_rng(2321)
    bank=[]
    for j,(im,gt) in enumerate(train):
        pool=[]
        for i in range(count):
            row=(rng.integers(im.shape[0]-crop+1),rng.integers(im.shape[1]-crop+1))
            a,b=crop_at(im,gt,row,crop)
            s=local_contrast(a,b)
            near=int(((s>=CONTRAST_RANGE[0]) & (s<=CONTRAST_RANGE[1])).sum())
            pool.append((*row,len(s),near))
        bank.append(np.asarray(pool,dtype=np.int32))
    return bank


def choose(pool, idx):
    """Choose no more than a density-matched minority; return anchor if sparse."""
    n=pool[idx,2]
    if n<40:
        return idx
    valid=np.flatnonzero((pool[:,2]*10>=n*7)&(pool[:,2]*10<=n*13))
    return int(max(valid,key=lambda j:(pool[j,3]/pool[j,2], j==idx)))


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    train=pairs(a.data,"train")
    random.Random(413).shuffle(train)
    train=[load(p) for p in train[20:]]
    bank=build_bank(train,a.crop)
    state=torch.load(a.start/f"baseline-seed{a.seed}.pth",weights_only=True,map_location="cpu")
    arms={k:EDMFF() for k in ("bankctrl","mined")}
    for model in arms.values():
        model.load_state_dict(state)
    opt={k:torch.optim.AdamW(m.parameters(),lr=.0002) for k,m in arms.items()}
    rng=np.random.default_rng(24401+a.seed)
    stats={k:np.zeros(2,dtype=np.int64) for k in arms}
    switched=0
    for i in range(a.steps):
        x={k:[] for k in arms}; y={k:[] for k in arms}
        for j in range(6):
            ix=int(rng.integers(len(train)))
            pool=bank[ix]
            idx=int(rng.integers(len(pool)))
            jr=choose(pool,idx) if j<2 else idx
            switched+=int(jr!=idx)
            flip=rng.random()<.5
            aug=int(rng.integers(2**31-1))
            for k,z in zip(("bankctrl","mined"),(idx,jr)):
                row=pool[z]; stats[k]+=row[2:]
                im,gt=crop_at(*train[ix],row,a.crop)
                if flip:
                    im,gt=im[:,::-1],gt[:,::-1]
                x[k].append(distort(im,np.random.default_rng(aug)))
                y[k].append(gt)
        for k,m in arms.items():
            a1=torch.from_numpy(norm(np.stack(x[k])))
            b1=torch.from_numpy(np.stack(y[k])[:,None].astype(np.float32))
            opt[k].zero_grad(set_to_none=True)
            obj=loss(m(a1),b1)
            obj.backward()
            opt[k].step()
        if (i+1)%100==0 or i+1==a.steps:
            print(a.seed,i+1,float(obj.detach()),flush=True)
    a.output.mkdir(exist_ok=True,parents=True)
    for k,m in arms.items():
        torch.save(m.state_dict(),a.output/f"{k}-seed{a.seed}.pth")
    (a.output/f"mining-{a.seed}.json").write_text(json.dumps(dict(
        seed=a.seed,steps=a.steps,crop=a.crop,train_images=len(train),switched=switched,
        contrast_range=CONTRAST_RANGE,example_counts={k:list(map(int,v)) for k,v in stats.items()}),
        indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","start","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--crop",type=int,default=112)
    a=p.parse_args()
    if min(a.threads,a.steps,a.crop)<1:
        p.error("threads, steps and crop must be positive")
    run(a)
