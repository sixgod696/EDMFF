"""Paired grayscale local-contrast augmentation, no inference changes."""
import argparse,json,random
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from edmff import EDMFF
from .train_biped import load, loss, norm, pairs, shift


def gray(rgb):
    return np.rint(rgb.astype(np.float32) @ np.array([.299,.587,.114],np.float32)).astype(np.uint8)


def local_compress(g, factor, sigma=5):
    """Attenuate high spatial frequencies, retain slowly varying intensity."""
    x=g.astype(np.float32)
    low=gaussian_filter(x,sigma=sigma,mode="reflect")
    return np.uint8(np.clip(np.rint(low+factor*(x-low)),0,255))


def expand(g):
    return np.repeat(g[...,None],3,axis=-1)


def shared_noisy(g,noise):
    return expand(np.uint8(np.clip(np.rint(g.astype(np.float32)+noise),0,255)))


def sample(train,rng,crop):
    control,compressed,labels=[],[],[]
    for j in range(6):
        im,y=train[int(rng.integers(len(train)))]
        i=int(rng.integers(im.shape[0]-crop+1))
        k=int(rng.integers(im.shape[1]-crop+1))
        im,y=im[i:i+crop,k:k+crop],y[i:i+crop,k:k+crop]
        if rng.random()<.5:
            im,y=im[:,::-1],y[:,::-1]
        if j>=2:
            im=shift(im,rng) if rng.random()<.5 else im
            a=b=im
        else:
            g=gray(im)
            factor=rng.uniform(.40,.75)
            sigma=rng.uniform(4,7)
            noise=rng.normal(0,.5,g.shape)
            a=shared_noisy(g,noise)
            b=shared_noisy(local_compress(g,factor,sigma),noise)
        control.append(a); compressed.append(b); labels.append(y)
    return (torch.from_numpy(norm(np.stack(control))),
            torch.from_numpy(norm(np.stack(compressed))),
            torch.from_numpy(np.stack(labels)[:,None].astype(np.float32)))


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    train=pairs(a.data,"train")
    random.Random(413).shuffle(train)
    train=[load(p) for p in train[20:]]
    state=torch.load(a.start/f"baseline-seed{a.seed}.pth",weights_only=True,map_location="cpu")
    arms={k:EDMFF() for k in ("grayctrl","localgray")}
    for m in arms.values():m.load_state_dict(state)
    opts={k:torch.optim.AdamW(m.parameters(),lr=.00015) for k,m in arms.items()}
    rng=np.random.default_rng(31711+a.seed)
    for i in range(a.steps):
        control,compressed,labels=sample(train,rng,a.crop)
        for k,x in (("grayctrl",control),("localgray",compressed)):
            opts[k].zero_grad(set_to_none=True)
            obj=loss(arms[k](x),labels)
            obj.backward()
            opts[k].step()
        if (i+1)%100==0 or i+1==a.steps:
            print(a.seed,i+1,float(obj.detach()),flush=True)
    a.output.mkdir(exist_ok=True,parents=True)
    for k,m in arms.items():
        torch.save(m.state_dict(),a.output/f"{k}-seed{a.seed}.pth")
    (a.output/f"localgray-{a.seed}.json").write_text(json.dumps(dict(seed=a.seed,steps=a.steps,
         train_images=len(train),crop=a.crop,lr=.00015,grayscale_per_batch=2,
         compression_range=[.40,.75],sigma_range=[4,7]),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","start","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--steps",type=int,default=500)
    p.add_argument("--crop",type=int,default=112)
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    run(a)
