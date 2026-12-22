"""Fixed training-only audit of the effect on ridge and step contrast."""
import argparse,json,random
from pathlib import Path
import numpy as np
from .train_biped import load,pairs
from .train_local_contrast import gray,expand,local_compress
from .train_crop_mining import local_contrast


def run(a):
    train=pairs(a.data,"train");random.Random(413).shuffle(train);train=train[20:]
    rng=np.random.default_rng(941)
    before=[];after=[]
    for p in train[::15]:
        im,gt=load(p)
        for _ in range(4):
            h,w=gt.shape
            y,x=int(rng.integers(h-111)),int(rng.integers(w-111))
            g=gray(im[y:y+112,x:x+112])
            mask=gt[y:y+112,x:x+112]
            before.append(local_contrast(expand(g),mask))
            after.append(local_contrast(expand(local_compress(g,.55,5)),mask))
    u,v=np.concatenate(before),np.concatenate(after)
    a.output.write_text(json.dumps(dict(n=int(len(u)),median_before=float(np.median(u)),
        median_after=float(np.median(v)),portion_4_to_20_before=float(np.mean((u>=4)&(u<=20))),
        portion_4_to_20_after=float(np.mean((v>=4)&(v<=20))),
        portion_under_4_before=float(np.mean(u<4)),portion_under_4_after=float(np.mean(v<4))),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    run(p.parse_args())
