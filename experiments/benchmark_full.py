"""Isolated CPU inference benchmark, no disk decode or preprocessing counted."""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from edmff import EDMFF
from .contrast_model import DetailEDMFF
from .train_biped import load,pairs,norm


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("--seed",type=int,default=41)
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    models=dict(baseline=EDMFF(),fixed_scale=DetailEDMFF(normalize=False),
                detail=DetailEDMFF())
    for k,m in models.items():
        m.load_state_dict(torch.load(a.weights/f"{k}-seed{a.seed}.pth",
                                     weights_only=True,map_location="cpu"))
        m.eval().to(memory_format=torch.channels_last)
    ims=[torch.from_numpy(norm(load(p)[0][None])).contiguous(memory_format=torch.channels_last)
         for p in pairs(a.root,"test")[:5]]
    rng = random.Random(187)
    ms={k:[] for k in models}
    with torch.inference_mode():
        for m in models.values():
            for _ in range(3):
                m(ims[0])[-1].sigmoid()
        for _ in range(3):
            for x in ims:
                keys=list(models)
                rng.shuffle(keys)
                for k in keys:
                    t=perf_counter()
                    y=models[k](x)[-1].sigmoid()
                    ms[k].append(1000*(perf_counter()-t))
                    assert y.shape==(1,1,*x.shape[-2:])
    print(json.dumps({k:dict(n=len(v),median_ms=float(np.median(v)),
                            p90_ms=float(np.percentile(v,90))) for k,v in ms.items()},
                     indent=2))


if __name__=="__main__":
    main()
