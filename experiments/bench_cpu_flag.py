"""Compare the two actual predict.py CPU configurations in isolation."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from copy import deepcopy

import numpy as np
import torch
from edmff import EDMFF
from .fusion_fast import remove_identity_shuffle
from .train_biped import load, norm, pairs, shift


def run(a):
    torch.set_num_threads(a.threads)
    m = EDMFF().eval()
    m.load_state_dict(torch.load(a.weights, weights_only=True, map_location="cpu"))
    models = (m, remove_identity_shuffle(deepcopy(m).to(memory_format=torch.channels_last)))
    samples, ids = [], []
    for j,p in enumerate(pairs(a.data,"test")[::5]):
        img,_=load(p)
        for condition, im in (("clean",img),("dark",shift(img,np.random.default_rng(12170+5*j)))):
            x=torch.from_numpy(norm(im[None]))
            samples.append((x,x.contiguous(memory_format=torch.channels_last)))
            ids.append([p[0].stem,condition])
    times=[[],[]]; maxerr=diff=png_diff=exact=0
    with torch.inference_mode():
        for row in samples[:4]:
            for k in range(2):
                models[k](row[k])[-1].sigmoid()
        for n,row in enumerate(samples):
            preds={}
            for k in (n%2,1-n%2):
                t=perf_counter()
                logit=models[k](row[k])[-1]
                preds[k]=(logit,logit.sigmoid())
                times[k].append((perf_counter()-t)*1e3)
            u,p=preds[0]; v,q=preds[1]
            torch.testing.assert_close(u,v,rtol=1e-5,atol=1e-5)
            exact+=torch.equal(u,v)
            maxerr=max(maxerr,float((u-v).abs().max()))
            diff+=int(((p>=a.threshold)!=(q>=a.threshold)).sum())
            p,q=(np.rint(255*(1-s.numpy())).astype(np.uint8) for s in (p,q))
            png_diff+=int((p!=q).sum())
    result=dict(inputs=ids,threshold=a.threshold,mask_pixel_flips=diff,png_value_changes=png_diff,
                bitwise_equal_images=exact,max_abs_logit_error=maxerr,
                timings={k:dict(median_ms=float(np.median(t)),p90_ms=float(np.quantile(t,.9)))
                         for k,t in zip(("default","cpu_fast"),times)})
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","weights","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--threshold",type=float,required=True)
    run(p.parse_args())
