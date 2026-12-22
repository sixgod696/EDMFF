"""Timing of an unchanged-graph candidate versus baseline, both using the fast path."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from .weak_eval import model_at,score,tensor
from .fusion_fast import remove_identity_shuffle
from .train_biped import load,pairs
p=argparse.ArgumentParser()
p.add_argument("seed",type=int);p.add_argument("candidate")
for flag in ("data","start","weights","output"):
    p.add_argument(flag,type=Path)
a=p.parse_args()
torch.set_num_threads(2)
base=remove_identity_shuffle(model_at(a.start,"baseline",a.seed))
cand=remove_identity_shuffle(model_at(a.weights,a.candidate,a.seed))
assert sum(p.numel() for p in base.parameters())==sum(p.numel() for p in cand.parameters())
im=[tensor(load(x)[0]) for x in pairs(a.data,"test")[::13]]
ts=[[],[]];models=[base,cand]
with torch.inference_mode():
    for model in models:
        for x in im:score(model,x)
    for n in range(20):
        for k in (n%2,1-n%2):
            t=perf_counter();score(models[k],im[n%len(im)])
            ts[k].append(1000*(perf_counter()-t))
out={k:{'median_ms':float(np.median(v)),'p90_ms':float(np.quantile(v,.9)),'samples':len(v)}
     for k,v in zip(("baseline",a.candidate),ts)}
a.output.write_text(json.dumps(out,indent=2)+"\n")
print(out)
