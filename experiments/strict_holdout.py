"""Evaluate one dev-qualified checkpoint, without changing its locked threshold."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from .check_uded import THRESHOLDS,counts,report
from .edge_refine import color_gradient
from .full_image_eval import center,one_to_one,strict_report
from .train_biped import load,pairs,shift
from .weak_eval import CONDITIONS,WINDOWS,continuity,model_at,old_record,score,tensor
from .strict_calibration import strict_feasible,tolerant_feasible


def run(a):
    torch.set_num_threads(a.threads)
    calibration=json.loads(a.calibration.read_text())
    seed=calibration["seed"]
    selected=calibration["models"][a.model]["locked"]
    if selected is None or not calibration["models"][a.model]["grid"][selected]["passes"]:
        raise ValueError("A dev-qualified locked threshold is required")
    t=float(selected)
    j=int(np.argmin(np.abs(THRESHOLDS-t)))
    ref=old_record(a.prior,seed)
    test=pairs(a.data,"test")
    if len(test)!=ref["test"] or [p.stem for p,_ in test[::5]]!=ref["strict_ids"]:
        raise ValueError("Holdout does not match the earlier report")
    m=model_at(a.weights,a.model,seed)
    base=model_at(a.start,"baseline",seed)
    sums={c:np.zeros((8,len(THRESHOLDS)),dtype=np.int64) for c in CONDITIONS}
    strict={c:np.zeros(5,dtype=np.int64) for c in CONDITIONS}
    with torch.inference_mode():
        for i,pair in enumerate(test):
            img,gt=load(pair)
            grad=color_gradient(img.astype(np.float32)/255)
            faint=gt & (grad<=np.median(grad[gt]))
            brightness=img.astype(np.float32) @ np.array([.299,.587,.114],np.float32)
            dark=gt & (brightness<=np.quantile(brightness[gt],.25))
            for c,im in zip(CONDITIONS,(img,shift(img,np.random.default_rng(12170+i)))):
                s=score(m,tensor(im))
                sums[c]+=counts(s,gt,faint,dark)
                if i%5==0:
                    strict[c]+=one_to_one(center(s,256)>=t,center(gt,256),center(faint,256))
        tire,gt=load((a.uded/"imgs/16-tire.png",a.uded/"gt/16-tire.png"))
        rng=np.random.default_rng(12170)
        z=(tire.astype(np.float32)/255)**rng.uniform(1.35,2.05)*rng.uniform(.45,.75)
        dark=np.clip(np.rint(255*z+rng.normal(0,1.2,gt.shape+(1,))),0,255).astype(np.uint8)
        out={}
        for c,img in zip(CONDITIONS,(tire,dark)):
            out[c]={}
            for k,p in (("baseline",score(base,tensor(img))>=ref["results"]["baseline"]["dev"][c]["threshold"]),
                        (a.model,score(m,tensor(img))>=t)):
                out[c][k]=[]
                for x1,y1,x2,y2 in WINDOWS:
                    sl=np.s_[y1:y2,x1:x2];g=gt[sl]; q=p[sl]
                    out[c][k].append(strict_report(one_to_one(q,g,g))|continuity(q,g))
    ref=ref["results"]["baseline"]
    actual={c:report(sums[c],j) for c in CONDITIONS}
    actual_strict={c:strict_report(strict[c]) for c in CONDITIONS}
    result=dict(seed=seed,model=a.model,threshold=t,tolerance=actual,strict=actual_strict,
                baseline=ref,tire=out,test_tolerance_pass=tolerant_feasible(actual,ref["test"]),
                test_strict_pass=strict_feasible(actual_strict,ref["one_to_one_crop"]))
    a.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","uded","start","weights","prior","calibration","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--model",required=True)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
