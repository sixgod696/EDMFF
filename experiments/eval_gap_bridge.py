"""Calibrate binary gap completion on BIPED dev; then audit a locked setting."""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import maximum_filter
import torch

from .edge_refine import color_gradient
from .full_image_eval import center,one_to_one,strict_report
from .fusion_fast import remove_identity_shuffle
from .gap_bridge import bridge,equal_count,thin_bridge
from .mining_tire_panel import CLUTTER
from .train_biped import load,pairs,shift
from .weak_eval import CONDITIONS,WINDOWS,continuity,model_at,old_record,score,tensor

GRID={f"{g}/{m:.2f}":(m,g) for g in (1,2) for m in (.04,.10,.18)}
TOL=("precision","recall","f1","faint_recall")


def apply(scores,threshold,opts):
    margin,gap=opts
    return thin_bridge(scores,threshold,margin) if gap==0 else bridge(scores,threshold,margin,gap)


def tolerant(pred,gt,faint):
    near=maximum_filter(pred,size=5)
    return np.array([pred.sum(),(pred & maximum_filter(gt,size=5)).sum(),
                     gt.sum(),(gt & near).sum(),faint.sum(),(faint & near).sum()])


def tol_report(x):
    n,mp,g,mg,nf,mf=map(int,x)
    p,r=mp/max(1,n),mg/max(1,g)
    return dict(precision=p,recall=r,f1=2*p*r/max(1e-12,p+r),
                faint_recall=mf/max(1,nf),far_predictions=n-mp)


def constraints(candidate,baseline):
    for c in CONDITIONS:
        a,b=candidate[c],baseline[c]
        strict,ref=a["strict"],b["strict"]
        if (strict["precision"] < ref["precision"]-.0025 or
            strict["unmatched_predictions"] > ref["unmatched_predictions"]*1.01 or
            any(strict[k]<ref[k] for k in ("recall","f1")) or
            a["tolerance"]["precision"]<b["tolerance"]["precision"]-.0025 or
            any(a["tolerance"][k]<b["tolerance"][k] for k in TOL[1:])):
            return False
    return True


def collect(model, data, threshold, options, every, ctrl=False):
    keys=["base",*options]+(["equal_count"] if ctrl else [])
    n={k:{c:[np.zeros(6,np.int64),np.zeros(5,np.int64)] for c in CONDITIONS} for k in keys}
    for i,p in enumerate(data):
        rgb,gt=load(p)
        grad=color_gradient(rgb.astype(np.float32)/255)
        faint=gt & (grad<=np.median(grad[gt]))
        for c,im in (("clean",rgb),("dark",shift(rgb,np.random.default_rng(12170+i)))):
            scores=score(model,tensor(im))
            base=scores>=threshold
            masks={k:apply(scores,threshold,opts) for k,opts in options.items()}
            if ctrl:
                count=np.count_nonzero(next(iter(masks.values())) & ~base)
                masks["equal_count"]=equal_count(scores,base,count)
            for k,pred in {"base":base,**masks}.items():
                n[k][c][0]+=tolerant(pred,gt,faint)
                if i%every==0:
                    n[k][c][1]+=one_to_one(*(center(x,256) for x in (pred,gt,faint)))
        if (i+1)%10==0:
            print("images",i+1,flush=True)
    return {k:{c:dict(tolerance=tol_report(t),strict=strict_report(s))
            for c,(t,s) in a.items()} for k,a in n.items()}


def calibration(a):
    model=remove_identity_shuffle(model_at(a.start,"baseline",a.seed))
    ref=old_record(a.prior,a.seed)
    threshold=ref["results"]["baseline"]["dev"]["clean"]["threshold"]
    dev=pairs(a.data,"train"); random.Random(413).shuffle(dev)
    results=collect(model,dev[:20],threshold,a.grid,2)
    eligible=[k for k in a.grid if constraints(results[k],results["base"])
              and any(results[k][c]["strict"]["f1"]>results["base"][c]["strict"]["f1"] for c in CONDITIONS)]
    result=dict(seed=a.seed,threshold=threshold,dev_ids=[p.stem for p,_ in dev[:20]],
                eligible=eligible,results=results)
    a.output.write_text(json.dumps(result,indent=2)+"\n")


def tire(model,uded,threshold,opts,preview):
    path=(uded/"imgs/16-tire.png",uded/"gt/16-tire.png")
    rgb,gt=load(path)
    assert (rgb==rgb[:,:,:1]).all()
    rng=np.random.default_rng(12170)
    x=(rgb.astype(np.float32)/255)**rng.uniform(1.35,2.05)*rng.uniform(.45,.75)
    dark=np.uint8(np.clip(np.rint(255*x+rng.normal(0,1.2,gt.shape+(1,))),0,255))
    result={}
    for c,img in zip(CONDITIONS,(rgb,dark)):
        s=score(model,tensor(img))
        base=s>=threshold
        repaired=apply(s,threshold,opts)
        masks={"base":base,"bridge":repaired,"equal_count":equal_count(s,base,int((repaired&~base).sum()))}
        result[c]={}
        for k,p in masks.items():
            result[c][k]=[]
            for box in (*WINDOWS,CLUTTER):
                xa,ya,xb,yb=box
                sl=np.s_[ya:yb,xa:xb];g=gt[sl];q=p[sl]
                stat=strict_report(one_to_one(q,g,g)) | continuity(q,g)
                stat["exact"]=int((q & g).sum())
                result[c][k].append(stat)
        if c=="clean" and preview:
            fig=Image.new("RGB",(590,492),"white"); d=ImageDraw.Draw(fig)
            comp=np.repeat(np.where(repaired,0,255).astype(np.uint8)[...,None],3,axis=2)
            comp[repaired & ~base]=(208,35,37)
            for col,(name,im) in enumerate((("Input",img),("Reference",np.uint8(~gt)*255),
                       ("Baseline",np.uint8(~base)*255),("New pixels: red",comp))):
                d.text((col*147+7,6),name,fill="black")
                for box,y in zip((*WINDOWS,CLUTTER),(24,213,384)):
                    tile=Image.fromarray(im).crop(box)
                    fig.paste(tile.resize((tile.width*2,tile.height*2),Image.Resampling.NEAREST),(col*147+10,y))
            d.text((10,460),"Last row: fixed adjacent clutter patch.",fill="black")
            fig.save(preview)
    return result


def benchmark(model, data, threshold, opts, n=24):
    inputs=[tensor(load(p)[0]) for p in data[::13]]
    def step(x,k):
        t=perf_counter()
        s=score(model,x)
        if k=="base":
            out=s>=threshold
        else:
            out=apply(s,threshold,opts)
        return (perf_counter()-t)*1000
    for x in inputs:
        step(x,"base");step(x,"bridge")
    samples={k:[] for k in ("base","bridge")}
    for i in range(n):
        for k in (("base","bridge") if i%2==0 else ("bridge","base")):
            samples[k].append(step(inputs[i%len(inputs)],k))
    return {k:dict(median_ms=float(np.median(v)),p90_ms=float(np.quantile(v,.9)),
                   samples_ms=v) for k,v in samples.items()}


def holdout(a):
    lock=json.loads(a.lock.read_text())
    k=lock["selected"]
    dev=json.loads(a.calibration.read_text())
    if a.seed not in lock["seeds"] or dev["seed"]!=a.seed or k not in dev["eligible"]:
        raise ValueError("Need an eligible locked development setting")
    t=dev["threshold"]
    model=remove_identity_shuffle(model_at(a.start,"baseline",a.seed))
    test=pairs(a.data,"test")
    prior=old_record(a.prior,a.seed)
    if len(test)!=prior["test"] or [p.stem for p,_ in test[::5]]!=prior["strict_ids"]:
        raise ValueError("Unexpected test split")
    out=dict(seed=a.seed,threshold=t,selected=k,strict_test_ids=[p.stem for p,_ in test[::5]])
    results=collect(model,test,t,{k:GRID[k]},5,ctrl=True)
    out.update(results=results,test_pass=constraints(results[k],results["base"]),
               tire=tire(model,a.uded,t,GRID[k],a.preview))
    if a.timing:
        out["timing"]=benchmark(model,test,t,GRID[k])
    a.output.write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("dev","test"))
    for k in ("data","start","prior","output"):
        p.add_argument(k,type=Path)
    for k in ("lock","calibration","uded","preview"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--timing",action="store_true")
    p.add_argument("--thin",action="store_true")
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    thin={f"0/{m:.2f}":(m,0) for m in (.04,.10,.18)}
    GRID.update(thin)
    a.grid=thin if a.thin else {k:v for k,v in GRID.items() if k not in thin}
    torch.set_num_threads(2)
    with torch.inference_mode():
        {"dev":calibration,"test":holdout}[a.mode](a)
