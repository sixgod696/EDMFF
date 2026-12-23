"""Three-condition development lock and evaluation of unchanged-graph models."""
import argparse,json,random
from pathlib import Path

import numpy as np
import torch
from .check_uded import THRESHOLDS,counts,report
from .edge_refine import color_gradient
from .full_image_eval import center,one_to_one,strict_report
from .train_biped import load,pairs,shift
from .train_local_contrast import gray,local_compress,shared_noisy
from .weak_eval import model_at,old_record,score,tensor
from .strict_calibration import strict_counts
from .fusion_fast import remove_identity_shuffle

CONDS=("clean","dark","lowcontrast")
KINDS=("baseline","grayctrl","localgray")
TOL=("precision","recall","f1","faint_recall")
STRICT=("precision","recall","f1")


def stress(rgb,i):
    g=local_compress(gray(rgb),.45,6)
    return shared_noisy(g,np.random.default_rng(23492+i).normal(0,.5,g.shape))


def metrics(model,data,every,threshold=None):
    sums={c:np.zeros((8,len(THRESHOLDS)),dtype=np.int64) for c in CONDS}
    windows={c:[] for c in CONDS}
    with torch.inference_mode():
        for i,p in enumerate(data):
            img,gt=load(p)
            grad=color_gradient(img.astype(np.float32)/255)
            faint=gt & (grad<=np.median(grad[gt]))
            brightness=gray(img)
            dark=gt & (brightness<=np.quantile(brightness[gt],.25))
            for c,im in zip(CONDS,(img,shift(img,np.random.default_rng(12170+i)),stress(img,i))):
                s=score(model,tensor(im))
                sums[c]+=counts(s,gt,faint,dark)
                if i%every==0:
                    windows[c].append(tuple(center(x,256).copy() for x in (s,gt,faint)))
    def at(j,strict=True):
        r={"tolerance":{c:report(sums[c],j) for c in CONDS}}
        if strict:r["strict"]={c:strict_counts(windows[c],THRESHOLDS[j]) for c in CONDS}
        return r
    return at


def tolerance_ok(a,b):
    return all(a["tolerance"][c][k]>=b["tolerance"][c][k] for c in CONDS for k in TOL)


def strict_ok(a,b):
    return all(a["strict"][c]["unmatched_predictions"]<=b["strict"][c]["unmatched_predictions"]
               and all(a["strict"][c][k]>=b["strict"][c][k] for k in STRICT) for c in CONDS)


def index(t):
    return int(np.argmin(abs(THRESHOLDS-float(t))))


def getmodel(a,k):
    return remove_identity_shuffle(model_at(a.start if k=="baseline" else a.weights,k,a.seed))


def calibrate(a,loader=getmodel):
    dev=pairs(a.data,"train");random.Random(413).shuffle(dev);dev=dev[:20]
    t=old_record(a.prior,a.seed)["results"]["baseline"]["dev"]["clean"]["threshold"]
    if a.reuse_baseline:
        old=json.loads(a.reuse_baseline.read_text())
        if old["seed"]!=a.seed or old["dev"]!=[p.stem for p,_ in dev] or old["models"]["baseline"]["threshold"]!=t:
            raise ValueError("baseline mismatch")
        base={k:old["models"]["baseline"][k] for k in ("tolerance","strict")}
    else:
        base=metrics(loader(a,"baseline"),dev,2)(index(t))
    out={"baseline":{"threshold":t,**base}}
    for k in a.candidates:
        at=metrics(loader(a,k),dev,2)
        grid={}
        # Also record the complete common-threshold result and the best
        # low-contrast strict F1 among thresholds passing tolerant guards,
        # even if no strict guard passes.
        same=at(index(t))
        for j,tt in enumerate(THRESHOLDS):
            v=at(j,False)
            if tolerance_ok(v,base):
                v=at(j)
                grid[f"{tt:.2f}"]=dict(**v,passes=strict_ok(v,base))
        eligible=[x for x,v in grid.items() if v["passes"]]
        locked=max(eligible,key=lambda x:sum(grid[x]["strict"][c]["f1"] for c in CONDS)) if eligible else None
        out[k]=dict(locked=locked,same_threshold=same,tolerant_feasible=len(grid),grid=grid)
        print(a.seed,k,len(grid),len(eligible),locked,flush=True)
    a.output.write_text(json.dumps(dict(seed=a.seed,dev=[p.stem for p,_ in dev],models=out),indent=2)+"\n")


def holdout(a,loader=getmodel):
    from .mining_tire_panel import CLUTTER
    from .weak_eval import WINDOWS,continuity
    from PIL import Image,ImageDraw
    cal=json.loads(a.calibration.read_text())
    if cal["seed"]!=a.seed:raise ValueError("incorrect seed")
    k=a.model
    t=cal["models"][k]["locked"]
    if not t or not cal["models"][k]["grid"][t]["passes"]:
        raise ValueError("candidate not qualified")
    prior=old_record(a.prior,a.seed)
    test=pairs(a.data,"test")
    if [p.stem for p,_ in test[::5]]!=prior["strict_ids"] or len(test)!=prior["test"]:
        raise ValueError("unexpected holdout")
    models={q:loader(a,q) for q in ("baseline",k)}
    thresholds={"baseline":cal["models"]["baseline"]["threshold"],k:float(t)}
    result={q:metrics(m,test,5)(index(thresholds[q])) for q,m in models.items()}
    rgb,gt=load((a.uded/"imgs/16-tire.png",a.uded/"gt/16-tire.png"))
    assert (rgb==rgb[:,:,:1]).all()
    rng=np.random.default_rng(12170)
    x=(rgb.astype(np.float32)/255)**rng.uniform(1.35,2.05)*rng.uniform(.45,.75)
    dark=np.uint8(np.clip(np.rint(255*x+rng.normal(0,1.2,gt.shape+(1,))),0,255))
    tire={}; panel=None
    with torch.inference_mode():
        for c,im in (("clean",rgb),("dark",dark)):
            masks={q:score(m,tensor(im))>=thresholds[q] for q,m in models.items()}
            tire[c]={}
            for q,p in masks.items():
                tire[c][q]=[]
                for x,y,r,b in (*WINDOWS,CLUTTER):
                    sl=np.s_[y:b,x:r];g=gt[sl];d=p[sl]
                    tire[c][q].append(strict_report(one_to_one(d,g,g))|continuity(d,g))
            if c=="clean" and a.preview:
                panel=Image.new("RGB",(590,492),"white");draw=ImageDraw.Draw(panel)
                for col,(name,img) in enumerate((("Input",rgb),("Reference",np.uint8(~gt)*255),
                         *((q,np.uint8(~p)*255) for q,p in masks.items()))):
                    draw.text((col*147+7,6),name,fill="black")
                    for box,y in zip((*WINDOWS,CLUTTER),(24,213,384)):
                        tile=Image.fromarray(img).crop(box)
                        panel.paste(tile.resize((tile.width*2,tile.height*2),Image.Resampling.NEAREST),(col*147+10,y))
                draw.text((10,460),"Last row: fixed adjacent no-label patch.",fill="black")
                panel.save(a.preview)
    # Audit every exactly grayscale UDED image except the preselected tire,
    # selected solely by original RGB equality, not by model performance.
    gray_set=[]
    gray_sums={q:np.zeros(5,np.int64) for q in models}
    with torch.inference_mode():
        for f in sorted((a.uded/"imgs").glob("*.png")):
            if f.name=="16-tire.png":continue
            im,g=load((f,a.uded/"gt"/f.name))
            if not (im==im[:,:,:1]).all():continue
            gray_set.append(f.name)
            grad=color_gradient(im.astype(np.float32)/255)
            faint=g & (grad<=np.median(grad[g]))
            for q,m in models.items():
                gray_sums[q]+=one_to_one(score(m,tensor(im))>=thresholds[q],g,faint)
    gray_audit=dict(images=gray_set,strict={q:strict_report(v) for q,v in gray_sums.items()})
    a.output.write_text(json.dumps(dict(seed=a.seed,model=k,thresholds=thresholds,test=result,gray_audit=gray_audit,
        tolerance_pass=tolerance_ok(result[k],result["baseline"]),
        strict_pass=strict_ok(result[k],result["baseline"]),tire=tire),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("dev","test"))
    for k in ("data","start","weights","prior","output"):p.add_argument(k,type=Path)
    for k in ("calibration","uded","preview"):p.add_argument("--"+k,type=Path)
    p.add_argument("--model",choices=(*KINDS[1:],"grayctrl25","localgray25","headctrl","headlocal","fine","mid","coarse_down","balanced","uniform"))
    p.add_argument("--candidates",nargs="+",default=KINDS[1:])
    p.add_argument("--reuse-baseline",type=Path)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args();torch.set_num_threads(2)
    {"dev":calibrate,"test":holdout}[a.mode](a)
