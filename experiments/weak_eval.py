"""Locked BIPED and grayscale tire checks for unchanged-graph fine-tuning."""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter
import numpy as np
from PIL import Image
from scipy.ndimage import label, maximum_filter
import torch

from edmff import EDMFF
from .contrast_model import DetailEDMFF
from .check_uded import THRESHOLDS, counts, report
from .edge_refine import color_gradient
from .full_image_eval import center, one_to_one, strict_report
from .fusion_fast import remove_identity_shuffle
from .train_biped import load, norm, pairs, shift

CONDITIONS=("clean","dark")
WINDOWS=((218,220,260,310),(252,300,286,367))


def model_at(root, k, seed):
    m=DetailEDMFF() if k=="detail" else EDMFF()
    m.load_state_dict(torch.load(root/f"{k}-seed{seed}.pth",weights_only=True,map_location="cpu"))
    return m.eval().to(memory_format=torch.channels_last)


def tensor(rgb):
    return torch.from_numpy(norm(rgb[None])).contiguous(memory_format=torch.channels_last)


def score(m,x):
    return m(x)[-1].sigmoid()[0,0].numpy()


def choose(sums, ref):
    """Predeclared dev-only precision guard. No tire/test labels here."""
    options=[tuple(report(sums[c],i) for c in CONDITIONS) for i in range(len(THRESHOLDS))]
    feasible=[i for i,row in enumerate(options) if all(
        r["precision"] >= ref[c]["precision"]
        for c,r in zip(CONDITIONS,row))]
    pool=feasible or range(len(options))
    return max(pool,key=lambda i:sum(m["f1"] for m in options[i])),bool(feasible)


def old_record(path, seed):
    if path.is_file():
        bundle=json.loads(path.read_text())
        return next(r for r in bundle["runs"] if r["seed"]==seed)
    return json.loads((path/f"ed-full-metrics-{seed}.json").read_text())


def evaluate(a):
    torch.set_num_threads(a.threads)
    archived=old_record(a.prior,a.seed)
    ref=archived["results"]["baseline"]
    kinds=("ordinary","weak")
    models={k:model_at(a.weights,k,a.seed) for k in kinds}
    dev,test=pairs(a.root,"train"),pairs(a.root,"test")
    random.Random(413).shuffle(dev)
    if [p.stem for p,_ in test[::5]] != archived["strict_ids"] or len(test)!=archived["test"]:
        raise ValueError("Test membership does not match prior comparison")
    selected={}
    sums={k:{s:{c:np.zeros((8,len(THRESHOLDS)),dtype=np.int64) for c in CONDITIONS}
             for s in ("dev","test")} for k in kinds}
    strict={k:{c:np.zeros(5,dtype=np.int64) for c in CONDITIONS} for k in kinds}
    for split,imgs in (("dev",dev[:20]),("test",test)):
        if split=="test":
            selected={k:choose(sums[k]["dev"],ref["dev"]) for k in kinds}
            print(a.seed,"locked", {k:float(THRESHOLDS[i]) for k,(i,_) in selected.items()},flush=True)
        for i,p in enumerate(imgs):
            rgb,gt=load(p)
            lin=rgb.astype(np.float32)/255
            g=color_gradient(lin)
            faint=gt & (g<=np.median(g[gt]))
            lm=lin @ np.array([.299,.587,.114],dtype=np.float32)
            dark=gt & (lm<=np.quantile(lm[gt],.25))
            for c,im in (("clean",rgb),("dark",shift(rgb,np.random.default_rng(12170+i)))):
                inp=tensor(im)
                for k,m in models.items():
                    s=score(m,inp)
                    sums[k][split][c]+=counts(s,gt,faint,dark)
                    if split=="test" and i%5==0:
                        pred=center(s,256)>=THRESHOLDS[selected[k][0]]
                        strict[k][c]+=one_to_one(pred,center(gt,256),center(faint,256))
            if (i+1)%10==0:
                print(a.seed,split,i+1,flush=True)
    result=dict(seed=a.seed,comparison={"baseline":ref})
    for k in kinds:
        i,ok=selected[k]
        result["comparison"][k]={split:{c:report(sums[k][split][c],i) for c in CONDITIONS}
                                  for split in ("dev","test")}
        result["comparison"][k].update(dev_precision_guard=ok,
            one_to_one_crop={c:strict_report(strict[k][c]) for c in CONDITIONS},
            parameters=sum(p.numel() for p in models[k].parameters()))
    a.output.write_text(json.dumps(result,indent=2)+"\n")


def continuity(pred, truth):
    """Per reference component, largest connected nearby prediction coverage."""
    conn=np.ones((3,3),dtype=np.uint8)
    ref,n=label(truth,structure=conn)
    hit=total=0
    for i in range(1,n+1):
        obj=ref==i
        length=int(obj.sum())
        if length<12:
            continue
        near=maximum_filter(obj,size=5)
        comp,m=label(pred & near,structure=conn)
        if m:
            hit+=max(int((obj & maximum_filter(comp==j,size=5)).sum())
                     for j in range(1,m+1))
        total+=length
    return dict(connected_nearby_coverage=hit/max(1,total),covered=hit,reference=total)


def tire(a):
    torch.set_num_threads(a.threads)
    rgb,gt=load((a.uded/"imgs/16-tire.png",a.uded/"gt/16-tire.png"))
    assert np.array_equal(rgb[...,0],rgb[...,1]) and np.array_equal(rgb[...,1],rgb[...,2])
    rng=np.random.default_rng(12170)
    z=(rgb.astype(np.float32)/255)**rng.uniform(1.35,2.05)*rng.uniform(.45,.75)
    dark=np.clip(np.rint(255*z+rng.normal(0,1.2,gt.shape+(1,))),0,255).astype(np.uint8)
    thresholds=json.loads((a.renew/f"ed-weak-metrics-{a.seed}.json").read_text())["comparison"]
    thresholds["detail"]=old_record(a.prior,a.seed)["results"]["detail"]
    scores={}; out={}
    for k in ("baseline","detail","ordinary","weak"):
        m=model_at(a.weights if k in ("ordinary","weak") else a.start,k,a.seed)
        t=thresholds[k]["dev"]["clean"]["threshold"]
        for c,im in zip(CONDITIONS,(rgb,dark)):
            pred=score(m,tensor(im))>=t
            scores[(k,c)]=pred
            out.setdefault(k,{})[c]=[]
            for x1,y1,x2,y2 in WINDOWS:
                sl=np.s_[y1:y2,x1:x2]; g=gt[sl]; p=pred[sl]
                out[k][c].append(strict_report(one_to_one(p,g,g)) | continuity(p,g))
    a.output.write_text(json.dumps(dict(seed=a.seed,windows=WINDOWS,results=out),indent=2)+"\n")
    if a.preview:
        from PIL import ImageDraw
        panel=Image.new("RGB",(864,554),"white")
        d=ImageDraw.Draw(panel)
        for n,(name,arr) in enumerate([("Input",rgb),("Reference",gt),
                    *((k,scores[k,"clean"]) for k in ("baseline","detail","ordinary","weak"))]):
            px=n*144
            d.text((px+5,8),name,fill="black")
            image=Image.fromarray(arr if arr.ndim==3 else np.where(arr,0,255).astype(np.uint8))
            panel.paste(image.resize((136,136)),(px+4,26))
            for j,box in enumerate(WINDOWS):
                crop=image.crop(box)
                crop.thumbnail((130,174))
                crop=crop.resize((crop.width*2,crop.height*2),Image.Resampling.NEAREST)
                panel.paste(crop,(px+4,176+j*188))
        panel.save(a.preview)


def benchmark(a):
    torch.set_num_threads(a.threads)
    models={k:model_at(a.weights if k!="baseline" else a.start,k,a.seed)
            for k in ("baseline","ordinary","weak")}
    models["baseline_no_shuffle"]=remove_identity_shuffle(model_at(a.start,"baseline",a.seed))
    models["weak_no_shuffle"]=remove_identity_shuffle(model_at(a.weights,"weak",a.seed))
    samples=[tensor(load(pair)[0]) for pair in pairs(a.root,"test")[::13]]
    for x in samples:
        for k in ("baseline","weak"):
            before=models[k](x)
            after=models[k+"_no_shuffle"](x)
            for u,v in zip(before,after):
                torch.testing.assert_close(u,v,atol=1e-6,rtol=1e-6)
    times={k:[] for k in models}
    for m in models.values():
        for x in samples:
            score(m,x)
    order=list(models)
    for i in range(21):
        for k in order[i%len(order):]+order[:i%len(order)]:
            t=perf_counter(); score(models[k],samples[i%len(samples)])
            times[k].append(1000*(perf_counter()-t))
    a.output.write_text(json.dumps({k:dict(median_ms=float(np.median(v)),
                    p90_ms=float(np.quantile(v,.9)),samples=len(v))
                    for k,v in times.items()},indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("evaluate","tire","benchmark"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--start",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--renew",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--uded",type=Path)
    p.add_argument("--preview",type=Path)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    with torch.inference_mode():
        {"evaluate":evaluate,"tire":tire,"benchmark":benchmark}[a.mode](a)
