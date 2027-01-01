"""Separate scorer, spatial extent and image-membership effects in locked target recovery."""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import maximum_filter
from .train_biped import pairs,load,shift
from .eval_local_contrast import CONDS,stress
from .full_image_eval import center,one_to_one,strict_report
from .audit_faint_assignment import faint_bounds,report_bounds
from .edge_refine import color_gradient
from .weak_eval import model_at,score,tensor
from .fusion_fast import remove_identity_shuffle
from .check_uded import counts,report,THRESHOLDS
from .train_local_contrast import gray

# This exact graph audit is predeclared for the contradictory positive
# example and a negative control; all seeds get center/full tolerant counts.
FULL_STRICT={(109,"lowcontrast"),(73,"dark")}
GRAPH_MAX_P=400_000
GRAPH_MAX_G=300_000

def mask_counts(pred,gt):
    p,g=int(pred.sum()),int(gt.sum())
    a=int((pred&maximum_filter(gt,size=5)).sum())
    b=int((gt&maximum_filter(pred,size=5)).sum())
    return np.array([p,g,a,b],np.int64)

def summarize(q,m=None):
    p,g,a,b=map(int,q)
    precision=a/max(1,p);recall=b/max(1,g)
    r=dict(predictions=p,labels=g,near_predictions=a,near_labels=b,
           tolerant_precision=precision,tolerant_recall=recall,
           tolerant_f1=2*precision*recall/max(1e-12,precision+recall),
           offband_predictions=p-a,labels_without_near_prediction=g-b)
    if m is not None:
        m=int(m)
        assert 0<=m<=min(a,b)
        r.update(matched=m,strict_precision=m/max(1,p),strict_recall=m/max(1,g),
                 strict_f1=2*m/max(1,p+g),unmatched_predictions=p-m,
                 near_prediction_competition=a-m,near_label_competition=b-m)
        assert p-m==(p-a)+(a-m) and g-m==(g-b)+(b-m)
    return r

def run(a):
    torch.set_num_threads(2)
    dev=pairs(a.data,"train");random.Random(413).shuffle(dev);dev=dev[:20]
    old=json.loads(a.prior.read_text());assert old["seed"]==a.seed
    assert [p.stem for p,_ in dev]==old["dev_ids"]
    t=old["threshold"];j=int(np.argmin(abs(THRESHOLDS-t)))
    models={k:remove_identity_shuffle(model_at(path,k,a.seed)) for k,path in (("baseline",a.start),("target",a.weights))}
    groups=("center_even","full_even","full_odd")
    q={k:{c:{g:np.zeros(4,np.int64) for g in groups} for c in CONDS} for k in models}
    m={k:{c:{g:0 for g in groups} for c in CONDS} for k in models}
    skipped={k:{c:{g:[] for g in groups} for c in CONDS} for k in models}
    sums={k:{c:np.zeros((8,len(THRESHOLDS)),np.int64) for c in CONDS} for k in models}
    windows={k:{c:[] for c in CONDS} for k in models}
    rows=[]
    with torch.inference_mode():
        for i,p in enumerate(dev):
            rgb,gt=load(p);grad=color_gradient(rgb.astype(np.float32)/255)
            faint=gt&(grad<=np.median(grad[gt]))
            dark=gt&(gray(rgb)<=np.quantile(gray(rgb)[gt],.25))
            for c,im in zip(CONDS,(rgb,shift(rgb,np.random.default_rng(12170+i)),stress(rgb,i))):
                x=tensor(im)
                for k,model in models.items():
                    s=score(model,x)
                    sums[k][c]+=counts(s,gt,faint,dark)
                    pred=s>=t
                    name="full_even" if i%2==0 else "full_odd"
                    fq=mask_counts(pred,gt);q[k][c][name]+=fq
                    rec=dict(id=p[0].stem,model=k,condition=c,group=name,counts=fq.tolist())
                    if (a.seed,c) in FULL_STRICT:
                        if fq[0]<=GRAPH_MAX_P and fq[1]<=GRAPH_MAX_G:
                            mm=int(one_to_one(pred,gt,faint)[2]);m[k][c][name]+=mm
                            rec["matched"]=mm
                        else:skipped[k][c][name].append(p[0].stem)
                    rows.append(rec)
                    if i%2==0:
                        s0,g0,f0=[center(v,256).copy() for v in (s,gt,faint)]
                        windows[k][c].append((s0,g0,f0))
                        p0=s0>=t
                        cq=mask_counts(p0,g0);mm=int(one_to_one(p0,g0,f0)[2])
                        q[k][c]["center_even"]+=cq;m[k][c]["center_even"]+=mm
                        rows.append(dict(id=p[0].stem,model=k,condition=c,group="center_even",counts=cq.tolist(),matched=mm))
            if (i+1)%5==0:print(a.seed,i+1,"/ 20",flush=True)
    res={}
    for k in models:
        res[k]={}
        for c in CONDS:
            row={}
            for g in groups:
                can_strict=(g=="center_even" or (a.seed,c) in FULL_STRICT) and not skipped[k][c][g]
                row[g]=summarize(q[k][c][g],m[k][c][g] if can_strict else None)
            both=(a.seed,c) in FULL_STRICT and not skipped[k][c]["full_even"] and not skipped[k][c]["full_odd"]
            row["full_all"]=summarize(q[k][c]["full_even"]+q[k][c]["full_odd"],
                       m[k][c]["full_even"]+m[k][c]["full_odd"] if both else None)
            row["skipped_full_strict"]=skipped[k][c]
            archived=old["reports"][k][c]
            assert row["center_even"]["matched"]==archived["matched"]
            assert row["center_even"]["predictions"]==archived["predictions"]
            assert row["center_even"]["labels"]==archived["labels"]
            prev=old["baseline_tolerant" if k=="baseline" else "target_tolerant"][c]
            assert report(sums[k][c],j)==prev
            # For exact same masks, the tolerant count may differ from the
            # old histogram at a floating-point equality; retain both.
            row["histogram_locked"]=prev
            row["mask_vs_histogram_counts_delta"]=(q[k][c]["full_even"]+q[k][c]["full_odd"]-
                     sums[k][c][[0,3,1,2],j]).tolist()
            res[k][c]=row
    # One dev-only feasibility check: common threshold per seed across all
    # conditions, never per-image thresholds, no holdout or tire access.
    # Only thresholds passing all tolerant metric guards merit strict matching.
    base_tol=old["baseline_tolerant"];base_strict=old["reports"]["baseline"]
    feasible={}
    for z,tt in enumerate(THRESHOLDS):
        rr={c:report(sums["target"][c],z) for c in CONDS}
        if not all(rr[c][v]>=base_tol[c][v] for c in CONDS for v in ("precision","recall","f1","faint_recall")):
            continue
        sr={}
        for c in CONDS:
            v=sum((faint_bounds(s>=float(tt),g,f) for s,g,f in windows["target"][c]),np.zeros(7,np.int64))
            sr[c]=report_bounds(v)
        ok=all(all(sr[c][v]>=base_strict[c][v] for v in ("precision","recall","f1")) and
               sr[c]["unmatched_predictions"]<=base_strict[c]["unmatched_predictions"] and
               sr[c]["faint_recall_lower"]>=base_strict[c]["faint_recall_upper"] for c in CONDS)
        feasible[f"{tt:.2f}"]=dict(tolerant=rr,strict=sr,passes=ok)
    a.output.write_text(json.dumps(dict(seed=a.seed,threshold=t,ids=old["dev_ids"],strict_ids=old["strict_ids"],
        regions=res,rows=rows,feasible=feasible,qualified=[k for k,v in feasible.items() if v["passes"]]),indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","start","weights","prior","output"):p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True)
    run(p.parse_args())
