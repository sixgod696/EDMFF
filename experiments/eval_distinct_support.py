"""Locked-threshold paired development checks for distinct support retention."""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .train_biped import pairs,load,shift
from .eval_local_contrast import CONDS,stress
from .full_image_eval import center,one_to_one
from .audit_faint_assignment import faint_bounds,report_bounds
from .edge_refine import color_gradient
from .weak_eval import model_at,score,tensor
from .fusion_fast import remove_identity_shuffle
from .check_uded import counts,report,THRESHOLDS
from .train_local_contrast import gray
from .audit_target_region import mask_counts,summarize,FULL_STRICT,GRAPH_MAX_P,GRAPH_MAX_G


def run(a):
    torch.set_num_threads(2)
    dev=pairs(a.data,"train");random.Random(413).shuffle(dev);dev=dev[:20]
    old=json.loads(a.prior.read_text());region=json.loads(a.region.read_text())
    assert old["seed"]==region["seed"]==a.seed
    assert [p.stem for p,_ in dev]==old["dev_ids"]==region["ids"]
    t=old["threshold"];assert t==region["threshold"]
    j=int(np.argmin(abs(THRESHOLDS-t)));assert abs(float(THRESHOLDS[j])-t)<1e-8
    m=remove_identity_shuffle(model_at(a.weights,"target",a.seed))
    totals={c:np.zeros(7,np.int64) for c in CONDS}
    tol={c:np.zeros((8,len(THRESHOLDS)),np.int64) for c in CONDS}
    sums={c:np.zeros(4,np.int64) for c in CONDS}
    matches={c:0 for c in CONDS}
    skipped={c:[] for c in CONDS}
    rows=[]
    with torch.inference_mode():
        for i,p in enumerate(dev):
            rgb,gt=load(p);grad=color_gradient(rgb.astype(np.float32)/255)
            faint=gt&(grad<=np.median(grad[gt]))
            dark=gt&(gray(rgb)<=np.quantile(gray(rgb)[gt],.25))
            g,f=center(gt,256),center(faint,256)
            for c,im in zip(CONDS,(rgb,shift(rgb,np.random.default_rng(12170+i)),stress(rgb,i))):
                s=score(m,tensor(im));tol[c]+=counts(s,gt,faint,dark)
                pred=s>=t;q=mask_counts(pred,gt);sums[c]+=q
                rec=dict(id=p[0].stem,condition=c,group="full_even" if i%2==0 else "full_odd",counts=q.tolist())
                if (a.seed,c) in FULL_STRICT:
                    if q[0]<=GRAPH_MAX_P and q[1]<=GRAPH_MAX_G:
                        mm=int(one_to_one(pred,gt,faint)[2]);matches[c]+=mm;rec["matched"]=mm
                    else:skipped[c].append(p[0].stem)
                rows.append(rec)
                if i%2==0:
                    p0=center(s,256)>=t
                    b=faint_bounds(p0,g,f);totals[c]+=b
                    rows.append(dict(id=p[0].stem,condition=c,group="center_even",counts=mask_counts(p0,g).tolist(),matched=int(b[2])))
            if (i+1)%5==0:print(a.seed,i+1,"/ 20",flush=True)
    strict={c:report_bounds(q) for c,q in totals.items()}
    tolerant={c:report(v,j) for c,v in tol.items()}
    full={c:summarize(q,matches[c] if (a.seed,c) in FULL_STRICT and not skipped[c] else None) for c,q in sums.items()}
    base=old["reports"]["baseline"]
    base_tol=old["baseline_tolerant"]
    gates={c:all(strict[c][k]>=base[c][k] for k in ("precision","recall","f1")) and
       strict[c]["unmatched_predictions"]<=base[c]["unmatched_predictions"] and
       strict[c]["faint_recall_lower"]>=base[c]["faint_recall_upper"] for c in CONDS}
    tol_gates={c:all(tolerant[c][k]>=base_tol[c][k] for k in ("precision","recall","f1","faint_recall")) for c in CONDS}
    a.output.write_text(json.dumps(dict(seed=a.seed,threshold=t,dev_ids=old["dev_ids"],strict_ids=old["strict_ids"],
       baseline=base,prior_target=old["reports"]["target"],distinct=strict,baseline_tolerant=base_tol,
       prior_target_tolerant=old["target_tolerant"],distinct_tolerant=tolerant,strict_gates=gates,
       tolerant_gates=tol_gates,full=full,skipped=skipped,rows=rows),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","weights","prior","region","output"):p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True)
    run(p.parse_args())
