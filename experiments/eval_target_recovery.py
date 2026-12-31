"""Evaluate a targeted training arm using frozen dev thresholds and old paired controls."""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .train_biped import pairs,load,shift
from .eval_local_contrast import CONDS,stress
from .full_image_eval import center
from .audit_faint_assignment import faint_bounds,report_bounds
from .edge_refine import color_gradient
from .weak_eval import model_at,score,tensor
from .fusion_fast import remove_identity_shuffle
from .check_uded import counts,report,THRESHOLDS
from .train_local_contrast import gray

def run(a):
    torch.set_num_threads(2)
    dev=pairs(a.data,"train");random.Random(413).shuffle(dev);dev=dev[:20]
    prior=json.loads(a.prior.read_text())
    controls=json.loads(a.controls.read_text())
    assert a.seed==prior["seed"]==controls["seed"] and [p.stem for p,_ in dev]==prior["dev"]
    assert controls["ids"]==[p.stem for p,_ in dev[::2]]
    t=prior["models"]["baseline"]["threshold"]
    assert controls["threshold"]==t
    j=int(np.argmin(abs(THRESHOLDS-t)));assert abs(float(THRESHOLDS[j])-t)<1e-8
    m=remove_identity_shuffle(model_at(a.weights,"target",a.seed))
    totals={c:np.zeros(7,np.int64) for c in CONDS}
    tol={c:np.zeros((8,len(THRESHOLDS)),np.int64) for c in CONDS}
    with torch.inference_mode():
        for i,p in enumerate(dev):
            rgb,gt=load(p);grad=color_gradient(rgb.astype(np.float32)/255)
            faint=gt&(grad<=np.median(grad[gt]))
            dark=gt&(gray(rgb)<=np.quantile(gray(rgb)[gt],.25))
            g,f=center(gt,256),center(faint,256)
            for c,im in zip(CONDS,(rgb,shift(rgb,np.random.default_rng(12170+i)),stress(rgb,i))):
                s=score(m,tensor(im))
                tol[c]+=counts(s,gt,faint,dark)
                if i%2==0:totals[c]+=faint_bounds(center(s,256)>=t,g,f)
            if (i+1)%5==0:print(a.seed,i+1,"/ 20",flush=True)
    strict={c:report_bounds(q) for c,q in totals.items()}
    tolerant={c:report(v,j) for c,v in tol.items()}
    base=controls["models"]["baseline"]
    gates={c:all(strict[c][k]>=base[c][k] for k in ("precision","recall","f1")) and
       strict[c]["unmatched_predictions"]<=base[c]["unmatched_predictions"] and
       strict[c]["faint_recall_lower"]>=base[c]["faint_recall_upper"] for c in CONDS}
    base_tol=prior["models"]["baseline"]["tolerance"]
    tol_gates={c:all(tolerant[c][k]>=base_tol[c][k] for k in ("precision","recall","f1","faint_recall")) for c in CONDS}
    a.output.write_text(json.dumps(dict(seed=a.seed,threshold=t,dev_ids=prior["dev"],strict_ids=controls["ids"],
       reports={k:controls["models"][k] for k in ("baseline","control","shallow")} | {"target":strict},
       target_tolerant=tolerant,baseline_tolerant=base_tol,strict_gates=gates,tolerant_gates=tol_gates),indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","weights","prior","controls","output"):p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True)
    run(p.parse_args())
