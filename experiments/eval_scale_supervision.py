"""Strict fixed-threshold dev screen for matched scale supervision arms."""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from .train_biped import pairs,load,shift
from .eval_local_contrast import CONDS,stress
from .full_image_eval import center,strict_report
from .audit_faint_assignment import faint_bounds,report_bounds
from .edge_refine import color_gradient
from .weak_eval import model_at,score,tensor
from .fusion_fast import remove_identity_shuffle
from .train_scale_supervision import ALLOC

def run(a):
    torch.set_num_threads(2)
    dev=pairs(a.data,"train");random.Random(413).shuffle(dev);dev=dev[:20]
    prior=json.loads(a.prior.read_text())
    assert a.seed==prior["seed"] and [p.stem for p,_ in dev]==prior["dev"]
    t=prior["models"]["baseline"]["threshold"]
    models={k:remove_identity_shuffle(model_at(a.start if k=="baseline" else a.weights,k,a.seed)) for k in ("baseline",*ALLOC)}
    totals={k:{c:np.zeros(7,np.int64) for c in CONDS} for k in models}
    with torch.inference_mode():
        for i in range(0,20,2):
            rgb,gt=load(dev[i]);grad=color_gradient(rgb.astype(np.float32)/255)
            faint=gt&(grad<=np.median(grad[gt]))
            g,f=center(gt,256),center(faint,256)
            for c,im in zip(CONDS,(rgb,shift(rgb,np.random.default_rng(12170+i)),stress(rgb,i))):
                x=tensor(im)
                for k,m in models.items():
                    mask=center(score(m,x),256)>=t
                    totals[k][c]+=faint_bounds(mask,g,f)
            print(a.seed,i//2+1,"/ 10",flush=True)
    assert all(strict_report(totals["baseline"][c][:5])==prior["models"]["baseline"]["strict"][c] for c in CONDS)
    reports={k:{c:report_bounds(v) for c,v in cs.items()} for k,cs in totals.items()}
    # Robust recall gate: new lower bound must equal/exceed old upper
    # for a claim of no strict faint recall regression. All other original
    # strict metrics guarded as well; full-frame tolerant eval still needed.
    gates={}
    for k,cs in reports.items():
        gates[k]={c:all(cs[c][s]>=reports["baseline"][c][s] for s in ("precision","recall","f1")) and
          cs[c]["unmatched_predictions"]<=reports["baseline"][c]["unmatched_predictions"] and
          cs[c]["faint_recall_lower"]>=reports["baseline"][c]["faint_recall_upper"] for c in CONDS}
    a.output.write_text(json.dumps(dict(seed=a.seed,threshold=t,ids=[p.stem for p,_ in dev[::2]],
      models=reports,strict_gate=gates),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","start","weights","prior","output"):p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True)
    run(p.parse_args())
