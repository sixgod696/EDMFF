"""Control strict center prediction counts in targeted-recovery ablation."""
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
from .gap_bridge import equal_count

def run(a):
    torch.set_num_threads(2)
    dev=pairs(a.data,"train");random.Random(413).shuffle(dev);dev=dev[:20]
    prior=json.loads(a.prior.read_text());assert prior["seed"]==a.seed and prior["strict_ids"]==[p.stem for p,_ in dev[::2]]
    t=prior["threshold"]
    models={k:remove_identity_shuffle(model_at(path,k,a.seed)) for k,path in (("baseline",a.start),("target",a.weights))}
    totals={budget:{k:{c:np.zeros(7,np.int64) for c in CONDS} for k in models} for budget in models}
    with torch.inference_mode():
        for i in range(0,20,2):
            rgb,g=load(dev[i]);grad=color_gradient(rgb.astype(np.float32)/255);faint=g&(grad<=np.median(grad[g]))
            g0,f0=center(g,256),center(faint,256)
            for c,im in zip(CONDS,(rgb,shift(rgb,np.random.default_rng(12170+i)),stress(rgb,i))):
                x=tensor(im)
                vals={k:center(score(m,x),256) for k,m in models.items()}
                locked={k:s>=t for k,s in vals.items()}
                for budget in models:
                    n=int(locked[budget].sum())
                    for k,s in vals.items():
                        mask=locked[k] if k==budget else equal_count(s,np.zeros_like(g0),n)
                        assert mask.sum()==n
                        totals[budget][k][c]+=faint_bounds(mask,g0,f0)
            print(a.seed,i//2+1,"/ 10",flush=True)
    out={b:{k:{c:report_bounds(v) for c,v in cs.items()} for k,cs in ks.items()} for b,ks in totals.items()}
    for k in models:
        for c in CONDS:assert out[k][k][c]==prior["reports"][k][c]
    a.output.write_text(json.dumps(dict(seed=a.seed,threshold=t,ids=prior["strict_ids"],reports=out),indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","start","weights","prior","output"):p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True)
    run(p.parse_args())
