"""Dev-only, equal prediction-budget diagnostic of the three side outputs."""
import argparse,json,random
from pathlib import Path

import numpy as np
import torch
from .edge_refine import color_gradient
from .eval_gap_bridge import tolerant,tol_report
from .eval_local_contrast import stress
from .full_image_eval import center,one_to_one,strict_report
from .fusion_fast import remove_identity_shuffle
from .gap_bridge import equal_count
from .train_biped import load,pairs,shift
from .weak_eval import model_at,old_record,tensor


def run(a):
    torch.set_num_threads(2)
    dev=pairs(a.data,"train");random.Random(413).shuffle(dev)
    dev=dev[:20]
    kinds=("side1","side2","side3","fused")
    conditions=("clean","dark","lowcontrast")
    result={}
    for seed in (41,73,109):
        model=remove_identity_shuffle(model_at(a.start,"baseline",seed))
        t=old_record(a.prior,seed)["results"]["baseline"]["dev"]["clean"]["threshold"]
        sums={k:{c:[np.zeros(6,np.int64),np.zeros(5,np.int64)] for c in conditions} for k in kinds}
        with torch.inference_mode():
            for i in range(0,20,2):
                im,g=load(dev[i])
                gr=color_gradient(im.astype(np.float32)/255)
                faint=g & (gr<=np.median(gr[g]))
                for c,x in zip(conditions,(im,shift(im,np.random.default_rng(12170+i)),stress(im,i))):
                    outputs=[v.sigmoid()[0,0].numpy() for v in model(tensor(x))]
                    pred=outputs[-1]>=t
                    n=int(pred.sum())
                    for k,sc in zip(kinds,outputs):
                        mask=pred if k=="fused" else equal_count(sc,np.zeros_like(pred),n)
                        if int(mask.sum())!=n:raise AssertionError("unequal predicted pixel count")
                        sums[k][c][0]+=tolerant(mask,g,faint)
                        sums[k][c][1]+=one_to_one(*(center(v,256) for v in (mask,g,faint)))
        result[seed]={k:{c:dict(tolerance=tol_report(t),strict=strict_report(s),
                              full_predicted=int(t[0]))
                       for c,(t,s) in row.items()} for k,row in sums.items()}
        print(seed,flush=True)
    a.output.write_text(json.dumps(dict(dev_images=[p.stem for p,_ in dev[::2]],results=result),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","start","prior","output"):p.add_argument(k,type=Path)
    run(p.parse_args())
