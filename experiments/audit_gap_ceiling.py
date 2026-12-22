"""Geometric ceiling for nonrecursive collinear fills of at most two pixels.

All bridgable gaps are filled regardless of score: this is not a deployable
variant or a new parameter selection. It bounds reach from these anchors only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
import torch

from .fusion_fast import remove_identity_shuffle
from .gap_bridge import bridge
from .mining_tire_panel import CLUTTER
from .train_biped import load
from .weak_eval import CONDITIONS,WINDOWS,continuity,model_at,old_record,score,tensor


def run(a):
    torch.set_num_threads(2)
    rgb,gt=load((a.uded/"imgs/16-tire.png",a.uded/"gt/16-tire.png"))
    assert (rgb==rgb[:,:,:1]).all()
    rng=np.random.default_rng(12170)
    x=(rgb.astype(np.float32)/255)**rng.uniform(1.35,2.05)*rng.uniform(.45,.75)
    dark=np.uint8(np.clip(np.rint(255*x+rng.normal(0,1.2,gt.shape+(1,))),0,255))
    result={}
    with torch.inference_mode():
        for seed in (41,73,109):
            m=remove_identity_shuffle(model_at(a.start,"baseline",seed))
            t=old_record(a.prior,seed)["results"]["baseline"]["dev"]["clean"]["threshold"]
            result[seed]={}
            for kind,img in zip(CONDITIONS,(rgb,dark)):
                s=score(m,tensor(img))
                base=s>=t
                ceiling=bridge(s,t,t,2)
                boxes={}
                for name,(x,y,r,b) in zip(("groove_1","groove_2","clutter"),(*WINDOWS,CLUTTER)):
                    g=gt[y:b,x:r]; p=base[y:b,x:r]; q=ceiling[y:b,x:r]
                    bp=maximum_filter(p,size=5); cp=maximum_filter(q,size=5)
                    boxes[name]=dict(labels=int(g.sum()),baseline_predicted=int(p.sum()),
                        added=int((q & ~p).sum()),baseline_near_labels=int((g & bp).sum()),
                        ceiling_new_near_labels=int((g & cp & ~bp).sum()),
                        baseline_connected=continuity(p,g),ceiling_connected=continuity(q,g))
                result[seed][kind]=boxes
    a.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("uded","start","prior","output"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
