"""Development-only signed coarse vote and paired faint-label coverage audit."""
import argparse,json,random
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter
import torch
import torch.nn.functional as F

from .edge_refine import color_gradient
from .eval_local_contrast import stress,CONDS
from .full_image_eval import center,one_to_one,strict_report
from .fusion_fast import remove_identity_shuffle
from .gap_bridge import equal_count
from .train_biped import load,pairs,shift
from .weak_eval import model_at,old_record,tensor


def side_maps(m,x):
    h,w=x.shape[-2:]
    pad=((-w)%4,(-h)%4)
    z=F.pad(x,(0,pad[0],0,pad[1]),mode="replicate") if any(pad) else x
    sides=m(z)[:3]
    raw=torch.cat(sides,1)
    base=m.block_cat(raw)[..., :h,:w]
    scaled=m.block_cat(torch.cat((sides[0],sides[1],sides[2]*.8),1))[..., :h,:w]
    return [s[..., :h,:w][0,0].numpy() for s in sides],base.sigmoid()[0,0].numpy(),scaled.sigmoid()[0,0].numpy()


def toggles(before,after,coarse,truth):
    near=maximum_filter(truth,size=5)
    out={}
    for name,changed in (("added",after&~before),("removed",before&~after)):
        out[name]={}
        for sign,mask in (("positive",coarse>0),("negative",coarse<0),("zero",coarse==0)):
            hit=changed&mask
            out[name][sign]=dict(near=int((hit&near).sum()),far=int((hit&~near).sum()))
    old=maximum_filter(before,size=5)&truth
    new=maximum_filter(after,size=5)&truth
    out["labels"]=dict(gained=int((new&~old).sum()),lost=int((old&~new).sum()))
    return out


def paired_labels(side,base,gt,faint):
    """Equal center-window budget; label coverage is many-to-one, not strict matching."""
    count=int(base.sum())
    masks=[equal_count(z,np.zeros_like(base),count) for z in side]
    hit=[maximum_filter(x,size=5)&faint for x in (*masks,base)]
    a,b,c,d=hit
    return dict(faint=int(faint.sum()),shallow_hit=int(a.sum()),middle_hit=int(b.sum()),
       coarse_hit=int(c.sum()),fused_hit=int(d.sum()),shallow_not_fused=int((a&~d).sum()),
       shallow_and_middle_not_fused=int((a&b&~d).sum()),
       shallow_not_middle_not_fused=int((a&~b&~d).sum()),
       fused_not_shallow=int((d&~a).sum()),budget=count)


def add(a,b):
    for k,v in b.items():
        if isinstance(v,dict):add(a.setdefault(k,{}),v)
        else:a[k]=a.get(k,0)+int(v)


def run(a):
    torch.set_num_threads(2)
    dev=pairs(a.data,"train");random.Random(413).shuffle(dev);dev=dev[:20]
    result={}
    for seed in (41,73,109):
        m=remove_identity_shuffle(model_at(a.start,"baseline",seed))
        t=old_record(a.prior,seed)["results"]["baseline"]["dev"]["clean"]["threshold"]
        r={c:{"full":{},"center":{},"paired_center_labels":{}} for c in CONDS}
        s={c:[np.zeros(5,np.int64),np.zeros(5,np.int64)] for c in CONDS}
        with torch.inference_mode():
            for i,(p,q) in enumerate(dev):
                im,g=load((p,q))
                grad=color_gradient(im.astype(np.float32)/255)
                faint=g&(grad<=np.median(grad[g]))
                for c,x in zip(CONDS,(im,shift(im,np.random.default_rng(12170+i)),stress(im,i))):
                    sides,b,d=side_maps(m,tensor(x))
                    before,after=b>=t,d>=t
                    add(r[c]["full"],toggles(before,after,sides[2],g))
                    if i%2==0:
                        b0,d0,z,g0,f0=[center(v,256) for v in (before,after,sides[2],g,faint)]
                        add(r[c]["center"],toggles(b0,d0,z,g0))
                        add(r[c]["paired_center_labels"],paired_labels([center(v,256) for v in sides],b0,g0,f0))
                        s[c][0]+=one_to_one(b0,g0,f0)
                        s[c][1]+=one_to_one(d0,g0,f0)
        for c in CONDS:
            r[c]["strict"]={"base":strict_report(s[c][0]),"coarse_down":strict_report(s[c][1])}
        result[seed]=r
        print(seed,flush=True)
    a.output.write_text(json.dumps(dict(dev=[p.stem for p,_ in dev],strict=[p.stem for p,_ in dev[::2]],results=result),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","start","prior","output"):p.add_argument(k,type=Path)
    run(p.parse_args())
