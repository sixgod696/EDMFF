"""Same learned gate, aligned vs spatially broken placement on dev only."""
import argparse,json,random
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import maximum_filter
from utils.AF.Fsmish import smish
from .edge_refine import color_gradient
from .eval_local_contrast import stress,CONDS
from .full_image_eval import center,one_to_one,strict_report
from .gap_bridge import equal_count
from .reliable_fusion import model_at
from .train_biped import load,pairs,shift
from .weak_eval import tensor

SHUFFLES=(1103,2393,7253)
KEYS=("aligned","mean",*(f"shuffle_{s}" for s in SHUFFLES),"baseline")


def replay(v,d):
    s,m,c=v[:,0:1],v[:,1:2],v[:,2:3]
    return smish(v.sum(1,keepdim=True)+d[:,0:1]*(s-c)+d[:,1:2]*(m-c))


def shuffle_pair(d,rng):
    h,w=d.shape[-2:]
    ix=torch.from_numpy(rng.permutation(h*w))
    return d.reshape(d.shape[0],2,-1).index_select(-1,ix).reshape(d.shape[0],2,h,w)


def possible_forced(v,t):
    z=v.sum(1,keepdim=True)
    lim=.25*((v[:,0:1]-v[:,2:3]).abs()+(v[:,1:2]-v[:,2:3]).abs())
    # The target prob > .5, Smish preserves sign and is increasing on positive inputs.
    return (smish(z+lim).sigmoid()>=t-1e-6,
            smish(z-lim).sigmoid()>t+1e-6)


def mask_stats(mask,g,faint):
    strict=one_to_one(mask,g,faint)
    faint_near=int((maximum_filter(mask,size=5)&faint).sum())
    return strict,np.array([faint_near,int(faint.sum())],np.int64)


def run(a):
    torch.set_num_threads(2)
    dev=pairs(a.data,"train");random.Random(413).shuffle(dev);dev=dev[:20]
    d0=json.loads(a.calibration.read_text())
    assert a.seed==d0["seed"] and d0["dev"]==[p.stem for p,_ in dev]
    t=d0["models"]["baseline"]["threshold"]
    model=model_at(a.weights,"dynamic",a.seed)
    hold=[]
    hook=model.block_cat.register_forward_pre_hook(lambda mod,args:hold.append(args[0]))
    modes=("locked","equal_center_count")
    n={mode:{k:{c:[np.zeros(5,np.int64),np.zeros(2,np.int64)] for c in CONDS}
             for k in KEYS} for mode in modes}
    ceiling={c:[np.zeros(5,np.int64),np.zeros(5,np.int64),0,0] for c in CONDS}
    with torch.inference_mode():
        for i in range(0,20,2):
            rgb,g=load(dev[i]);grad=color_gradient(rgb.astype(np.float32)/255)
            faint=g&(grad<=np.median(grad[g]))
            h,w=g.shape
            for j,(c,im) in enumerate(zip(CONDS,(rgb,shift(rgb,np.random.default_rng(12170+i)),stress(rgb,i)))):
                hold.clear()
                actual=model(tensor(im))[-1]
                v=model.block_cat.votes(hold[0])
                d=model.block_cat.deltas(v)
                z=replay(v,d)[..., :h,:w]
                torch.testing.assert_close(z,actual,rtol=0,atol=0)
                values={"aligned":actual.sigmoid(),"mean":replay(v,d.mean((2,3),keepdim=True)).sigmoid(),
                        "baseline":smish(v.sum(1,keepdim=True)).sigmoid()}
                for seed in SHUFFLES:
                    shuffled=shuffle_pair(d,np.random.default_rng(seed+100*i+j))
                    values[f"shuffle_{seed}"]=replay(v,shuffled).sigmoid()
                scores={k:center(q[0,0,:h,:w].numpy(),256) for k,q in values.items()}
                g0,f0=center(g,256),center(faint,256)
                ref=scores["aligned"]>=t
                count=int(ref.sum())
                for mode in modes:
                    for k,r in scores.items():
                        mask=r>=t if mode=="locked" else (ref if k=="aligned" else equal_count(r,np.zeros_like(ref),count))
                        if mode=="equal_center_count":assert int(mask.sum())==count
                        q,u=mask_stats(mask,g0,f0)
                        n[mode][k][c][0]+=q;n[mode][k][c][1]+=u
                P,F=possible_forced(v,t)
                p,f=[center(q[0,0,:h,:w].numpy(),256) for q in (P,F)]
                assert not (ref&~p).any() and not (f&~ref).any()
                ceiling[c][0]+=one_to_one(p,g0,f0)
                ceiling[c][1]+=one_to_one(f,g0,f0)
                missed=f0&~maximum_filter(ref,size=5)
                ceiling[c][2]+=int(missed.sum())
                ceiling[c][3]+=int((missed&~maximum_filter(p,size=5)).sum())
    hook.remove()
    result={}
    for mode,row in n.items():
        result[mode]={k:{c:dict(strict=strict_report(q),tolerant_faint_coverage_hits=int(u[0]),
                            tolerant_faint_coverage=float(u[0]/max(1,u[1]))) for c,(q,u) in cs.items()}
                      for k,cs in row.items()}
    ceilings={}
    for c,(p,f,missed,blocked) in ceiling.items():
        P,F=strict_report(p),strict_report(f)
        m=P["matched"];N=P["labels"];u=F["unmatched_predictions"]
        ceilings[c]=dict(recall_upper=P["recall"],unmatched_lower=u,
           f1_upper=2*m/max(1,N+m+u),missed_faint=missed,missed_faint_unreachable=blocked)
        assert result["locked"]["aligned"][c]["strict"]==d0["models"]["dynamic"]["same_threshold"]["strict"][c]
        assert result["locked"]["baseline"][c]["strict"]==d0["models"]["baseline"]["strict"][c]
    a.output.write_text(json.dumps(dict(seed=a.seed,threshold=t,ids=[p.stem for p,_ in dev[::2]],
        shuffle_seeds=SHUFFLES,results=result,relaxed_ceiling=ceilings),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","weights","calibration","output"):p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True)
    run(p.parse_args())
