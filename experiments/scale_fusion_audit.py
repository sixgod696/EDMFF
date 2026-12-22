"""Dev-only side balance with no new inference ops (fold into existing head)."""
import argparse,json,random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from .edge_refine import color_gradient
from .eval_gap_bridge import tolerant,tol_report
from .eval_local_contrast import stress,CONDS
from .full_image_eval import center,one_to_one,strict_report
from .fusion_fast import remove_identity_shuffle
from .train_biped import load,pairs,shift
from .weak_eval import model_at,old_record,tensor

# Fixed after the side-budget diagnosis, before inspecting these results.
SCALES={"fine":(1.15,1.,1.),"mid":(1.,1.15,1.),"coarse_down":(1.,1.,.8),
        "balanced":(1.15,1.15,.8),"uniform":(1.15,1.15,1.15)}
OFFSETS=(-.01,0.,.01)


def fold(m,scales):
    with torch.no_grad():
        for name,s in zip(("up_block_1","up_block_2","up_block_3"),scales):
            conv=getattr(m,name).features[-1]
            assert isinstance(conv,torch.nn.ConvTranspose2d)
            conv.weight.mul_(s)
            if conv.bias is not None:conv.bias.mul_(s)
    return m


def maps(m,x,scales):
    h,w=x.shape[-2:]
    pad=((-w)%4,(-h)%4)
    z=F.pad(x,(0,pad[0],0,pad[1]),mode="replicate") if any(pad) else x
    side=m(z)[:3]
    return {k:m.block_cat(torch.cat([v*s for v,s in zip(side,ss)],1))[..., :h,:w]
            for k,ss in scales.items()}


def gate(r,b):
    return all(all(r[c]["tolerance"][k]>=b[c]["tolerance"][k] for k in
                   ("precision","recall","f1","faint_recall"))
               and r[c]["strict"]["unmatched_predictions"]<=b[c]["strict"]["unmatched_predictions"]
               and all(r[c]["strict"][k]>=b[c]["strict"][k] for k in
                   ("precision","recall","f1")) for c in CONDS)


def run(a):
    torch.set_num_threads(2)
    base=old_record(a.prior,a.seed)["results"]["baseline"]
    t=base["dev"]["clean"]["threshold"]
    m=remove_identity_shuffle(model_at(a.start,"baseline",a.seed))
    dev=pairs(a.data,"train");random.Random(413).shuffle(dev);dev=dev[:20]
    opts={"base":(1.,1.,1.),**SCALES}
    settings={k:[t] if k=="base" else [round(t+dt,2) for dt in OFFSETS] for k in opts}
    counts={k:{f"{j:.2f}":{c:np.zeros(6,np.int64) for c in CONDS} for j in tt}
            for k,tt in settings.items()}
    windows={k:{c:[] for c in CONDS} for k in opts}
    with torch.inference_mode():
        for i,p in enumerate(dev):
            im,g=load(p);grad=color_gradient(im.astype(np.float32)/255)
            faint=g & (grad<=np.median(grad[g]))
            for c,x in zip(CONDS,(im,shift(im,np.random.default_rng(12170+i)),stress(im,i))):
                d=maps(m,tensor(x),opts)
                for k,v in d.items():
                    score=v.sigmoid()[0,0].numpy()
                    for threshold in settings[k]:
                        counts[k][f"{threshold:.2f}"][c]+=tolerant(score>=threshold,g,faint)
                    if i%2==0:windows[k][c].append(tuple(center(q,256).copy() for q in (score,g,faint)))
            if (i+1)%10==0:print(a.seed,"images",i+1,flush=True)
    def result(k,s):
        return {c:dict(tolerance=tol_report(counts[k][s][c]),strict=strict_report(sum(
            one_to_one(v>=float(s),g,f) for v,g,f in windows[k][c]))) for c in CONDS}
    ref=result("base",f"{t:.2f}")
    out={"base":{"threshold":t,"results":ref}}
    for k in SCALES:
        grid={f"{j:.2f}":result(k,f"{j:.2f}") for j in settings[k]}
        eligible=[j for j,r in grid.items() if gate(r,ref)]
        lock=max(eligible,key=lambda j:sum(grid[j][c]["strict"]["f1"] for c in CONDS)) if eligible else None
        out[k]=dict(scales=SCALES[k],locked=lock,grid=grid)
        if lock:
            # Actual deployable state uses only original parameters; no new graph.
            model=fold(model_at(a.start,"baseline",a.seed),SCALES[k])
            x=tensor(load(dev[0])[0])
            with torch.inference_mode():
                # Match scores through the real folded checkpoint.
                direct=remove_identity_shuffle(model)(x)[-1]
                target=maps(m,x,{k:SCALES[k]})[k]
                torch.testing.assert_close(direct,target,atol=2e-5,rtol=1e-5)
                if not torch.equal(direct.sigmoid()>=float(lock),target.sigmoid()>=float(lock)):
                    raise AssertionError("threshold mask not equal on parity sample")
            a.weights.mkdir(exist_ok=True,parents=True)
            torch.save(model.state_dict(),a.weights/f"{k}-seed{a.seed}.pth")
        print(a.seed,k,lock,flush=True)
    a.output.write_text(json.dumps(dict(seed=a.seed,dev=[p.stem for p,_ in dev],models=out),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","start","prior","weights","output"):p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True)
    run(p.parse_args())
