"""Development calibration, optional locked holdout and real CPU timing."""
import argparse,json,random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from . import eval_local_contrast as e
from .reliable_fusion import model_at
from .train_biped import pairs,load,shift
from .weak_eval import score,tensor


def loader(a,k):
    return e.getmodel(a,k) if k=="baseline" else model_at(a.weights,k,a.seed)


def timing(a):
    dev=pairs(a.data,"train");random.Random(413).shuffle(dev);dev=dev[:20]
    sample=[tensor(load(p)[0]) for p in dev[::5]]
    models={k:loader(a,k) for k in ("baseline","static","dynamic")}
    # Same actual model path, same channels-last CPU inference and sigmoid,
    # no image I/O or gate instrumentation during timed forwards.
    v={k:[] for k in models}
    with torch.inference_mode():
        for m in models.values():
            for x in sample:score(m,x)
        order=list(models)
        for i in range(24):
            for k in order[i%3:]+order[:i%3]:
                t=perf_counter();score(models[k],sample[i%len(sample)])
                v[k].append((perf_counter()-t)*1000)
        # Actual gate values on fixed clean/dark/low-contrast dev images.
        gate_stats={}
        m=models["dynamic"]
        hold=[]
        hook=m.block_cat.register_forward_pre_hook(lambda mod,args:hold.append(args[0]))
        for c in e.CONDS:
            values=[]
            for j,p in enumerate(dev[::5]):
                rgb=load(p)[0]
                if c=="dark":rgb=shift(rgb,np.random.default_rng(12170+5*j))
                elif c=="lowcontrast":rgb=e.stress(rgb,5*j)
                hold.clear();m(tensor(rgb))
                w=m.block_cat.weights(m.block_cat.votes(hold[0]))[0,:,::8,::8].numpy()
                values.append(w.reshape(3,-1))
            w=np.concatenate(values,axis=1)
            gate_stats[c]=dict(mean=w.mean(1).tolist(),std=w.std(1).tolist(),
                              p10=np.quantile(w,.1,axis=1).tolist(),p90=np.quantile(w,.9,axis=1).tolist())
        hook.remove()
    out={k:dict(median_ms=float(np.median(s)),p90_ms=float(np.quantile(s,.9)),samples=s,
                parameters=sum(p.numel() for p in models[k].parameters())) for k,s in v.items()}
    a.output.write_text(json.dumps(dict(seed=a.seed,dev_samples=[p.stem for p,_ in dev[::5]],
                                       latency=out,gate_weights=gate_stats),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("dev","test","timing"))
    for k in ("data","start","weights","prior","output"):p.add_argument(k,type=Path)
    for k in ("calibration","uded","preview","reuse-baseline"):p.add_argument("--"+k,type=Path)
    p.add_argument("--model",choices=("static","dynamic"))
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args();a.candidates=("static","dynamic")
    torch.set_num_threads(2)
    if a.mode=="dev":e.calibrate(a,loader)
    elif a.mode=="test":e.holdout(a,loader)
    else:timing(a)
