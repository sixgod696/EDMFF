"""Freeze the feature extractor, learn only existing output projections/fusion."""
import argparse,json,random
from pathlib import Path

import numpy as np
import torch
from edmff import EDMFF
from .train_biped import load,loss,pairs
from .train_local_contrast import sample


def configure(m):
    """Keep only the three last transposed-convs and two active partial-convs."""
    m.requires_grad_(False)
    for name in ("up_block_1","up_block_2","up_block_3"):
        last=getattr(m,name).features[-1]
        if not isinstance(last,torch.nn.ConvTranspose2d):
            raise AssertionError(f"unexpected final projection: {name}")
        last.requires_grad_(True)
    m.block_cat.PTconv1.requires_grad_(True)
    m.block_cat.PTconv2.requires_grad_(True)
    trainable=[(k,p) for k,p in m.named_parameters() if p.requires_grad]
    if not trainable:raise AssertionError("no output parameters")
    return trainable


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    train=pairs(a.data,"train")
    random.Random(413).shuffle(train)
    train=[load(p) for p in train[20:]]
    state=torch.load(a.start/f"baseline-seed{a.seed}.pth",weights_only=True,map_location="cpu")
    arms={k:EDMFF() for k in ("headctrl","headlocal")}
    opt={};params={}
    for k,m in arms.items():
        m.load_state_dict(state)
        params[k]=configure(m)
        opt[k]=torch.optim.AdamW([p for _,p in params[k]],lr=.00015)
    # Same seed, crop, augmentation and optimizer as the earlier full update.
    rng=np.random.default_rng(31711+a.seed)
    for i in range(a.steps):
        control,compressed,labels=sample(train,rng,a.crop)
        for k,x in (("headctrl",control),("headlocal",compressed)):
            opt[k].zero_grad(set_to_none=True)
            obj=loss(arms[k](x),labels)
            obj.backward()
            opt[k].step()
        if (i+1)%100==0 or i+1==a.steps:
            print(a.seed,i+1,float(obj.detach()),flush=True)
    a.output.mkdir(exist_ok=True,parents=True)
    meta={}
    for k,m in arms.items():
        trained=dict(params[k]); actual=m.state_dict()
        assert actual.keys()==state.keys()
        frozen=[n for n in actual if n not in trained]
        assert all(torch.equal(actual[n],state[n]) for n in frozen)
        changed=[n for n in trained if not torch.equal(actual[n],state[n])]
        if not changed:raise AssertionError("no parameter update")
        meta[k]=dict(trainable=sum(p.numel() for p in trained.values()),
            total=sum(p.numel() for p in m.parameters()),trainable_keys=list(trained),
            frozen_tensor_count=len(frozen),changed_keys=changed,
            update_norm=float(sum((actual[n]-state[n]).square().sum() for n in changed).sqrt()))
        torch.save(actual,a.output/f"{k}-seed{a.seed}.pth")
    (a.output/f"lighthead-{a.seed}.json").write_text(json.dumps(dict(seed=a.seed,
        steps=a.steps,train_images=len(train),crop=a.crop,lr=.00015,arms=meta),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","start","output"):p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--steps",type=int,default=500)
    p.add_argument("--crop",type=int,default=112)
    p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
