"""Train only the new gate with frozen baseline votes; matched static control."""
import argparse,json,math,random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from edmff import EDMFF
from .reliable_fusion import from_base
from .train_biped import load,pairs,loss
from .train_local_contrast import sample
from .weak_eval import old_record


def masked_mean(v,m):
    return (v*m).sum()/m.sum().clamp_min(1)


def threshold_anchors(x,y,reference,t):
    # The 3x3 range sees ridges as well as steps; use center brightness
    # offsets (mean subtraction is spatially constant).
    mono=x.mean(1,keepdim=True)
    contrast=F.max_pool2d(mono,3,1,1)+F.max_pool2d(-mono,3,1,1)
    positive=y.bool() & (contrast<=20) & (reference<t+.15)
    # Exclude ambiguous reference boundary bands from negatives.
    negative=(~F.max_pool2d(y,5,1,2).bool()) & (reference>=t-.15)
    return positive,negative


def objective(logits,base,y,anchors,t):
    p,n=anchors
    # Anchors are selected using frozen baseline logits, shared by both arms.
    # Separate normalization prevents hard background count drowning weak targets.
    margin=masked_mean(F.softplus(t+.10-logits),p)+masked_mean(F.softplus(logits-t+.10),n)
    return loss([logits],y)+.20*margin+.05*(logits-base).square().mean()


def retained_objective(logits,base,y,anchors,t):
    """Training-only soft coverage retention and off-band clutter protection."""
    p,n=anchors
    s=((logits-t)/.10).sigmoid()
    old=((base-t)/.10).sigmoid()
    coverage=F.max_pool2d(s,5,1,2)
    old_coverage=F.max_pool2d(old,5,1,2)
    # Exact weak labels get a neighborhood gain incentive, while already
    # covered labels are protected from losing their best nearby response.
    weak_gain=masked_mean(1-coverage,p)
    off_band=~F.max_pool2d(y,5,1,2).bool()
    clutter_gain=masked_mean(s,n)
    keep=masked_mean(F.relu(old_coverage-coverage),y.bool())
    new_false=masked_mean(F.relu(s-old),off_band & (base>=t-.35))
    return .15*loss([logits],y)+weak_gain+clutter_gain+4*keep+4*new_false+.1*(logits-base).square().mean()


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    base=EDMFF().eval()
    base.load_state_dict(torch.load(a.start/f"baseline-seed{a.seed}.pth",map_location="cpu",weights_only=True))
    arms={k:from_base(base,k=="dynamic").eval() for k in ("static","dynamic")}
    train=pairs(a.data,"train");random.Random(413).shuffle(train)
    train=[load(p) for p in train[20:]]
    opts={}
    for k,m in arms.items():
        m.requires_grad_(False)
        for name,p in m.named_parameters():
            if "block_cat.reliability" in name:p.requires_grad_(True)
        opts[k]=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.003,weight_decay=.01)
    # Capture exactly the original fusion input. The expensive feature forward
    # is shared; only the tiny gates participate in backward.
    box=[]
    h=base.block_cat.register_forward_pre_hook(lambda mod,args:box.append(args[0]))
    threshold=old_record(a.prior,a.seed)["results"]["baseline"]["dev"]["clean"]["threshold"]
    t=math.log(threshold/(1-threshold))
    rng=np.random.default_rng(31711+a.seed)
    count=np.zeros(2,dtype=np.int64)
    for i in range(a.steps):
        _,x,y=sample(train,rng,a.crop)
        with torch.no_grad():
            box.clear()
            ref=base(x)[-1]
            v=arms["static"].block_cat.votes(box[0])
            anchors=threshold_anchors(x,y,ref,t)
            count+=np.array([int(q.sum()) for q in anchors])
            torch.testing.assert_close(arms["static"].block_cat.votes(box[0]),v,rtol=0,atol=0)
        for k,m in arms.items():
            opts[k].zero_grad(set_to_none=True)
            z=m.block_cat.fuse_votes(v)
            obj=(retained_objective if a.retain else objective)(z,ref,y,anchors,t)
            obj.backward()
            opts[k].step()
        if (i+1)%100==0 or i+1==a.steps:print(a.seed,i+1,float(obj.detach()),flush=True)
    h.remove()
    a.output.mkdir(exist_ok=True,parents=True)
    meta={}
    for k,m in arms.items():
        state=m.state_dict()
        assert all(torch.equal(state[n],v) for n,v in base.state_dict().items())
        gate={n:state[n].tolist() for n in state if "block_cat.reliability" in n}
        meta[k]=dict(parameters=sum(p.numel() for p in m.parameters()),gate=gate)
        torch.save(state,a.output/f"{k}-seed{a.seed}.pth")
    (a.output/f"gate-{a.seed}.json").write_text(json.dumps(dict(seed=a.seed,steps=a.steps,crop=a.crop,
        train_images=len(train),threshold=threshold,retain=a.retain,positive_anchors=int(count[0]),
        negative_anchors=int(count[1]),models=meta),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","start","prior","output"):p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--steps",type=int,default=500)
    p.add_argument("--crop",type=int,default=112)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--retain",action="store_true")
    run(p.parse_args())
