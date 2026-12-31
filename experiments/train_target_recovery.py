"""Training-only targeted boundary recovery with locked-threshold protection."""
import argparse,json,random,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from edmff import EDMFF
from .train_biped import load,loss,pairs
from .train_local_contrast import sample
from .train_scale_supervision import weak_mask

def pool(x):
    return F.max_pool2d(x,5,stride=1,padding=2)

def masked_mean(x,mask):
    m=mask.to(x.dtype)
    return ((x*m).sum((1,2,3))/m.sum((1,2,3)).clamp_min(1)).mean()

def positive_hinge(error):
    # Linear tail avoids an extreme logit dominating a mini-batch.
    z=error.clamp_min(0)
    return F.smooth_l1_loss(z,torch.zeros_like(z),beta=.25,reduction="none")

def objective(scores,y,weak,teacher,threshold):
    z=scores[-1]
    t=math.log(threshold/(1-threshold))
    with torch.no_grad():
        teacher_near=pool(teacher)
        missed=(weak>0)&(teacher_near<t)
        protected=(y>0)&(teacher_near>=t)
        background=pool(y)==0
        hard=background&((teacher>=t-.10)|(z.detach()>=t-.10))
        # Preserve a small fraction of the existing teacher margin, but
        # never force its possibly overconfident absolute score.
        floor=torch.minimum(teacher_near,torch.full_like(teacher_near,t+.15))
    near=pool(z)
    recovery=masked_mean(positive_hinge(t+.15-near),missed)
    retention=masked_mean(positive_hinge(floor-near),protected)
    suppress=masked_mean(positive_hinge(z-(t-.10)),hard)
    # Loss terms are one-sided and normalized independently per crop.
    # Original positive/negative supervision always remains active.
    base=loss(scores,y)
    total=base+.60*recovery+.80*retention+.80*suppress
    return total,(recovery,retention,suppress),(missed,protected,hard)

def run(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    train=pairs(a.data,"train");random.Random(413).shuffle(train)
    train=[load(p) for p in train[20:]]
    prior=json.loads(a.prior.read_text());assert prior["seed"]==a.seed
    threshold=prior["models"]["baseline"]["threshold"]
    state=torch.load(a.start/f"baseline-seed{a.seed}.pth",weights_only=True,map_location="cpu")
    m=EDMFF();m.load_state_dict(state)
    teacher=EDMFF();teacher.load_state_dict(state);teacher.eval().requires_grad_(False)
    opt=torch.optim.AdamW(m.parameters(),lr=.00015)
    rng=np.random.default_rng(31711+a.seed)
    counts=[0,0,0]; loss_sums=[0.,0.,0.]; positives=0
    for i in range(a.steps):
        _,x,y=sample(train,rng,a.crop)
        weak=weak_mask(x,y);positives+=int(y.sum())
        with torch.no_grad():ref=teacher(x)[-1]
        opt.zero_grad(set_to_none=True)
        obj,terms,masks=objective(m(x),y,weak,ref,threshold)
        obj.backward();opt.step()
        for j,(v,mask) in enumerate(zip(terms,masks)):
            counts[j]+=int(mask.sum());loss_sums[j]+=float(v.detach())
        if (i+1)%25==0 or i+1==a.steps:
            print(a.seed,i+1,float(obj.detach()),flush=True)
    a.output.mkdir(exist_ok=True,parents=True)
    torch.save(m.state_dict(),a.output/f"target-seed{a.seed}.pth")
    (a.output/f"target-{a.seed}.json").write_text(json.dumps(dict(seed=a.seed,steps=a.steps,crop=a.crop,
      train_images=len(train),threshold=threshold,positive_pixels=positives,missed=counts[0],protected=counts[1],hard_offband=counts[2],
      mean_extra_terms=[v/a.steps for v in loss_sums],coefficients=[.60,.80,.80]),indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","start","prior","output"):p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--crop",type=int,default=112)
    a=p.parse_args()
    if min(a.steps,a.crop)<1:p.error("invalid settings")
    run(a)
