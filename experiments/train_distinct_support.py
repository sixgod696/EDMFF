"""Replace pooled positive retention with distinct matched teacher support (training only)."""
import argparse, hashlib, json, math, random
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from edmff import EDMFF
from .train_biped import load, pairs
from .train_local_contrast import sample
from .train_scale_supervision import weak_mask
from .train_target_recovery import objective, masked_mean, positive_hinge


def matched_support(pred, gt, radius=2):
    """Return the prediction subset of one deterministic maximum matching.
    Retaining all its distinct positions preserves attainable cardinality
    on this exact crop; no claim that this matching minimizes distance.
    """
    if pred.shape != gt.shape or pred.ndim != 2:
        raise ValueError("Expected aligned 2D masks")
    py, px = np.nonzero(pred)
    gy, gx = np.nonzero(gt)
    h,w = gt.shape
    support = np.zeros_like(pred, dtype=bool)
    if not len(py) or not len(gy):
        return support
    index = np.full((h,w), -1, dtype=np.int32)
    index[gy,gx] = np.arange(len(gy), dtype=np.int32)
    src,dst=[],[]
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            sy,sx=py+dy,px+dx
            ok=(sy>=0)&(sy<h)&(sx>=0)&(sx<w)
            rows=np.flatnonzero(ok)
            cols=index[sy[ok],sx[ok]]
            near=cols>=0
            src.append(rows[near]);dst.append(cols[near])
    rows,cols=np.concatenate(src),np.concatenate(dst)
    graph=coo_matrix((np.ones(len(rows),dtype=np.int8),(rows,cols)),
                     shape=(len(py),len(gy))).tocsr()
    p=maximum_bipartite_matching(graph,perm_type="column")>=0
    support[py[p],px[p]]=True
    return support


def direct_retention(z,y,teacher,threshold):
    t=math.log(threshold/(1-threshold))
    with torch.no_grad():
        p=(teacher>=t).cpu().numpy()
        g=(y>0).cpu().numpy()
        mask=torch.from_numpy(np.stack([matched_support(a[0],b[0])[None] for a,b in zip(p,g)])).to(z.device)
        floor=torch.minimum(teacher,torch.full_like(teacher,t+.15))
    return masked_mean(positive_hinge(floor-z),mask),mask


def distinct_objective(scores,y,weak,teacher,threshold):
    total,terms,masks=objective(scores,y,weak,teacher,threshold)
    direct,support=direct_retention(scores[-1],y,teacher,threshold)
    # Only retention changes; recovery and hard negatives are identical.
    return total-.80*terms[1]+.80*direct,(terms[0],direct,terms[2]),(masks[0],support,masks[2])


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
    digest=hashlib.sha256()
    for i in range(a.steps):
        _,x,y=sample(train,rng,a.crop)
        digest.update(x.numpy().tobytes());digest.update(y.numpy().tobytes())
        weak=weak_mask(x,y);positives+=int(y.sum())
        with torch.no_grad():ref=teacher(x)[-1]
        opt.zero_grad(set_to_none=True)
        obj,terms,masks=distinct_objective(m(x),y,weak,ref,threshold)
        obj.backward();opt.step()
        for j,(v,mask) in enumerate(zip(terms,masks)):
            counts[j]+=int(mask.sum());loss_sums[j]+=float(v.detach())
        if (i+1)%25==0 or i+1==a.steps:
            print(a.seed,i+1,float(obj.detach()),flush=True)
    a.output.mkdir(exist_ok=True,parents=True)
    torch.save(m.state_dict(),a.output/f"target-seed{a.seed}.pth")
    (a.output/f"target-{a.seed}.json").write_text(json.dumps(dict(seed=a.seed,steps=a.steps,crop=a.crop,
      train_images=len(train),threshold=threshold,positive_pixels=positives,missed=counts[0],matched_support=counts[1],
      hard_offband=counts[2],sample_sha256=digest.hexdigest(),mean_extra_terms=[v/a.steps for v in loss_sums],
      coefficients=[.60,.80,.80]),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","start","prior","output"):p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--crop",type=int,default=112)
    a=p.parse_args()
    if min(a.steps,a.crop)<1:p.error("invalid settings")
    run(a)
