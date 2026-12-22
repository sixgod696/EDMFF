"""Paired clean-to-degraded detail distillation with an unchanged EDMFF student."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from edmff import EDMFF
from .contrast_model import DetailEDMFF
from .train_biped import load, loss, norm, pairs
from .weak_eval import old_record


def distort(rgb, rng):
    """Global contrast compression or darkening, preserving exact geometry."""
    if rng.random() < .25:
        return rgb.copy()
    x = rgb.astype(np.float32) / 255
    if rng.random() < .5:
        g = x @ np.array([.299, .587, .114],np.float32)
        x = np.broadcast_to(g[...,None],x.shape)
    if rng.random() < .5:
        x = x**rng.uniform(1.25,2.05)*rng.uniform(.48,.80)
    else:
        mean = x.mean(axis=(0,1),keepdims=True)
        x = mean + (x-mean)*rng.uniform(.35,.8)
    noise = rng.normal(0,.004,x.shape[:2]+(1,))
    return np.clip(np.rint((x+noise)*255),0,255).astype(np.uint8)


def batch(train,rng,n=6,crop=112):
    clean,student,labels=[],[],[]
    for _ in range(n):
        img,gt=train[int(rng.integers(len(train)))]
        dy=int(rng.integers(img.shape[0]-crop+1))
        dx=int(rng.integers(img.shape[1]-crop+1))
        im,y=img[dy:dy+crop,dx:dx+crop],gt[dy:dy+crop,dx:dx+crop]
        if rng.random()<.5:
            im,y=im[:,::-1],y[:,::-1]
        clean.append(im)
        student.append(distort(im,rng))
        labels.append(y)
    return (torch.from_numpy(norm(np.stack(clean))),
            torch.from_numpy(norm(np.stack(student))),
            torch.from_numpy(np.stack(labels)[:,None].astype(np.float32)))


def transfer_loss(student,teacher,y,teacher_offset,student_offset):
    """Learn confident teacher values only where they agree with exact labels."""
    teacher_centered=teacher.detach()-teacher_offset
    confident_positive=y.bool() & (teacher_centered>.12)
    close_background=(~y.bool()) & F.max_pool2d(y,5,1,2).bool()
    confident_negative=close_background & (teacher_centered<-.12)
    target=(teacher_centered*2).sigmoid()
    x=(student-student_offset)*2
    cost=F.binary_cross_entropy_with_logits(x,target,reduction="none")
    def masked_mean(mask):
        return (cost*mask).sum()/mask.sum().clamp_min(1)
    return masked_mean(confident_positive)+masked_mean(confident_negative)


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    state=torch.load(a.start/f"baseline-seed{a.seed}.pth",weights_only=True,map_location="cpu")
    arms={k:EDMFF() for k in ("augctrl","transfer")}
    for model in arms.values():
        model.load_state_dict(state)
    teacher=DetailEDMFF().eval()
    teacher.load_state_dict(torch.load(a.start/f"detail-seed{a.seed}.pth",
                                       weights_only=True,map_location="cpu"))
    rec=old_record(a.prior,a.seed)["results"]
    t={k:float(torch.logit(torch.tensor(rec[k]["dev"]["clean"]["threshold"])))
       for k in ("baseline","detail")}
    opts={k:torch.optim.AdamW(m.parameters(),lr=.0002) for k,m in arms.items()}
    train=pairs(a.data,"train")
    random.Random(413).shuffle(train)
    train=[load(p) for p in train[20:]]
    rng=np.random.default_rng(18031+a.seed)
    for i in range(a.steps):
        clean,x,y=batch(train,rng)
        with torch.no_grad():
            soft=teacher(clean)[-1]
        for k,m in arms.items():
            opts[k].zero_grad(set_to_none=True)
            pred=m(x)
            obj=loss(pred,y)
            if k=="transfer":
                obj=obj+.22*transfer_loss(pred[-1],soft,y,t["detail"],t["baseline"])
            obj.backward()
            opts[k].step()
        if (i+1)%100==0 or i+1==a.steps:
            print(a.seed,i+1,float(obj.detach()),flush=True)
    a.output.mkdir(exist_ok=True,parents=True)
    for k,m in arms.items():
        torch.save(m.state_dict(),a.output/f"{k}-seed{a.seed}.pth")
    (a.output/f"transfer-config-{a.seed}.json").write_text(json.dumps(
        dict(seed=a.seed,steps=a.steps,teacher_offset=t["detail"],student_offset=t["baseline"]),
        indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","start","prior","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--steps",type=int,default=450)
    a=p.parse_args()
    if min(a.steps,a.threads)<1:
        p.error("steps and threads must be positive")
    run(a)
