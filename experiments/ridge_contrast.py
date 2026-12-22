"""Diagnostic contrast at labeled pixels, including symmetric narrow ridges."""
import argparse
import json
from pathlib import Path
import random
import numpy as np

from .edge_refine import color_gradient
from .train_biped import load,pairs

NORMALS=((0,1),(1,0),(1,1),(1,-1))


def flanking_contrast(rgb,gt):
    """Max local flank difference at labels; tangent median rejects lone impulses."""
    padded=np.pad(rgb.astype(np.float32)/255,((3,3),(3,3),(0,0)),mode="edge")
    y,x=np.nonzero(gt)
    y,x=y+3,x+3
    contrast=np.zeros(len(y),np.float32)
    for dy,dx in NORMALS:
        tx,ty=-dy,dx
        for rad in (1,2):
            samples=[np.median(np.stack(
                [padded[y+i*dy+j*ty,x+i*dx+j*tx] for j in (-1,0,1)]),axis=0)
                                      for i in (-rad,0,rad)]
            a,b,c=samples
            contrast=np.maximum(contrast,np.maximum.reduce((np.abs(a-b).max(1),
                                np.abs(b-c).max(1),np.abs(a-c).max(1))))
    return contrast


def toy():
    ref=np.zeros((9,9),bool); ref[3:6,4]=True
    def panel(level,kind):
        im=np.zeros((9,9,3),np.uint8)
        if kind=="step":im[:,4:]=level
        if kind=="ridge":im[:,4]=level
        if kind=="impulse":im[4,4]=level
        return float(np.median(flanking_contrast(im,ref)))
    return {label:panel(level,kind) for label,level,kind in (
        ("strong_ridge",255,"ridge"),("faint_ridge",8,"ridge"),("strong_step",255,"step"),
        ("faint_step",8,"step"),("impulse",255,"impulse"),("flat",0,"flat"))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path); p.add_argument("output",type=Path)
    a=p.parse_args()
    train=pairs(a.data,"train")
    random.Random(413).shuffle(train)
    rows=[]
    for pair in train[:20]:
        rgb,gt=load(pair)
        g=color_gradient(rgb.astype(np.float32)/255)[gt]
        flank=flanking_contrast(rgb,gt)
        weak_old=g<=np.median(g)
        weak_flank=flank<=np.median(flank)
        rows.append(dict(id=pair[0].stem,labels=len(g),
            subset_disagreement=int((weak_old!=weak_flank).sum()),
            first_derivative_median=float(np.median(g)),flank_median=float(np.median(flank))))
    a.output.write_text(json.dumps(dict(toy=toy(),development=rows),indent=2)+"\n")


if __name__=="__main__":
    main()
