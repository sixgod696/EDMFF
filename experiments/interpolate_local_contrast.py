"""Restore 75% of the original checkpoint, keeping graph and shape identical."""
import argparse
from pathlib import Path
import torch


def blend(base,updated,fraction):
    if base.keys()!=updated.keys():raise ValueError("different checkpoint graph")
    result={}
    for k,b in base.items():
        u=updated[k]
        if b.shape!=u.shape or b.dtype!=u.dtype:raise ValueError(k)
        # Integral counters are not interpolated.
        result[k]=torch.lerp(b,u,fraction) if b.is_floating_point() else b.clone()
    return result


def run(a):
    a.output.mkdir(exist_ok=True,parents=True)
    for s in (41,73,109):
        base=torch.load(a.start/f"baseline-seed{s}.pth",map_location="cpu",weights_only=True)
        for k in ("grayctrl","localgray"):
            u=torch.load(a.weights/f"{k}-seed{s}.pth",map_location="cpu",weights_only=True)
            torch.save(blend(base,u,.25),a.output/f"{k}25-seed{s}.pth")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("start","weights","output"):p.add_argument(k,type=Path)
    run(p.parse_args())
