"""Optional binary preview of the first three fixed matching windows."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from edmff import EDMFF
from .contrast_model import DetailEDMFF
from .full_image_eval import center
from .train_biped import load, norm, pairs, shift


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("metrics", type=Path)
    p.add_argument("output", type=Path)
    a=p.parse_args()
    data=json.loads(a.metrics.read_text())
    seed,size=data["seed"],data["strict_crop"]
    torch.set_num_threads(2)
    models=dict(baseline=EDMFF(), fixed_scale=DetailEDMFF(normalize=False), detail=DetailEDMFF())
    for name,m in models.items():
        m.load_state_dict(torch.load(a.weights/f"{name}-seed{seed}.pth",
                                     weights_only=True,map_location="cpu"))
        m.eval().to(memory_format=torch.channels_last)
    columns=["Simulated low light","Ground truth","Rebuilt baseline","Fixed-scale head","Normalized head"]
    gap,cell=12,256
    im=Image.new("RGB",(gap+5*(cell+gap),58+3*(cell+37)),"#f1f4f9")
    draw=ImageDraw.Draw(im)
    draw.text((gap,7),f"EDMFF: full-frame inference, center windows, development-locked thresholds (seed {seed})",
              fill="#142034",font_size=20)
    for col,header in enumerate(columns):
        draw.text((gap+col*(cell+gap),38),header,fill="#142034",font_size=15)
    data_pairs=pairs(a.root,"test")
    with torch.inference_mode():
        for row,i in enumerate([0,5,10]):
            pair=data_pairs[i]
            rgb,gt=load(pair)
            degraded=shift(rgb,np.random.default_rng(12170+i))
            x=torch.from_numpy(norm(degraded[None])).contiguous(memory_format=torch.channels_last)
            values=[center(degraded,size), (~center(gt,size)).astype(np.uint8)*255]
            for k,m in models.items():
                scores=center(m(x)[-1].sigmoid()[0,0].numpy(),size)
                threshold=data["results"][k]["test"]["dark"]["threshold"]
                values.append((scores<threshold).astype(np.uint8)*255)
            y=58+row*(cell+37)
            draw.text((gap,y+4),pair[0].stem,fill="#142034",font_size=14)
            for col,z in enumerate(values):
                im.paste(Image.fromarray(z).resize((cell,cell),Image.Resampling.NEAREST),
                         (gap+col*(cell+gap),y+23))
    with a.output.open("xb") as file:
        im.save(file,format="PNG")


if __name__=="__main__":
    main()
