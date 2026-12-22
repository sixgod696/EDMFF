"""Fixed two tire windows and adjacent no-label clutter patch; no selection."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
import torch
from scipy.ndimage import maximum_filter

from .train_biped import load
from .weak_eval import WINDOWS,model_at,score,tensor

CLUTTER=(318,302,350,337)


def run(a):
    torch.set_num_threads(2)
    r=json.loads(a.holdout.read_text())
    seed=r["seed"]
    k=r["model"]
    image,gt=load((a.uded/"imgs/16-tire.png",a.uded/"gt/16-tire.png"))
    assert np.array_equal(image[...,0],image[...,1]) and np.array_equal(image[...,1],image[...,2])
    region=np.s_[CLUTTER[1]:CLUTTER[3],CLUTTER[0]:CLUTTER[2]]
    assert not gt[region].any()
    near=maximum_filter(gt,size=5)[region]
    rng=np.random.default_rng(12170)
    tmp=(image.astype(np.float32)/255)**rng.uniform(1.35,2.05)*rng.uniform(.45,.75)
    dark=np.clip(np.rint(255*tmp+rng.normal(0,1.2,gt.shape+(1,))),0,255).astype(np.uint8)
    stats={}
    panels=[("Original",Image.fromarray(image)),("Reference",Image.fromarray(np.uint8(~gt)*255))]
    with torch.inference_mode():
        for kind,threshold,location in (
            ("baseline",r["baseline"]["dev"]["clean"]["threshold"],a.start),
            (k,r["threshold"],a.weights)):
            m=model_at(location,kind,seed)
            for c,img in (("clean",image),("dark",dark)):
                mask=score(m,tensor(img))>=threshold
                stats.setdefault(kind,{})[c]=dict(predictions=int(mask[region].sum()),
                                                  far_from_label=int((mask[region]&~near).sum()))
                if c=="clean":
                    panels.append((f"{kind} {threshold:.2f}",Image.fromarray(np.uint8(~mask)*255)))
    out=Image.new("RGB",(520,493),"white")
    draw=ImageDraw.Draw(out)
    for i,(name,im) in enumerate(panels):
        draw.text((i*130+7,8),name,fill="black")
        for row,(b,y) in enumerate(zip((*WINDOWS,CLUTTER),(28,218,389))):
            crop=im.crop(b)
            out.paste(crop.resize((crop.width*2,crop.height*2),Image.Resampling.NEAREST),(i*130+10,y))
    draw.text((10,465),"Last row: preselected adjacent clutter patch",fill="black")
    out.save(a.preview)
    a.output.write_text(json.dumps(dict(seed=seed,model=k,clutter_box=CLUTTER,results=stats),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("uded","start","weights","holdout","output","preview"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
