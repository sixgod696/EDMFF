"""Export a baseline, detail or opt-in reliable-fusion checkpoint as a PNG."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from edmff import EDMFF
from .contrast_model import DetailEDMFF
from .fusion_fast import remove_identity_shuffle
from .reliable_fusion import ReliableFusion
from .train_biped import norm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", required=True, choices=["baseline", "detail", "reliable-static", "reliable-dynamic"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cpu-fast", action="store_true",
                   help="Use channels-last CPU layout and remove the factor-one shuffle")
    a = p.parse_args()
    if a.output.suffix.lower() != ".png":
        p.error("Output must be a .png")
    torch.set_num_threads(a.threads)
    if a.model.startswith("reliable-"):
        model = EDMFF()
        model.block_cat = ReliableFusion(a.model=="reliable-dynamic")
        model.eval()
    else:
        model = {"baseline": EDMFF, "detail": DetailEDMFF}[a.model]().eval()
    model.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True))
    with Image.open(a.image) as im:
        image = np.asarray(im.convert("RGB"))
    x = torch.from_numpy(norm(image[None]))
    if a.cpu_fast:
        x = x.contiguous(memory_format=torch.channels_last)
        model = remove_identity_shuffle(model.to(memory_format=torch.channels_last))
    with torch.inference_mode():
        scores = model(x)[-1].sigmoid()[0, 0].numpy()
    with a.output.open("xb") as f:
        Image.fromarray(np.rint(255*(1-scores)).astype(np.uint8)).save(f, format="PNG")


if __name__ == "__main__":
    main()
