"""Export a recovered-baseline or detail-model checkpoint prediction as a PNG."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from edmff import EDMFF
from .contrast_model import DetailEDMFF
from .train_biped import norm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", required=True, choices=["baseline", "detail"])
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if a.output.suffix.lower() != ".png":
        p.error("Output must be a .png")
    torch.set_num_threads(a.threads)
    model = {"baseline": EDMFF, "detail": DetailEDMFF}[a.model]().eval()
    model.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True))
    with Image.open(a.image) as im:
        image = np.asarray(im.convert("RGB"))
    with torch.inference_mode():
        scores = model(torch.from_numpy(norm(image[None])))[-1].sigmoid()[0, 0].numpy()
    with a.output.open("xb") as f:
        Image.fromarray(np.rint(255*(1-scores)).astype(np.uint8)).save(f, format="PNG")


if __name__ == "__main__":
    main()
