"""Optional refinement of archived or newly exported dark-on-light EDMFF maps."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter


def read_rgb(path):
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.float32) / 255


def read_dark_map(path, white_level):
    with Image.open(path) as img:
        if img.mode != "L":
            raise ValueError(f"Expected an 8-bit grayscale edge map: {path}")
        arr = np.asarray(img, dtype=np.float32)
    if not 1 <= white_level <= 255 or arr.max() > white_level:
        raise ValueError("White level must be 1–255 and cover every map pixel")
    return 1 - arr / white_level


def color_gradient(rgb, sigma=1.0):
    """Gaussian derivative on RGB, using distance in color rather than luma alone."""
    x = gaussian_filter(rgb, (sigma, sigma, 0), order=(0, 1, 0), mode="reflect")
    y = gaussian_filter(rgb, (sigma, sigma, 0), order=(1, 0, 0), mode="reflect")
    return np.sqrt(np.mean(x*x + y*y, axis=2))


def image_evidence(rgb):
    fine = color_gradient(rgb)
    coarse = color_gradient(rgb, sigma=2) * 2
    local = gaussian_filter(fine, 5, mode="reflect")
    # Require evidence at both scales; a noise floor avoids amplifying uniform areas.
    return np.clip((np.minimum(fine, coarse) - .003) / (.012 + 1.5*local), 0, 1)


def refine(rgb, score, strength=.35):
    if rgb.shape != (*score.shape, 3) or score.ndim != 2:
        raise ValueError("RGB image and edge map must have identical spatial dimensions")
    if not 0 <= strength <= 1:
        raise ValueError("Strength must be between 0 and 1")
    if strength == 0:
        return score.copy()
    evidence = image_evidence(rgb)
    near = maximum_filter(score, 5, mode="reflect")
    # Recover faint neighboring detail, but do not create wholly unsupported edges.
    return np.clip(score + strength * evidence * near * (1-score), 0, 1)


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("map", type=Path)
    p.add_argument("output", type=Path, help="New .png, black edges on white")
    p.add_argument("--white-level", type=int, default=255,
                   help="Use 143 only for the matching archived UDED maps")
    p.add_argument("--strength", type=float, default=.35)
    a = p.parse_args()
    if a.output.suffix.lower() != ".png":
        p.error("Output must be PNG")
    result = refine(read_rgb(a.image), read_dark_map(a.map, a.white_level), a.strength)
    # Exclusive creation keeps input and previous results untouched.
    with a.output.open("xb") as f:
        Image.fromarray(np.rint(255*(1-result)).astype(np.uint8)).save(f, format="PNG")


if __name__ == "__main__":
    main()
