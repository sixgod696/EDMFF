"""Opt-in inference cleanup: factor-one pixel shuffle is an identity."""
from torch import nn


def remove_identity_shuffle(model):
    """Remove only the expected no-op from an eval-mode EDMFF instance."""
    if model.training:
        raise ValueError("Use eval mode before enabling this path")
    op=model.block_cat.PSconv1
    if not isinstance(op,nn.PixelShuffle) or op.upscale_factor!=1:
        raise ValueError("Unexpected fusion shuffle; refusing to alter it")
    model.block_cat.PSconv1=nn.Identity()
    return model
