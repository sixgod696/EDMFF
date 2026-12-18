"""Trainable, optional high-resolution detail residual for EDMFF."""
import torch
from torch import nn
import torch.nn.functional as F

from edmff import EDMFF


class DetailEDMFF(EDMFF):
    def __init__(self, normalize=True):
        super().__init__()
        self.normalize = normalize
        # Nine full-resolution features: two signed RGB contrast components
        # and a three-channel low-pass neighborhood residual.
        self.detail = nn.Sequential(nn.Conv2d(12, 12, 3, padding=1),
                                    nn.SiLU(),
                                    nn.Conv2d(12, 1, 1))
        nn.init.zeros_(self.detail[-1].weight)
        nn.init.zeros_(self.detail[-1].bias)

    def forward(self, x, single_test=False):
        sides = super().forward(x, single_test)
        z = F.avg_pool2d(F.pad(x / 255, (1, 1, 1, 1), mode="replicate"), 3, 1)
        padded = F.pad(z, (1, 1, 1, 1), mode="replicate")
        dx = (padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]) / 2
        dy = (padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]) / 2
        hp = x / 255 - z
        cues = torch.cat([dx, dy, hp], 1)
        if self.normalize:
            local = F.avg_pool2d(dx.abs() + dy.abs(), 5, 1, 2, count_include_pad=False)
            cues = cues / (.035 + local.repeat(1, 3, 1, 1))
        else:
            cues = cues / .035
        out = self.detail(torch.cat([cues.clamp(-4, 4), *sides[:3]], 1))
        return [*sides[:3], sides[-1] + out]
