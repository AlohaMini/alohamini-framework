"""Wan video patch projection shared by FastWAM and OpenWAM."""

import torch
from torch import nn
from torch.nn import functional as F


class WanPatchEmbedding(nn.Conv3d):
    """Project non-overlapping video patches using the checkpoint's Conv3d weights."""

    def __init__(self, in_channels, out_channels, patch_size):
        super().__init__(in_channels, out_channels, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        if x.device.type != "cpu" or (
            x.dtype != torch.bfloat16 and not torch.is_autocast_enabled("cpu")
        ):
            return super().forward(x)
        # Some CPU oneDNN kernels lack BF16 Conv3d backward or give incorrect
        # results on small grids. Non-overlapping patches share this linear map.
        pt, ph, pw = self.kernel_size
        patches = x.unfold(2, pt, pt).unfold(3, ph, ph).unfold(4, pw, pw)
        patches = patches.permute(0, 2, 3, 4, 1, 5, 6, 7).flatten(4)
        return F.linear(patches, self.weight.flatten(1), self.bias).movedim(-1, 1)
