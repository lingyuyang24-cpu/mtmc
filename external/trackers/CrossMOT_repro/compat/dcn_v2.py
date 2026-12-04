"""Inference DCNv2 bridge using torchvision's masked deform_conv2d.

Preserves original DCN weight/bias/conv_offset_mask state-dict names and the
original offset/mask channel construction. Not a plain-convolution replacement.
The compiled kernel differs from the original extension; report this in timing.
"""
import math
import torch
from torch import nn
from torch.nn.modules.utils import _pair
from torchvision.ops import deform_conv2d


class DCNv2(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride,
                 padding, dilation=1, deformable_groups=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)
        self.deformable_groups = deformable_groups
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, *self.kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        bound = 1 / math.sqrt(in_channels * math.prod(self.kernel_size))
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x, offset, mask):
        expected = self.deformable_groups * math.prod(self.kernel_size)
        if offset.shape[1] != expected * 2 or mask.shape[1] != expected:
            raise ValueError('Unexpected deformable offset/mask layout')
        return deform_conv2d(x, offset, self.weight, self.bias,
                            self.stride, self.padding, self.dilation, mask)


class DCN(DCNv2):
    def __init__(self, in_channels, out_channels, kernel_size, stride,
                 padding, dilation=1, deformable_groups=1):
        super().__init__(in_channels, out_channels, kernel_size, stride,
                         padding, dilation, deformable_groups)
        self.conv_offset_mask = nn.Conv2d(in_channels,
            deformable_groups * 3 * math.prod(self.kernel_size),
            self.kernel_size, self.stride, self.padding, bias=True)
        nn.init.zeros_(self.conv_offset_mask.weight)
        nn.init.zeros_(self.conv_offset_mask.bias)

    def forward(self, x):
        o1, o2, mask = torch.chunk(self.conv_offset_mask(x), 3, dim=1)
        return super().forward(x, torch.cat((o1, o2), dim=1), mask.sigmoid())
