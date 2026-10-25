"""RRA：从支持图前景的 2x2 区域提取四个区域参考锚点。"""

import torch
from torch import nn

from .functional import EPS, weighted_pool


class RRA(nn.Module):
    """无可学习参数；空前景区域回退到全局前景原型。"""

    def __init__(self, grid_size=2):
        super().__init__()
        self.grid_size = grid_size

    def forward(self, support, mask):
        """[B,C,H,W] 与 [B,1,H,W] -> [B,4,C]。"""
        global_foreground = weighted_pool(support, mask).flatten(1)
        height, width = support.shape[-2:]
        anchors = []
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                ys = slice(row * height // self.grid_size, (row + 1) * height // self.grid_size)
                xs = slice(col * width // self.grid_size, (col + 1) * width // self.grid_size)
                region_mask = mask[:, :, ys, xs]
                prototype = weighted_pool(support[:, :, ys, xs], region_mask).flatten(1)
                valid = region_mask.sum((-2, -1)) > EPS
                anchors.append(torch.where(valid, prototype, global_foreground))
        return torch.stack(anchors, dim=1)
