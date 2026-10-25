"""RCGNet 使用的 ASPP 公共组件。"""

import torch
from torch import nn
from torch.nn import functional as F


class ASPP(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        self.layer6_0 = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.ReLU())
        self.layer6_1 = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.ReLU())
        for index, dilation in enumerate((6, 12, 18), start=2):
            setattr(self, f"layer6_{index}", nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
                nn.ReLU(),
            ))
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight)

    def forward(self, feature):
        size = feature.shape[-2:]
        global_feature = self.layer6_0(F.avg_pool2d(feature, size)).expand(-1, -1, *size)
        return torch.cat([
            global_feature, self.layer6_1(feature), self.layer6_2(feature),
            self.layer6_3(feature), self.layer6_4(feature),
        ], dim=1)
