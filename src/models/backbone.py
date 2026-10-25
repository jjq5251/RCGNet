"""RCGNet 的 deep-stem ResNet-50，保持原模型的 stem 与 stride/dilation 布局。"""

import torch
from torch import nn


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, channels * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, image):
        residual = image if self.downsample is None else self.downsample(image)
        feature = self.relu(self.bn1(self.conv1(image)))
        feature = self.relu(self.bn2(self.conv2(feature)))
        return self.relu(self.bn3(self.conv3(feature)) + residual)


class ResNet50Backbone(nn.Module):
    """输出 block2/3/4；输出步长为 8，整个 backbone 始终冻结。"""

    def __init__(self):
        super().__init__()
        self.in_channels = 128
        self.layer0 = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(64, 3)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)
        # 与源实现一致：只修改 conv2 和下采样支路的步长。
        for layer, dilation in ((self.layer3, 2), (self.layer4, 4)):
            for name, module in layer.named_modules():
                if "conv2" in name:
                    module.dilation = module.padding = (dilation, dilation)
                    module.stride = (1, 1)
                elif "downsample.0" in name:
                    module.stride = (1, 1)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        self.requires_grad_(False)
        self.eval()

    def _make_layer(self, channels, blocks, stride=1):
        out_channels = channels * Bottleneck.expansion
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        layers = [Bottleneck(self.in_channels, channels, stride, downsample)]
        self.in_channels = out_channels
        layers.extend(Bottleneck(out_channels, channels) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def train(self, mode=True):
        # 冻结参数之外还要固定 BatchNorm 的 running statistics。
        super().train(False)
        return self

    def load_pretrained(self, state_dict):
        """加载外部 deep-stem ImageNet state_dict；不触发自动下载。"""
        stem_names = {
            "conv1": "layer0.0", "bn1": "layer0.1",
            "conv2": "layer0.3", "bn2": "layer0.4",
            "conv3": "layer0.6", "bn3": "layer0.7",
        }
        converted = {}
        for name, value in state_dict.items():
            name = name.removeprefix("module.")
            if name in ("fc.weight", "fc.bias"):
                continue
            root, separator, suffix = name.partition(".")
            name = stem_names.get(root, root) + separator + suffix
            converted[name] = value
        return self.load_state_dict(converted, strict=True)

    @torch.no_grad()
    def forward(self, image):
        block1 = self.layer1(self.layer0(image))
        block2 = self.layer2(block1)
        block3 = self.layer3(block2)
        return block2, block3, self.layer4(block3)
