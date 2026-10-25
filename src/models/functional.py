"""RCGNet 共享张量运算；两种池化各自保留原实现的稳定项。"""

import math

import torch
from torch.nn import functional as F

EPS = 1e-7


def resize(tensor, size):
    return F.interpolate(tensor, size=size, mode="bilinear", align_corners=True)


def weighted_pool(feature, weight):
    """RRA / 查询自校正使用的软加权池化，返回 [B,C,1,1]。"""
    return (feature * weight).sum((-2, -1), keepdim=True) / (
        weight.sum((-2, -1), keepdim=True) + EPS
    )


def support_pool(feature, mask):
    """高层支持原型池化，保留历史权重所用的 0.0005 稳定项。"""
    height, width = feature.shape[-2:]
    area = F.avg_pool2d(mask, (height, width)) * height * width + 0.0005
    return F.avg_pool2d(feature * mask, (height, width)) * height * width / area


def cosine_map(feature, prototype):
    return (
        F.normalize(feature, dim=1, eps=EPS)
        * F.normalize(prototype, dim=1, eps=EPS)
    ).sum(1, keepdim=True)


def logmeanexp(tensor, dim, temperature):
    """按证据数量归一化，重复同一证据不会改变聚合值。"""
    return temperature * (
        torch.logsumexp(tensor / temperature, dim=dim, keepdim=True)
        - math.log(tensor.shape[dim])
    )
