"""RCGNet 的支持背景挖掘与训练类原型记忆，供 CEG 负证据计算使用。"""

import math

import torch
from torch.nn import functional as F

from .functional import EPS, support_pool


def hard_background_prototype(support_high, foreground_mask, positive, background, ratio):
    """取与前景最相似的 top-ratio 支持背景，排除前景位置。"""
    background_mask = ~(foreground_mask >= 0.5)
    similarity = F.cosine_similarity(support_high, positive, dim=1, eps=EPS)
    batch, _, height, width = support_high.shape
    selected = support_high.new_zeros((batch, height * width))
    background_flat = background_mask.reshape(batch, -1)
    similarity_flat = similarity.reshape(batch, -1)
    counts = background_flat.sum(1)
    for index in range(batch):
        count = int(counts[index])
        if count == 0:
            continue
        topk = max(1, min(count, math.ceil(ratio * count)))
        scores = similarity_flat[index].masked_fill(~background_flat[index], float("-inf"))
        positions = torch.topk(scores, topk, dim=0).indices
        selected[index].scatter_(0, positions, 1.0)
    prototype = support_pool(support_high, selected.reshape(batch, 1, height, width))
    return torch.where((counts > 0).reshape(batch, 1, 1, 1), prototype, background)


@torch.no_grad()
def update_memory(memory, prototypes, class_ids):
    """原更新规则：旧原型作为一个样本，与本 batch 同类原型共同平均。

    这是递推记忆，不是按历史样本数加权的全局平均。返回新字典，不原地改写输入。
    """
    updated = dict(memory)
    for label in torch.unique(class_ids):
        key = int(label)
        values = prototypes[class_ids == label].reshape(-1, prototypes.shape[1])
        if key in updated:
            values = torch.cat([updated[key].detach().to(values).reshape(1, -1), values], dim=0)
        updated[key] = values.mean(dim=0, keepdim=True).detach()
    return updated
