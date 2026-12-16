"""CEG：前景与负证据竞争，引导区域参考向查询图传播并抑制背景干扰。"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .functional import EPS, cosine_map, logmeanexp, resize


class CEG(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.temperature = config.competition_temperature
        self.anchor_temperature = config.anchor_temperature
        self.known_temperature = config.known_temperature
        self.source_temperature = config.source_temperature
        initial = config.alpha_init
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(initial / (1 - initial))))

    @property
    def alpha(self):
        return self.alpha_logit.sigmoid()

    def negative_evidence(self, query_high, hard_background, memory, class_ids):
        hard_similarity = cosine_map(query_high, hard_background)
        keys = sorted(memory)
        if any(type(key) is not int or not 0 <= key < 10 for key in keys):
            raise ValueError("Memory keys must be fold-local base-class IDs in 0..9")
        if keys:
            prototypes = torch.stack([
                memory[key].detach().to(query_high).reshape(-1) for key in keys
            ])
            if prototypes.shape[1] != query_high.shape[1]:
                raise ValueError("Memory prototypes must have 2048 channels")
            similarities = torch.einsum(
                "bchw,nc->bnhw", F.normalize(query_high, dim=1, eps=EPS),
                F.normalize(prototypes, dim=1, eps=EPS),
            )
        negatives = []
        for batch_index in range(query_high.shape[0]):
            # novel 类的索引与 base 类的索引含义不同；推理时保留全部库项。
            usable = [
                index for index, key in enumerate(keys)
                if not self.training or key != int(class_ids[batch_index])
            ]
            hard = hard_similarity[batch_index:batch_index + 1]
            if not usable:
                negatives.append(hard)
                continue
            known = logmeanexp(
                similarities[batch_index:batch_index + 1, usable],
                1, self.known_temperature,
            )
            negatives.append(logmeanexp(
                torch.cat([known, hard], dim=1), 1, self.source_temperature,
            ))
        return torch.cat(negatives)

    def forward(self, query, anchors, query_high, positive_high, hard_background,
                memory, class_ids=None):
        positive = cosine_map(query_high, positive_high)
        negative = self.negative_evidence(query_high, hard_background, memory, class_ids)
        margin = positive - negative
        reliability = resize((margin / self.temperature).sigmoid(), query.shape[-2:])

        similarity = torch.einsum(
            "bcn,bkc->bkn", F.normalize(query.flatten(2), dim=1, eps=EPS),
            F.normalize(anchors, dim=2, eps=EPS),
        )
        attention = (similarity / self.anchor_temperature).softmax(1)
        propagated = torch.einsum("bkn,bkc->bcn", attention, anchors).reshape_as(query)
        updated_query = query + self.alpha * reliability * propagated

        # 同一可靠性图也用于聚合四个锚点，得到供解码器使用的支持原型。
        relevance = (similarity * reliability.flatten(2)).sum(-1) / (
            reliability.flatten(2).sum(-1) + EPS
        )
        weights = relevance.softmax(1)
        support_prototype = torch.einsum("bk,bkc->bc", weights, anchors)[:, :, None, None]
        anchor_similarity = (
            (similarity.max(1, keepdim=True).values + 1) * 0.5
        ).clamp(0, 1).reshape_as(reliability)
        evidence = {
            "R": reliability, "D": resize(margin, query.shape[-2:]),
            "S_pos": resize(positive, query.shape[-2:]),
            "S_neg": resize(negative, query.shape[-2:]),
            "anchor_weights": weights,
        }
        return updated_query, support_prototype, anchor_similarity, evidence
