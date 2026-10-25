"""CQSC：Confidence-guided Query Self-Correction，补充查询信息并校正预测。"""

import math

import torch
from torch import nn

from .functional import EPS, cosine_map, weighted_pool


class CQSC(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.calibration_weight = config.calibration_weight
        self.evidence_weight = config.correction_evidence_weight
        self.residual_weight = config.correction_residual_weight

    @staticmethod
    def confidence(probability):
        entropy = -(probability * probability.clamp_min(EPS).log()).sum(1, keepdim=True)
        return (1 - entropy / math.log(2)).clamp(0, 1)

    def forward(self, query, initial_logits, evidence):
        margin = evidence["D"]
        calibrated = initial_logits + self.calibration_weight * torch.cat([-margin, margin], dim=1)
        probability = calibrated.softmax(1)
        cross_image = torch.cat([evidence["S_neg"], evidence["S_pos"]], dim=1)
        rounds, confidences = [], []
        for _ in range(2):
            confidence = self.confidence(probability)
            background = weighted_pool(query, confidence * probability[:, 0:1])
            foreground = weighted_pool(query, confidence * probability[:, 1:2])
            self_similarity = torch.cat([
                cosine_map(query, background), cosine_map(query, foreground),
            ], dim=1)
            refined = (
                10 * self_similarity
                + self.evidence_weight * (1 - confidence) * cross_image
                + self.residual_weight * initial_logits
            )
            rounds.append(refined)
            confidences.append(confidence)
            # 校准只发生一次；两轮残差始终引用 initial_logits。
            probability = refined.softmax(1)
        return rounds, confidences
