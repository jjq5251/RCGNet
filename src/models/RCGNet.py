"""RCGNet 主网络：区域参考、竞争引导与 CQSC。

Regional Reference and Competitive Guidance Network。
"""

import torch
from torch import nn
from torch.nn import functional as F

from ..losses import segmentation_losses
from .ASPP import ASPP
from .CEG import CEG
from .CQSC import CQSC
from .RRA import RRA
from .config import ModelConfig
from .functional import EPS, resize, support_pool
from .memory import hard_background_prototype, update_memory
from .backbone import ResNet50Backbone

PRIOR_NAMES = ("P_H1", "P_H3", "P_H5", "P_M1", "P_M3", "P_M5")


def regional_correlation(query, support, patch):
    """动态支持区域匹配：[B,C,Hq,Wq] × [B,C,Hs,Ws] -> [B,Nq,Ns]。"""
    kernels = F.unfold(support, patch, padding=patch // 2)
    query_regions = F.unfold(query, patch, padding=patch // 2)
    return torch.bmm(query_regions.transpose(1, 2), kernels)


class NoiseSuppression(nn.Module):
    """区域相关矩阵的噪声抑制；同一层级共享参数。"""

    def __init__(self, support_positions):
        super().__init__()
        self.positions = support_positions
        self.rectify = nn.Sequential(
            nn.Linear(support_positions, 256), nn.ReLU(), nn.Linear(256, support_positions),
        )

    def forward(self, correlation, query_size):
        if correlation.shape[-1] != self.positions:
            raise ValueError("Support grid does not match the trained NSM parameters")
        weights = self.rectify(correlation.mean(dim=1))
        # 使用有符号权重；末层不附加 sigmoid 或 softmax。
        prior = (correlation * weights[:, None, :]).sum(dim=2)
        low, high = prior.amin(dim=1, keepdim=True), prior.amax(dim=1, keepdim=True)
        prior = (prior - low) / (high - low + EPS)
        return prior.reshape(prior.shape[0], 1, *query_size)


class MultiLevelPriorBank(nn.Module):
    """多层级区域匹配与特征聚合。"""

    def __init__(self, feature_size=(32, 32)):
        super().__init__()
        self.feature_size = tuple(feature_size)
        self.support_size = tuple(value // 2 for value in feature_size)
        self.theta_high = nn.Sequential(nn.Conv2d(2048, 256, 1, bias=False), nn.ReLU())
        self.theta_mid = nn.Sequential(nn.Conv2d(1536, 256, 1, bias=False), nn.ReLU())
        positions = self.support_size[0] * self.support_size[1]
        self.nsm_high = NoiseSuppression(positions)
        self.nsm_mid = NoiseSuppression(positions)

    def one_level(self, query, support, mask, projection, suppression):
        if tuple(query.shape[-2:]) != self.feature_size:
            raise ValueError("Expected a 32x32 feature grid; use 256x256 input images")
        if support.shape[-2:] != query.shape[-2:] or mask.shape[-2:] != support.shape[-2:]:
            raise ValueError("Query, support and mask feature grids must match")
        query = F.normalize(projection(query), dim=1, eps=EPS)
        # 先掩码、再投影，确保背景不作为匹配源；只有支持特征下采样。
        support = F.normalize(projection(support * mask), dim=1, eps=EPS)
        support = resize(support, self.support_size)
        priors = []
        for patch in (1, 3, 5):
            correlation = regional_correlation(query, support, patch)
            priors.append(suppression(correlation, query.shape[-2:]))
        return priors

    def forward(self, query_high, support_high, query_mid, support_mid, mask):
        high = self.one_level(query_high, support_high, mask, self.theta_high, self.nsm_high)
        middle = self.one_level(query_mid, support_mid, mask, self.theta_mid, self.nsm_mid)
        return torch.cat(high + middle, dim=1)


def feature_projection():
    return nn.Sequential(
        nn.Conv2d(1536, 256, 1, bias=False), nn.ReLU(inplace=True), nn.Dropout2d(0.5),
    )


def residual_block(channels):
    return nn.Sequential(
        nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.ReLU(inplace=True),
        nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.ReLU(inplace=True),
    )


class SegmentationDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        # 融合查询特征、支持原型与辅助证据。
        self.merge = nn.Sequential(nn.Conv2d(520, 256, 1, bias=False), nn.ReLU(inplace=True))
        self.refine_before_aspp = residual_block(256)
        self.aspp = ASPP(256)
        self.reduce = nn.Sequential(nn.Conv2d(1280, 256, 1, bias=False), nn.ReLU(inplace=True))
        self.refine_after_aspp = residual_block(256)
        self.classifier = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1, bias=False), nn.ReLU(inplace=True),
            nn.Dropout2d(0.1), nn.Conv2d(256, 2, 1),
        )

    def forward(self, feature):
        feature = self.merge(feature)
        feature = self.refine_before_aspp(feature) + feature
        feature = self.reduce(self.aspp(feature))
        feature = self.refine_after_aspp(feature) + feature
        return self.classifier(feature)


class RCGNet(nn.Module):
    """区域参考与竞争引导网络；ResNet-50 / 1-shot / 二分类分割。

    query: [B,3,256,256]，support_images: [B,1,3,256,256]，
    support_masks: [B,1,256,256]（1 为目标前景，0/255 不作为前景）。
    默认不加载或下载权重。训练返回损失和更新后的记忆；推理默认返回 logits。
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config if config is not None else ModelConfig()
        self.backbone = ResNet50Backbone()
        self.query_projection = feature_projection()
        self.support_projection = feature_projection()
        self.rra = RRA(self.config.grid_size)
        self.ceg = CEG(self.config)
        self.prior_bank = MultiLevelPriorBank(self.config.prior_feature_size)
        self.prior_adapter = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1, bias=False), nn.ReLU(),
            nn.Conv2d(32, 256, 1, bias=False),
        )
        self.decoder = SegmentationDecoder()
        self.query_correction = CQSC(self.config)
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.config.ignore_label)

    @staticmethod
    def _check_inputs(query, support_images, support_masks):
        if query.ndim != 4 or tuple(query.shape[1:]) != (3, 256, 256) or query.shape[0] < 1:
            raise ValueError("query must have shape [B,3,256,256] with B >= 1")
        batch = query.shape[0]
        if tuple(support_images.shape) != (batch, 1, 3, 256, 256):
            raise ValueError("support_images must have shape [B,1,3,256,256]")
        if tuple(support_masks.shape) != (batch, 1, 256, 256):
            raise ValueError("support_masks must have shape [B,1,256,256]")
        if support_images.device != query.device or support_masks.device != query.device:
            raise ValueError("All episode tensors must be on the same device")
        if not query.is_floating_point() or support_images.dtype != query.dtype:
            raise ValueError("Query and support images must have the same floating-point dtype")

    def forward(self, query, support_images, support_masks, *, target=None, class_ids=None,
                foreground_memory=None, background_memory=None, return_aux=False):
        self._check_inputs(query, support_images, support_masks)
        foreground_memory = {} if foreground_memory is None else foreground_memory
        background_memory = {} if background_memory is None else background_memory
        if self.training:
            if target is None or tuple(target.shape) != (query.shape[0], 256, 256):
                raise ValueError("Training requires target with shape [B,256,256]")
            if class_ids is None:
                raise ValueError("Training requires fold-local base-class IDs in 0..9")
            class_ids = torch.as_tensor(class_ids, device=query.device)
            if class_ids.shape != (query.shape[0],) or class_ids.is_floating_point():
                raise ValueError("class_ids must be an integer tensor with shape [B]")
            if not ((class_ids >= 0) & (class_ids < 10)).all():
                raise ValueError("Training class_ids must be in 0..9")

        # 冻结 backbone；支持高层特征保留原模型的掩码重提取路径。
        with torch.no_grad():
            query2, query3, query4 = self.backbone(query)
            support2, support3, support4 = self.backbone(support_images[:, 0])
            original_mask = (support_masks == 1).to(query.dtype)
            soft_mask = resize(original_mask, support3.shape[-2:])
            masked_support4 = self.backbone.layer4(support3 * soft_mask)
            positive_high = support_pool(support4, soft_mask)
            background_high = support_pool(support4, 1 - soft_mask)
            anchor_mask = F.interpolate(original_mask, size=support4.shape[-2:], mode="nearest")
            hard_background = hard_background_prototype(
                support4, anchor_mask, positive_high, background_high,
                self.config.hard_background_ratio,
            )

        query_mid = torch.cat([query3, query2], dim=1)
        support_mid = torch.cat([support3, support2], dim=1)
        query_feature = self.query_projection(query_mid)
        support_feature = self.support_projection(support_mid)

        # 1. 区域参考：RRA 提供四个锚点；2. 竞争引导：CEG 控制参考传播。
        anchors = self.rra(support_feature, anchor_mask)
        updated_query, support_prototype, positive_prior, evidence = self.ceg(
            query_feature, anchors, query4, positive_high, hard_background,
            foreground_memory, class_ids,
        )
        # 聚合区域匹配信息，并对查询特征进行残差调制。
        priors = self.prior_bank(query4, masked_support4, query_mid, support_mid, soft_mask)
        prior_query = updated_query * (
            1 + self.config.prior_beta * self.prior_adapter(priors).tanh()
        )
        merged = torch.cat([
            prior_query, support_prototype.expand_as(query_feature), priors,
            positive_prior, evidence["R"],
        ], dim=1)
        initial = self.decoder(merged)

        # CQSC 从原 query_feature 提取查询自身的信息，补充证据并校正预测。
        rounds, confidences = self.query_correction(query_feature, initial, evidence)
        stages = tuple(resize(logits, query.shape[-2:]) for logits in [initial] + rounds)
        logits = stages[-1]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("RCGNet produced non-finite logits")
        if not self.training and not return_aux:
            return logits

        result = {"logits": logits, "stages": stages}
        if return_aux:
            result.update(anchors=anchors, evidence=evidence, priors=priors, confidences=confidences)
        if self.training:
            main_loss, auxiliary_loss = segmentation_losses(stages, target, self.criterion)
            result.update(
                loss=main_loss + auxiliary_loss,
                main_loss=main_loss, aux_loss=auxiliary_loss,
                foreground_memory=update_memory(foreground_memory, positive_high, class_ids),
                background_memory=update_memory(background_memory, background_high, class_ids),
            )
        return result
