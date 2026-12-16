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
from .functional import resize, support_pool
from .memory import hard_background_prototype, update_memory
from .backbone import ResNet50Backbone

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
        # 查询特征 256 + 支持原型 256 + 锚点相似度 1 + 竞争可靠性 1。
        self.merge = nn.Sequential(nn.Conv2d(514, 256, 1, bias=False), nn.ReLU(inplace=True))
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

        # 冻结 backbone，提取竞争引导所需的高层特征。
        with torch.no_grad():
            query2, query3, query4 = self.backbone(query)
            support2, support3, support4 = self.backbone(support_images[:, 0])
            original_mask = (support_masks == 1).to(query.dtype)
            soft_mask = resize(original_mask, support3.shape[-2:])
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
        updated_query, support_prototype, anchor_similarity, evidence = self.ceg(
            query_feature, anchors, query4, positive_high, hard_background,
            foreground_memory, class_ids,
        )
        merged = torch.cat([
            updated_query, support_prototype.expand_as(query_feature),
            anchor_similarity, evidence["R"],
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
            result.update(anchors=anchors, evidence=evidence, confidences=confidences)
        if self.training:
            main_loss, auxiliary_loss = segmentation_losses(stages, target, self.criterion)
            result.update(
                loss=main_loss + auxiliary_loss,
                main_loss=main_loss, aux_loss=auxiliary_loss,
                foreground_memory=update_memory(foreground_memory, positive_high, class_ids),
                background_memory=update_memory(background_memory, background_high, class_ids),
            )
        return result
