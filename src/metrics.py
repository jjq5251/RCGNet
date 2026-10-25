"""三阶段逐类混淆矩阵；mIoU 为新类别前景 IoU 的算术平均。"""

import torch
from torch.nn import functional as F

STAGES = ("initial", "round1", "round2")


class SegmentationMetrics:
    def __init__(self, class_ids):
        self.class_ids = list(class_ids)
        self.confusion = torch.zeros(3, len(self.class_ids), 2, 2, dtype=torch.int64)
        self.class_episodes = [0] * len(self.class_ids)
        self.episodes = 0

    def update(self, stages, target, class_index):
        if target.shape[0] != 1 or len(stages) != 3 or not 0 <= class_index < len(self.class_ids):
            raise ValueError("Evaluation requires one episode, three stages and a valid novel-class index")
        valid = target != 255
        truth = target[valid].long()
        if not ((truth == 0) | (truth == 1)).all():
            raise ValueError("Evaluation target must contain only 0, 1 and 255")
        for index, logits in enumerate(stages):
            prediction = F.interpolate(logits, size=target.shape[-2:], mode="bilinear", align_corners=True).argmax(1)[valid]
            counts = torch.bincount(truth * 2 + prediction, minlength=4).reshape(2, 2).cpu()
            self.confusion[index, class_index] += counts
        self.class_episodes[class_index] += 1
        self.episodes += 1

    def result(self):
        result = {"episodes": self.episodes, "class_ids": self.class_ids,
                  "class_episodes": self.class_episodes, "stages": {}}
        for name, matrix in zip(STAGES, self.confusion.double()):
            true_positive = matrix[:, 1, 1]
            predicted = matrix[:, :, 1].sum(1)
            actual = matrix[:, 1, :].sum(1)
            iou = true_positive / (predicted + actual - true_positive + 1e-10)
            f1 = 2 * true_positive / (predicted + actual + 1e-10)
            pooled = matrix.sum(0)
            pooled_iou = pooled.diag() / (pooled.sum(0) + pooled.sum(1) - pooled.diag() + 1e-10)
            result["stages"][name] = {"miou": float(iou.mean()), "class_iou": iou.tolist(),
                "mean_f1": float(f1.mean()), "class_f1": f1.tolist(), "fbiou": float(pooled_iou.mean()),
                "foreground_iou": float(pooled_iou[1]), "confusion": matrix.long().tolist()}
        result["miou"] = result["stages"]["round2"]["miou"]
        return result
