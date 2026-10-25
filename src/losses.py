"""完整模型的 Final 与 Initial 交叉熵，权重均为 1。"""


def segmentation_losses(stages, target, criterion):
    """忽略标签 255 的处理由模型的 CrossEntropyLoss 统一负责。"""
    target = target.long()
    return criterion(stages[-1], target), criterion(stages[0], target)
