"""iSAID 原训练增强与验证缩放；图像双线性、标签最近邻。"""

import random

import cv2
import numpy as np
import torch

MEAN = [value * 255 for value in (0.485, 0.456, 0.406)]
STD = [value * 255 for value in (0.229, 0.224, 0.225)]


def to_tensor(image, label):
    image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()
    for channel, mean, std in zip(image, MEAN, STD):
        channel.sub_(mean).div_(std)
    return image, torch.from_numpy(np.ascontiguousarray(label)).long()


class TrainingTransform:
    def __init__(self, size=256, scale=(0.9, 1.1), rotate=(-10, 10)):
        self.size, self.scale, self.rotate = size, scale, rotate

    def __call__(self, image, label):
        scale = self.scale[0] + (self.scale[1] - self.scale[0]) * random.random()
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        label = cv2.resize(label, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        if random.random() < 0.5:
            angle = self.rotate[0] + (self.rotate[1] - self.rotate[0]) * random.random()
            height, width = label.shape
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
            image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=MEAN)
            label = cv2.warpAffine(label, matrix, (width, height), flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        if random.random() < 0.5:
            image = cv2.GaussianBlur(image, (5, 5), 0)
        if random.random() < 0.5:
            image, label = cv2.flip(image, 1), cv2.flip(label, 1)

        height, width = label.shape
        pad_h, pad_w = max(self.size - height, 0), max(self.size - width, 0)
        if pad_h or pad_w:
            border = (pad_h // 2, pad_h - pad_h // 2, pad_w // 2, pad_w - pad_w // 2)
            image = cv2.copyMakeBorder(image, *border, cv2.BORDER_CONSTANT, value=MEAN)
            label = cv2.copyMakeBorder(label, *border, cv2.BORDER_CONSTANT, value=255)
        height, width = label.shape
        original_image, original_label = image, label
        foreground = np.sum(label == 1)
        # 与原增强一致：初次裁剪后最多再尝试 31 次，保留至少 85% 前景。
        for attempt in range(32):
            top, left = random.randint(0, height - self.size), random.randint(0, width - self.size)
            image = original_image[top:top + self.size, left:left + self.size]
            label = original_label[top:top + self.size, left:left + self.size]
            if np.sum(label == 1) >= 0.85 * foreground:
                break
        return to_tensor(image, label)


class ValidationTransform:
    def __init__(self, size=256):
        self.size = size

    def __call__(self, image, label):
        height, width = label.shape
        ratio = self.size / max(height, width)
        new_h = self.size if height >= width else int(height * ratio)
        new_w = self.size if width >= height else int(width * ratio)
        new_h, new_w = (new_h // 8) * 8, (new_w // 8) * 8
        if min(new_h, new_w) < 8:
            raise ValueError("Image aspect ratio produces a validation side smaller than 8 pixels")
        # 原验证器在右侧/下侧填充：RGB 填 0，mask 填 255。
        padded_image = np.zeros((self.size, self.size, 3))
        padded_label = np.full((self.size, self.size), 255.0)
        padded_image[:new_h, :new_w] = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded_label[:new_h, :new_w] = cv2.resize(label.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        return to_tensor(padded_image, padded_label)
