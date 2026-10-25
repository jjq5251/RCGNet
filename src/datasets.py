"""按归档 query 顺序及类别池采样的 iSAID-5i、1-shot 数据集。"""

import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .transforms import TrainingTransform, ValidationTransform


def fold_classes(split):
    if split not in (0, 1, 2):
        raise ValueError("iSAID-5i split must be 0, 1 or 2")
    novel = list(range(split * 5 + 1, split * 5 + 6))
    return [value for value in range(1, 16) if value not in novel], novel


class ISaidEpisodes(Dataset):
    def __init__(self, data_root, lists_root, split, phase, transform=None):
        if phase not in ("train", "val"):
            raise ValueError("phase must be train or val")
        self.root = Path(data_root).resolve()
        self.split, self.phase = split, phase
        self.base_classes, self.novel_classes = fold_classes(split)
        self.classes = self.base_classes if phase == "train" else self.novel_classes
        folder = Path(lists_root) / phase
        self.queries = [tuple(line.split()) for line in (folder / f"data_list_{split}.txt").read_text().splitlines() if line.strip()]
        self.pools = {int(key): [tuple(pair) for pair in pairs] for key, pairs in
                      json.loads((folder / f"sub_class_file_list_{split}.json").read_text()).items()}
        if not self.queries or set(self.pools) != set(self.classes):
            raise ValueError("Empty query list or class pools do not match this fold")
        for pair in self.queries + [pair for pool in self.pools.values() for pair in pool]:
            if len(pair) != 2:
                raise ValueError("Each list entry must contain one image and one label")
            for name in pair:
                if Path(name).is_absolute() or ".." in Path(name).parts:
                    raise ValueError(f"List paths must be relative to data_root: {name}")
        if any(len(set(pool)) < 2 for pool in self.pools.values()):
            raise ValueError("Each class needs at least two different image/label pairs")
        self.transform = transform or (TrainingTransform() if phase == "train" else ValidationTransform())

    def __len__(self):
        return len(self.queries)

    def check_files(self):
        """显式检查清单中的文件存在性，不修改图像、标签或索引。"""
        paths = {name for pair in self.queries for name in pair}
        paths.update(name for pool in self.pools.values() for pair in pool for name in pair)
        missing = [name for name in sorted(paths) if not (self.root / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} dataset files missing, first entries: {missing[:5]}")
        return len(paths)

    def _read(self, pair):
        image = cv2.imread(str(self.root / pair[0]), cv2.IMREAD_COLOR)
        label = cv2.imread(str(self.root / pair[1]), cv2.IMREAD_GRAYSCALE)
        if image is None or label is None:
            raise FileNotFoundError(f"Cannot read image/label under {self.root}: {pair}")
        if image.shape[:2] != label.shape:
            raise ValueError(f"Image and label shapes differ: {pair}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
        return image, label

    @staticmethod
    def binary_mask(label, class_id):
        target = (label == class_id).astype(np.uint8)
        target[label == 255] = 255
        return target

    def __getitem__(self, index):
        query_pair = self.queries[index]
        image, label = self._read(query_pair)
        candidates = [int(value) for value in np.unique(label) if value in self.classes]
        if not candidates:
            raise ValueError(f"Query has no eligible foreground class: {query_pair[1]}")
        class_id = candidates[random.randint(1, len(candidates)) - 1]
        target = self.binary_mask(label, class_id)
        pool = self.pools[class_id]
        # 保留原 sampler 的随机数消耗顺序，保证固定 seed 的 episode 序列。
        random.randint(1, len(pool))
        support_pair = query_pair
        while support_pair == query_pair:
            support_pair = pool[random.randint(1, len(pool)) - 1]
        support, support_label = self._read(support_pair)
        support_mask = self.binary_mask(support_label, class_id)
        original_target = target.copy()
        image, target = self.transform(image, target)
        support, support_mask = self.transform(support, support_mask)
        if self.phase == "val":
            height, width = original_target.shape
            target = torch.full((max(height, width), max(height, width)), 255, dtype=torch.long)
            target[:height, :width] = torch.from_numpy(original_target.astype(np.int64))
        return {"query": image, "target": target, "support_images": support.unsqueeze(0),
                "support_masks": support_mask.unsqueeze(0), "class_index": self.classes.index(class_id),
                "class_id": class_id, "query_path": query_pair[0], "support_path": support_pair[0]}
