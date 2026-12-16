"""配置、随机种子、学习率和原子产物读写。"""

import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
import yaml

from .models import load_legacy_weights

ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def load_config(path, *, data_root=None, lists_root=None, output_dir=None):
    config = yaml.safe_load(Path(path).read_text())
    expected = {"dataset", "split", "shot", "image_size", "backbone", "data_root", "lists_root",
                "backbone_weights", "output_dir", "training", "evaluation"}
    if not isinstance(config, dict) or set(config) != expected:
        raise ValueError(f"Config must define exactly these top-level keys: {sorted(expected)}")
    if (config["dataset"], config["backbone"], config["shot"], config["image_size"]) != ("iSAID", "resnet50", 1, 256):
        raise ValueError("This release supports iSAID / ResNet-50 / 1-shot / 256x256")
    if config["split"] not in (0, 1, 2):
        raise ValueError("split must be 0, 1 or 2")
    training, evaluation = config["training"], config["evaluation"]
    required_train = {"seed", "epochs", "lr_horizon", "patience", "batch_size", "workers", "base_lr",
                      "lr_multiplier", "power", "momentum", "weight_decay", "prototype_warmup_fraction",
                      "scale", "rotate", "max_hours"}
    if not isinstance(training, dict) or set(training) != required_train:
        raise ValueError(f"training must define exactly: {sorted(required_train)}")
    if not isinstance(evaluation, dict) or set(evaluation) != {"selection_seed", "test_seed", "episodes", "workers"}:
        raise ValueError("evaluation requires selection_seed, test_seed, episodes and workers")
    for name in ("epochs", "lr_horizon", "patience", "batch_size"):
        if type(training[name]) is not int or training[name] < 1:
            raise ValueError(f"training.{name} must be a positive integer")
    for name, value in (("training.workers", training["workers"]), ("evaluation.workers", evaluation["workers"])):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if training["epochs"] > training["lr_horizon"] or training["lr_horizon"] > 200:
        raise ValueError("epochs must be <= lr_horizon <= 200")
    for name in ("base_lr", "lr_multiplier", "power", "max_hours"):
        if not math.isfinite(training[name]) or training[name] <= 0:
            raise ValueError(f"training.{name} must be positive and finite")
    if not 0 <= training["prototype_warmup_fraction"] <= 1:
        raise ValueError("prototype_warmup_fraction must be in [0, 1]")
    if not 0 <= training["momentum"] < 1 or training["weight_decay"] < 0:
        raise ValueError("Invalid SGD momentum or weight_decay")
    if not 0 < training["scale"][0] < training["scale"][1] or not training["rotate"][0] < training["rotate"][1]:
        raise ValueError("scale and rotate must be increasing ranges; scale must be positive")
    seed_values = [training["seed"], evaluation["selection_seed"], evaluation["test_seed"]]
    if any(type(value) is not int or not 0 <= value < 2**32 for value in seed_values):
        raise ValueError("Seeds must be integers in [0, 2**32)")
    if type(evaluation["episodes"]) is not int or evaluation["episodes"] < 1:
        raise ValueError("evaluation.episodes must be a positive integer")
    for key, override in (("data_root", data_root), ("lists_root", lists_root), ("output_dir", output_dir)):
        if override is not None:
            config[key] = override
    for key in ("data_root", "lists_root", "backbone_weights", "output_dir"):
        config[key] = str(project_path(config[key]))
    return config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_runtime():
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    torch.backends.cuda.matmul.allow_tf32 = False


def build_optimizer(model, training):
    modules = ("query_projection", "support_projection", "decoder.merge", "decoder.refine_before_aspp",
               "decoder.reduce", "decoder.refine_after_aspp", "decoder.aspp", "decoder.classifier",
               "ceg")
    groups = [{"params": list(model.get_submodule(name).parameters())} for name in modules]
    parameters = [parameter for group in groups for parameter in group["params"]]
    if len({id(parameter) for parameter in parameters}) != len(parameters):
        raise ValueError("Optimizer groups contain duplicate parameters")
    if {id(p) for p in parameters} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("Optimizer groups must cover every trainable parameter exactly once")
    return torch.optim.SGD(groups, lr=training["base_lr"], momentum=training["momentum"],
                           weight_decay=training["weight_decay"])


def set_learning_rate(optimizer, training, iteration, steps_per_epoch):
    horizon = training["lr_horizon"] * steps_per_epoch
    if not 1 <= iteration <= horizon:
        raise ValueError("Iteration is outside the configured LR horizon")
    # 原 index_split=-1：全部有效参数组均为 10 × base_lr。
    value = training["base_lr"] * training["lr_multiplier"] * (1 - iteration / horizon) ** training["power"]
    for group in optimizer.param_groups:
        group["lr"] = value
    return value


def check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Runtime budget exhausted; only completed epochs are retained")


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(item) for item in value)
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_checkpoint(model, path, split, legacy=False):
    """legacy=True 仅用于可信的自有历史 pickle checkpoint。"""
    checkpoint = torch.load(path, map_location="cpu", weights_only=not legacy)
    if legacy:
        if "split" in checkpoint and checkpoint["split"] != split:
            raise ValueError("Legacy checkpoint belongs to a different split")
        load_legacy_weights(model, checkpoint)
        return {"legacy": True, "split": split, "epoch": checkpoint.get("epoch")}
    if checkpoint.get("format") != "rcgnet-no-extra-priors-v1" or checkpoint.get("split") != split:
        raise ValueError("Expected a native rcgnet-no-extra-priors-v1 checkpoint for this split")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return {key: checkpoint[key] for key in ("run_id", "split", "epoch")}


def load_foreground_memory(path, device, split, checkpoint, legacy=False):
    value = torch.load(path, map_location="cpu", weights_only=True)
    if legacy:
        memory = value
    else:
        if (value.get("kind"), value.get("split"), value.get("run_id")) != ("foreground_memory", split, checkpoint["run_id"]):
            raise ValueError("Foreground memory and checkpoint must come from the same run and split")
        if value.get("role") != "final":
            raise ValueError("Evaluation requires the final memory, not a best-epoch or in-progress memory")
        if value["epoch"] < checkpoint["epoch"]:
            raise ValueError("Foreground memory predates the selected checkpoint")
        memory = value["memory"]
    if set(memory) != set(range(10)):
        raise ValueError("Foreground memory must contain all ten fold-local training classes (0..9)")
    if any(not torch.is_tensor(item) or item.shape != (1, 2048) or not torch.isfinite(item).all() for item in memory.values()):
        raise ValueError("Each memory entry must be a finite [1,2048] tensor")
    return {key: item.to(device) for key, item in memory.items()}
