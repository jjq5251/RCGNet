"""单进程训练与固定 episode 评估；无后台队列或自动重试。"""

from pathlib import Path
import time
import uuid

import torch
from torch.utils.data import DataLoader

from .datasets import ISaidEpisodes
from .metrics import SegmentationMetrics
from .models import RCGNet
from .transforms import TrainingTransform
from .utils import (atomic_json, atomic_torch, build_optimizer, check_deadline, cpu_tree,
                    load_checkpoint, load_foreground_memory, seed_everything, set_learning_rate, sha256)


def make_datasets(config):
    training = config["training"]
    return (ISaidEpisodes(config["data_root"], config["lists_root"], config["split"], "train",
                         TrainingTransform(config["image_size"], training["scale"], training["rotate"])),
            ISaidEpisodes(config["data_root"], config["lists_root"], config["split"], "val"))


def validation_loader(dataset, workers):
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=workers, pin_memory=False)


@torch.no_grad()
def evaluate(model, loader, memory, device, seed, episodes, deadline=None):
    if not 0 < episodes <= len(loader):
        raise ValueError(f"Evaluation episodes must be between 1 and {len(loader)}")
    seed_everything(seed)
    model.eval()
    metrics = SegmentationMetrics(loader.dataset.novel_classes)
    start = time.monotonic()
    for index, batch in enumerate(loader):
        if index >= episodes:
            break
        check_deadline(deadline)
        output = model(batch["query"].to(device), batch["support_images"].to(device),
                       batch["support_masks"].to(device), foreground_memory=memory, return_aux=True)
        metrics.update(output["stages"], batch["target"].to(device), int(batch["class_index"][0]))
        if (index + 1) % 100 == 0:
            print(f"EVALUATION seed={seed} episodes={index + 1}/{episodes}", flush=True)
    if metrics.episodes != episodes:
        raise RuntimeError("Evaluation loader ended before the requested episode count")
    result = metrics.result()
    result.update(seed=seed, workers=loader.num_workers, seconds=time.monotonic() - start)
    return result


def train_epoch(model, optimizer, loader, memories, device, training, epoch, deadline):
    seed_everything(training["seed"] + epoch)
    model.train()
    foreground, background = memories
    losses = torch.zeros(3, dtype=torch.float64)
    updates = 0
    start = time.monotonic()
    for step, batch in enumerate(loader, 1):
        check_deadline(deadline)
        iteration = epoch * len(loader) + step
        lr = set_learning_rate(optimizer, training, iteration, len(loader))
        output = model(batch["query"].to(device), batch["support_images"].to(device), batch["support_masks"].to(device),
                       target=batch["target"].to(device), class_ids=batch["class_index"].to(device),
                       foreground_memory=foreground, background_memory=background)
        foreground, background = output["foreground_memory"], output["background_memory"]
        loss = output["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError("Training loss is NaN or Inf")
        optimizer.zero_grad(set_to_none=True)
        # 首轮前 80% batch 只累计 prototype；LR horizon 保持 200 轮。
        if iteration >= training["prototype_warmup_fraction"] * len(loader):
            loss.backward()
            gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
            if any(gradient is None or not torch.isfinite(gradient).all() for gradient in gradients):
                raise FloatingPointError("A trainable gradient is missing, NaN or Inf")
            optimizer.step()
            updates += 1
        losses += torch.tensor([float(output["main_loss"].detach()), float(output["aux_loss"].detach()), float(loss.detach())])
        if step == 1 or step % 10 == 0 or step == len(loader):
            print(f"TRAIN epoch={epoch + 1} step={step}/{len(loader)} loss={float(loss.detach()):.6f} lr={lr:.8f}", flush=True)
    if any(set(memory) != set(range(10)) for memory in (foreground, background)):
        raise ValueError("Completed epoch did not accumulate all ten training-class prototypes")
    mean = (losses / len(loader)).tolist()
    return {"main_loss": mean[0], "aux_loss": mean[1], "loss": mean[2], "optimizer_updates": updates,
            "seconds": time.monotonic() - start}, (foreground, background)


def memory_artifact(memory, kind, run_id, split, epoch, role):
    return {"kind": kind, "run_id": run_id, "split": split, "epoch": epoch, "role": role, "memory": cpu_tree(memory)}


def run_training(config, device):
    training, evaluation = config["training"], config["evaluation"]
    folder = Path(config["output_dir"])
    if folder.exists():
        raise FileExistsError(f"Choose a new run directory: {folder}")
    deadline = time.monotonic() + training["max_hours"] * 3600
    seed_everything(training["seed"])
    if not Path(config["backbone_weights"]).is_file():
        raise FileNotFoundError(f"Provide deep-stem ImageNet weights: {config['backbone_weights']}")
    train_data, val_data = make_datasets(config)
    loader = DataLoader(train_data, batch_size=training["batch_size"], shuffle=True,
                        num_workers=training["workers"], pin_memory=device.type == "cuda", drop_last=True)
    if not len(loader) or evaluation["episodes"] > len(val_data):
        raise ValueError("Not enough training samples or validation queries for this config")
    validation = validation_loader(val_data, evaluation["workers"])
    model = RCGNet().to(device)
    pretrained = torch.load(config["backbone_weights"], map_location="cpu", weights_only=True)
    model.backbone.load_pretrained(pretrained.get("state_dict", pretrained))
    optimizer = build_optimizer(model, training)
    # 新训练始终使用新目录，避免覆盖已有结果或意外恢复旧 run。
    folder.mkdir(parents=True, exist_ok=False)
    run_id = uuid.uuid4().hex
    atomic_json(folder / "config.json", config)
    atomic_json(folder / "run.json", {"run_id": run_id, "split": config["split"], "format": "rcgnet-no-extra-priors-v1"})
    memories, history, best, best_epoch = ({}, {}), [], -1.0, 0
    try:
        for epoch in range(training["epochs"]):
            train_stats, memories = train_epoch(model, optimizer, loader, memories, device, training, epoch, deadline)
            validation_score = evaluate(model, validation, memories[0], device, evaluation["selection_seed"],
                                        evaluation["episodes"], deadline)
            improved = validation_score["miou"] > best
            if improved:
                best, best_epoch = validation_score["miou"], epoch + 1
            history.append({"epoch": epoch + 1, "train": train_stats, "validation": validation_score})
            checkpoint = {"format": "rcgnet-no-extra-priors-v1", "run_id": run_id, "split": config["split"], "epoch": epoch + 1,
                          "state_dict": cpu_tree(model.state_dict()), "optimizer": cpu_tree(optimizer.state_dict()),
                          "foreground_memory": cpu_tree(memories[0]), "background_memory": cpu_tree(memories[1]),
                          "best_miou": best, "best_epoch": best_epoch, "config": config}
            for suffix, bank, kind in (("foreground", memories[0], "foreground_memory"),
                                       ("background", memories[1], "background_memory")):
                artifact = memory_artifact(bank, kind, run_id, config["split"], epoch + 1, "last")
                atomic_torch(folder / f"prototypes/last_{suffix}_memory.pth", artifact)
                if improved:
                    atomic_torch(folder / f"prototypes/{suffix}_at_best.pth", {**artifact, "role": "best"})
            if improved:
                atomic_torch(folder / "checkpoints/best.pth", checkpoint)
            atomic_torch(folder / "checkpoints/last.pth", checkpoint)
            del checkpoint
            atomic_json(folder / "history.json", history)
            atomic_json(folder / "progress.json", {"phase": "EPOCH_SAVED", "epochs_completed": epoch + 1,
                        "best_epoch": best_epoch, "best_miou": best})
            print(f"EPOCH_SAVED epoch={epoch + 1} Final_mIoU={validation_score['miou'] * 100:.4f}% best_epoch={best_epoch}", flush=True)
            if epoch + 1 - best_epoch >= training["patience"]:
                break
        stop_epoch = len(history)
        stop_reason = "patience" if stop_epoch < training["epochs"] else "maximum_epochs"
        for suffix, bank in zip(("foreground", "background"), memories):
            atomic_torch(folder / f"prototypes/final_{suffix}_memory.pth",
                         memory_artifact(bank, f"{suffix}_memory", run_id, config["split"], stop_epoch, "final"))
        best_path = folder / "checkpoints/best.pth"
        memory_path = folder / "prototypes/final_foreground_memory.pth"
        metadata = load_checkpoint(model, best_path, config["split"])
        final_memory = load_foreground_memory(memory_path, device, config["split"], metadata)
        pairing = {"run_id": run_id, "split": config["split"], "best_epoch": best_epoch, "memory_epoch": stop_epoch,
                   "checkpoint": "checkpoints/best.pth", "checkpoint_sha256": sha256(best_path),
                   "foreground_memory": "prototypes/final_foreground_memory.pth", "memory_sha256": sha256(memory_path)}
        atomic_json(folder / "pairing.json", pairing)
        check_deadline(deadline)
        score = evaluate(model, validation, final_memory, device, evaluation["test_seed"], evaluation["episodes"], deadline)
        atomic_json(folder / "evaluation.json", score)
        result = {"status": "COMPLETED", "stop_reason": stop_reason, "epochs_completed": stop_epoch,
                  "pairing": pairing, "test_seed": evaluation["test_seed"], "test_miou": score["miou"],
                  "evaluation": score, "data_scope": "验证和报告共用 val/test，非独立测试集。"}
        atomic_json(folder / "result.json", result)
        atomic_json(folder / "progress.json", {"phase": "DONE", "epochs_completed": stop_epoch, "best_epoch": best_epoch})
        print(f"DONE split={config['split']} seed={evaluation['test_seed']} Final_mIoU={score['miou'] * 100:.4f}%", flush=True)
        return result
    except BaseException as error:
        atomic_json(folder / "failure.json", {"error": type(error).__name__, "message": str(error),
                    "complete_epochs": len(history), "automatic_retry": False})
        raise
