"""固定 episode 的三阶段评估；显式指定 best 权重与最终前景记忆。"""

import argparse
import json
from pathlib import Path

import torch

from src.datasets import ISaidEpisodes
from src.engine import evaluate, validation_loader
from src.models import RCGNet
from src.utils import (atomic_json, load_checkpoint, load_config, load_foreground_memory,
                       prepare_runtime, project_path, sha256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(project_path("configs/isaid_1shot_split0.yaml")))
    parser.add_argument("--checkpoint", help="同一 run 的 best.pth")
    parser.add_argument("--foreground-memory", help="该 run 实际停止完整轮的最终前景记忆")
    parser.add_argument("--data-root")
    parser.add_argument("--lists-root")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, help="测试随机种子，默认 510")
    parser.add_argument("--episodes", type=int, help="默认 1000 个 episode")
    parser.add_argument("--output", help="结果 JSON 文件；已存在时拒绝覆盖")
    parser.add_argument("--legacy-checkpoint", action="store_true", help="读取可信的历史 PriorPP 完整 checkpoint 和裸最终库")
    parser.add_argument("--check-config", action="store_true", help="只检查配置，不加载模型或数据")
    args = parser.parse_args()
    config = load_config(args.config, data_root=args.data_root, lists_root=args.lists_root)
    if args.check_config:
        print(json.dumps(config, indent=2, ensure_ascii=False))
        return
    if not args.checkpoint or not args.foreground_memory:
        parser.error("--checkpoint and --foreground-memory are both required")
    seed = config["evaluation"]["test_seed"] if args.seed is None else args.seed
    if not 0 <= seed < 2**32:
        parser.error("--seed must be an integer in [0, 2**32)")
    output = Path(args.output) if args.output else project_path(f"outputs/evaluations/split{config['split']}_seed{seed}.json")
    if output.exists():
        raise FileExistsError(f"Choose a new output file: {output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; install a matching PyTorch build or use --device cpu")
    prepare_runtime()
    dataset = ISaidEpisodes(config["data_root"], config["lists_root"], config["split"], "val")
    loader = validation_loader(dataset, config["evaluation"]["workers"])
    model = RCGNet().to(device)
    metadata = load_checkpoint(model, args.checkpoint, config["split"], args.legacy_checkpoint)
    memory = load_foreground_memory(args.foreground_memory, device, config["split"], metadata, args.legacy_checkpoint)
    episodes = config["evaluation"]["episodes"] if args.episodes is None else args.episodes
    score = evaluate(model, loader, memory, device, seed, episodes)
    report = {"split": config["split"], "checkpoint": str(Path(args.checkpoint).resolve()),
              "checkpoint_sha256": sha256(args.checkpoint), "foreground_memory": str(Path(args.foreground_memory).resolve()),
              "foreground_memory_sha256": sha256(args.foreground_memory), "checkpoint_metadata": metadata,
              "legacy_pairing_requires_same_run": args.legacy_checkpoint, "test_seed": seed, "evaluation": score,
              "metric_unit": "fraction", "data_scope": "验证和报告共用 val/test，非独立测试集。"}
    atomic_json(output, report)
    final = score["stages"]["round2"]
    print(f"split={config['split']} seed={seed} Final_mIoU={final['miou'] * 100:.4f}% mean_F1={final['mean_f1'] * 100:.4f}%")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
