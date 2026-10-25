"""RCGNet / iSAID-5i 从头训练入口。"""

import argparse
import json

import torch

from src.engine import make_datasets, run_training
from src.utils import load_config, prepare_runtime, project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(project_path("configs/isaid_1shot_split0.yaml")))
    parser.add_argument("--device", default="cuda:0", help="cuda:0 或 cpu")
    parser.add_argument("--data-root", help="iSAID 数据根目录，下面应有 train/ 与 val/")
    parser.add_argument("--lists-root", help="替换随仓库提供的三折清单目录")
    parser.add_argument("--output-dir", help="新 run 的输出目录；已存在时拒绝覆盖")
    parser.add_argument("--backbone-weights", help="匹配的 deep-stem ImageNet backbone 权重")
    parser.add_argument("--check-config", action="store_true", help="只检查配置，不读取数据或训练")
    parser.add_argument("--check-data", action="store_true", help="只检查 train/val 清单文件存在性，不训练")
    args = parser.parse_args()
    config = load_config(args.config, data_root=args.data_root, lists_root=args.lists_root, output_dir=args.output_dir)
    if args.backbone_weights:
        config["backbone_weights"] = str(project_path(args.backbone_weights))
    if args.check_config:
        print(json.dumps(config, indent=2, ensure_ascii=False))
        return
    prepare_runtime()
    if args.check_data:
        for dataset in make_datasets(config):
            print(json.dumps({"phase": dataset.phase, "queries": len(dataset), "classes": dataset.classes,
                              "files_checked": dataset.check_files()}, ensure_ascii=False))
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; install a matching PyTorch build or use --device cpu")
    run_training(config, device)


if __name__ == "__main__":
    main()
