# RCGNet

**Regional Reference and Competitive Guidance Network（区域参考与竞争引导网络）**

面向遥感小样本语义分割，包含区域参考锚点 RRA、竞争引导 CEG、查询自校正 CQSC。

配置：**iSAID-5i / ResNet-50 / 1-shot / 256×256**。

## 目录

```text
RCGNet/
├── configs/             # 三折配置
├── src/
│   ├── models/          # RCGNet、RRA、CEG、CQSC、backbone
│   ├── datasets.py
│   ├── transforms.py
│   ├── losses.py
│   ├── metrics.py
│   ├── engine.py
│   └── utils.py
├── lists/               # 数据清单
├── examples/            # CPU 冒烟检查
├── train.py
├── test.py
├── requirements.txt
├── LICENSE
└── THIRD_PARTY.md
```

## 环境与数据

Python 3.10、PyTorch 2.5.1：

```bash
pip install -r requirements.txt
python -m examples.smoke_test --backward
```

[iSAID 数据](https://captain-whu.github.io/iSAID/dataset.html)按清单准备为 `data/iSAID/{train,val}/{images,semantic_png}/`。标签使用单通道类别 ID：背景 0、前景 1–15、忽略 255。

将匹配的 deep-stem ResNet-50 ImageNet 权重放到 `weights/resnet50_v2.pth`，参考 [DMNet](https://github.com/HanboBizl/DMNet#backbone-preparation)。


```bash
python train.py --config configs/isaid_1shot_split0.yaml --data-root /path/to/iSAID --device cuda:0

python test.py --config configs/isaid_1shot_split0.yaml \
  --data-root /path/to/iSAID \
  --checkpoint outputs/isaid_1shot/split0/checkpoints/best.pth \
  --foreground-memory outputs/isaid_1shot/split0/prototypes/final_foreground_memory.pth \
  --seed 510 --device cuda:0
```

split1/2 使用对应配置和输出路径。训练上限 200 轮、patience75，验证和测试各 1000 episodes；测试配同一 run 的 best 权重与实际最终前景原型库，输出 mIoU、F1、FB-IoU。验证与测试共用 val/test 数据。

来源与许可见 [THIRD_PARTY.md](THIRD_PARTY.md) 和 [LICENSE](LICENSE)。
