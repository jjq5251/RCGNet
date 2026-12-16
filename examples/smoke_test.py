"""CPU 合成 episode 检查；不下载权重、不读取数据集、不执行完整训练。"""

import argparse

import torch

from src.models.RCGNet import RCGNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backward", action="store_true", help="同时检查一次合成损失反向传播")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(321)
    model = RCGNet().eval()
    query = torch.randn(1, 3, 256, 256)
    support = torch.randn(1, 1, 3, 256, 256)
    mask = torch.zeros(1, 1, 256, 256, dtype=torch.long)
    mask[:, :, 64:192, 80:176] = 1
    with torch.no_grad():
        result = model(query, support, mask, return_aux=True)
    assert result["logits"].shape == (1, 2, 256, 256)
    assert result["anchors"].shape == (1, 4, 256)
    assert "priors" not in result
    assert model.decoder.merge[0].in_channels == 514
    assert result["evidence"]["R"].shape == (1, 1, 32, 32)
    assert len(result["confidences"]) == 2
    assert len(result["stages"]) == 3
    print("CPU forward: passed; logits=(1,2,256,256), anchors=4, decoder_channels=514, correction_rounds=2")
    if args.backward:
        model.train()
        target = torch.zeros(1, 256, 256, dtype=torch.long)
        target[:, 64:192, 80:176] = 1
        result = model(query, support, mask, target=target, class_ids=torch.tensor([0]))
        result["loss"].backward()
        assert all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters() if parameter.requires_grad
        )
        assert all(parameter.grad is None for parameter in model.backbone.parameters())
        assert not any(module.training for module in model.backbone.modules())
        assert set(result["foreground_memory"]) == {0}
        print("CPU backward: passed; trainable gradients finite; backbone frozen; memory updated")


if __name__ == "__main__":
    main()
