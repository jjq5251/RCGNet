"""将历史完整 PriorPP state_dict 映射到 RCGNet 的模块命名。"""

from collections import OrderedDict


# 仅移除已确认未参与完整 PriorPP 前向的八个历史张量。
UNUSED_LEGACY_KEYS = frozenset({
    "coatten_linear.weight", "coatten_linear_channel.weight", "fuse_conv.weight",
    "extra_gate.weight", "afha1", "afha2", "beta1", "beta2",
})
PREFIX_MAP = {
    **{f"layer{index}": f"backbone.layer{index}" for index in range(5)},
    "down_query": "query_projection", "down_supp": "support_projection",
    "init_merge": "decoder.merge", "beta_conv": "decoder.refine_before_aspp",
    "ASPP": "decoder.aspp", "res1": "decoder.reduce",
    "res2": "decoder.refine_after_aspp", "cls": "decoder.classifier",
    "cri": "ceg", "prior_bank": "prior_bank", "prior_adapter": "prior_adapter",
}


def convert_legacy_state_dict(state_dict):
    """只重命名与移除明确列出的闲置张量；未知键报错，不做宽松加载。"""
    converted = OrderedDict()
    for name, tensor in state_dict.items():
        name = name.removeprefix("module.")
        if name in UNUSED_LEGACY_KEYS:
            continue
        prefix, separator, suffix = name.partition(".")
        if prefix not in PREFIX_MAP:
            raise ValueError(f"Unexpected legacy parameter: {name}")
        name = PREFIX_MAP[prefix] + separator + suffix
        if name in converted:
            raise ValueError(f"Duplicate converted parameter: {name}")
        converted[name] = tensor
    return converted


def load_legacy_weights(model, checkpoint):
    """接收已经读入的历史 checkpoint 或裸 state_dict，严格加载全部有效权重。"""
    state_dict = checkpoint.get("state_dict", checkpoint)
    return model.load_state_dict(convert_legacy_state_dict(state_dict), strict=True)
