"""RCGNet：Regional Reference and Competitive Guidance Network。"""

from .checkpoint import convert_legacy_state_dict, load_legacy_weights
from .config import ModelConfig
from .RCGNet import RCGNet

__all__ = ["RCGNet", "ModelConfig", "convert_legacy_state_dict", "load_legacy_weights"]
