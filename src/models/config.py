"""完整 RCGNet / ResNet-50 / 1-shot 模型实际使用的配置。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    grid_size: int = 2
    competition_temperature: float = 0.2
    anchor_temperature: float = 0.2
    known_temperature: float = 0.15
    source_temperature: float = 0.15
    alpha_init: float = 0.5
    hard_background_ratio: float = 0.3
    calibration_weight: float = 0.5
    correction_evidence_weight: float = 2.0
    correction_residual_weight: float = 0.3
    prior_beta: float = 0.5
    prior_feature_size: tuple[int, int] = (32, 32)
    ignore_label: int = 255

    def __post_init__(self):
        if self.grid_size != 2:
            raise ValueError("This release uses a 2x2 regional anchor grid")
        temperatures = (
            self.competition_temperature, self.anchor_temperature,
            self.known_temperature, self.source_temperature,
        )
        if not all(value > 0 for value in temperatures):
            raise ValueError("Temperatures must be positive")
        if not 0 < self.alpha_init < 1:
            raise ValueError("alpha_init must be in (0, 1)")
        if not 0 < self.hard_background_ratio <= 1:
            raise ValueError("hard_background_ratio must be in (0, 1]")
        if self.prior_beta != 0.5:
            raise ValueError("The complete RCGNet model uses prior_beta=0.5")
        if tuple(self.prior_feature_size) != (32, 32):
            raise ValueError("This release uses the 32x32 prior grid for 256x256 images")
