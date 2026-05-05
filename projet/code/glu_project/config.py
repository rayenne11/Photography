from dataclasses import dataclass

from .constants import EPS


@dataclass
class GLUConfig:
    scale: int = 8
    window_size: int = 3
    epsilon: float = EPS
    optimize_downsampling: bool = False
    error_threshold: float = 30.0 / 255.0
    max_downsample_iterations: int = 3
    verbose: bool = True


@dataclass
class OperatorConfig:
    mode: str = "unsharp"
    unsharp_sigma: float = 1.2
    unsharp_amount: float = 1.5
    l0_lambda: float = 0.02
    l0_kappa: float = 2.0
    l0_beta_max: float = 1e5


@dataclass
class Metrics:
    psnr: float
    ssim: float