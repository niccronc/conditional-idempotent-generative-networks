"""Picklable tensor transforms shared across datasets."""

from typing import Optional, Tuple

import torch


class RescaleToMinusOneOne:
    """Rescale tensor values from ``[0, 1]`` to ``[-1, 1]`` (multiprocessing-safe)."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x - 0.5) * 2.0


class AddGaussianNoise:
    """Add i.i.d. Gaussian noise and optionally clamp to ``clamp_range``."""

    def __init__(
        self,
        std: float = 0.15,
        clamp_range: Optional[Tuple[float, float]] = (-1.0, 1.0),
    ):
        self.std = std
        self.clamp_range = clamp_range

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.std <= 0.0:
            return x
        noisy = x + torch.randn_like(x) * self.std
        if self.clamp_range is not None:
            noisy = noisy.clamp(min=self.clamp_range[0], max=self.clamp_range[1])
        return noisy
