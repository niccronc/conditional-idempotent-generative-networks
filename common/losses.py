"""Differentiable SSIM and combined L1+SSIM image losses wrapping torchmetrics."""

from typing import Literal, Tuple, Union

import torch
import torch.nn as nn
from torchmetrics.functional.image import structural_similarity_index_measure

DataRange = Union[float, Tuple[float, float]]
VALID_CRITERIA: Tuple[str, ...] = ("l1", "ssim", "l1_ssim")


def _parse_data_range(data_range: DataRange) -> Tuple[float, float]:
    """Return ``(offset, span)`` so inputs are shifted to non-negative ``[0, span]``.

    Wang et al. (2004) defines SSIM on non-negative intensities ``[0, L]``.
    Passing signed ``[-1, 1]`` tensors directly allows opposite-sign patch means
    to yield a negative luminance term that cancels a negative covariance term
    (``(-1) * (-1) = +1``), falsely assigning high SSIM to photo-negative images.
    Passing a ``(min_val, max_val)`` tuple shifts inputs by ``-min_val`` into
    ``[0, max_val - min_val]`` before computing SSIM; passing a positive scalar
    ``L`` assumes inputs already lie in ``[0, L]``.
    """
    if isinstance(data_range, tuple):
        if len(data_range) != 2:
            raise ValueError(
                f"data_range tuple must have length 2 (min, max), got {data_range!r}."
            )
        vmin, vmax = float(data_range[0]), float(data_range[1])
        if vmax <= vmin:
            raise ValueError(
                f"data_range must satisfy max > min, got {data_range!r}."
            )
        return vmin, vmax - vmin
    span = float(data_range)
    if span <= 0.0:
        raise ValueError(f"data_range must be > 0, got {data_range}.")
    return 0.0, span


def _validate_image_tensors(pred: torch.Tensor, target: torch.Tensor) -> None:
    if pred.ndim != 4 or target.ndim != 4:
        raise ValueError(
            "Expected 4D (B, C, H, W) image tensors, "
            f"got pred.shape={tuple(pred.shape)} and target.shape={tuple(target.shape)}."
        )
    if pred.shape != target.shape:
        raise ValueError(
            "pred and target must have identical shapes, "
            f"got pred.shape={tuple(pred.shape)} and target.shape={tuple(target.shape)}."
        )


def _to_stable_float(
    pred: torch.Tensor, target: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Promote half-precision tensors to float32 for variance-subtraction stability."""
    if pred.dtype in (torch.float16, torch.bfloat16) or target.dtype in (
        torch.float16,
        torch.bfloat16,
    ):
        return pred.float(), target.float()
    if pred.dtype != target.dtype:
        return pred, target.to(pred.dtype)
    return pred, target


class SSIMLoss(nn.Module):
    """Differentiable Structural Similarity loss ``1 - SSIM``.

    Wraps :func:`torchmetrics.functional.image.structural_similarity_index_measure`
    using a Gaussian window (``k1=0.01``, ``k2=0.03``). Defaults to
    ``data_range=(-1.0, 1.0)`` to match the repository's ``[-1, 1]`` normalized
    image tensors, shifting them to non-negative ``[0, 2]`` internally so the
    SSIM luminance term stays non-negative (preventing the ``(-1) * (-1) = +1``
    sign-flip artifact on photo-negative images).
    """

    def __init__(
        self,
        data_range: DataRange = (-1.0, 1.0),
        sigma: float = 1.5,
        reduction: Literal["mean", "none"] = "mean",
    ) -> None:
        super().__init__()
        self._offset, self._span = _parse_data_range(data_range)
        if sigma <= 0.0:
            raise ValueError(f"sigma must be > 0, got {sigma}.")
        if reduction not in ("mean", "none"):
            raise ValueError(
                f"reduction must be 'mean' or 'none', got {reduction!r}."
            )
        self.data_range = data_range
        self.sigma = float(sigma)
        self.reduction = reduction

    def per_sample(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Compute per-sample ``1 - SSIM`` loss of shape ``(B,)``."""
        _validate_image_tensors(pred, target)
        pred_f, target_f = _to_stable_float(pred, target)
        if self._offset != 0.0:
            pred_f = pred_f - self._offset
            target_f = target_f - self._offset
        ssim_vals = structural_similarity_index_measure(
            pred_f,
            target_f,
            gaussian_kernel=True,
            sigma=self.sigma,
            reduction="none",
            data_range=self._span,
            k1=0.01,
            k2=0.03,
        )
        return (1.0 - ssim_vals.reshape(pred.shape[0])).clamp_min(0.0)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        losses = self.per_sample(pred, target)
        return losses.mean() if self.reduction == "mean" else losses


class L1SSIMLoss(nn.Module):
    """Weighted combination ``(1 - ssim_weight) * L1 + ssim_weight * (1 - SSIM)``.

    Pairs pixelwise L1 (anchoring global color/brightness) with SSIM (penalizing
    local contrast and structural blur). Setting ``ssim_weight=0.0`` reduces to
    pure L1; ``ssim_weight=1.0`` reduces to pure :class:`SSIMLoss`.
    """

    def __init__(
        self,
        ssim_weight: float = 0.5,
        data_range: DataRange = (-1.0, 1.0),
        sigma: float = 1.5,
        reduction: Literal["mean", "none"] = "mean",
    ) -> None:
        super().__init__()
        if not (0.0 <= ssim_weight <= 1.0):
            raise ValueError(
                f"ssim_weight must be in [0, 1], got {ssim_weight}."
            )
        if reduction not in ("mean", "none"):
            raise ValueError(
                f"reduction must be 'mean' or 'none', got {reduction!r}."
            )
        self.ssim_weight = float(ssim_weight)
        self.data_range = data_range
        self.sigma = float(sigma)
        self.reduction = reduction
        self.ssim_loss = SSIMLoss(
            data_range=data_range,
            sigma=sigma,
            reduction="none",
        )

    def per_sample(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Compute per-sample weighted ``L1 + SSIM`` loss of shape ``(B,)``."""
        _validate_image_tensors(pred, target)
        if self.ssim_weight == 1.0:
            return self.ssim_loss.per_sample(pred, target)

        pred_f, target_f = _to_stable_float(pred, target)
        l1_per_sample = (pred_f - target_f).abs().flatten(1).mean(dim=1)
        if self.ssim_weight == 0.0:
            return l1_per_sample

        ssim_per_sample = self.ssim_loss.per_sample(pred, target)
        return (1.0 - self.ssim_weight) * l1_per_sample + self.ssim_weight * ssim_per_sample

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        losses = self.per_sample(pred, target)
        return losses.mean() if self.reduction == "mean" else losses


def build_criterion(
    criterion: str = "l1",
    ssim_weight: float = 0.5,
    ssim_sigma: float = 1.5,
    data_range: DataRange = (-1.0, 1.0),
) -> nn.Module:
    """Build a loss criterion module from config string name."""
    if criterion == "l1":
        return nn.L1Loss()
    if criterion == "ssim":
        return SSIMLoss(data_range=data_range, sigma=ssim_sigma)
    if criterion == "l1_ssim":
        return L1SSIMLoss(
            ssim_weight=ssim_weight,
            data_range=data_range,
            sigma=ssim_sigma,
        )
    raise ValueError(
        f"criterion must be one of {VALID_CRITERIA}, got {criterion!r}."
    )
