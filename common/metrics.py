"""In-memory multi-scale Fréchet Inception Distance (FID) utilities using pytorch-fid."""

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from pytorch_fid.inception import InceptionV3
from scipy import linalg
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_FID_DIMS: Tuple[int, ...] = (64, 192, 768)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve ``auto`` to CUDA, Apple Silicon MPS, or CPU."""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_inception_rgb(
    images: torch.Tensor,
    value_range: Tuple[float, float] = (-1.0, 1.0),
    quantize_uint8: bool = True,
) -> torch.Tensor:
    """Convert ``(B, C, H, W)`` tensors to ``[0, 1]`` 3-channel RGB matching PIL/pytorch-fid.

    Args:
        images: Image batch with 1 or 3 channels in ``value_range``.
        value_range: Input ``(min, max)`` range (defaults to ``(-1, 1)``).
        quantize_uint8: If ``True``, round to 8-bit grid ``round(x * 255) / 255``
            to match ``pytorch-fid``'s disk PNG loader without writing files.

    Returns:
        Float32 tensor of shape ``(B, 3, H, W)`` valued in ``[0, 1]``.
    """
    vmin, vmax = value_range
    scaled = ((images.float().clamp(vmin, vmax) - vmin) / (vmax - vmin)).clamp(0.0, 1.0)
    if quantize_uint8:
        scaled = torch.round(scaled * 255.0) / 255.0
    if scaled.shape[1] == 1:
        scaled = scaled.repeat(1, 3, 1, 1)
    elif scaled.shape[1] != 3:
        raise ValueError(f"Expected 1 or 3 image channels, got {scaled.shape[1]}.")
    return scaled


def build_inception_extractor(
    dims: Sequence[int] = DEFAULT_FID_DIMS,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Build a single ``InceptionV3`` model returning features for all requested ``dims``."""
    block_idxs = []
    for dim in dims:
        if dim not in InceptionV3.BLOCK_INDEX_BY_DIM:
            valid = sorted(InceptionV3.BLOCK_INDEX_BY_DIM.keys())
            raise ValueError(f"Unsupported FID dim {dim}; expected one of {valid}.")
        block_idxs.append(InceptionV3.BLOCK_INDEX_BY_DIM[dim])

    model = InceptionV3(output_blocks=block_idxs)
    if device is not None:
        model = model.to(device)
    model.eval()
    return model


@torch.no_grad()
def extract_multiscale_activations(
    image_batches: Iterable[torch.Tensor],
    feature_extractor: nn.Module,
    dims: Sequence[int] = DEFAULT_FID_DIMS,
    device: Optional[torch.device] = None,
    value_range: Tuple[float, float] = (-1.0, 1.0),
    quantize_uint8: bool = True,
) -> Dict[int, np.ndarray]:
    """Extract pooled feature arrays for each dimension in ``dims`` in one pass.

    Args:
        image_batches: Iterable yielding ``(B, C, H, W)`` image tensors.
        feature_extractor: Callable returning a list/tuple of feature tensors
            aligned with ``dims`` (e.g. from :func:`build_inception_extractor`).
        dims: Feature dimensions corresponding to the extractor outputs.
        device: Device to run ``feature_extractor`` on.
        value_range: Input value range passed to :func:`to_inception_rgb`.
        quantize_uint8: Match 8-bit PNG quantization.

    Returns:
        Mapping ``dim -> np.ndarray`` of shape ``(N, dim)``.
    """
    target_device = (
        next(feature_extractor.parameters()).device
        if device is None and any(True for _ in feature_extractor.parameters())
        else (device if device is not None else torch.device("cpu"))
    )
    feature_extractor.eval()

    buckets: Dict[int, List[np.ndarray]] = {dim: [] for dim in dims}
    for batch in image_batches:
        rgb = to_inception_rgb(
            batch, value_range=value_range, quantize_uint8=quantize_uint8
        ).to(target_device)
        outputs = feature_extractor(rgb)
        if not isinstance(outputs, (list, tuple)):
            outputs = [outputs]
        if len(outputs) != len(dims):
            raise ValueError(
                f"Feature extractor returned {len(outputs)} tensors, expected {len(dims)}."
            )
        for dim, feat in zip(dims, outputs):
            if feat.ndim == 4 and (feat.shape[2] != 1 or feat.shape[3] != 1):
                feat = F.adaptive_avg_pool2d(feat, output_size=(1, 1))
            pooled = feat.flatten(1).detach().cpu().numpy()
            buckets[dim].append(pooled)

    return {dim: np.concatenate(parts, axis=0) for dim, parts in buckets.items()}


def compute_activation_stats(activations: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sample mean and covariance matching ``pytorch-fid``."""
    mu = np.mean(activations, axis=0)
    sigma = np.cov(activations, rowvar=False)
    return mu, sigma


def calculate_frechet_distance(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute Fréchet distance between two Gaussians (SciPy 1.18+ compatible).

    Equivalent to ``pytorch_fid.fid_score.calculate_frechet_distance`` without
    passing the removed ``disp=False`` keyword argument to ``scipy.linalg.sqrtm``.
    """
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    if mu1.shape != mu2.shape:
        raise ValueError(f"Mean shapes do not match: {mu1.shape} vs {mu2.shape}.")
    if sigma1.shape != sigma2.shape:
        raise ValueError(
            f"Covariance shapes do not match: {sigma1.shape} vs {sigma2.shape}."
        )

    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            max_imag = float(np.max(np.abs(covmean.imag)))
            raise ValueError(f"Imaginary component {max_imag}")
        covmean = covmean.real

    tr_covmean = np.trace(covmean)
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * tr_covmean)


def compute_fid_from_activations(
    real_acts: np.ndarray, fake_acts: np.ndarray
) -> float:
    """Compute scalar Fréchet distance between two activation matrices."""
    mu_real, sigma_real = compute_activation_stats(real_acts)
    mu_fake, sigma_fake = compute_activation_stats(fake_acts)
    return calculate_frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)


def compute_multiscale_fid(
    real_acts_by_dim: Dict[int, np.ndarray],
    fake_acts_by_dim: Dict[int, np.ndarray],
    dims: Sequence[int] = DEFAULT_FID_DIMS,
) -> Dict[str, float]:
    """Compute ``FID_{dim}`` for each requested dimension."""
    return {
        f"FID_{dim}": compute_fid_from_activations(
            real_acts_by_dim[dim], fake_acts_by_dim[dim]
        )
        for dim in dims
    }


def summarize_per_class_fid(
    per_class_fids: Dict[int, Dict[str, float]],
    dims: Sequence[int] = DEFAULT_FID_DIMS,
) -> Dict[str, Dict[str, float]]:
    """Aggregate per-class FID scores into mean, min, and max (WCFID)."""
    summary: Dict[str, Dict[str, float]] = {}
    for dim in dims:
        key = f"FID_{dim}"
        values = [scores[key] for scores in per_class_fids.values()]
        summary[key] = {
            "mean": float(np.mean(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    return summary
