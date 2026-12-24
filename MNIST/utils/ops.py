"""Optimized tensor operations shared across CIGN architectures."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def batch_channel_wise_2d_convolution(
    image: torch.Tensor,
    kernel: torch.Tensor,
    stride: int,
    padding: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply per-sample, per-channel 2D cross-correlation.

    Args:
        image: Input tensor of shape ``(B, C, H, W)``.
        kernel: Filter tensor of shape ``(B, C, h, w)``.
        stride: Convolution stride.
        padding: Convolution padding.
        bias: Optional bias tensor of shape ``(B * C,)``.

    Returns:
        Output tensor of shape ``(B, C, H_out, W_out)``.
    """
    if image.shape[:2] != kernel.shape[:2]:
        raise ValueError(
            f"Batch and channel dimensions must match, got image {tuple(image.shape[:2])} "
            f"and kernel {tuple(kernel.shape[:2])}."
        )

    batch_size, channels, height, width = image.shape
    _, _, kernel_h, kernel_w = kernel.shape

    result = F.conv2d(
        image.reshape(1, batch_size * channels, height, width),
        kernel.reshape(batch_size * channels, 1, kernel_h, kernel_w),
        stride=stride,
        padding=padding,
        bias=bias,
        groups=batch_size * channels,
    )
    return result.reshape(batch_size, channels, result.shape[2], result.shape[3])


def batch_channel_wise_2d_transpose_convolution(
    image: torch.Tensor,
    kernel: torch.Tensor,
    stride: int,
    padding: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply per-sample, per-channel 2D transposed cross-correlation.

    Args:
        image: Input tensor of shape ``(B, C, H, W)``.
        kernel: Filter tensor of shape ``(B, C, h, w)``.
        stride: Transposed convolution stride.
        padding: Transposed convolution padding.
        bias: Optional bias tensor of shape ``(B * C,)``.

    Returns:
        Output tensor of shape ``(B, C, H_out, W_out)``.
    """
    if image.shape[:2] != kernel.shape[:2]:
        raise ValueError(
            f"Batch and channel dimensions must match, got image {tuple(image.shape[:2])} "
            f"and kernel {tuple(kernel.shape[:2])}."
        )

    batch_size, channels, height, width = image.shape
    _, _, kernel_h, kernel_w = kernel.shape

    result = F.conv_transpose2d(
        image.reshape(1, batch_size * channels, height, width),
        kernel.reshape(batch_size * channels, 1, kernel_h, kernel_w),
        stride=stride,
        padding=padding,
        bias=bias,
        groups=batch_size * channels,
    )
    return result.reshape(batch_size, channels, result.shape[2], result.shape[3])


def apply_channel_mixer_1x1(x: torch.Tensor, linear: nn.Linear) -> torch.Tensor:
    """Apply a channel-wise ``nn.Linear`` layer in NCHW layout via 1x1 convolution.

    Mathematically identical to ``linear(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)``,
    avoiding both memory-layout permutations while keeping ``nn.Linear`` state_dict
    compatibility with existing checkpoints.

    Args:
        x: Input feature map of shape ``(B, C_in, H, W)``.
        linear: Channel mixing layer mapping ``C_in -> C_out``.

    Returns:
        Output feature map of shape ``(B, C_out, H, W)``.
    """
    weight = linear.weight.unsqueeze(-1).unsqueeze(-1)
    return F.conv2d(x, weight, linear.bias)
