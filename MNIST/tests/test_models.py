"""Unit tests for shared tensor ops and CIGN channel/filter model forward passes."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from MNIST.CIGN_channel.model_with_channel_conditioning import CIGNWithChannelConditioning
from MNIST.CIGN_filter.discriminator_with_filter_conditioning import (
    batch_channel_wise_2d_convolution as disc_conv_reexport,
)
from MNIST.CIGN_filter.generator_with_filter_conditioning import (
    batch_channel_wise_2d_transpose_convolution as gen_tconv_reexport,
)
from MNIST.CIGN_filter.model_with_filter_conditioning import CIGNWithFilterConditioning
from common.ops import (
    apply_channel_mixer_1x1,
    batch_channel_wise_2d_convolution,
    batch_channel_wise_2d_transpose_convolution,
)


def test_apply_channel_mixer_1x1_matches_permute_linear_forward_and_backward():
    torch.manual_seed(0)
    x = torch.randn(4, 16, 7, 7, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    linear_fast = nn.Linear(16, 32)
    linear_ref = nn.Linear(16, 32)
    linear_ref.load_state_dict(linear_fast.state_dict())

    y_fast = apply_channel_mixer_1x1(x, linear_fast)
    y_ref = linear_ref(x_ref.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    assert y_fast.shape == (4, 32, 7, 7)
    assert torch.allclose(y_fast, y_ref, atol=1e-5)

    y_fast.sum().backward()
    y_ref.sum().backward()
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5)
    assert torch.allclose(linear_fast.weight.grad, linear_ref.weight.grad, atol=1e-5)
    assert torch.allclose(linear_fast.bias.grad, linear_ref.bias.grad, atol=1e-5)


def test_batch_channel_wise_2d_convolution_matches_reference_loop():
    torch.manual_seed(1)
    image = torch.randn(3, 4, 14, 14)
    kernel = torch.randn(3, 4, 4, 4)

    out = batch_channel_wise_2d_convolution(image, kernel, stride=2, padding=1)
    ref = torch.stack(
        [
            F.conv2d(
                image[b : b + 1],
                kernel[b].unsqueeze(1),
                stride=2,
                padding=1,
                groups=4,
            ).squeeze(0)
            for b in range(3)
        ],
        dim=0,
    )
    assert out.shape == (3, 4, 7, 7)
    assert torch.allclose(out, ref, atol=1e-5)
    assert disc_conv_reexport is batch_channel_wise_2d_convolution


def test_batch_channel_wise_2d_transpose_convolution_matches_reference_loop():
    torch.manual_seed(2)
    image = torch.randn(3, 4, 7, 7)
    kernel = torch.randn(3, 4, 4, 4)

    out = batch_channel_wise_2d_transpose_convolution(image, kernel, stride=2, padding=1)
    ref = torch.stack(
        [
            F.conv_transpose2d(
                image[b : b + 1],
                kernel[b].unsqueeze(1),
                stride=2,
                padding=1,
                groups=4,
            ).squeeze(0)
            for b in range(3)
        ],
        dim=0,
    )
    assert out.shape == (3, 4, 14, 14)
    assert torch.allclose(out, ref, atol=1e-5)
    assert gen_tconv_reexport is batch_channel_wise_2d_transpose_convolution


def test_batch_channel_wise_ops_raise_on_shape_mismatch():
    image = torch.randn(2, 4, 8, 8)
    bad_kernel = torch.randn(2, 3, 4, 4)
    with pytest.raises(ValueError, match="Batch and channel dimensions must match"):
        batch_channel_wise_2d_convolution(image, bad_kernel, stride=2, padding=1)
    with pytest.raises(ValueError, match="Batch and channel dimensions must match"):
        batch_channel_wise_2d_transpose_convolution(image, bad_kernel, stride=2, padding=1)


@pytest.mark.parametrize("model_cls", [CIGNWithChannelConditioning, CIGNWithFilterConditioning])
@pytest.mark.parametrize("num_classes", [10, 4])
def test_cign_models_forward_and_custom_num_classes(model_cls, num_classes):
    torch.manual_seed(3)
    model = model_cls(
        data_channels=1,
        latent_dim=8,
        intermediate_dim=16,
        embedding_dim=5,
        num_classes=num_classes,
    ).eval()

    x = torch.randn(2, 1, 28, 28)
    y = torch.randint(0, num_classes, (2,))
    out, out_label = model(x, y)

    assert out.shape == (2, 1, 28, 28)
    assert torch.equal(out_label, y)
    assert torch.all(out >= -1.0) and torch.all(out <= 1.0)


def test_filter_cign_preserves_linear_channel_mixer_checkpoint_keys():
    model = CIGNWithFilterConditioning(
        data_channels=1, latent_dim=8, intermediate_dim=16, embedding_dim=5
    )
    state_dict = model.state_dict()

    for idx in range(1, 6):
        assert f"discriminator.channel_mixer_{idx}.weight" in state_dict
        assert f"discriminator.channel_mixer_{idx}.bias" in state_dict
        assert f"generator.channel_mixer_{idx}.weight" in state_dict
        assert f"generator.channel_mixer_{idx}.bias" in state_dict
        # Must remain 2D Linear weights so existing 2024 checkpoints load cleanly
        assert state_dict[f"discriminator.channel_mixer_{idx}.weight"].ndim == 2
        assert state_dict[f"generator.channel_mixer_{idx}.weight"].ndim == 2
