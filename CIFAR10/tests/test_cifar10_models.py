"""Unit tests for CIFAR-10 (32x32 RGB) Vanilla IGN, Channel CIGN, and Filter CIGN models."""

import pytest
import torch

from CIFAR10.CIGN_channel.model_with_channel_conditioning import (
    CIGNWithChannelConditioning,
)
from CIFAR10.CIGN_filter.model_with_filter_conditioning import (
    CIGNWithFilterConditioning,
)
from CIFAR10.IGN_vanilla.model import VanillaIGN
from CIFAR10.IGN_vanilla.resnet import ResNetVanillaIGN
from common.training import sync_frozen_model


def test_vanilla_ign_cifar10_forward_shapes_and_bounds():
    torch.manual_seed(0)
    model = VanillaIGN(data_channels=3, latent_dim=16, intermediate_dim=32, dropout_prob=0.15).eval()
    x = torch.randn(4, 3, 32, 32)
    out = model(x)

    assert out.shape == (4, 3, 32, 32)
    assert torch.all(out >= -1.0) and torch.all(out <= 1.0)


@pytest.mark.parametrize(
    "model_cls",
    [CIGNWithChannelConditioning, CIGNWithFilterConditioning],
)
@pytest.mark.parametrize("num_classes", [10, 4])
def test_cign_cifar10_forward_shapes_bounds_and_num_classes(model_cls, num_classes):
    torch.manual_seed(0)
    model = model_cls(
        data_channels=3,
        latent_dim=16,
        intermediate_dim=32,
        embedding_dim=8,
        dropout_prob=0.15,
        num_classes=num_classes,
    ).eval()
    x = torch.randn(4, 3, 32, 32)
    y = torch.arange(4) % num_classes
    out, out_y = model(x, y)

    assert out.shape == (4, 3, 32, 32)
    assert torch.equal(out_y, y)
    assert torch.all(out >= -1.0) and torch.all(out <= 1.0)


def test_cifar10_parameter_counts_scale_and_preserve_filter_efficiency():
    vanilla_96 = VanillaIGN(latent_dim=96, intermediate_dim=512)
    channel_96 = CIGNWithChannelConditioning(latent_dim=96, intermediate_dim=512, embedding_dim=32)
    filter_96 = CIGNWithFilterConditioning(latent_dim=96, intermediate_dim=512, embedding_dim=32)
    channel_128 = CIGNWithChannelConditioning(latent_dim=128, intermediate_dim=512, embedding_dim=32)

    p_v96 = sum(p.numel() for p in vanilla_96.parameters())
    p_c96 = sum(p.numel() for p in channel_96.parameters())
    p_f96 = sum(p.numel() for p in filter_96.parameters())
    p_c128 = sum(p.numel() for p in channel_128.parameters())

    # Recommended (96, 512, 32): ~15.6M Vanilla, ~15.7M Channel, ~2.8M Filter
    assert 15_000_000 < p_v96 < 16_000_000
    assert 15_000_000 < p_c96 < 16_200_000
    assert 2_500_000 < p_f96 < 3_200_000
    # Larger (128, 512, 32): ~26.4M Channel
    assert 25_500_000 < p_c128 < 27_500_000
    # Filter CIGN remains >4x smaller than Channel CIGN at same width
    assert p_c96 / p_f96 > 4.0


@pytest.mark.parametrize("dropout_prob", [0.0, 0.25])
def test_cifar10_models_respect_custom_dropout(dropout_prob):
    v = VanillaIGN(latent_dim=8, intermediate_dim=16, dropout_prob=dropout_prob)
    c = CIGNWithChannelConditioning(latent_dim=8, intermediate_dim=16, embedding_dim=4, dropout_prob=dropout_prob)
    f = CIGNWithFilterConditioning(latent_dim=8, intermediate_dim=16, embedding_dim=4, dropout_prob=dropout_prob)

    for net in (v, c, f):
        assert net.discriminator.dropout_1.p == pytest.approx(dropout_prob)
        assert net.generator.dropout_1.p == pytest.approx(dropout_prob)


def test_resnet_vanilla_ign_shapes_bottleneck_bounds_dropout_and_params():
    torch.manual_seed(0)
    small = ResNetVanillaIGN(
        data_channels=3, latent_dim=16, intermediate_dim=8, dropout_prob=0.2
    )
    x = torch.randn(4, 3, 32, 32, requires_grad=True)
    z = small.discriminator(x)
    assert z.shape == (4, 8, 4, 4)
    # No Sigmoid bottleneck: spatial latent spans both negative and positive values
    assert z.min().item() < 0.0 and z.max().item() > 0.0

    out = small.generator(z)
    assert out.shape == (4, 3, 32, 32)
    assert torch.all(out >= -1.0) and torch.all(out <= 1.0)

    out.abs().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    dropouts = [m.p for m in small.modules() if isinstance(m, torch.nn.Dropout)]
    assert len(dropouts) > 0
    assert all(p == pytest.approx(0.2) for p in dropouts)

    # Full CIFAR-10 configuration (ld=96, id=32 -> 4x4x32=512 bottleneck): ~16-17M params
    full = ResNetVanillaIGN(data_channels=3, latent_dim=96, intermediate_dim=32, dropout_prob=0.15)
    n_params = sum(p.numel() for p in full.parameters())
    assert 15_500_000 < n_params < 18_500_000


def test_resnet_vanilla_ign_uses_batchnorm_bias_free_convs_and_syncs_buffers():
    torch.manual_seed(0)
    src = ResNetVanillaIGN(
        data_channels=3, latent_dim=16, intermediate_dim=8, dropout_prob=0.15
    )
    dst = ResNetVanillaIGN(
        data_channels=3, latent_dim=16, intermediate_dim=8, dropout_prob=0.15
    )

    group_norms = [m for m in src.modules() if isinstance(m, torch.nn.GroupNorm)]
    batch_norms = [m for m in src.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    convs = [m for m in src.modules() if isinstance(m, torch.nn.Conv2d)]

    assert len(group_norms) == 0
    assert len(batch_norms) == 19
    assert isinstance(src.generator.entry_norm, torch.nn.BatchNorm2d)
    assert src.generator.entry_norm.num_features == 8
    assert len(convs) > 0
    assert all(conv.bias is None for conv in convs)

    src.train()
    x = torch.randn(4, 3, 32, 32)
    _ = src(x)
    sync_frozen_model(src, dst)
    for b_src, b_dst in zip(src.buffers(), dst.buffers()):
        assert torch.equal(b_src, b_dst)
