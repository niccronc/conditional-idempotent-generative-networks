"""ResNet spatial-bottleneck Vanilla IGN F = g o d for CIFAR-10 (32x32 RGB)."""

import torch
import torch.nn as nn


def _resolve_num_groups(channels: int, max_groups: int = 32) -> int:
    """Return the largest divisor of ``channels`` that is <= ``max_groups``."""
    for groups in range(min(channels, max_groups), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ResBlock(nn.Module):
    """Pre-activation residual block using GroupNorm, SiLU, and Dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout_prob: float = 0.15,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_resolve_num_groups(in_channels), in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_resolve_num_groups(out_channels), out_channels)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout(dropout_prob)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        h = self.conv2(self.dropout(self.act2(self.norm2(h))))
        return h + self.skip(x)


class ResNetDiscriminator(nn.Module):
    """ResNet encoder mapping (B, C_in, 32, 32) to a (B, output_dim, 4, 4) latent grid."""

    def __init__(
        self,
        input_channels: int = 3,
        latent_dim: int = 96,
        output_dim: int = 32,
        dropout_prob: float = 0.15,
    ) -> None:
        super().__init__()
        c = latent_dim
        self.stem = nn.Conv2d(input_channels, c, kernel_size=3, padding=1)

        # 32x32 -> 16x16
        self.block1 = ResBlock(c, c, dropout_prob=dropout_prob)
        self.down1 = nn.Conv2d(c, c * 2, kernel_size=3, stride=2, padding=1)

        # 16x16 -> 8x8
        self.block2 = ResBlock(c * 2, c * 2, dropout_prob=dropout_prob)
        self.down2 = nn.Conv2d(c * 2, c * 4, kernel_size=3, stride=2, padding=1)

        # 8x8 -> 4x4
        self.block3 = ResBlock(c * 4, c * 4, dropout_prob=dropout_prob)
        self.down3 = nn.Conv2d(c * 4, c * 4, kernel_size=3, stride=2, padding=1)

        # 4x4 spatial bottleneck (no Sigmoid saturation)
        self.block4 = ResBlock(c * 4, c * 4, dropout_prob=dropout_prob)
        self.out_norm = nn.GroupNorm(_resolve_num_groups(c * 4), c * 4)
        self.out_act = nn.SiLU()
        self.out_proj = nn.Conv2d(c * 4, output_dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.down1(self.block1(h))
        h = self.down2(self.block2(h))
        h = self.down3(self.block3(h))
        h = self.block4(h)
        return self.out_proj(self.out_act(self.out_norm(h)))


class ResNetGenerator(nn.Module):
    """ResNet decoder mapping (B, input_dim, 4, 4) to (B, C_out, 32, 32) in [-1, 1]."""

    def __init__(
        self,
        input_dim: int = 32,
        output_channels: int = 3,
        latent_dim: int = 96,
        dropout_prob: float = 0.15,
    ) -> None:
        super().__init__()
        c = latent_dim
        self.entry = nn.Conv2d(input_dim, c * 4, kernel_size=3, padding=1)
        self.block1 = ResBlock(c * 4, c * 4, dropout_prob=dropout_prob)

        # 4x4 -> 8x8
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c * 4, c * 4, kernel_size=3, padding=1),
        )
        self.block2 = ResBlock(c * 4, c * 4, dropout_prob=dropout_prob)

        # 8x8 -> 16x16
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c * 4, c * 2, kernel_size=3, padding=1),
        )
        self.block3 = ResBlock(c * 2, c * 2, dropout_prob=dropout_prob)

        # 16x16 -> 32x32
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c * 2, c, kernel_size=3, padding=1),
        )
        self.block4 = ResBlock(c, c, dropout_prob=dropout_prob)

        self.out_norm = nn.GroupNorm(_resolve_num_groups(c), c)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(c, output_channels, kernel_size=3, padding=1)
        self.final_activation = nn.Tanh()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.block1(self.entry(z))
        h = self.block2(self.up1(h))
        h = self.block3(self.up2(h))
        h = self.block4(self.up3(h))
        return self.final_activation(self.out_conv(self.out_act(self.out_norm(h))))


class ResNetVanillaIGN(nn.Module):
    """Composite ResNet-based Vanilla IGN F = g o d with a 4x4 spatial bottleneck."""

    def __init__(
        self,
        data_channels: int = 3,
        latent_dim: int = 96,
        intermediate_dim: int = 32,
        dropout_prob: float = 0.15,
    ) -> None:
        super().__init__()
        self.discriminator = ResNetDiscriminator(
            input_channels=data_channels,
            latent_dim=latent_dim,
            output_dim=intermediate_dim,
            dropout_prob=dropout_prob,
        )
        self.generator = ResNetGenerator(
            input_dim=intermediate_dim,
            output_channels=data_channels,
            latent_dim=latent_dim,
            dropout_prob=dropout_prob,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.generator(self.discriminator(x))
