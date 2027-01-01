"""Composite channel-conditioned CIGN F = g o d for CIFAR-10."""

import torch
import torch.nn as nn

from CIFAR10.CIGN_channel.discriminator_with_channel_conditioning import (
    DiscriminatorWithChannelConditioning,
)
from CIFAR10.CIGN_channel.generator_with_channel_conditioning import (
    GeneratorWithChannelConditioning,
)


class CIGNWithChannelConditioning(nn.Module):
    def __init__(
        self,
        data_channels: int = 3,
        latent_dim: int = 96,
        intermediate_dim: int = 512,
        embedding_dim: int = 32,
        dropout_prob: float = 0.15,
        num_classes: int = 10,
        cond_channels: int = 1,
    ):
        super().__init__()
        self.discriminator = DiscriminatorWithChannelConditioning(
            input_channels=data_channels,
            latent_dim=latent_dim,
            output_dim=intermediate_dim,
            embedding_dim=embedding_dim,
            dropout_prob=dropout_prob,
            num_classes=num_classes,
            cond_channels=cond_channels,
        )
        self.generator = GeneratorWithChannelConditioning(
            input_dim=intermediate_dim,
            output_channels=data_channels,
            latent_dim=latent_dim,
            embedding_dim=embedding_dim,
            dropout_prob=dropout_prob,
            num_classes=num_classes,
            cond_channels=cond_channels,
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        return self.generator(*self.discriminator(x, y))
