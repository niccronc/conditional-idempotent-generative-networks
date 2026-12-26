"""Composite vanilla Idempotent Generative Network F = g o d for CIFAR-10."""

import torch
import torch.nn as nn

from CIFAR10.IGN_vanilla.discriminator import VanillaDiscriminator
from CIFAR10.IGN_vanilla.generator import VanillaGenerator


class VanillaIGN(nn.Module):
    def __init__(
        self,
        data_channels: int = 3,
        latent_dim: int = 96,
        intermediate_dim: int = 512,
        dropout_prob: float = 0.15,
    ):
        super().__init__()
        self.discriminator = VanillaDiscriminator(
            input_channels=data_channels,
            latent_dim=latent_dim,
            output_dim=intermediate_dim,
            dropout_prob=dropout_prob,
        )
        self.generator = VanillaGenerator(
            input_dim=intermediate_dim,
            output_channels=data_channels,
            latent_dim=latent_dim,
            dropout_prob=dropout_prob,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.generator(self.discriminator(x))
