"""Unconditional 5-layer DCGAN-style discriminator (encoder) for vanilla IGN on CIFAR-10."""

import torch
import torch.nn as nn


class VanillaDiscriminator(nn.Module):
    def __init__(
        self,
        input_channels: int = 3,
        latent_dim: int = 96,
        output_dim: int = 512,
        dropout_prob: float = 0.15,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.dropout_prob = dropout_prob

        self.activation = nn.LeakyReLU(0.2, inplace=True)
        self.final_activation = nn.Sigmoid()

        self.conv_1 = nn.Conv2d(input_channels, latent_dim, 4, 2, 1, bias=False)
        self.conv_2 = nn.Conv2d(latent_dim, latent_dim * 2, 4, 2, 1, bias=False)
        self.conv_3 = nn.Conv2d(latent_dim * 2, latent_dim * 4, 4, 2, 1, bias=False)
        self.conv_4 = nn.Conv2d(latent_dim * 4, latent_dim * 8, 4, 2, 1, bias=False)
        self.conv_5 = nn.Conv2d(latent_dim * 8, output_dim, 2, 1, 0, bias=False)

        self.dropout_1 = nn.Dropout(dropout_prob)
        self.dropout_2 = nn.Dropout(dropout_prob)
        self.dropout_3 = nn.Dropout(dropout_prob)
        self.dropout_4 = nn.Dropout(dropout_prob)
        self.dropout_5 = nn.Dropout(dropout_prob)

        self.batch_norm_1 = nn.BatchNorm2d(latent_dim)
        self.batch_norm_2 = nn.BatchNorm2d(latent_dim * 2)
        self.batch_norm_3 = nn.BatchNorm2d(latent_dim * 4)
        self.batch_norm_4 = nn.BatchNorm2d(latent_dim * 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, 3, 32, 32) -> (B, latent_dim, 16, 16)
        out = self.activation(self.dropout_1(self.conv_1(x)))
        # -> (B, latent_dim * 2, 8, 8)
        out = self.activation(self.dropout_2(self.conv_2(self.batch_norm_1(out))))
        # -> (B, latent_dim * 4, 4, 4)
        out = self.activation(self.dropout_3(self.conv_3(self.batch_norm_2(out))))
        # -> (B, latent_dim * 8, 2, 2)
        out = self.activation(self.dropout_4(self.conv_4(self.batch_norm_3(out))))
        # -> (B, output_dim, 1, 1)
        out = self.final_activation(self.dropout_5(self.conv_5(self.batch_norm_4(out))))
        return out
