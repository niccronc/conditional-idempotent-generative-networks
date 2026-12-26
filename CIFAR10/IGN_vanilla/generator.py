"""Unconditional 5-layer DCGAN-style generator (decoder) for vanilla IGN on CIFAR-10."""

import torch
import torch.nn as nn


class VanillaGenerator(nn.Module):
    def __init__(
        self,
        input_dim: int = 512,
        output_channels: int = 3,
        latent_dim: int = 96,
        dropout_prob: float = 0.15,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_channels = output_channels
        self.latent_dim = latent_dim
        self.dropout_prob = dropout_prob

        self.activation = nn.ReLU(True)
        self.final_activation = nn.Tanh()

        self.conv_1 = nn.ConvTranspose2d(input_dim, latent_dim * 8, 2, 1, 0, bias=False)
        self.conv_2 = nn.ConvTranspose2d(latent_dim * 8, latent_dim * 4, 4, 2, 1, bias=False)
        self.conv_3 = nn.ConvTranspose2d(latent_dim * 4, latent_dim * 2, 4, 2, 1, bias=False)
        self.conv_4 = nn.ConvTranspose2d(latent_dim * 2, latent_dim, 4, 2, 1, bias=False)
        self.conv_5 = nn.ConvTranspose2d(latent_dim, output_channels, 4, 2, 1, bias=False)

        self.dropout_1 = nn.Dropout(dropout_prob)
        self.dropout_2 = nn.Dropout(dropout_prob)
        self.dropout_3 = nn.Dropout(dropout_prob)
        self.dropout_4 = nn.Dropout(dropout_prob)

        self.batch_norm_1 = nn.BatchNorm2d(input_dim)
        self.batch_norm_2 = nn.BatchNorm2d(latent_dim * 8)
        self.batch_norm_3 = nn.BatchNorm2d(latent_dim * 4)
        self.batch_norm_4 = nn.BatchNorm2d(latent_dim * 2)
        self.batch_norm_5 = nn.BatchNorm2d(latent_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # (B, input_dim, 1, 1) -> (B, latent_dim * 8, 2, 2)
        out = self.activation(self.dropout_1(self.conv_1(self.batch_norm_1(z))))
        # -> (B, latent_dim * 4, 4, 4)
        out = self.activation(self.dropout_2(self.conv_2(self.batch_norm_2(out))))
        # -> (B, latent_dim * 2, 8, 8)
        out = self.activation(self.dropout_3(self.conv_3(self.batch_norm_3(out))))
        # -> (B, latent_dim, 16, 16)
        out = self.activation(self.dropout_4(self.conv_4(self.batch_norm_4(out))))
        # -> (B, output_channels, 32, 32)
        out = self.final_activation(self.conv_5(self.batch_norm_5(out)))
        return out
