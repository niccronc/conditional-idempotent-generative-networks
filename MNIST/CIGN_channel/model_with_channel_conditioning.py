import torch
import torch.nn as nn

from MNIST.CIGN_channel.discriminator_with_channel_conditioning import DiscriminatorWithChannelConditioning
from MNIST.CIGN_channel.generator_with_channel_conditioning import GeneratorWithChannelConditioning

class CIGNWithChannelConditioning(nn.Module):
    def __init__(self, data_channels=1, latent_dim=64, intermediate_dim=512, embedding_dim=5, dropout_prob=0.15, num_classes=10, cond_channels=1):
        super(CIGNWithChannelConditioning, self).__init__()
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

    def forward(self, x, y):
        return self.generator(*self.discriminator(x, y))
