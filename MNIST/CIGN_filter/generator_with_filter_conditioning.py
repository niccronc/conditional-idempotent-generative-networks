import torch
import torch.nn as nn

from common.ops import apply_channel_mixer_1x1, batch_channel_wise_2d_transpose_convolution

class GeneratorWithFilterConditioning(nn.Module):
    def __init__(self, 
                 input_dim=512, 
                 output_channels=1, 
                 latent_dim=64, 
                 embedding_dim=5,
                 dropout_prob=0.15,
                 num_classes=10,
                ):
        super(GeneratorWithFilterConditioning, self).__init__()
        self.input_dim = input_dim
        self.output_channels = output_channels
        self.latent_dim = latent_dim
        self.embedding_dim = embedding_dim
        self.dropout_prob = dropout_prob
        self.num_classes = num_classes

        # image layers
        
        self.kernel_1 = 2
        self.kernel_2 = 4
        self.kernel_3 = 3
        self.kernel_4 = 4
        self.kernel_5 = 4

        self.activation = nn.ReLU(True)
        self.final_activation = nn.Tanh()
        
        self.dropout_1 = nn.Dropout(self.dropout_prob)
        self.dropout_2 = nn.Dropout(self.dropout_prob)
        self.dropout_3 = nn.Dropout(self.dropout_prob)
        self.dropout_4 = nn.Dropout(self.dropout_prob)

        self.batch_norm_1 = nn.BatchNorm2d(self.input_dim)
        self.batch_norm_2 = nn.BatchNorm2d(self.latent_dim * 8)
        self.batch_norm_3 = nn.BatchNorm2d(self.latent_dim * 4)
        self.batch_norm_4 = nn.BatchNorm2d(self.latent_dim * 2)
        self.batch_norm_5 = nn.BatchNorm2d(self.latent_dim)

        self.channel_mixer_1 = nn.Linear(self.input_dim, self.latent_dim * 8)
        self.channel_mixer_2 = nn.Linear(self.latent_dim * 8, self.latent_dim * 4)
        self.channel_mixer_3 = nn.Linear(self.latent_dim * 4, self.latent_dim * 2)
        self.channel_mixer_4 = nn.Linear(self.latent_dim * 2, self.latent_dim)
        self.channel_mixer_5 = nn.Linear(self.latent_dim, self.output_channels)

        # labels layers

        self.label_embedder = nn.Embedding(num_embeddings=self.num_classes, embedding_dim=self.embedding_dim)
        self.linear_1 = nn.Linear(self.embedding_dim, self.input_dim * self.kernel_1 * self.kernel_1)
        self.linear_2 = nn.Linear(self.embedding_dim, (self.latent_dim * 8) * self.kernel_2 * self.kernel_2)
        self.linear_3 = nn.Linear(self.embedding_dim, (self.latent_dim * 4) * self.kernel_3 * self.kernel_3)
        self.linear_4 = nn.Linear(self.embedding_dim, (self.latent_dim * 2) * self.kernel_4 * self.kernel_4)
        self.linear_5 = nn.Linear(self.embedding_dim, self.latent_dim * self.kernel_5 * self.kernel_5)

        self.label_activation_function = nn.Tanh()

    def forward(self, input, label):

        label_embedded = self.label_embedder(label)        
        label_weight_layer_1 = self.label_activation_function(
            self.linear_1(label_embedded).view(-1, self.input_dim, self.kernel_1, self.kernel_1))
        label_weight_layer_2 = self.label_activation_function(
            self.linear_2(label_embedded).view(-1, self.latent_dim * 8, self.kernel_2, self.kernel_2))
        label_weight_layer_3 = self.label_activation_function(
            self.linear_3(label_embedded).view(-1, self.latent_dim * 4, self.kernel_3, self.kernel_3))
        label_weight_layer_4 = self.label_activation_function(
            self.linear_4(label_embedded).view(-1, self.latent_dim * 2, self.kernel_4, self.kernel_4))
        label_weight_layer_5 = self.label_activation_function(
            self.linear_5(label_embedded).view(-1, self.latent_dim, self.kernel_5, self.kernel_5))
        
        # input is input_dim x 1 x 1
        output = self.batch_norm_1(input)
        output = batch_channel_wise_2d_transpose_convolution(
            image = output,
            kernel = label_weight_layer_1,
            stride = 1,
            padding = 0,
            bias = None
        )
        output = apply_channel_mixer_1x1(output, self.channel_mixer_1)
        output = self.dropout_1(output)
        output = self.activation(output)

        # shape is (latent_dim*8) x 2 x 2
        output = self.batch_norm_2(output)
        output = batch_channel_wise_2d_transpose_convolution(
            image = output,
            kernel = label_weight_layer_2,
            stride = 2,
            padding = 1,
            bias = None
        )
        output = apply_channel_mixer_1x1(output, self.channel_mixer_2)
        output = self.dropout_2(output)
        output = self.activation(output)

        # shape is (latent_dim*4) x 4 * 4
        output = self.batch_norm_3(output)
        output = batch_channel_wise_2d_transpose_convolution(
            image = output,
            kernel = label_weight_layer_3,
            stride = 2,
            padding = 1,
            bias = None
        )
        output = apply_channel_mixer_1x1(output, self.channel_mixer_3)
        output = self.dropout_3(output)
        output = self.activation(output)

        # shape is (latent_dim*2) x 7 x 7
        output = self.batch_norm_4(output)
        output = batch_channel_wise_2d_transpose_convolution(
            image = output,
            kernel = label_weight_layer_4,
            stride = 2,
            padding = 1,
            bias = None
        )
        output = apply_channel_mixer_1x1(output, self.channel_mixer_4)
        output = self.dropout_4(output)
        output = self.activation(output)

        # shape is latent_dim x 14 x 14
        output = self.batch_norm_5(output)
        output = batch_channel_wise_2d_transpose_convolution(
            image = output,
            kernel = label_weight_layer_5,
            stride = 2,
            padding = 1,
            bias = None
        )
        output = apply_channel_mixer_1x1(output, self.channel_mixer_5)
        output = self.final_activation(output)

        # shape is output_channels x 28 x 28

        return output, label