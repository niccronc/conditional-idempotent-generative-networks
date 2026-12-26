"""Unit and integration tests for shared training utilities and CIGN Lightning module."""

from copy import deepcopy

import pytest
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from MNIST.CIGN_channel.model_with_channel_conditioning import CIGNWithChannelConditioning
from common.lightning_modules import IdempotentNetworkWithConditioning
from common.training import (
    create_mismatched_pairs,
    freeze_model,
    sample_prior,
    sync_frozen_model,
)


def test_create_mismatched_pairs_exhaustive_matches_all_other_labels():
    torch.manual_seed(0)
    x = torch.randn(4, 1, 8, 8)
    y = torch.tensor([0, 3, 7, 9])

    x_mism, y_mism = create_mismatched_pairs(x, y, num_classes=10, num_mismatches=None)

    assert x_mism.shape == (36, 1, 8, 8)
    assert y_mism.shape == (36,)
    for i, true_label in enumerate(y.tolist()):
        chunk_x = x_mism[i * 9 : (i + 1) * 9]
        chunk_y = y_mism[i * 9 : (i + 1) * 9]
        assert torch.all(chunk_x == x[i])
        assert set(chunk_y.tolist()) == set(range(10)) - {true_label}


@pytest.mark.parametrize("num_mismatches", [1, 3])
def test_create_mismatched_pairs_sampled_are_distinct_and_non_matching(num_mismatches):
    torch.manual_seed(1)
    x = torch.randn(8, 1, 4, 4)
    y = torch.arange(8) % 6

    x_mism, y_mism = create_mismatched_pairs(
        x, y, num_classes=6, num_mismatches=num_mismatches
    )

    assert x_mism.shape == (8 * num_mismatches, 1, 4, 4)
    assert y_mism.shape == (8 * num_mismatches,)
    for i, true_label in enumerate(y.tolist()):
        chunk_y = y_mism[i * num_mismatches : (i + 1) * num_mismatches].tolist()
        assert true_label not in chunk_y
        assert len(set(chunk_y)) == num_mismatches


def test_create_mismatched_pairs_validates_arguments():
    x = torch.randn(2, 1, 4, 4)
    y = torch.tensor([0, 1])

    with pytest.raises(ValueError, match="num_classes"):
        create_mismatched_pairs(x, y, num_classes=1)
    with pytest.raises(ValueError, match="num_mismatches"):
        create_mismatched_pairs(x, y, num_classes=5, num_mismatches=0)
    with pytest.raises(ValueError, match="num_mismatches"):
        create_mismatched_pairs(x, y, num_classes=5, num_mismatches=5)


def test_sync_frozen_model_copies_parameters_and_buffers_in_place():
    torch.manual_seed(2)
    src = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.BatchNorm2d(4))
    dst = freeze_model(deepcopy(src))

    # Mutate src parameters and BatchNorm running buffers
    x = torch.randn(4, 1, 8, 8) * 5.0 + 3.0
    src.train()
    _ = src(x)
    with torch.no_grad():
        for p in src.parameters():
            p.add_(1.5)

    sync_frozen_model(src, dst)

    for p_src, p_dst in zip(src.parameters(), dst.parameters()):
        assert torch.equal(p_src, p_dst)
        assert p_dst.requires_grad is False
    for b_src, b_dst in zip(src.buffers(), dst.buffers()):
        assert torch.equal(b_src, b_dst)


def test_sample_prior_clamping_and_dtype():
    torch.manual_seed(3)
    z_clamped = sample_prior(
        (64, 1, 16, 16),
        device=torch.device("cpu"),
        dtype=torch.float32,
        clamp_range=(-1.0, 1.0),
    )
    assert z_clamped.shape == (64, 1, 16, 16)
    assert z_clamped.dtype == torch.float32
    assert z_clamped.min().item() >= -1.0
    assert z_clamped.max().item() <= 1.0

    z_unclamped = sample_prior(
        (64, 1, 16, 16),
        device=torch.device("cpu"),
        dtype=torch.float64,
        clamp_range=None,
    )
    assert z_unclamped.dtype == torch.float64
    assert z_unclamped.abs().max().item() > 1.0


def test_generate_n_runs_without_grad_and_matches_shape():
    net = CIGNWithChannelConditioning(
        data_channels=1, latent_dim=8, intermediate_dim=16, embedding_dim=5
    ).eval()
    module = IdempotentNetworkWithConditioning(prior=None, model=net)

    samples = module.generate_n(n=5, label=4, device=torch.device("cpu"))
    assert samples.shape == (5, 1, 28, 28)
    assert samples.requires_grad is False
    assert torch.isfinite(samples).all()


def test_sampled_mismatches_training_smoke():
    pl.seed_everything(0)
    images = torch.rand(12, 1, 28, 28) * 2.0 - 1.0
    labels = torch.arange(12) % 10
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)

    net = CIGNWithChannelConditioning(
        data_channels=1, latent_dim=8, intermediate_dim=16, embedding_dim=5
    )
    module = IdempotentNetworkWithConditioning(
        prior=None,
        model=net,
        lr=1e-3,
        num_mismatches=2,
        clamp_prior=True,
    )

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=2,
        limit_val_batches=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.fit(module, loader, loader)
    assert trainer.global_step == 2
