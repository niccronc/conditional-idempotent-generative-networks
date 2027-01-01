"""Offline tests for CIFAR-10 in-memory multi-scale FID evaluation and dense RGB grids."""

import json

import numpy as np
from PIL import Image
import pytest
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from CIFAR10 import evaluate as eval_cli
from CIFAR10.CIGN_channel.model_with_channel_conditioning import (
    CIGNWithChannelConditioning,
)
from CIFAR10.CIGN_filter.model_with_filter_conditioning import (
    CIGNWithFilterConditioning,
)
from CIFAR10.IGN_vanilla.model import VanillaIGN
from CIFAR10.IGN_vanilla.resnet import ResNetVanillaIGN
from common.lightning_modules import (
    IdempotentNetworkWithConditioning,
    VanillaIdempotentNetwork,
)


class _MockMultiScaleExtractor(nn.Module):
    """Lightweight offline substitute for InceptionV3 returning 4D spatial feature maps."""

    def __init__(self, dims=(4, 8, 12, 16)):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv2d(3, dim, kernel_size=3, padding=1) for dim in dims]
        )

    def forward(self, x: torch.Tensor):
        return [conv(x) for conv in self.convs]


def test_cli_defaults_and_overrides():
    defaults = eval_cli.argument_parser(["--ckpt", "dummy.ckpt"])
    assert defaults.ckpt == "dummy.ckpt"
    assert defaults.conditioning == "none"
    assert defaults.backbone == "dcgan"
    assert defaults.latent_dim == 96
    assert defaults.intermediate_dim == 512
    assert defaults.embedding_dim == 32
    assert defaults.dropout == pytest.approx(0.15)
    assert defaults.num_classes == 10
    assert defaults.num_samples == 10000
    assert defaults.samples_per_class == 1000
    assert defaults.batch_size == 128
    assert defaults.dims == [64, 192, 768, 2048]
    assert defaults.wcfid_dims is None
    assert defaults.data_root == "cifar10"
    assert defaults.download is False
    assert defaults.out_dir == "eval_outputs"
    assert defaults.device == "auto"
    assert defaults.seed == 0
    assert defaults.skip_fid is False

    overrides = eval_cli.argument_parser(
        [
            "--ckpt",
            "model.ckpt",
            "-c",
            "channel",
            "-ld",
            "128",
            "-id",
            "256",
            "-ed",
            "16",
            "--dropout",
            "0.2",
            "--num-classes",
            "5",
            "--num-samples",
            "500",
            "--samples-per-class",
            "100",
            "-b",
            "64",
            "--dims",
            "64",
            "192",
            "768",
            "--wcfid-dims",
            "64",
            "192",
            "--data-root",
            "/tmp/cifar",
            "-d",
            "--out-dir",
            "/tmp/out",
            "--device",
            "cpu",
            "-s",
            "42",
            "--skip-fid",
        ]
    )
    assert overrides.conditioning == "channel"
    assert overrides.latent_dim == 128
    assert overrides.intermediate_dim == 256
    assert overrides.embedding_dim == 16
    assert overrides.dropout == pytest.approx(0.2)
    assert overrides.num_classes == 5
    assert overrides.num_samples == 500
    assert overrides.samples_per_class == 100
    assert overrides.batch_size == 64
    assert overrides.dims == [64, 192, 768]
    assert overrides.wcfid_dims == [64, 192]
    assert overrides.data_root == "/tmp/cifar"
    assert overrides.download is True
    assert overrides.out_dir == "/tmp/out"
    assert overrides.device == "cpu"
    assert overrides.seed == 42
    assert overrides.skip_fid is True

    # Explicit --wcfid-dims outside --dims must be rejected
    with pytest.raises(SystemExit):
        eval_cli.argument_parser(
            ["--ckpt", "model.ckpt", "--dims", "64", "192", "--wcfid-dims", "64", "768"]
        )


def test_evaluate_vanilla_ign_checkpoint_roundtrip_and_metrics(tmp_path):
    pl.seed_everything(0)
    dims = (4, 8, 12, 16)
    device = torch.device("cpu")

    images = torch.rand(24, 3, 32, 32) * 2.0 - 1.0
    labels = torch.arange(24) % 10
    dataset = TensorDataset(images, labels)
    loader = DataLoader(dataset, batch_size=4)

    net = VanillaIGN(data_channels=3, latent_dim=8, intermediate_dim=16, dropout_prob=0.15)
    module = VanillaIdempotentNetwork(
        model=net,
        lr=1e-3,
        image_shape=(3, 32, 32),
    )

    ckpt_path = tmp_path / "vanilla_cifar10.ckpt"
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=1,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.fit(module, loader)
    trainer.save_checkpoint(str(ckpt_path))

    loaded = eval_cli.load_trained_module(
        ckpt_path=ckpt_path,
        conditioning="none",
        latent_dim=8,
        intermediate_dim=16,
        dropout=0.15,
        device=device,
    )
    assert isinstance(loaded, VanillaIdempotentNetwork)
    assert loaded.image_shape == (3, 32, 32)
    assert loaded.clamp_range is None

    out_dir = tmp_path / "eval_vanilla"
    results = eval_cli.evaluate_module(
        module=loaded,
        conditioning="none",
        val_dataset=dataset,
        out_dir=out_dir,
        device=device,
        dims=dims,
        num_samples=20,
        batch_size=8,
        feature_extractor=_MockMultiScaleExtractor(dims=dims),
    )

    metrics_file = out_dir / "metrics.json"
    assert metrics_file.exists()
    saved_json = json.loads(metrics_file.read_text())
    assert saved_json["dims"] == list(dims)
    assert set(saved_json["overall_fid"].keys()) == {"FID_4", "FID_8", "FID_12", "FID_16"}
    assert all(np.isfinite(v) for v in saved_json["overall_fid"].values())

    grid_path = out_dir / "vanilla_ign_grid_5x5.png"
    assert grid_path.exists()
    with Image.open(grid_path) as img:
        assert img.mode == "RGB"
        assert img.size == (5 * 32 + 6 * 2, 5 * 32 + 6 * 2)
    assert "Overall FID" in eval_cli.format_metrics_summary(results)


def test_evaluate_channel_cign_checkpoint_auto_filters_wcfid_dims_and_grid(tmp_path):
    pl.seed_everything(0)
    # 10 classes * 10 samples/class = 100 total samples (> 16 so overall_fid covers all 4 dims),
    # while per-class count is 10 so dims >= 10 (12, 16) are auto-filtered out of wcfid_dims.
    dims = (4, 8, 12, 16)
    num_classes = 10
    samples_per_class = 10
    device = torch.device("cpu")

    images = torch.rand(num_classes * samples_per_class, 3, 32, 32) * 2.0 - 1.0
    labels = torch.arange(num_classes).repeat_interleave(samples_per_class)
    dataset = TensorDataset(images, labels)
    loader = DataLoader(dataset, batch_size=10)

    net = CIGNWithChannelConditioning(
        data_channels=3,
        latent_dim=8,
        intermediate_dim=16,
        embedding_dim=4,
        dropout_prob=0.15,
        num_classes=num_classes,
    )
    module = IdempotentNetworkWithConditioning(
        prior=None,
        model=net,
        lr=1e-3,
        num_classes=num_classes,
        num_mismatches=1,
        image_shape=(3, 32, 32),
    )

    ckpt_path = tmp_path / "cign_channel_cifar10.ckpt"
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=1,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.fit(module, loader)
    trainer.save_checkpoint(str(ckpt_path))

    loaded = eval_cli.load_trained_module(
        ckpt_path=ckpt_path,
        conditioning="channel",
        latent_dim=8,
        intermediate_dim=16,
        embedding_dim=4,
        dropout=0.15,
        num_classes=num_classes,
        device=device,
    )
    assert isinstance(loaded, IdempotentNetworkWithConditioning)
    assert loaded.image_shape == (3, 32, 32)
    assert loaded.clamp_range is None

    out_dir = tmp_path / "eval_cign_channel"
    results = eval_cli.evaluate_module(
        module=loaded,
        conditioning="channel",
        val_dataset=dataset,
        out_dir=out_dir,
        device=device,
        dims=dims,
        samples_per_class=samples_per_class,
        batch_size=10,
        num_classes=num_classes,
        feature_extractor=_MockMultiScaleExtractor(dims=dims),
    )

    metrics_file = out_dir / "metrics.json"
    assert metrics_file.exists()
    saved_json = json.loads(metrics_file.read_text())

    # All 4 dims evaluated for overall_fid
    assert set(saved_json["overall_fid"].keys()) == {"FID_4", "FID_8", "FID_12", "FID_16"}
    assert all(np.isfinite(v) for v in saved_json["overall_fid"].values())

    # Only dims < 10 (4, 8) evaluated for wcfid and per_class_fid
    assert saved_json["wcfid_dims"] == [4, 8]
    assert set(saved_json["wcfid"].keys()) == {"FID_4", "FID_8"}
    assert len(saved_json["per_class_fid"]) == num_classes
    for class_scores in saved_json["per_class_fid"].values():
        assert set(class_scores.keys()) == {"FID_4", "FID_8"}
    for key in ("FID_4", "FID_8"):
        stats = saved_json["wcfid"][key]
        assert stats["min"] <= stats["mean"] <= stats["max"]

    grid_path = out_dir / "cign_channel_grid_5x10.png"
    assert grid_path.exists()
    with Image.open(grid_path) as img:
        assert img.mode == "RGB"
        assert img.size == (10 * 32 + 11 * 2, 5 * 32 + 6 * 2)

    summary = eval_cli.format_metrics_summary(results)
    assert "Overall FID" in summary
    assert "Within-Class FID" in summary

    # Direct API validation rejects invalid explicit wcfid_dims
    with pytest.raises(ValueError, match="subset of dims"):
        eval_cli.evaluate_module(
            module=loaded,
            conditioning="channel",
            val_dataset=dataset,
            out_dir=tmp_path / "invalid_wcfid",
            device=device,
            dims=(4, 8),
            wcfid_dims=(4, 16),
            skip_fid=True,
        )


def test_evaluate_filter_cign_checkpoint_load_and_skip_fid(tmp_path):
    pl.seed_everything(0)
    device = torch.device("cpu")

    images = torch.rand(8, 3, 32, 32) * 2.0 - 1.0
    labels = torch.arange(8) % 10
    dataset = TensorDataset(images, labels)
    loader = DataLoader(dataset, batch_size=4)

    net = CIGNWithFilterConditioning(
        data_channels=3,
        latent_dim=8,
        intermediate_dim=16,
        embedding_dim=4,
        dropout_prob=0.15,
        num_classes=10,
    )
    module = IdempotentNetworkWithConditioning(
        prior=None,
        model=net,
        lr=1e-3,
        num_classes=10,
        num_mismatches=1,
        image_shape=(3, 32, 32),
    )

    ckpt_path = tmp_path / "cign_filter_cifar10.ckpt"
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=1,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.fit(module, loader)
    trainer.save_checkpoint(str(ckpt_path))

    loaded = eval_cli.load_trained_module(
        ckpt_path=ckpt_path,
        conditioning="filter",
        latent_dim=8,
        intermediate_dim=16,
        embedding_dim=4,
        dropout=0.15,
        num_classes=10,
        device=device,
    )
    assert isinstance(loaded, IdempotentNetworkWithConditioning)
    assert isinstance(loaded.model, CIGNWithFilterConditioning)

    out_dir = tmp_path / "eval_cign_filter_skip"
    results = eval_cli.evaluate_module(
        module=loaded,
        conditioning="filter",
        val_dataset=None,
        out_dir=out_dir,
        device=device,
        skip_fid=True,
    )

    assert "overall_fid" not in results
    assert "wcfid" not in results
    assert (out_dir / "metrics.json").exists()
    grid_path = out_dir / "cign_filter_grid_5x10.png"
    assert grid_path.exists()
    with Image.open(grid_path) as img:
        assert img.mode == "RGB"
        assert img.size == (10 * 32 + 11 * 2, 5 * 32 + 6 * 2)


def test_evaluate_resnet_vanilla_ign_checkpoint_roundtrip(tmp_path):
    pl.seed_everything(0)
    device = torch.device("cpu")

    parsed = eval_cli.argument_parser(
        ["--ckpt", "dummy.ckpt", "-c", "none", "--backbone", "resnet", "-ld", "8", "-id", "4"]
    )
    assert parsed.backbone == "resnet"

    images = torch.rand(8, 3, 32, 32) * 2.0 - 1.0
    labels = torch.zeros(8, dtype=torch.long)
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)

    net = ResNetVanillaIGN(data_channels=3, latent_dim=8, intermediate_dim=4, dropout_prob=0.15)
    module = VanillaIdempotentNetwork(model=net, lr=1e-3, image_shape=(3, 32, 32))

    ckpt_path = tmp_path / "resnet_vanilla.ckpt"
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=1,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.fit(module, loader)
    trainer.save_checkpoint(str(ckpt_path))

    loaded = eval_cli.load_trained_module(
        ckpt_path=ckpt_path,
        conditioning="none",
        backbone="resnet",
        latent_dim=8,
        intermediate_dim=4,
        dropout=0.15,
        device=device,
    )
    assert isinstance(loaded, VanillaIdempotentNetwork)
    assert isinstance(loaded.model, ResNetVanillaIGN)

    out_dir = tmp_path / "eval_resnet"
    eval_cli.evaluate_module(
        module=loaded,
        conditioning="none",
        val_dataset=None,
        out_dir=out_dir,
        device=device,
        skip_fid=True,
    )
    grid_path = out_dir / "vanilla_ign_grid_5x5.png"
    assert grid_path.exists()
    with Image.open(grid_path) as img:
        assert img.mode == "RGB"
        assert img.size == (5 * 32 + 6 * 2, 5 * 32 + 6 * 2)


def test_evaluate_channel_cign_cond_channels_roundtrip(tmp_path):
    pl.seed_everything(0)
    device = torch.device("cpu")

    defaults = eval_cli.argument_parser(["--ckpt", "dummy.ckpt"])
    assert defaults.cond_channels == 1

    parsed = eval_cli.argument_parser(
        ["--ckpt", "dummy.ckpt", "-c", "channel", "--cond-channels", "32"]
    )
    assert parsed.cond_channels == 32

    images = torch.rand(8, 3, 32, 32) * 2.0 - 1.0
    labels = torch.arange(8) % 10
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)

    prior = torch.distributions.Normal(torch.zeros(3, 32, 32), torch.ones(3, 32, 32))
    net = CIGNWithChannelConditioning(
        data_channels=3,
        latent_dim=8,
        intermediate_dim=16,
        embedding_dim=4,
        cond_channels=4,
    )
    module = IdempotentNetworkWithConditioning(
        prior=prior, model=net, lr=1e-3, num_mismatches=1, image_shape=(3, 32, 32)
    )

    ckpt_path = tmp_path / "channel_k4.ckpt"
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=1,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.fit(module, loader)
    trainer.save_checkpoint(str(ckpt_path))

    loaded = eval_cli.load_trained_module(
        ckpt_path=ckpt_path,
        conditioning="channel",
        latent_dim=8,
        intermediate_dim=16,
        embedding_dim=4,
        cond_channels=4,
        device=device,
    )
    assert isinstance(loaded, IdempotentNetworkWithConditioning)
    assert isinstance(loaded.model, CIGNWithChannelConditioning)
    assert loaded.model.discriminator.cond_channels == 4
    assert loaded.model.generator.cond_channels == 4
