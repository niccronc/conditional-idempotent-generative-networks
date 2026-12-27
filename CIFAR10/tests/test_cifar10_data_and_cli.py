"""Unit tests for CIFAR-10 picklable transforms, CLI defaults/overrides, and trainer setup."""

import pickle

import numpy as np
from PIL import Image
import pytest
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
import torch
from torch.utils.data import DataLoader, TensorDataset

from CIFAR10 import main as cifar_main
from CIFAR10.CIGN_channel.model_with_channel_conditioning import (
    CIGNWithChannelConditioning,
)
from CIFAR10.CIGN_filter.model_with_filter_conditioning import (
    CIGNWithFilterConditioning,
)
from CIFAR10.IGN_vanilla.model import VanillaIGN
from CIFAR10.data import build_cifar10_transforms
from common.lightning_modules import (
    IdempotentNetworkWithConditioning,
    VanillaIdempotentNetwork,
)
from common.metrics import MultiScaleFIDMetric
from common.training import MetricCallback
from common.transforms import AddGaussianNoise
from common.visualization import SampleGridCallback


def test_cifar10_transforms_are_picklable_and_respect_noise_and_hflip():
    train_clean, val_tf = build_cifar10_transforms(noise_std=0.0, horizontal_flip=True)
    train_noisy, _ = build_cifar10_transforms(noise_std=0.05, horizontal_flip=False)

    # Verify multiprocessing picklability
    train_clean = pickle.loads(pickle.dumps(train_clean))
    val_tf = pickle.loads(pickle.dumps(val_tf))
    train_noisy = pickle.loads(pickle.dumps(train_noisy))

    assert not any(isinstance(t, AddGaussianNoise) for t in train_clean.transforms)
    assert any(isinstance(t, AddGaussianNoise) for t in train_noisy.transforms)

    arr = np.full((32, 32, 3), 255, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    t_val = val_tf(img)
    assert t_val.shape == (3, 32, 32)
    assert torch.allclose(t_val, torch.ones_like(t_val))

    t_clean = train_clean(img)
    assert torch.allclose(t_clean, torch.ones_like(t_clean))

    torch.manual_seed(0)
    mid_img = Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8), mode="RGB")
    t_noisy = train_noisy(mid_img)
    assert t_noisy.shape == (3, 32, 32)
    assert t_noisy.min().item() >= -1.0 and t_noisy.max().item() <= 1.0
    assert not torch.allclose(t_noisy, val_tf(mid_img))


def test_cli_defaults_and_larger_capacity_override():
    defaults = cifar_main.argument_parser([])
    assert defaults.latent_dim == 96
    assert defaults.intermediate_dim == 512
    assert defaults.embedding_dim == 32
    assert defaults.dropout == pytest.approx(0.15)
    assert defaults.learning_rate == pytest.approx(1e-4)
    assert defaults.batch_size == 128
    assert defaults.num_epochs == 100
    assert defaults.conditioning == "channel"
    assert defaults.noise_std == pytest.approx(0.0)
    assert defaults.tightness_loss_ratio_cap is None
    assert defaults.num_mismatches is None
    assert defaults.sample_generation_every_n_epochs == 5
    assert defaults.metric_every_n_epochs == 5

    # Switching to larger capacity (ld=128) + noise injection + tightness loss cap purely via CLI
    large = cifar_main.argument_parser(
        [
            "-c",
            "filter",
            "-ld",
            "128",
            "--noise-std",
            "0.05",
            "--tightness-loss-ratio-cap",
            "1.5",
        ]
    )
    assert large.conditioning == "filter"
    assert large.latent_dim == 128
    assert large.noise_std == pytest.approx(0.05)
    assert large.tightness_loss_ratio_cap == pytest.approx(1.5)

    # Removed CLI flags must be rejected
    for removed in (
        "--strategy",
        "--no-hflip",
        "--clamp-prior",
        "--tight-clamp-ratio",
        "--sample-every-n-epochs",
    ):
        with pytest.raises(SystemExit):
            cifar_main.argument_parser([removed])


@pytest.mark.parametrize(
    ("conditioning", "expected_module_cls", "expected_net_cls"),
    [
        ("none", VanillaIdempotentNetwork, VanillaIGN),
        ("channel", IdempotentNetworkWithConditioning, CIGNWithChannelConditioning),
        ("filter", IdempotentNetworkWithConditioning, CIGNWithFilterConditioning),
    ],
)
def test_initialize_model_all_three_modes(
    conditioning, expected_module_cls, expected_net_cls
):
    args = cifar_main.argument_parser(
        [
            "-c",
            conditioning,
            "-ld",
            "8",
            "-id",
            "16",
            "-ed",
            "4",
            "--dropout",
            "0.2",
            "--tightness-loss-ratio-cap",
            "1.5",
        ]
    )
    module = cifar_main.initialize_model(args)

    assert isinstance(module, expected_module_cls)
    assert isinstance(module.model, expected_net_cls)
    assert module.image_shape == (3, 32, 32)
    assert module.clamp_range is None
    assert module.tightness_loss_ratio_cap == pytest.approx(1.5)
    assert module.model.discriminator.dropout_1.p == pytest.approx(0.2)


def test_build_trainer_configures_static_checkpoint_and_rgb_sample_grid(tmp_path):
    args = cifar_main.argument_parser(
        [
            "-c",
            "channel",
            "-ld",
            "8",
            "-id",
            "16",
            "-ed",
            "4",
            "-e",
            "1",
            "--out-dir",
            str(tmp_path),
            "--sample-generation-every-n-epochs",
            "1",
            "--num-mismatches",
            "2",
        ]
    )
    trainer = cifar_main.build_trainer(args, logging_timestamp=12345)

    ckpt_cbs = [cb for cb in trainer.callbacks if isinstance(cb, ModelCheckpoint)]
    grid_cbs = [cb for cb in trainer.callbacks if isinstance(cb, SampleGridCallback)]
    metric_cbs = [cb for cb in trainer.callbacks if isinstance(cb, MetricCallback)]
    assert len(ckpt_cbs) == 2
    assert ckpt_cbs[0].filename == "best"
    assert ckpt_cbs[0].monitor == "val/loss"
    assert ckpt_cbs[0].save_last is False
    assert ckpt_cbs[1].filename == "last"
    assert ckpt_cbs[1].monitor is None
    assert ckpt_cbs[1].save_last is False
    assert len(grid_cbs) == 1
    assert grid_cbs[0].image_shape == (3, 32, 32)
    assert grid_cbs[0].clamp_range is None
    assert len(metric_cbs) == 1
    assert metric_cbs[0].every_n_epochs == 5
    assert isinstance(metric_cbs[0].metric_fn, MultiScaleFIDMetric)
    assert metric_cbs[0].metric_fn.dims == (64, 192, 768, 2048)
    assert metric_cbs[0].metric_fn.samples_per_class == 250
    assert metric_cbs[0].metric_fn.total_samples == 2500

    # Setting --metric-every-n-epochs 0 omits MetricCallback
    disabled_args = cifar_main.argument_parser(
        ["--out-dir", str(tmp_path), "--metric-every-n-epochs", "0"]
    )
    disabled_trainer = cifar_main.build_trainer(disabled_args, logging_timestamp=12346)
    assert not any(isinstance(cb, MetricCallback) for cb in disabled_trainer.callbacks)

    # Verify static best.ckpt + last.ckpt + RGB sample grid written on a 1-epoch CPU fit
    pl.seed_everything(0)
    module = cifar_main.initialize_model(args)
    images = torch.rand(8, 3, 32, 32) * 2.0 - 1.0
    labels = torch.arange(8) % 10
    loader = DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=False)
    trainer.fit(module, loader, loader)

    ckpt_dir = tmp_path / "checkpoints_with_channel_conditioning" / "12345"
    assert sorted(p.name for p in ckpt_dir.glob("*.ckpt")) == [
        "best.ckpt",
        "last.ckpt",
    ]
    sample_png = tmp_path / "channel_conditioning" / "12345" / "samples" / "samples_epoch_0001.png"
    assert sample_png.exists()
    with Image.open(sample_png) as im:
        assert im.mode == "RGB"
        assert im.size == (10 * 32 + 11 * 2, 5 * 32 + 6 * 2)
